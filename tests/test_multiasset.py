import json

import numpy as np
import pandas as pd
import pytest

from portfolio_rl.multiasset import (
    PortfolioCosts,
    align_prices,
    passive_backtest,
    rebalance_trade,
    run_passive_comparison,
)


def prices(openings, dates=None):
    index = pd.to_datetime(dates) if dates else pd.bdate_range("2024-01-02", periods=len(openings))
    values = np.asarray(openings, dtype=float)
    return pd.DataFrame(
        {
            "Open": values,
            "Close": values,
            "High": values * 1.01,
            "Low": values * 0.99,
            "Volume": 1000,
        },
        index=index,
    )


def test_single_asset_matches_analytic_buy_hold_and_charges_only_entry():
    panel = align_prices({"SPY": prices([100, 100, 110, 90])})
    path = passive_backtest(panel, [1.0], "never", initial_capital=1000)
    entry_cost = path.cost.iloc[0]
    assert path.equity.iloc[-1] == pytest.approx((1000 - entry_cost) * 0.9)
    assert path.cost.iloc[1:].sum() == 0
    assert path.shares_SPY.nunique() == 1
    assert path.cash.max() < 1e-8
    assert np.allclose(1000 + path.net_pnl.cumsum(), path.equity)


def test_monthly_rebalance_restores_targets_after_prices_drift():
    dates = ["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"]
    panel = align_prices(
        {"A": prices([100, 100, 120, 120], dates), "B": prices([100, 100, 80, 80], dates)}
    )
    costs = PortfolioCosts(0, 0)
    monthly = passive_backtest(panel, [0.5, 0.5], "monthly", 1000, costs)
    held = passive_backtest(panel, [0.5, 0.5], "never", 1000, costs)
    assert monthly.rebalanced.tolist() == [True, True]
    assert monthly.weight_A.iloc[0] == pytest.approx(0.6)
    assert monthly.execution_weight_A.iloc[1] == pytest.approx(0.5)
    assert monthly.trade_notional_A.iloc[1] == pytest.approx(-100)
    assert monthly.trade_notional_B.iloc[1] == pytest.approx(100)
    assert held.rebalanced.tolist() == [True, False]
    assert held.weight_A.iloc[-1] == pytest.approx(0.6)


def test_execution_charges_both_sides_against_post_cost_capital():
    costs = PortfolioCosts(proportional=0.001, quadratic=0.0001)
    before, target = np.array([0.8, 0.2]), np.array([0.2, 0.8])
    cost, trade = rebalance_trade(before, target, costs)
    assert cost > 0.001
    assert cost == pytest.approx(0.001 * abs(trade).sum() + 0.0001 * np.square(trade).sum())
    assert np.allclose((before + trade) / (1 - cost), target)
    assert trade.sum() == pytest.approx(-cost)


def test_cash_and_position_values_reconcile_without_borrowing():
    panel = align_prices({"A": prices([100, 100, 120, 90]), "B": prices([100, 100, 80, 110])})
    path = passive_backtest(panel, [0.3, 0.2], "never", 1000, PortfolioCosts(0, 0))
    assert np.allclose(path.cash, 500)
    assert np.allclose(path.cash + path.value_A + path.value_B, path.equity)
    assert (path[["shares_A", "shares_B", "cash"]] >= 0).all().all()
    assert ((path.weight_A + path.weight_B) <= 1).all()


@pytest.mark.parametrize("weights", [[0.8, 0.8], [-0.1, 0.5], [np.nan, 0.2], [0.5]])
def test_invalid_or_leveraged_allocations_are_rejected(weights):
    panel = align_prices({"A": prices([100, 100, 100]), "B": prices([100, 100, 100])})
    with pytest.raises(ValueError):
        passive_backtest(panel, weights)


def test_missing_sessions_are_rejected_and_inception_dates_are_respected():
    full = prices([100, 100, 100, 100, 100])
    with pytest.raises(ValueError, match="Trading calendars differ"):
        align_prices({"A": full, "B": full.drop(full.index[2])})
    aligned = align_prices({"A": full, "B": full.iloc[1:]})
    assert aligned.dates[0] == full.index[1]
    assert len(aligned.dates) == 4


def test_comparison_outputs_use_identical_sessions_and_record_provenance(tmp_path):
    paths = {}
    for name, openings in {"SPY": [100, 100, 120, 90], "OTHER": [100, 100, 80, 110]}.items():
        paths[name] = tmp_path / f"{name}.csv"
        prices(openings).to_csv(paths[name], index_label="Date")
    output = tmp_path / "results"
    summary = run_passive_comparison(paths, output, start="2024-01-01", end="2024-01-31")
    portfolio = pd.read_csv(output / "portfolio.csv")
    benchmark = pd.read_csv(output / "benchmark.csv")
    manifest = json.loads((output / "manifest.json").read_text())
    assert portfolio.valuation_date.tolist() == benchmark.valuation_date.tolist()
    assert summary.observations.tolist() == [2, 2, 2]
    assert manifest["weights"] == [0.5, 0.5]
    assert manifest["cash_target"] == 0
    assert set(manifest["inputs"]) == set(paths)
    assert len(manifest["inputs"]["SPY"]["sha256"]) == 64


def test_individual_references_hold_one_asset_and_report_excess_returns(tmp_path):
    paths = {}
    data = {"SPY": [100, 100, 120, 90], "QQQ": [100, 100, 80, 110], "TLT": [100, 100, 95, 105]}
    for name, openings in data.items():
        paths[name] = tmp_path / f"{name}.csv"
        prices(openings).to_csv(paths[name], index_label="Date")
    output = tmp_path / "results"
    summary = run_passive_comparison(paths, output, "2024-01-01", "2024-01-31")
    metrics = summary.set_index("strategy")
    manifest = json.loads((output / "manifest.json").read_text())
    assert len(summary) == 4
    assert metrics.loc["SPY_buy_hold", "excess_return_vs_benchmark"] == 0
    benchmark = pd.read_csv(output / "benchmark.csv")
    for asset, openings in data.items():
        specification = manifest["strategies"][f"{asset}_buy_hold"]
        path = pd.read_csv(output / specification["file"])
        assert specification["rebalance"] == "never"
        assert path.execution_date.tolist() == benchmark.execution_date.tolist()
        assert path.valuation_date.tolist() == benchmark.valuation_date.tolist()
        assert path.cost.iloc[1:].sum() == 0
        assert path.rebalanced.sum() == 1
        assert np.allclose(path[f"weight_{asset}"], 1)
        for other in data.keys() - {asset}:
            assert (path[f"shares_{other}"] == 0).all()
        expected = (10000 - path.cost.iloc[0]) * openings[-1] / openings[1]
        assert path.equity.iloc[-1] == pytest.approx(expected)
        expected_excess = (
            metrics.loc[f"{asset}_buy_hold", "total_return"]
            - metrics.loc["SPY_buy_hold", "total_return"]
        )
        assert metrics.loc[f"{asset}_buy_hold", "excess_return_vs_benchmark"] == pytest.approx(
            expected_excess
        )


def test_benchmark_choice_remains_explicit_when_all_assets_are_compared(tmp_path):
    paths = {}
    for name, openings in {"SPY": [100, 100, 120, 90], "OTHER": [100, 100, 80, 110]}.items():
        paths[name] = tmp_path / f"{name}.csv"
        prices(openings).to_csv(paths[name], index_label="Date")
    output = tmp_path / "results"
    summary = run_passive_comparison(paths, output, "2024-01-01", "2024-01-31", benchmark="OTHER")
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["strategies"]["OTHER_buy_hold"]["file"] == "benchmark.csv"
    assert manifest["strategies"]["SPY_buy_hold"]["file"] == "buy_hold_SPY.csv"
    assert summary.set_index("strategy").loc["OTHER_buy_hold", "excess_return_vs_benchmark"] == 0
