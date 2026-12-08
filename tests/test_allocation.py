import numpy as np
import pandas as pd
import pytest
from test_data_backtest import prices_fixture

from portfolio_rl.allocation import (
    AllocationCosts,
    allocation_backtest,
    allocation_heuristics,
    allocation_metrics,
    allocation_step,
)
from portfolio_rl.features import allocation_dataset, chronological_window, fit_market_states
from portfolio_rl.mdp import StateSpace


def test_full_investment_preserves_buy_hold_identity_with_entry_cost():
    dataset = allocation_dataset(prices_fixture()).iloc[:100]
    costs = AllocationCosts()
    path = allocation_backtest(dataset, allocation_heuristics()["buy_hold"], costs)
    first_cost = path.cost.iloc[0] / 10000
    expected = 10000 * (1 - first_cost) * np.prod(1 + dataset["return"])
    assert path.equity.iloc[-1] == pytest.approx(expected)
    assert path.cost.iloc[1:].sum() < 1e-8
    assert path.cash.abs().max() < 1e-8
    assert np.allclose(10000 + path.net_pnl.cumsum(), path.equity)
    assert allocation_metrics(path)["total_return"] == pytest.approx(expected / 10000 - 1)


def test_execution_uses_post_cost_capital_and_respects_band():
    costs = AllocationCosts(proportional=0.01, quadratic=0.001, band=0)
    net, next_weight, cost, trade = allocation_step(0, 0.6, 0.1, costs)
    assert trade == pytest.approx(0.6 * (1 - cost))
    assert cost == pytest.approx(0.01 * abs(trade) + 0.001 * trade**2)
    assert 1 + net == pytest.approx((1 - cost) * 1.06)
    assert next_weight == pytest.approx(0.66 / 1.06)
    net, _, cost, trade = allocation_step(0.58, 0.6, 0.1, AllocationCosts(band=0.05))
    assert cost == trade == 0
    assert net == pytest.approx(0.058)
    with pytest.raises(ValueError):
        allocation_step(0, 1.5, 0, costs)


def test_extended_features_and_bins_do_not_use_future_data():
    prices = prices_fixture()
    altered = prices.copy()
    altered.loc["2014-01-01":, ["Open", "High", "Low", "Close", "Volume"]] *= 3
    first, second = allocation_dataset(prices), allocation_dataset(altered)
    training, _ = chronological_window(first, "2014-01-01", "2015-12-31")
    other_training, _ = chronological_window(second, "2014-01-01", "2015-12-31")
    pd.testing.assert_frame_equal(training, other_training)
    _, first_bins = fit_market_states(training, first, StateSpace(price_bins=5))
    _, second_bins = fit_market_states(other_training, second, StateSpace(price_bins=5))
    assert np.array_equal(first_bins.edges, second_bins.edges)
    assert (training.exit_date < pd.Timestamp("2014-01-01")).all()


def test_policy_weights_are_observed_before_the_execution_open():
    prices = prices_fixture()
    dataset = allocation_dataset(prices).iloc[:100]
    future_open = dataset.execution_date.iloc[10]
    altered = prices.copy()
    altered.loc[future_open, "Open"] *= 1.005
    other_dataset = allocation_dataset(altered).loc[dataset.index]

    def policy(row, weight):
        return 0.6 if weight == 0 else 0.5 + 0.1 * weight

    original = allocation_backtest(dataset, policy)
    changed = allocation_backtest(other_dataset, policy)
    assert np.allclose(original.target.iloc[:11], changed.target.iloc[:11], atol=1e-14)
    assert np.allclose(
        original.signal_weight.iloc[:11], changed.signal_weight.iloc[:11], atol=1e-14
    )
