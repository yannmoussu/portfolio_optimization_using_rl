import numpy as np
import pandas as pd
import pytest

from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import MarketPanel, PortfolioCosts, align_prices, passive_backtest


def price_frames():
    dates = pd.bdate_range("2024-01-02", periods=75)
    rng = np.random.default_rng(42)
    result = {}
    for asset in ("SPY", "QQQ", "TLT"):
        close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, len(dates))))
        opening = close * np.exp(rng.normal(0, 0.003, len(dates)))
        result[asset] = pd.DataFrame(
            {
                "Open": opening,
                "Close": close,
                "High": np.maximum(opening, close) * 1.01,
                "Low": np.minimum(opening, close) * 0.99,
                "Volume": 1000,
            },
            index=dates,
        )
    return result


def run_episode(environment, first_action, monthly=False):
    observation, _ = environment.reset()
    assert observation.shape == (19,)
    assert observation.dtype == np.float32
    previous_month = None
    while True:
        month = environment.panel.dates[environment.index + 1].to_period("M")
        action = (
            first_action if previous_month is None or (monthly and month != previous_month) else 0
        )
        observation, _, terminated, truncated, _ = environment.step(action)
        assert np.isfinite(observation).all()
        assert not truncated
        previous_month = month
        if terminated:
            assert np.array_equal(observation, np.zeros(19))
            return environment.history
        assert observation[-4:].sum() == pytest.approx(1, abs=1e-6)
        assert (observation[-4:] >= 0).all()


@pytest.mark.parametrize("asset", ["SPY", "QQQ", "TLT"])
def test_constant_asset_then_hold_matches_passive_reference(asset):
    panel = align_prices(price_frames())
    environment = MultiAssetEnvironment(panel)
    history = run_episode(environment, environment.actions.index(asset))
    subset = MarketPanel(panel.assets, panel.dates[20:], panel.opens[20:], panel.closes[20:])
    weights = [float(name == asset) for name in panel.assets]
    reference = passive_backtest(subset, weights, "never")
    assert history.equity.iloc[-1] == pytest.approx(reference.equity.iloc[-1])
    assert history.cost.sum() == pytest.approx(reference.cost.sum())
    assert history.cost.iloc[1:].sum() == 0
    for name in panel.assets:
        assert np.allclose(history[f"shares_{name}"], reference[f"shares_{name}"])
    if asset == "SPY":
        assert np.allclose(history.reward, 0)
    final = history.iloc[-1]
    expected_reward = 10000 * np.log(final.equity / final.benchmark_equity)
    assert history.reward.sum() == pytest.approx(expected_reward, abs=1e-9)
    assert np.allclose(10000 + history.net_pnl.cumsum(), history.equity)


def test_monthly_equal_weight_actions_reproduce_passive_rebalancing():
    panel = align_prices(price_frames())
    environment = MultiAssetEnvironment(panel)
    history = run_episode(environment, environment.actions.index("equal_weight"), monthly=True)
    subset = MarketPanel(panel.assets, panel.dates[20:], panel.opens[20:], panel.closes[20:])
    reference = passive_backtest(subset, [1 / 3] * 3)
    assert history.equity.iloc[-1] == pytest.approx(reference.equity.iloc[-1])
    assert history.cost.sum() == pytest.approx(reference.cost.sum())
    for name in panel.assets:
        assert np.allclose(history[f"shares_{name}"], reference[f"shares_{name}"])


def test_observation_and_reward_do_not_see_the_following_execution_open():
    frames = price_frames()
    changed = {asset: frame.copy() for asset, frame in frames.items()}
    for frame in changed.values():
        frame.iloc[22:, frame.columns.get_loc("Open")] *= 1.02
        frame["High"] = np.maximum(frame.Open, frame.Close) * 1.01
        frame["Low"] = np.minimum(frame.Open, frame.Close) * 0.99
    original = MultiAssetEnvironment(align_prices(frames))
    altered = MultiAssetEnvironment(align_prices(changed))
    assert np.array_equal(original.reset()[0], altered.reset()[0])
    first = original.step(original.actions.index("QQQ"))
    second = altered.step(altered.actions.index("QQQ"))
    assert np.array_equal(first[0], second[0])
    assert first[1] == second[1]
    assert first[4]["valuation_date"] < frames["SPY"].index[22]


def test_future_closes_do_not_change_past_features_or_positions():
    frames = price_frames()
    changed = {asset: frame.copy() for asset, frame in frames.items()}
    for frame in changed.values():
        frame.iloc[22:, :4] *= 2
    original = MultiAssetEnvironment(align_prices(frames))
    altered = MultiAssetEnvironment(align_prices(changed))
    assert np.array_equal(original.reset()[0], altered.reset()[0])
    first = original.step(original.actions.index("equal_weight"))
    second = altered.step(altered.actions.index("equal_weight"))
    assert np.array_equal(first[0], second[0])
    assert first[1] == second[1]


def test_cash_action_reset_and_terminal_accounting():
    environment = MultiAssetEnvironment(align_prices(price_frames()), costs=PortfolioCosts())
    with pytest.raises(RuntimeError, match="reset"):
        environment.step(0)
    history = run_episode(environment, environment.actions.index("cash"))
    assert np.allclose(history.equity, 10000)
    assert history.cost.sum() == 0
    assert history.benchmark_cost.sum() > 0
    assert history.reward.sum() == pytest.approx(
        10000 * np.log(10000 / history.benchmark_equity.iloc[-1])
    )
    with pytest.raises(RuntimeError, match="reset"):
        environment.step(0)
    observation, _ = environment.reset(start_index=25, end_index=25)
    assert environment.history.empty
    assert np.array_equal(observation[-4:], [0, 0, 0, 1])
    _, _, terminated, _, info = environment.step(environment.actions.index("SPY"))
    assert terminated
    assert info["valuation_price"] == "open"


def test_switching_assets_charges_both_legs_and_can_liquidate_to_cash():
    panel = align_prices(price_frames())
    environment = MultiAssetEnvironment(panel)
    environment.reset(start_index=20, end_index=22)
    _, _, _, _, first = environment.step(environment.actions.index("SPY"))
    _, _, _, _, second = environment.step(environment.actions.index("QQQ"))
    sold = first["shares_SPY"] * panel.opens[22, panel.assets.index("SPY")]
    bought = second["shares_QQQ"] * panel.opens[22, panel.assets.index("QQQ")]
    assert second["cost"] > environment.costs.proportional * (sold + bought)
    assert second["shares_SPY"] == 0
    assert second["shares_QQQ"] > 0
    _, _, terminated, _, final = environment.step(environment.actions.index("cash"))
    assert terminated
    assert final["cost"] > 0
    assert final["cash"] == pytest.approx(final["equity"])
    assert all(final[f"shares_{asset}"] == 0 for asset in panel.assets)
    assert environment.history.reward.sum() == pytest.approx(
        10000 * np.log(final["equity"] / final["benchmark_equity"]), abs=1e-9
    )


@pytest.mark.parametrize("action", [-1, 6, 1.5, True])
def test_invalid_actions_leave_the_portfolio_unchanged(action):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    observation, _ = environment.reset()
    with pytest.raises(ValueError):
        environment.step(action)
    assert environment.history.empty
    assert np.array_equal(observation, environment.reset()[0])


def test_episode_bounds_and_action_menu_enforce_the_contract():
    panel = align_prices(price_frames())
    environment = MultiAssetEnvironment(panel)
    with pytest.raises(ValueError):
        environment.reset(start_index=19)
    with pytest.raises(ValueError):
        environment.reset(end_index=len(panel.dates) - 2)
    assert environment.actions == ("hold", "cash", "SPY", "QQQ", "TLT", "equal_weight")
    for weights in environment.action_weights[1:]:
        assert min(weights) >= 0
        assert sum(weights) <= 1
