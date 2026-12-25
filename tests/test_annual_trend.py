import numpy as np
import pandas as pd
import pytest

from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import MarketPanel

pytest.importorskip("torch")
trend = pytest.importorskip("portfolio_rl.annual_trend")
research = pytest.importorskip("portfolio_rl.multiasset_research")


def market(sessions=40):
    dates = pd.bdate_range("2001-01-01", periods=sessions)
    prices = np.full((sessions, 3), 100.0)
    return MarketPanel(("SPY", "QQQ", "TLT"), dates, prices.copy(), prices.copy())


def baseline():
    return {"lookback": 20, "costs": {"proportional": 0.0005, "quadratic": 0.0001}}


def test_leader_uses_only_complete_training_open_intervals_including_last_exit():
    panel = market()
    panel.closes[:, 1] = np.exp(np.arange(40) / 5)
    panel.opens[:21, 0] = 1
    panel.opens[-1, 2] = 110
    leader, info = trend.training_leader(panel, baseline())
    assert leader == "TLT"
    assert info["last_label_exit"] == str(panel.dates[-1].date())
    panel.opens[-1, 2] = 100
    assert trend.training_leader(panel, baseline())[0] == "cash"


@pytest.mark.parametrize(("growth", "expected"), [(0.00055, "cash"), (0.00065, "QQQ")])
def test_leader_compares_five_session_growth_to_both_entry_costs(growth, expected):
    panel = market()
    panel.opens[:, 1] *= np.exp(np.arange(40) * growth / 5)
    assert trend.training_leader(panel, baseline())[0] == expected


def test_leader_breaks_ties_in_registered_asset_order():
    panel = market()
    panel.opens[:] *= np.exp(np.arange(40)[:, None] * 0.01)
    assert trend.training_leader(panel, baseline())[0] == "SPY"
    panel.opens[:, 0] = 100
    assert trend.training_leader(panel, baseline())[0] == "QQQ"


def test_filter_uses_exact_annual_lag_strict_sign_and_actual_account_every_fifth_signal():
    panel = market(271)
    panel.closes[[0, 2], 1] = 150
    panel.closes[253:, 1] = 90
    panel.closes[[253, 258, 263, 268], 1] = [110, 100, 90, 120]
    panel.opens[254, 1] = 130
    environment = MultiAssetEnvironment(panel)
    seen = []

    def fallback(observation):
        seen.append((environment.index, observation[-4:].copy()))
        return environment.actions.index("TLT" if len(seen) == 1 else "hold")

    policy = trend.TrendPolicy(environment, "QQQ", fallback)
    history = research.rollout(environment, policy, 253, 268)
    assert [index for index, _ in seen] == [258, 263]
    np.testing.assert_allclose(seen[0][1], [0, 1, 0, 0], atol=1e-8)
    np.testing.assert_allclose(seen[1][1], [0, 0, 1, 0], atol=1e-8)
    assert history.action.iloc[::5].tolist() == ["QQQ", "TLT", "hold", "QQQ"]
    assert history.action[history.index % 5 != 0].eq("hold").all()
    assert history.shares_QQQ.iloc[0] == pytest.approx((10000 - history.cost.iloc[0]) / 130)
    assert history.shares_QQQ.iloc[:5].nunique() == 1
    assert history.shares_TLT.iloc[5:15].nunique() == 1
    assert history.cost.iloc[6:15].eq(0).all()
    assert history.valuation_date.iloc[-1] == panel.dates[-1]
    decisions = pd.DataFrame(policy.decisions)
    assert pd.to_datetime(decisions.signal_date).tolist() == list(panel.dates[253:269:5])
    assert decisions.leader.tolist() == ["QQQ"] * 4
    assert np.sign(decisions.trend).tolist() == [1, 0, -1, 1]
    assert decisions.fallback_used.tolist() == [False, True, True, False]
    assert decisions.action.tolist() == history.action.iloc[::5].tolist()


def test_changing_future_open_and_close_does_not_change_signal():
    actions = []
    for future in (1, 500):
        panel = market()
        panel.closes[22, 2] = 110
        panel.opens[23:] = future
        panel.closes[23:] = future
        environment = MultiAssetEnvironment(panel)
        policy = trend.TrendPolicy(environment, "TLT", None, horizon=1)
        observation, _ = environment.reset(22)
        actions.append(environment.actions[policy(observation)])
    assert actions == ["TLT", "TLT"]


def test_cash_ablation_exits_on_a_flat_trend_and_holds_units_between_decisions():
    panel = market()
    panel.closes[20, 0] = 110
    panel.closes[25, 0] = 110
    environment = MultiAssetEnvironment(panel)
    policy = trend.TrendPolicy(environment, "SPY", None, horizon=5)
    history = research.rollout(environment, policy, 20, 26)
    assert history.action.tolist() == ["SPY", "hold", "hold", "hold", "hold", "cash", "hold"]
    assert history.cost.iloc[5] > 0
    assert history.shares_SPY.iloc[5:].eq(0).all()
    assert history.equity.iloc[5] == history.equity.iloc[6]


def test_cash_leader_has_zero_trend_and_delegates_to_fallback():
    environment = MultiAssetEnvironment(market())
    policy = trend.TrendPolicy(environment, "cash", lambda obs: 2, horizon=20)
    history = research.rollout(environment, policy, 20, 25)
    assert history.action.iloc[::5].tolist() == ["SPY", "SPY"]
    assert [row["trend"] for row in policy.decisions] == [0, 0]
    assert all(row["fallback_used"] for row in policy.decisions)


@pytest.mark.parametrize("horizon", [True, 0, -1, 1.5])
def test_invalid_trend_horizon_rejected(horizon):
    environment = MultiAssetEnvironment(market())
    with pytest.raises(ValueError):
        trend.TrendPolicy(environment, "SPY", None, horizon=horizon)


def test_too_little_trend_history_rejected_before_negative_indexing():
    environment = MultiAssetEnvironment(market())
    observation, _ = environment.reset(20)
    with pytest.raises(ValueError):
        trend.TrendPolicy(environment, "SPY", None, horizon=21)(observation)


def test_bootstrap_retains_each_window_length_and_annualizes_over_all_marks():
    first = np.tile([0.001, -0.003], (7, 1))
    second = np.tile([-0.002, 0.005], (11, 1))
    interval = trend.paired_bootstrap([first, second], block_sessions=4, draws=200, seed=3)
    expected = np.expm1((first.sum(axis=0) + second.sum(axis=0)) * 252 / 18)
    assert interval.shape == (2, 2)
    np.testing.assert_allclose(interval, np.stack([expected, expected]))


def test_bootstrap_uses_paired_indices_and_contiguous_circular_blocks():
    alternating = np.tile([0.001, -0.001], 20)
    values = np.column_stack([alternating, alternating, alternating + 0.0002])
    paired = trend.paired_bootstrap([values], block_sessions=2, draws=256, seed=23)
    np.testing.assert_allclose(paired[:, :2], 0, atol=1e-12)
    np.testing.assert_allclose(paired[:, 2], np.expm1(0.0002 * 252))
    independent = trend.paired_bootstrap([values], block_sessions=1, draws=256, seed=23)
    assert independent[0, 0] < 0 < independent[1, 0]
    np.testing.assert_array_equal(independent[:, 0], independent[:, 1])
    np.testing.assert_allclose(
        (1 + independent[:, 2]) / (1 + independent[:, 0]), np.exp(0.0002 * 252)
    )
    repeated = trend.paired_bootstrap([values], block_sessions=1, draws=256, seed=23)
    np.testing.assert_array_equal(independent, repeated)


def test_bootstrap_wraps_blocks_at_the_window_boundary():
    values = np.array([[0.001], [-0.002], [0.001]])
    interval = trend.paired_bootstrap([values], block_sessions=2, draws=1024, seed=18)
    expected = np.expm1(np.array([[-0.003], [0.003]]) * 252 / 3)
    np.testing.assert_allclose(interval, expected)
