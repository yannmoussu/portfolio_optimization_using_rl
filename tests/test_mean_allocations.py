import numpy as np
import pytest
from test_annual_trend import market

pytest.importorskip("torch")
allocation = pytest.importorskip("portfolio_rl.mean_allocations")
trend = pytest.importorskip("portfolio_rl.annual_trend")
research = pytest.importorskip("portfolio_rl.multiasset_research")


def fixed(env, *votes):
    return allocation.MeanAllocation(
        env, [lambda observation, vote=vote: env.actions.index(vote) for vote in votes]
    )


@pytest.mark.parametrize("count", [0, 1, 2, 4])
def test_three_networks_are_required(count):
    env = allocation.AllocationEnvironment(market())
    with pytest.raises(ValueError):
        fixed(env, *(["SPY"] * count))


@pytest.mark.parametrize("vote", ["hold", "cash", "SPY", "QQQ", "TLT", "equal_weight"])
def test_unanimity_preserves_original_action_and_hold_keeps_units(vote):
    panel = market()
    panel.opens[22, 1] = 170
    env = allocation.AllocationEnvironment(panel)
    env.reset(20)
    observation, *_ = env.step(env.actions.index("equal_weight"))
    action = fixed(env, vote, vote, vote)(observation)
    assert env.actions[action] == vote
    env.step(action)
    if vote == "hold":
        shares = env.history.filter(like="shares_")
        np.testing.assert_array_equal(shares.iloc[0], shares.iloc[1])
        assert env.history.cost.iloc[1] == env.history.turnover_fraction.iloc[1] == 0


@pytest.mark.parametrize(
    ("votes", "weights"),
    [
        (("SPY", "SPY", "QQQ"), [2 / 3, 1 / 3, 0, 0]),
        (("cash", "TLT", "equal_weight"), [1 / 9, 1 / 9, 4 / 9, 1 / 3]),
        (("hold", "QQQ", "SPY"), [1 / 3, 1 / 3, 0, 1 / 3]),
    ],
)
def test_one_net_order_includes_cash_and_both_cost_terms(votes, weights):
    env = allocation.AllocationEnvironment(market())
    observation, _ = env.reset(20)
    env.step(fixed(env, *votes)(observation))
    row = env.history.iloc[0]
    assert row.action == "mean_weights"
    traded = row[["value_SPY", "value_QQQ", "value_TLT"]].to_numpy(dtype=float)
    np.testing.assert_allclose(np.r_[traded, row.cash] / row.equity, weights, atol=1e-12)
    volume = traded.sum()
    cost = 0.0005 * volume + 0.0001 * (traded @ traded) / env.initial_capital
    assert row.cost == pytest.approx(cost, abs=1e-9)
    assert row.turnover_fraction == pytest.approx(volume / env.initial_capital)
    assert row.equity == pytest.approx(env.initial_capital - cost)


@pytest.mark.parametrize("future", [40, 250])
def test_mixed_hold_uses_drifted_close_weights_before_the_next_open(future):
    panel = market()
    panel.closes[21] = [100, 200, 100]
    panel.opens[22] = [future, 100, 100]
    panel.closes[22:] = future
    env = allocation.AllocationEnvironment(panel)
    env.reset(20)
    observation, *_ = env.step(env.actions.index("equal_weight"))
    env.step(fixed(env, "hold", "cash", "TLT")(observation))
    shares = env.history.filter(like="shares_").to_numpy()
    opening = shares * panel.opens[22]
    post = np.r_[opening[1], env.history.cash.iloc[1]]
    np.testing.assert_allclose(post / post.sum(), [1 / 12, 1 / 6, 5 / 12, 1 / 3])
    trade = opening[1] - opening[0]
    fee = 0.0005 * abs(trade).sum() + 0.0001 * (trade @ trade) / opening[0].sum()
    assert env.history.cost.iloc[1] == pytest.approx(fee, abs=1e-9)
    assert post.sum() + fee == pytest.approx(opening[0].sum())


def test_each_network_reads_the_same_live_account_only_on_fallback_dates():
    panel = market(271)
    panel.closes[[253, 258, 263, 268], 1] = [110, 90, 100, 120]
    env = allocation.AllocationEnvironment(panel)
    seen = []

    def voter(name):
        def choose(observation):
            seen.append((env.index, observation.copy()))
            return env.actions.index(name)

        return choose

    fallback = allocation.MeanAllocation(env, [voter(name) for name in ("SPY", "TLT", "cash")])
    history = research.rollout(env, trend.TrendPolicy(env, "QQQ", fallback), 253, 268)
    assert [index for index, _ in seen] == [258] * 3 + [263] * 3
    for calls, weights in [(seen[:3], [0, 1, 0, 0]), (seen[3:], [1 / 3, 0, 1 / 3, 1 / 3])]:
        for _, observed in calls:
            np.testing.assert_array_equal(observed, calls[0][1])
            np.testing.assert_allclose(observed[-4:], weights, atol=1e-7)
    assert history.action.iloc[::5].tolist() == ["QQQ", "mean_weights", "mean_weights", "QQQ"]
    between = history.loc[history.index % 5 != 0]
    assert between.action.eq("hold").all()
    assert between.cost.eq(0).all()
