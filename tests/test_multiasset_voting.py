import numpy as np
import pandas as pd
import pytest
from test_environment import price_frames

from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import align_prices

torch = pytest.importorskip("torch")
voting = pytest.importorskip("portfolio_rl.multiasset_voting")
cadence = pytest.importorskip("portfolio_rl.multiasset_cadence")
research = pytest.importorskip("portfolio_rl.multiasset_research")


class FixedQ:
    def __init__(self, values):
        self.values = np.array(values, dtype=float)

    def q_values(self, observation):
        return self.values


def policies_for(votes):
    return [FixedQ(np.eye(6)[action]) for action in votes]


@pytest.mark.parametrize(
    ("votes", "expected", "fallback"),
    [([2, 2, 3], 2, False), ([1, 1, 1], 1, False), ([0, 0, 4], 0, False), ([2, 3, 4], 0, True)],
)
def test_strict_majority_and_no_majority_hold(votes, expected, fallback):
    policy = voting.MajorityVotePolicy(policies_for(votes), 6)
    assert policy(np.zeros(19)) == expected
    record = policy.records[-1]
    assert record["fallback_hold"] is fallback
    assert record["unanimous"] == (len(set(votes)) == 1)
    assert [record[f"vote_{index}"] for index in range(3)] == votes
    assert record["majority_count"] == max(votes.count(action) for action in votes)
    if fallback:
        assert expected not in votes


def test_positive_q_rescaling_cannot_change_the_votes_or_break_a_tie():
    values = np.array([[0, 0, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 100, 0, 0]])
    original = voting.MajorityVotePolicy([FixedQ(row) for row in values], 6)
    transformed = values * np.array([1, 1, 0.001])[:, None] + np.array([100, -20, 7])[:, None]
    rescaled = voting.MajorityVotePolicy([FixedQ(row) for row in transformed], 6)
    assert original(np.zeros(19)) == rescaled(np.zeros(19)) == 2
    assert original.records[-1]["mean_q_action"] == 3
    assert rescaled.records[-1]["mean_q_action"] == 2
    tied = voting.MajorityVotePolicy(
        [
            FixedQ(np.eye(6)[action] * scale)
            for action, scale in zip([2, 3, 4], [1, 10, 1000], strict=True)
        ],
        6,
    )
    assert tied(np.zeros(19)) == 0
    assert tied.records[-1]["mean_q_action"] == 4


@pytest.mark.parametrize("count", [0, 2, 4])
def test_exactly_three_frozen_networks_are_required(count):
    with pytest.raises(ValueError, match="exactly three"):
        voting.MajorityVotePolicy(policies_for([2] * count), 6)


@pytest.mark.parametrize("bad", [[1, 2], [np.nan] * 6, [np.inf] * 6])
def test_incompatible_or_nonfinite_predictions_are_rejected(bad):
    policy = voting.MajorityVotePolicy([FixedQ(bad), *policies_for([2, 2])], 6)
    with pytest.raises(ValueError):
        policy(np.zeros(19))
    assert not policy.records


def test_each_network_argmax_uses_the_first_action_when_q_values_tie():
    policy = voting.MajorityVotePolicy([FixedQ(np.zeros(6)) for _ in range(3)], 6)
    assert policy(np.zeros(19)) == 0
    assert policy.records[-1]["unanimous"]
    assert not policy.records[-1]["fallback_hold"]


def test_voting_uses_its_current_portfolio_and_keeps_five_session_execution():
    class PortfolioAwareQ:
        def __init__(self):
            self.observations = []

        def q_values(self, observation):
            self.observations.append(observation.copy())
            action = 3 if observation[-4] > 0.5 else 2
            return np.eye(6)[action]

    policies = [PortfolioAwareQ() for _ in range(3)]
    voter = voting.MajorityVotePolicy(policies, 6)
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    history = research.rollout(environment, cadence.CadencedPolicy(voter, 5), 20, 32)
    assert len(voter.records) == 3
    assert history.action.iloc[[0, 5, 10]].tolist() == ["SPY", "QQQ", "SPY"]
    for policy in policies:
        assert len(policy.observations) == 3
        assert policy.observations[0][-1] == 1
        assert policy.observations[1][-4] == 1
        assert policy.observations[2][-3] == 1
    held = np.arange(len(history)) % 5 != 0
    assert (history.loc[held, "action"] == "hold").all()
    assert (history.loc[held, "cost"] == 0).all()
    for asset in environment.panel.assets:
        assert (history[f"shares_{asset}"].diff().loc[held] == 0).all()


def test_comparison_matches_windows_and_rejects_missing_controls():
    original = pd.DataFrame(
        [
            {
                "window": "one",
                "strategy": "ensemble",
                "total_return": 0.1,
                "net_log_growth": np.log(1.1),
                "costs": 100,
                "turnover": 20,
            }
        ]
    )
    candidate = original.copy()
    candidate["total_return"] = 0.2
    candidate["costs"] = 50
    compared = voting.compare_ensembles(candidate, original)
    assert compared.total_return_difference.iloc[0] == pytest.approx(0.1)
    assert compared.costs_difference.iloc[0] == -50
    with pytest.raises(ValueError, match="matching mean-Q"):
        voting.compare_ensembles(candidate, original.iloc[:0])
