import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_environment import price_frames

from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import align_prices

torch = pytest.importorskip("torch")
deep = pytest.importorskip("portfolio_rl.multiasset_deep")
interval = pytest.importorskip("portfolio_rl.multiasset_interval")
driver = pytest.importorskip("portfolio_rl.multiasset_interval_research")
cadence = pytest.importorskip("portfolio_rl.multiasset_cadence")
research = pytest.importorskip("portfolio_rl.multiasset_research")


def small_parameters():
    parameters = json.loads(Path("experiments/multiasset_interval_training.json").read_text())[
        "training"
    ]
    return {
        **parameters,
        "updates": 4,
        "learning_starts": 8,
        "train_interval": 2,
        "episode_sessions": 7,
        "batch_size": 8,
        "replay_capacity": 32,
        "target_update_interval": 2,
    }


def test_block_rewards_preserve_daily_discounting_and_short_terminal_blocks():
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    blocks = interval.ActionBlockEnvironment(environment, 5, 0.9)
    with pytest.raises(RuntimeError, match="reset"):
        blocks.step(2)
    blocks.reset(20, 32)
    returns, durations, starts = [], [], []
    while True:
        observation, reward, terminal, truncated, info = blocks.step(3)
        returns.append(reward)
        durations.append(info["duration"])
        starts.append(info["decision_signal_date"])
        assert info["continuation_discount"] == pytest.approx(0.9 ** info["duration"])
        assert not truncated
        if terminal:
            assert np.array_equal(observation, np.zeros(19))
            break
    assert durations == [5, 5, 3]
    assert starts == environment.panel.dates[[20, 25, 30]].tolist()
    offsets = np.r_[0, np.cumsum(durations)[:-1]]
    actual = np.dot(0.9**offsets, returns)
    expected = np.dot(0.9 ** np.arange(13), environment.history.reward)
    assert actual == pytest.approx(expected, abs=1e-8)
    assert info["undiscounted_block_reward"] == pytest.approx(
        environment.history.reward.iloc[-3:].sum()
    )
    assert environment.history.valuation_price.iloc[-1] == "open"
    with pytest.raises(RuntimeError, match="reset"):
        blocks.step(0)


def test_block_execution_matches_the_deployed_five_session_wrapper():
    environment = MultiAssetEnvironment(align_prices(price_frames()))

    def policy(observation):
        return 3 if observation[-4] > 0.5 else 2

    expected = research.rollout(environment, cadence.CadencedPolicy(policy, 5), 20, 32)
    actual = research.rollout(interval.ActionBlockEnvironment(environment), policy, 20, 32)
    pd.testing.assert_frame_equal(actual, expected)


def test_duration_targets_use_actual_time_and_mask_terminal_continuation():
    online, target = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    with torch.no_grad():
        online.weight.zero_()
        target.weight.zero_()
        online.bias.copy_(torch.tensor([2.0, 1.0]))
        target.bias.copy_(torch.tensor([4.0, 9.0]))
    targets = interval.duration_targets(
        online,
        target,
        torch.zeros((3, 2)),
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([0.0, 0.0, 1.0]),
        torch.tensor([5, 2, 3]),
        0.9,
    )
    assert targets.tolist() == pytest.approx([1 + 4 * 0.9**5, 2 + 4 * 0.9**2, 3])
    assert not targets.requires_grad


def test_duration_replay_keeps_times_aligned_after_wraparound():
    replay = interval.DurationReplayBuffer(3, 2)
    with pytest.raises(ValueError, match="empty"):
        replay.sample(1, np.random.default_rng(0))
    with pytest.raises(ValueError, match="positive integer"):
        replay.add(np.zeros(2), 0, 0, np.zeros(2), False, 0)
    assert replay.size == 0
    for index in range(5):
        replay.add(
            np.full(2, index), index, index + 10, np.full(2, index + 1), index == 4, index + 1
        )
    states, actions, rewards, successors, terminals, durations = replay.sample(
        100, np.random.default_rng(0)
    )
    assert set(actions.tolist()) == {2, 3, 4}
    assert torch.equal(durations, actions + 1)
    assert torch.equal(states[:, 0], actions.float())
    assert torch.equal(successors[:, 0], actions.float() + 1)
    assert torch.equal(rewards, actions.float() + 10)
    assert torch.equal(terminals.bool(), actions == 4)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_action_intervals_are_rejected(value):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    with pytest.raises(ValueError, match="positive integer"):
        interval.ActionBlockEnvironment(environment, value)


@pytest.mark.parametrize("gamma", [-0.1, 1.1, np.nan])
def test_invalid_daily_discounts_are_rejected(gamma):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    with pytest.raises(ValueError, match="Daily discount"):
        interval.ActionBlockEnvironment(environment, gamma=gamma)


def test_interval_one_reproduces_original_daily_training(tmp_path):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    parameters = small_parameters()
    original, old = deep.train_policy(environment, parameters, 7, tmp_path / "daily.pt")
    candidate, new = interval.train_interval_policy(
        environment, parameters, 1, 7, tmp_path / "one.pt"
    )
    assert new["market_sessions"] == old["interactions"] == 14
    assert new["decision_transitions"] == 14
    for index in range(20, 25):
        observation, _ = environment.reset(start_index=index)
        assert np.array_equal(original.q_values(observation), candidate.q_values(observation))


def test_five_session_training_is_repeatable_and_keeps_budget_and_checkpoint(tmp_path):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    parameters = small_parameters()
    first, details = interval.train_interval_policy(
        environment, parameters, 5, 7, tmp_path / "first.pt"
    )
    second, _ = interval.train_interval_policy(
        environment, parameters, 5, 7, tmp_path / "second.pt"
    )
    restored = deep.load_policy(tmp_path / "first.pt", environment)
    assert details["updates"] == 4
    assert details["market_sessions_target"] == details["market_sessions"] == 14
    assert details["decision_transitions"] == 4
    assert details["duration_counts"] == {"2": 2, "5": 2}
    assert details["parameters"] == 5830
    assert np.isfinite(details["final_huber_loss"])
    observation, _ = environment.reset()
    assert np.array_equal(first.q_values(observation), second.q_values(observation))
    assert np.array_equal(first.q_values(observation), restored.q_values(observation))


def test_budget_finishes_an_action_block_instead_of_truncating_control(tmp_path):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    parameters = {**small_parameters(), "episode_sessions": 13}
    _, details = interval.train_interval_policy(
        environment, parameters, 5, 7, tmp_path / "model.pt"
    )
    assert details["market_sessions_target"] == 14
    assert details["market_sessions"] == 18
    assert details["duration_counts"] == {"3": 1, "5": 3}
    assert sum(details["daily_action_counts"].values()) == 18
    assert sum(details["chosen_action_counts"].values()) == 4


def test_training_comparison_requires_matching_seeds_and_windows():
    original = pd.DataFrame(
        [
            {
                "window": "one",
                "strategy": "ensemble",
                "seed": -1,
                "total_return": 0.1,
                "net_log_growth": np.log(1.1),
                "costs": 100,
                "turnover": 20,
            }
        ]
    )
    candidate = original.copy()
    candidate["total_return"] = 0.2
    compared = driver.compare_training(candidate, original)
    assert compared.total_return_difference.iloc[0] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="matching reference"):
        driver.compare_training(candidate, original.iloc[:0])
