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
scaling = pytest.importorskip("portfolio_rl.multiasset_reward_scaling")
research = pytest.importorskip("portfolio_rl.multiasset_reward_research")


def small_training():
    original = json.loads(Path("experiments/multiasset_double_dqn.json").read_text())
    return {
        **original["training"],
        "updates": 4,
        "learning_starts": 8,
        "train_interval": 2,
        "episode_sessions": 5,
        "batch_size": 8,
        "replay_capacity": 32,
        "target_update_interval": 2,
    }


@pytest.mark.parametrize("multiplier", [0, -0.01, np.inf, np.nan, True])
def test_invalid_reward_multiplier_is_rejected(multiplier):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    with pytest.raises(ValueError, match="strictly positive"):
        scaling.RewardScaledEnvironment(environment, multiplier)


def test_only_learning_reward_changes_and_economic_history_keeps_original_units():
    panel = align_prices(price_frames())
    original = MultiAssetEnvironment(panel)
    scaled = scaling.RewardScaledEnvironment(MultiAssetEnvironment(panel), 0.01)
    old_observation, _ = original.reset(20, 27)
    new_observation, _ = scaled.reset(20, 27)
    np.testing.assert_array_equal(old_observation, new_observation)
    for action in [2, 0, 3, 0, 1, 4, 5, 0]:
        old_observation, old_reward, terminal, truncated, _ = original.step(action)
        new_observation, new_reward, new_terminal, new_truncated, info = scaled.step(action)
        np.testing.assert_array_equal(old_observation, new_observation)
        assert new_reward == pytest.approx(old_reward / 100)
        assert info["reward"] == old_reward
        assert info["learning_reward"] == new_reward
        assert new_terminal == terminal and new_truncated == truncated
    pd.testing.assert_frame_equal(original.history, scaled.history)
    assert terminal
    assert len(scaled.raw_rewards) == 8
    assert scaled.history.reward.sum() == pytest.approx(
        10000 * np.log(scaled.history.equity.iloc[-1] / scaled.history.benchmark_equity.iloc[-1])
    )


def test_unit_multiplier_recovers_original_training_predictions_and_budgets(tmp_path):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    first, original = deep.train_policy(environment, small_training(), 7, tmp_path / "old.pt")
    second, scaled = scaling.train_scaled_policy(
        environment, small_training(), 1.0, 7, tmp_path / "new.pt"
    )
    for key in ["updates", "interactions", "episodes_started", "action_counts"]:
        assert original[key] == scaled[key]
    assert scaled["interactions"] == scaled["training_reward_count"] == 14
    for index in range(20, 25):
        observation, _ = environment.reset(start_index=index)
        np.testing.assert_array_equal(first.q_values(observation), second.q_values(observation))


def test_scaled_training_repeats_and_roundtrips_with_original_loader(tmp_path):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    checkpoint = tmp_path / "scaled.pt"
    first, details = scaling.train_scaled_policy(environment, small_training(), 0.01, 7, checkpoint)
    second, _ = scaling.train_scaled_policy(
        environment, small_training(), 0.01, 7, tmp_path / "repeat.pt"
    )
    recovered = deep.load_policy(checkpoint, environment)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["training_reward_multiplier"] == 0.01
    assert saved["environment_reward_scale"] == environment.reward_scale == 10000
    assert details["learning_reward_std"] == pytest.approx(0.01 * details["raw_reward_std"])
    assert details["learning_reward_abs_max"] == pytest.approx(0.01 * details["raw_reward_abs_max"])
    for index in range(20, 25):
        observation, _ = environment.reset(start_index=index)
        np.testing.assert_array_equal(first.q_values(observation), second.q_values(observation))
        np.testing.assert_array_equal(first.q_values(observation), recovered.q_values(observation))


def test_positive_reward_scaling_preserves_the_exact_double_dqn_target_order():
    online, target = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    with torch.no_grad():
        online.weight.fill_(1)
        target.weight.fill_(2)
        online.bias.copy_(torch.tensor([2.0, 1.0]))
        target.bias.copy_(torch.tensor([4.0, 9.0]))
    observations = torch.ones((2, 2))
    rewards, terminals = torch.tensor([3.0, -1.0]), torch.tensor([0.0, 1.0])
    original = deep.double_dqn_targets(online, target, observations, rewards, terminals, 0.99)
    with torch.no_grad():
        for network in [online, target]:
            for parameter in network.parameters():
                parameter.mul_(0.01)
    scaled = deep.double_dqn_targets(online, target, observations, rewards * 0.01, terminals, 0.99)
    torch.testing.assert_close(scaled, original * 0.01)


def test_comparison_requires_all_registered_seed_and_ensemble_pairs():
    frame = pd.DataFrame(
        [
            {
                "window": "development",
                "strategy": strategy,
                "seed": seed,
                "total_return": 0.1,
                "net_log_growth": np.log(1.1),
                "costs": 5.0,
                "turnover": 1.0,
            }
            for strategy, seed in [("double_dqn", 0), ("ensemble", -1)]
        ]
    )
    compared = research.compare_reward_scales(frame, frame)
    assert len(compared) == 2
    assert (compared.net_log_growth_difference == 0).all()
    with pytest.raises(ValueError, match="matching reference"):
        research.compare_reward_scales(frame, frame.iloc[:1])
