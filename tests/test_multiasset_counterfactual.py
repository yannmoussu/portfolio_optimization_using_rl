import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_environment import price_frames

from portfolio_rl.data import file_hash
from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import MarketPanel, align_prices

torch = pytest.importorskip("torch")
deep = pytest.importorskip("portfolio_rl.multiasset_deep")
counterfactual = pytest.importorskip("portfolio_rl.multiasset_counterfactual")
research = pytest.importorskip("portfolio_rl.multiasset_counterfactual_research")
folds = pytest.importorskip("portfolio_rl.multiasset_research")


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


@pytest.mark.parametrize("prefix", [[], [2, 0], [3, 1], [4, 5]])
def test_all_action_forks_match_independent_execution_without_changing_original(prefix):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    environment.reset(20, 30)
    for action in prefix:
        environment.step(action)
    before = copy.deepcopy(environment)
    successors, rewards, terminals, records = counterfactual.all_action_transitions(environment)
    assert environment.index == before.index
    assert environment._cash == before._cash
    assert environment._benchmark_cash == before._benchmark_cash
    assert environment._equity == before._equity
    assert environment._benchmark_equity == before._benchmark_equity
    np.testing.assert_array_equal(environment._shares, before._shares)
    np.testing.assert_array_equal(environment._benchmark_shares, before._benchmark_shares)
    pd.testing.assert_frame_equal(environment.history, before.history)
    assert successors.shape == (6, 19)
    for action in range(6):
        reference = copy.deepcopy(before)
        observation, reward, terminal, truncated, info = reference.step(action)
        np.testing.assert_array_equal(successors[action], observation)
        assert rewards[action] == reward
        assert terminals[action] == terminal
        assert not truncated
        assert records[action] == info


def test_terminal_forks_keep_final_open_mark_and_require_reset_after_actual_terminal():
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    with pytest.raises(RuntimeError, match="reset"):
        counterfactual.all_action_transitions(environment)
    environment.reset(20, 22)
    environment.step(2)
    environment.step(3)
    successors, _, terminals, records = counterfactual.all_action_transitions(environment)
    assert terminals.all()
    np.testing.assert_array_equal(successors, np.zeros((6, 19)))
    assert all(record["valuation_price"] == "open" for record in records)
    assert all(record["valuation_date"] == environment.panel.dates[24] for record in records)
    assert environment.index == 22
    environment.step(0)
    with pytest.raises(RuntimeError, match="reset"):
        counterfactual.all_action_transitions(environment)


def test_evaluation_prices_cannot_enter_any_training_fork():
    panel = align_prices(price_frames())
    window = {
        "train_end": str(panel.dates[44].date()),
        "start": str(panel.dates[45].date()),
        "end": str(panel.dates[-1].date()),
    }
    opens, closes = panel.opens.copy(), panel.closes.copy()
    opens[45:] *= 100
    closes[45:] *= 100
    altered = MarketPanel(panel.assets, panel.dates, opens, closes)
    results = []
    for candidate in [panel, altered]:
        training, _, _, _ = folds.prepare_fold(candidate, window, 20)
        environment = MultiAssetEnvironment(training)
        environment.reset(42, 42)
        results.append(counterfactual.all_action_transitions(environment))
    for index in range(3):
        np.testing.assert_array_equal(results[0][index], results[1][index])
    assert results[0][3] == results[1][3]
    assert all(record["valuation_date"] < pd.Timestamp(window["start"]) for record in results[0][3])


def test_replay_wraparound_preserves_entire_state_action_groups():
    replay = counterfactual.AllActionReplayBuffer(3, 2, 6)
    with pytest.raises(ValueError, match="empty"):
        replay.sample(1, np.random.default_rng(0))
    for index in range(5):
        rewards = index + np.arange(6)
        successors = np.repeat(rewards[:, None], 2, axis=1)
        replay.add(np.full(2, index), rewards, successors, np.full(6, index == 4))
    states, rewards, successors, terminals = replay.sample(200, np.random.default_rng(0))
    assert set(states[:, 0].tolist()) == {2, 3, 4}
    assert rewards.shape == terminals.shape == (200, 6)
    torch.testing.assert_close(rewards, states[:, :1] + torch.arange(6))
    torch.testing.assert_close(successors[:, :, 0], rewards)
    torch.testing.assert_close(terminals, (states[:, :1] == 4).float().expand_as(terminals))


def test_full_action_targets_keep_branch_order_online_selection_and_terminal_mask():
    online, target = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    with torch.no_grad():
        online.weight.copy_(torch.eye(2))
        online.bias.zero_()
        target.weight.zero_()
        target.bias.copy_(torch.tensor([10.0, 20.0]))
    successors = torch.tensor([[[2.0, 1.0], [1.0, 2.0]], [[3.0, 1.0], [0.0, 4.0]]])
    rewards = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    terminals = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    targets = counterfactual.all_action_targets(online, target, successors, rewards, terminals, 0.5)
    torch.testing.assert_close(targets, torch.tensor([[6.0, 12.0], [3.0, 14.0]]))
    assert not targets.requires_grad
    with pytest.raises(ValueError, match="aligned"):
        counterfactual.all_action_targets(online, target, successors, rewards[:1], terminals, 0.5)


def test_counterfactual_training_repeats_and_preserves_checkpoint_and_accounting(tmp_path):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    checkpoint = tmp_path / "models" / "window_seed_7.pt"
    first, details = counterfactual.train_counterfactual_policy(
        environment, small_training(), 7, checkpoint
    )
    second, _ = counterfactual.train_counterfactual_policy(
        environment, small_training(), 7, tmp_path / "second.pt"
    )
    restored = deep.load_policy(checkpoint, environment)
    assert details["updates"] == 4 and details["interactions"] == 14
    assert details["episodes_started"] == 3
    assert details["counterfactual_transitions"] == 84
    assert details["optimizer_target_pairs"] == 192
    assert details["simulator_step_calls"] == 98
    assert details["behavior_fork_equality_verified"]
    assert set(details["counterfactual_transition_counts"].values()) == {14}
    assert environment.reward_scale == 10000
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["training_method"] == "all_action_double_dqn"
    for index in range(20, 25):
        observation, _ = environment.reset(start_index=index)
        np.testing.assert_array_equal(first.q_values(observation), second.q_values(observation))
        np.testing.assert_array_equal(first.q_values(observation), restored.q_values(observation))
    details["checkpoint_sha256"] = file_hash(checkpoint)
    checkpoint.with_suffix(".json").write_text(json.dumps(details))
    (tmp_path / "training_details.json").write_text(json.dumps([{"window": "window", **details}]))
    protocol = {
        "windows": [{"name": "window"}],
        "seeds": [7],
        "assets": ["SPY", "QQQ", "TLT"],
        "training": small_training(),
    }
    research.verify_counterfactual_artifacts(tmp_path, protocol)
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        research.verify_counterfactual_artifacts(tmp_path, protocol)


def test_counterfactual_comparison_requires_every_seed_and_ensemble():
    rows = pd.DataFrame(
        [
            {
                "window": "window",
                "strategy": strategy,
                "seed": seed,
                "total_return": 0.1,
                "net_log_growth": np.log(1.1),
                "costs": 5,
                "turnover": 1,
            }
            for strategy, seed in [("double_dqn", 0), ("ensemble", -1)]
        ]
    )
    assert (research.compare_counterfactual_training(rows, rows).total_return_difference == 0).all()
    with pytest.raises(ValueError, match="matching reference"):
        research.compare_counterfactual_training(rows, rows.iloc[:1])
