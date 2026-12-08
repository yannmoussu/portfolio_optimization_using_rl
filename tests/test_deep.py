import json
from pathlib import Path

import numpy as np
import pytest
from test_data_backtest import prices_fixture

from portfolio_rl.allocation import AllocationCosts
from portfolio_rl.features import FeatureScaler, allocation_dataset

torch = pytest.importorskip("torch")
deep = pytest.importorskip("portfolio_rl.deep")
build_replay = deep.build_replay
double_dqn_targets = deep.double_dqn_targets
load_deep_policy = deep.load_deep_policy
train_double_dqn = deep.train_double_dqn


def test_double_dqn_selects_with_online_and_evaluates_with_target():
    online, target = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    with torch.no_grad():
        online.weight.zero_()
        target.weight.zero_()
        online.bias.copy_(torch.tensor([2.0, 1.0]))
        target.bias.copy_(torch.tensor([4.0, 9.0]))
    actual = double_dqn_targets(online, target, torch.zeros((1, 2)), torch.ones(1), 0.5)
    assert actual.item() == pytest.approx(3.0)
    assert not actual.requires_grad


def test_replay_next_signal_state_cannot_observe_the_following_open():
    training = allocation_dataset(prices_fixture()).iloc[:100]
    scaler = FeatureScaler.fit(training)
    replay = build_replay(training, 6, AllocationCosts(), scaler)
    altered = training.copy()
    altered["return"] *= 2
    changed = build_replay(altered, 6, AllocationCosts(), scaler)
    assert len(replay[0]) == len(training) * 36
    assert np.array_equal(replay[1], changed[1])
    assert not np.array_equal(replay[3], changed[3])


def test_training_checkpoint_round_trip_preserves_actions(tmp_path):
    training = allocation_dataset(prices_fixture()).iloc[:100]
    parameters = json.loads(Path("experiments/protocol_v2.json").read_text())["dqn"]
    parameters["updates"] = 20
    parameters["target_update_interval"] = 5
    checkpoint = tmp_path / "model.pt"
    policy, metadata = train_double_dqn(training, 6, AllocationCosts(), 7, parameters, checkpoint)
    restored = load_deep_policy(checkpoint)
    assert metadata["parameters"] == 5318
    assert np.isfinite(metadata["final_training_loss"])
    for _, row in training.iloc[:5].iterrows():
        assert restored(row, 0.5) == policy(row, 0.5)
