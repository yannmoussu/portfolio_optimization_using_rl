import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_environment import price_frames

from portfolio_rl.data import file_hash
from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import align_prices

torch = pytest.importorskip("torch")
deep = pytest.importorskip("portfolio_rl.multiasset_deep")
long = pytest.importorskip("portfolio_rl.multiasset_long_training")
research = pytest.importorskip("portfolio_rl.multiasset_long_research")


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


def test_training_probes_use_feasible_fixed_states_without_resetting_training():
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    environment.reset(25, 30)
    environment.step(2)
    old_history, old_index = environment.history, environment.index
    probes, dates, portfolios = long.training_probe_observations(environment, 4)
    pd.testing.assert_frame_equal(environment.history, old_history)
    assert environment.index == old_index
    assert probes.shape == (20, 19)
    assert dates[0] == str(environment.panel.dates[environment.lookback].date())
    assert dates[-1] == str(environment.panel.dates[-3].date())
    for index in range(0, 20, 5):
        np.testing.assert_array_equal(
            probes[index : index + 5, :15], np.tile(probes[index, :15], (5, 1))
        )
        np.testing.assert_allclose(probes[index : index + 5, 15:].sum(axis=1), 1)
        assert (probes[index : index + 5, 15:] >= 0).all()
        assert portfolios[index : index + 5].tolist() == [
            "cash",
            "SPY",
            "QQQ",
            "TLT",
            "equal_weight",
        ]


@pytest.mark.parametrize("count", [0, 1000, True])
def test_invalid_training_probe_count_is_rejected(count):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    with pytest.raises(ValueError, match="signal count"):
        long.training_probe_observations(environment, count)


@pytest.mark.parametrize("allocations", [[], ["SPY", "SPY"], ["leveraged"]])
def test_invalid_training_probe_portfolios_are_rejected(allocations):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    with pytest.raises(ValueError, match="feasible portfolios"):
        long.training_probe_observations(environment, 4, allocations)


def test_fixed_state_probe_statistics_measure_action_changes_and_first_index_ties():
    previous = np.array([[2, 1, 0], [0, 2, 1]])
    values = np.array([[3, 1, 0], [1, 1, 2]])
    stats = long.probe_statistics(values, previous)
    assert stats["changed_action_fraction"] == 0.5
    assert stats["mean_action_gap"] == 1.5
    assert stats["action_0_count"] == stats["action_2_count"] == 1
    first = long.probe_statistics(np.ones((2, 3)))
    assert first["changed_action_fraction"] is None
    assert first["action_0_count"] == 2
    with pytest.raises(ValueError, match="fixed"):
        long.probe_statistics(values, previous[:1])


def test_extended_training_preserves_prefix_and_roundtrips_final_policy_and_probes(tmp_path):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    parameters = small_training()
    baseline = tmp_path / "baseline.pt"
    original, _ = deep.train_policy(environment, parameters, 7, baseline)
    checkpoint = tmp_path / "models" / "window_seed_7.pt"
    final_parameters = {**parameters, "updates": 12}
    first, details = long.train_extended_policy(
        environment, final_parameters, 4, 7, checkpoint, baseline, [4, 8, 12], 4
    )
    second, _ = long.train_extended_policy(
        environment, final_parameters, 4, 7, tmp_path / "repeat.pt", baseline, [4, 8, 12], 4
    )
    assert details["updates"] == 12
    assert details["interactions"] == 30
    assert details["reference_prefix_interactions"] == 14
    assert details["exploration_horizon_interactions"] == 14
    assert details["reference_prefix_verified"]
    assert details["prefix_maximum_parameter_difference"] == 0
    assert details["reference_checkpoint_sha256"] == file_hash(baseline)
    assert details["probe_observations"] == 20
    old_curve = pd.read_csv(baseline.with_suffix(".csv"))
    new_curve = pd.read_csv(checkpoint.with_suffix(".csv"))
    pd.testing.assert_frame_equal(old_curve, new_curve.iloc[: len(old_curve)])
    restored = deep.load_policy(checkpoint, environment)
    for index in range(20, 25):
        observation, _ = environment.reset(start_index=index)
        np.testing.assert_array_equal(first.q_values(observation), second.q_values(observation))
        np.testing.assert_array_equal(first.q_values(observation), restored.q_values(observation))
    assert any(
        not torch.equal(value, original.network.state_dict()[name])
        for name, value in first.network.state_dict().items()
    )
    probe_file = checkpoint.with_suffix(".probes.npz")
    probes = np.load(probe_file, allow_pickle=False)
    assert probes["updates"].tolist() == [4, 8, 12]
    observations, _, _ = long.training_probe_observations(environment, 4)
    with torch.no_grad():
        expected = first.network(torch.from_numpy(first.scaler.transform(observations))).numpy()
    np.testing.assert_array_equal(probes["q_values"][-1], expected)
    rows = pd.read_csv(checkpoint.with_suffix(".probes.csv"))
    expected_stats = long.probe_statistics(probes["q_values"][-1], probes["q_values"][-2])
    assert rows.changed_action_fraction.iloc[-1] == expected_stats["changed_action_fraction"]
    details["checkpoint_sha256"] = file_hash(checkpoint)
    checkpoint.with_suffix(".json").write_text(json.dumps(details))
    fits = [{"window": "window", **details}]
    (tmp_path / "training_details.json").write_text(json.dumps(fits))
    protocol = {"windows": [{"name": "window"}], "seeds": [7], "training": final_parameters}
    research.verify_training_artifacts(tmp_path, protocol)
    probe_file.write_bytes(probe_file.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        research.verify_training_artifacts(tmp_path, protocol)


@pytest.mark.parametrize("changed", ["weights", "mean", "seed"])
def test_mismatched_training_prefix_aborts_before_final_checkpoint(tmp_path, changed):
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    parameters = small_training()
    reference = tmp_path / "reference.pt"
    deep.train_policy(environment, parameters, 7, reference)
    saved = torch.load(reference, map_location="cpu", weights_only=True)
    if changed == "weights":
        next(iter(saved["state_dict"].values())).add_(1)
    elif changed == "mean":
        saved["mean"][0] += 1
    else:
        saved["seed"] += 1
    torch.save(saved, reference)
    destination = tmp_path / "rejected.pt"
    with pytest.raises(ValueError, match="training prefix"):
        long.train_extended_policy(
            environment,
            {**parameters, "updates": 8},
            4,
            7,
            destination,
            reference,
            [4, 8],
            4,
        )
    assert not destination.exists()


def test_training_budget_comparison_requires_every_seed_and_ensemble():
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
    assert (research.compare_training_budgets(rows, rows).total_return_difference == 0).all()
    with pytest.raises(ValueError, match="matching reference"):
        research.compare_training_budgets(rows, rows.iloc[:1])
