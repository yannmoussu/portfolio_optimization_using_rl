import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from portfolio_rl.data import file_hash
from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset_deep import (
    DeepPolicy,
    ObservationScaler,
    QNetwork,
    ReplayBuffer,
    double_dqn_targets,
)


def training_probe_observations(environment, count, allocations=None):
    allocations = tuple(
        ("cash", *environment.panel.assets, "equal_weight") if allocations is None else allocations
    )
    allowed = {"cash", *environment.panel.assets, "equal_weight"}
    if not allocations or len(set(allocations)) != len(allocations) or set(allocations) - allowed:
        raise ValueError("Probe allocations must be distinct feasible portfolios")
    available = len(environment.panel.dates) - 2 - environment.lookback
    if (
        isinstance(count, bool)
        or not isinstance(count, (int, np.integer))
        or not 1 <= count <= available
    ):
        raise ValueError("Probe signal count must fit within valid training dates")
    probe = MultiAssetEnvironment(
        environment.panel,
        environment.costs,
        environment.initial_capital,
        environment.lookback,
        environment.benchmark,
    )
    indices = np.linspace(environment.lookback, len(environment.panel.dates) - 3, count, dtype=int)
    observations, dates, portfolios = [], [], []
    assets = environment.panel.assets
    for index in indices:
        observation, _ = probe.reset(start_index=int(index))
        for name in allocations:
            weights = np.array([float(asset == name) for asset in assets])
            if name == "equal_weight":
                weights[:] = 1 / len(assets)
            observations.append(
                np.r_[observation[: len(environment.feature_names)], weights, 1 - weights.sum()]
            )
            dates.append(str(environment.panel.dates[index].date()))
            portfolios.append(name)
    return np.asarray(observations, dtype=np.float32), np.asarray(dates), np.asarray(portfolios)


def verify_training_prefix(network, scaler, environment, seed, reference_checkpoint):
    saved = torch.load(reference_checkpoint, map_location="cpu", weights_only=True)
    if (
        saved["seed"] != seed
        or tuple(saved["observation_names"]) != environment.observation_names
        or tuple(saved["actions"]) != environment.actions
        or not np.array_equal(np.asarray(saved["mean"], dtype=scaler.mean.dtype), scaler.mean)
        or not np.array_equal(np.asarray(saved["scale"], dtype=scaler.scale.dtype), scaler.scale)
        or set(saved["state_dict"]) != set(network.state_dict())
        or any(
            not torch.equal(value, saved["state_dict"][name])
            for name, value in network.state_dict().items()
        )
    ):
        raise ValueError("Original training prefix differs from its frozen checkpoint")


def probe_statistics(values, previous=None):
    if values.ndim != 2 or not len(values) or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("Probe Q values must be finite observation-by-action matrices")
    if previous is not None and previous.shape != values.shape:
        raise ValueError("Probe observations and action schema must remain fixed")
    selected = values.argmax(axis=1)
    top = np.partition(values, -2, axis=1)[:, -2:]
    return {
        "observations": len(values),
        "changed_action_fraction": float(np.mean(selected != previous.argmax(axis=1)))
        if previous is not None
        else None,
        "mean_absolute_q_change": float(np.abs(values - previous).mean())
        if previous is not None
        else None,
        "mean_absolute_q_value": float(np.abs(values).mean()),
        "mean_action_gap": float((top[:, 1] - top[:, 0]).mean()),
        **{
            f"action_{index}_count": int((selected == index).sum())
            for index in range(values.shape[1])
        },
    }


def train_extended_policy(
    environment,
    parameters,
    baseline_updates,
    seed,
    checkpoint,
    reference_checkpoint,
    probe_updates,
    probe_signals=128,
    probe_allocations=None,
):
    started = time.perf_counter()
    if not 0 < baseline_updates < parameters["updates"]:
        raise ValueError("An extension must exceed a positive baseline update count")
    if (
        not probe_updates
        or list(probe_updates) != sorted(set(probe_updates))
        or (probe_updates[0] != baseline_updates or probe_updates[-1] != parameters["updates"])
    ):
        raise ValueError("Probe checkpoints must be ordered from the prefix to the final update")
    torch.set_num_threads(parameters["threads"])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if parameters["device"] != "cpu":
        raise ValueError("This registered experiment uses CPU training only")
    rng = np.random.default_rng(seed)
    scaler = ObservationScaler.fit(environment)
    probes, probe_dates, probe_portfolios = training_probe_observations(
        environment, probe_signals, probe_allocations
    )
    normalized_probes = torch.from_numpy(scaler.transform(probes))
    inputs, actions = environment.observation_shape[0], environment.action_count
    network = QNetwork(inputs, actions, parameters["hidden"])
    target = QNetwork(inputs, actions, parameters["hidden"])
    target.load_state_dict(network.state_dict())
    target.eval()
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=parameters["learning_rate"],
        weight_decay=parameters["weight_decay"],
    )
    replay = ReplayBuffer(parameters["replay_capacity"], inputs)
    updates, interactions, episodes = 0, 0, 0
    horizon = parameters["learning_starts"] + parameters["train_interval"] * (baseline_updates - 1)
    episode_length = parameters["episode_sessions"]
    last_start = len(environment.panel.dates) - 2 - episode_length
    if last_start < environment.lookback:
        raise ValueError("Training panel is too short for the registered episode length")
    terminal, observation, losses = True, None, []
    action_counts = np.zeros(actions, dtype=int)
    probe_rows, probe_q_values = [], []
    prefix_verified = False
    while updates < parameters["updates"]:
        if terminal:
            start = int(rng.integers(environment.lookback, last_start + 1))
            observation, _ = environment.reset(start, start + episode_length - 1)
            episodes += 1
        epsilon = parameters["epsilon_start"] + (
            parameters["epsilon_end"] - parameters["epsilon_start"]
        ) * min(interactions / max(horizon * parameters["epsilon_decay_fraction"], 1), 1)
        state = scaler.transform(observation)
        if rng.random() < epsilon:
            action = int(rng.integers(actions))
        else:
            with torch.no_grad():
                action = int(network(torch.from_numpy(state)).argmax())
        successor, reward, terminal, _, _ = environment.step(action)
        replay.add(state, action, reward, scaler.transform(successor), terminal)
        action_counts[action] += 1
        observation = successor
        interactions += 1
        if (
            interactions < parameters["learning_starts"]
            or (interactions - parameters["learning_starts"]) % parameters["train_interval"]
        ):
            continue
        states, chosen, rewards, successors, terminals = replay.sample(
            parameters["batch_size"], rng
        )
        desired = double_dqn_targets(
            network, target, successors, rewards, terminals, parameters["gamma"]
        )
        actual = network(states).gather(1, chosen[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(actual, desired)
        if not torch.isfinite(loss):
            raise RuntimeError("Training produced a nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), parameters["gradient_clip"])
        optimizer.step()
        updates += 1
        if updates % parameters["target_update_interval"] == 0:
            target.load_state_dict(network.state_dict())
            losses.append(
                {
                    "update": updates,
                    "interactions": interactions,
                    "huber_loss": float(loss.detach()),
                }
            )
        if updates == baseline_updates:
            verify_training_prefix(network, scaler, environment, seed, reference_checkpoint)
            prefix_verified = True
            prefix_interactions = interactions
            print(f"Verified exact {updates}-update training prefix for seed {seed}", flush=True)
        if updates in probe_updates:
            with torch.no_grad():
                values = network(normalized_probes).numpy().copy()
            row = probe_statistics(values, probe_q_values[-1] if probe_q_values else None)
            probe_rows.append({"update": updates, "interactions": interactions, **row})
            probe_q_values.append(values)
    if not prefix_verified:
        raise RuntimeError("The original training prefix was not verified")
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": network.state_dict(),
            "hidden": parameters["hidden"],
            "mean": scaler.mean.tolist(),
            "scale": scaler.scale.tolist(),
            "observation_names": list(environment.observation_names),
            "actions": list(environment.actions),
            "seed": seed,
            "training_updates": parameters["updates"],
            "exploration_schedule_reference_updates": baseline_updates,
        },
        checkpoint,
    )
    pd.DataFrame(losses).to_csv(checkpoint.with_suffix(".csv"), index=False)
    pd.DataFrame(probe_rows).to_csv(checkpoint.with_suffix(".probes.csv"), index=False)
    np.savez_compressed(
        checkpoint.with_suffix(".probes.npz"),
        updates=np.asarray(probe_updates),
        q_values=np.stack(probe_q_values),
        signal_dates=probe_dates,
        portfolios=probe_portfolios,
    )
    diagnostics = {
        "seed": seed,
        "updates": updates,
        "interactions": interactions,
        "episodes_started": episodes,
        "parameters": sum(value.numel() for value in network.parameters()),
        "final_huber_loss": float(loss.detach()),
        "action_counts": dict(zip(environment.actions, action_counts.tolist(), strict=True)),
        "training_first_date": str(environment.panel.dates[0].date()),
        "training_last_date": str(environment.panel.dates[-1].date()),
        "normalization_last_signal": str(environment.panel.dates[-3].date()),
        "elapsed_seconds": time.perf_counter() - started,
        "device": "cpu",
        "baseline_updates": baseline_updates,
        "exploration_horizon_interactions": horizon,
        "reference_prefix_verified": prefix_verified,
        "reference_prefix_interactions": prefix_interactions,
        "reference_checkpoint_sha256": file_hash(reference_checkpoint),
        "prefix_maximum_parameter_difference": 0.0,
        "probe_observations": len(probes),
        "probe_updates": list(probe_updates),
        "final_probe_changed_action_fraction": probe_rows[-1]["changed_action_fraction"],
        "probe_summary_sha256": file_hash(checkpoint.with_suffix(".probes.csv")),
        "probe_values_sha256": file_hash(checkpoint.with_suffix(".probes.npz")),
    }
    checkpoint.with_suffix(".json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    return DeepPolicy(
        network, scaler, environment.observation_names, environment.actions
    ), diagnostics
