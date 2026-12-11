import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from portfolio_rl.multiasset_deep import (
    DeepPolicy,
    ObservationScaler,
    QNetwork,
    double_dqn_targets,
)


def all_action_transitions(environment):
    if not environment._initialized or environment._terminated:
        raise RuntimeError("Call reset before requesting simulator forks")
    successors, rewards, terminals, records = [], [], [], []
    for action in range(environment.action_count):
        fork = copy.copy(environment)
        fork._shares = environment._shares.copy()
        fork._benchmark_shares = environment._benchmark_shares.copy()
        fork._history = environment._history.copy()
        observation, reward, terminal, truncated, info = fork.step(action)
        if truncated:
            raise RuntimeError("Counterfactual episodes must use explicit terminal flags")
        successors.append(observation)
        rewards.append(reward)
        terminals.append(terminal)
        records.append(info)
    return np.stack(successors), np.asarray(rewards), np.asarray(terminals), tuple(records)


class AllActionReplayBuffer:
    def __init__(self, capacity, observation_size, actions):
        self.states = np.empty((capacity, observation_size), dtype=np.float32)
        self.rewards = np.empty((capacity, actions), dtype=np.float32)
        self.successors = np.empty((capacity, actions, observation_size), dtype=np.float32)
        self.terminals = np.empty((capacity, actions), dtype=np.float32)
        self.capacity, self.size, self.cursor = capacity, 0, 0

    def add(self, state, rewards, successors, terminals):
        index = self.cursor
        self.states[index], self.rewards[index] = state, rewards
        self.successors[index], self.terminals[index] = successors, terminals
        self.cursor = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, size, rng):
        if not self.size:
            raise ValueError("Cannot sample an empty all-action replay buffer")
        indices = rng.integers(self.size, size=size)
        return tuple(
            torch.from_numpy(values[indices])
            for values in (
                self.states,
                self.rewards,
                self.successors,
                self.terminals,
            )
        )


@torch.no_grad()
def all_action_targets(online, target, successors, rewards, terminals, gamma):
    if (
        successors.ndim != 3
        or rewards.shape != successors.shape[:2]
        or terminals.shape != rewards.shape
    ):
        raise ValueError("Every context/action reward requires an aligned successor and terminal")
    flat = successors.reshape(-1, successors.shape[-1])
    targets = double_dqn_targets(
        online, target, flat, rewards.flatten(), terminals.flatten(), gamma
    )
    return targets.reshape_as(rewards)


def train_counterfactual_policy(environment, parameters, seed, checkpoint):
    started = time.perf_counter()
    torch.set_num_threads(parameters["threads"])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if parameters["device"] != "cpu":
        raise ValueError("This registered experiment uses CPU training only")
    rng = np.random.default_rng(seed)
    scaler = ObservationScaler.fit(environment)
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
    replay = AllActionReplayBuffer(parameters["replay_capacity"], inputs, actions)
    updates, interactions, episodes = 0, 0, 0
    horizon = parameters["learning_starts"] + parameters["train_interval"] * (
        parameters["updates"] - 1
    )
    episode_length = parameters["episode_sessions"]
    last_start = len(environment.panel.dates) - 2 - episode_length
    if last_start < environment.lookback:
        raise ValueError("Training panel is too short for the registered episode length")
    terminal, observation, losses = True, None, []
    action_counts = np.zeros(actions, dtype=int)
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
        successors, rewards, terminals, branch_info = all_action_transitions(environment)
        successor, reward, terminal, truncated, info = environment.step(action)
        if (
            truncated
            or terminal != terminals[action]
            or reward != rewards[action]
            or not np.array_equal(successor, successors[action])
            or info != branch_info[action]
        ):
            raise RuntimeError("The chosen simulator fork differs from the actual training step")
        replay.add(state, rewards, scaler.transform(successors), terminals)
        action_counts[action] += 1
        observation = successor
        interactions += 1
        if (
            interactions < parameters["learning_starts"]
            or (interactions - parameters["learning_starts"]) % parameters["train_interval"]
        ):
            continue
        states, rewards, successors, terminals = replay.sample(parameters["batch_size"], rng)
        desired = all_action_targets(
            network, target, successors, rewards, terminals, parameters["gamma"]
        )
        actual = network(states)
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
            "training_method": "all_action_double_dqn",
            "counterfactual_actions_per_state": actions,
        },
        checkpoint,
    )
    pd.DataFrame(losses).to_csv(checkpoint.with_suffix(".csv"), index=False)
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
        "training_method": "all_action_double_dqn",
        "counterfactual_actions_per_state": actions,
        "counterfactual_transitions": interactions * actions,
        "counterfactual_transition_counts": dict.fromkeys(environment.actions, interactions),
        "optimizer_target_pairs": updates * parameters["batch_size"] * actions,
        "simulator_step_calls": interactions * (actions + 1),
        "behavior_fork_equality_verified": True,
        "replay_size": replay.size,
        "replay_capacity": replay.capacity,
    }
    checkpoint.with_suffix(".json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    return DeepPolicy(
        network, scaler, environment.observation_names, environment.actions
    ), diagnostics
