import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, inputs, actions, hidden=(64, 64)):
        super().__init__()
        layers = []
        for width in hidden:
            layers.extend((nn.Linear(inputs, width), nn.ReLU()))
            inputs = width
        layers.append(nn.Linear(inputs, actions))
        self.layers = nn.Sequential(*layers)

    def forward(self, observations):
        return self.layers(observations)


@dataclass
class ObservationScaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, environment):
        count = len(environment.feature_names)
        signals = range(environment.lookback, len(environment.panel.dates) - 2)
        market = np.stack([environment.reset(start_index=index)[0][:count] for index in signals])
        return cls(market.mean(axis=0), np.maximum(market.std(axis=0), 1e-6))

    def transform(self, observation):
        count = len(self.mean)
        market = np.clip((observation[..., :count] - self.mean) / self.scale, -10, 10)
        return np.concatenate((market, 2 * observation[..., count:] - 1), axis=-1).astype(
            np.float32
        )


class ReplayBuffer:
    def __init__(self, capacity, observation_size):
        self.states = np.empty((capacity, observation_size), dtype=np.float32)
        self.successors = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminals = np.empty(capacity, dtype=np.float32)
        self.capacity, self.size, self.cursor = capacity, 0, 0

    def add(self, state, action, reward, successor, terminal):
        index = self.cursor
        self.states[index], self.successors[index] = state, successor
        self.actions[index], self.rewards[index], self.terminals[index] = action, reward, terminal
        self.cursor = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, size, rng):
        if not self.size:
            raise ValueError("Cannot sample an empty replay buffer")
        indices = rng.integers(self.size, size=size)
        return tuple(
            torch.from_numpy(values[indices])
            for values in (
                self.states,
                self.actions,
                self.rewards,
                self.successors,
                self.terminals,
            )
        )


@torch.no_grad()
def double_dqn_targets(online, target, successors, rewards, terminals, gamma):
    actions = online(successors).argmax(dim=1, keepdim=True)
    continuation = target(successors).gather(1, actions).squeeze(1)
    return rewards + gamma * (1 - terminals) * continuation


class DeepPolicy:
    def __init__(self, network, scaler, observation_names, actions):
        self.network = network.cpu().eval()
        self.scaler = scaler
        self.observation_names, self.actions = tuple(observation_names), tuple(actions)

    @torch.no_grad()
    def q_values(self, observation):
        values = self.scaler.transform(observation)
        if values.shape != (len(self.observation_names),):
            raise ValueError("Observation shape differs from the policy schema")
        return self.network(torch.from_numpy(values)).numpy()

    def __call__(self, observation):
        return int(self.q_values(observation).argmax())

    def validate(self, environment):
        if (
            self.observation_names != environment.observation_names
            or self.actions != environment.actions
        ):
            raise ValueError("Policy schema differs from the environment")


class EnsemblePolicy:
    def __init__(self, policies):
        if not policies:
            raise ValueError("At least one policy is required")
        self.policies = policies

    def __call__(self, observation):
        return int(
            np.mean([policy.q_values(observation) for policy in self.policies], axis=0).argmax()
        )


def load_policy(checkpoint, environment):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    network = QNetwork(len(saved["observation_names"]), len(saved["actions"]), saved["hidden"])
    network.load_state_dict(saved["state_dict"])
    scaler = ObservationScaler(
        np.array(saved["mean"], dtype=np.float32), np.array(saved["scale"], dtype=np.float32)
    )
    policy = DeepPolicy(network, scaler, saved["observation_names"], saved["actions"])
    policy.validate(environment)
    return policy


def train_policy(environment, parameters, seed, checkpoint):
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
    replay = ReplayBuffer(parameters["replay_capacity"], inputs)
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
    }
    checkpoint.with_suffix(".json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    return DeepPolicy(
        network, scaler, environment.observation_names, environment.actions
    ), diagnostics
