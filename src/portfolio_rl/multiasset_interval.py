import json
import time
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from portfolio_rl.multiasset_deep import (
    DeepPolicy,
    ObservationScaler,
    QNetwork,
    ReplayBuffer,
    double_dqn_targets,
)


class ActionBlockEnvironment:
    def __init__(self, environment, interval=5, gamma=0.99):
        if isinstance(interval, bool) or not isinstance(interval, Integral) or interval < 1:
            raise ValueError("Action interval must be a positive integer")
        if not np.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError("Daily discount must be finite and in [0, 1]")
        self.environment, self.interval, self.gamma = environment, int(interval), float(gamma)
        self.hold_action = environment.actions.index("hold")

    def reset(self, start_index=None, end_index=None):
        return self.environment.reset(start_index, end_index)

    def step(self, action):
        first_signal = None
        reward, raw_reward, duration = 0.0, 0.0, 0
        for offset in range(self.interval):
            observation, daily_reward, terminal, truncated, info = self.environment.step(
                action if offset == 0 else self.hold_action
            )
            if offset == 0:
                first_signal = info["signal_date"]
            reward += self.gamma**offset * daily_reward
            raw_reward += daily_reward
            duration += 1
            if terminal or truncated:
                break
        return (
            observation,
            float(reward),
            terminal,
            truncated,
            {
                **info,
                "decision_signal_date": first_signal,
                "duration": duration,
                "continuation_discount": self.gamma**duration,
                "undiscounted_block_reward": float(raw_reward),
            },
        )

    @property
    def history(self):
        return self.environment.history


class DurationReplayBuffer(ReplayBuffer):
    def __init__(self, capacity, observation_size):
        super().__init__(capacity, observation_size)
        self.durations = np.empty(capacity, dtype=np.int64)

    def add(self, state, action, reward, successor, terminal, duration):
        if isinstance(duration, bool) or not isinstance(duration, Integral) or duration < 1:
            raise ValueError("Replay duration must be a positive integer")
        index = self.cursor
        super().add(state, action, reward, successor, terminal)
        self.durations[index] = duration

    def sample(self, size, rng):
        if not self.size:
            raise ValueError("Cannot sample an empty duration replay buffer")
        indices = rng.integers(self.size, size=size)
        return tuple(
            torch.from_numpy(values[indices])
            for values in (
                self.states,
                self.actions,
                self.rewards,
                self.successors,
                self.terminals,
                self.durations,
            )
        )


@torch.no_grad()
def duration_targets(online, target, successors, rewards, terminals, durations, daily_gamma):
    discounts = torch.pow(torch.full_like(rewards, daily_gamma), durations)
    return double_dqn_targets(online, target, successors, rewards, terminals, discounts)


def train_interval_policy(environment, parameters, interval, seed, checkpoint):
    started = time.perf_counter()
    torch.set_num_threads(parameters["threads"])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if parameters["device"] != "cpu":
        raise ValueError("The registered interval experiment uses CPU training")
    rng = np.random.default_rng(seed)
    scaler = ObservationScaler.fit(environment)
    blocks = ActionBlockEnvironment(environment, interval, parameters["gamma"])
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
    replay = DurationReplayBuffer(parameters["replay_capacity"], inputs)
    horizon = parameters["learning_starts"] + parameters["train_interval"] * (
        parameters["updates"] - 1
    )
    episode_length = parameters["episode_sessions"]
    last_start = len(environment.panel.dates) - 2 - episode_length
    if last_start < environment.lookback:
        raise ValueError("Training panel is too short for the registered episode length")
    updates, sessions, decisions, episodes = 0, 0, 0, 0
    terminal, observation, losses = True, None, []
    action_counts = np.zeros(actions, dtype=int)
    duration_counts = np.zeros(interval + 1, dtype=int)
    while updates < parameters["updates"]:
        if terminal:
            start = int(rng.integers(environment.lookback, last_start + 1))
            observation, _ = blocks.reset(start, start + episode_length - 1)
            episodes += 1
        epsilon = parameters["epsilon_start"] + (
            parameters["epsilon_end"] - parameters["epsilon_start"]
        ) * min(sessions / max(horizon * parameters["epsilon_decay_fraction"], 1), 1)
        state = scaler.transform(observation)
        if rng.random() < epsilon:
            action = int(rng.integers(actions))
        else:
            with torch.no_grad():
                action = int(network(torch.from_numpy(state)).argmax())
        successor, reward, terminal, truncated, info = blocks.step(action)
        if truncated:
            raise RuntimeError("The registered training episodes must end with explicit terminals")
        duration = info["duration"]
        replay.add(state, action, reward, scaler.transform(successor), terminal, duration)
        action_counts[action] += 1
        duration_counts[duration] += 1
        observation = successor
        sessions += duration
        decisions += 1
        while (
            updates < parameters["updates"]
            and sessions >= parameters["learning_starts"] + parameters["train_interval"] * updates
        ):
            states, chosen, rewards, successors, terminals, durations = replay.sample(
                parameters["batch_size"], rng
            )
            desired = duration_targets(
                network, target, successors, rewards, terminals, durations, parameters["gamma"]
            )
            actual = network(states).gather(1, chosen[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(actual, desired)
            if not torch.isfinite(loss):
                raise RuntimeError("Interval training produced a nonfinite loss")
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
                        "market_sessions": sessions,
                        "decision_transitions": decisions,
                        "huber_loss": float(loss.detach()),
                    }
                )
    if not horizon <= sessions <= horizon + interval - 1:
        raise RuntimeError("The daily-equivalent training budget was exceeded")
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
            "training_control_interval": interval,
            "daily_gamma": parameters["gamma"],
        },
        checkpoint,
    )
    pd.DataFrame(losses).to_csv(checkpoint.with_suffix(".csv"), index=False)
    daily_actions = action_counts.copy()
    daily_actions[blocks.hold_action] += sessions - decisions
    diagnostics = {
        "seed": seed,
        "updates": updates,
        "market_sessions_target": horizon,
        "market_sessions": sessions,
        "decision_transitions": decisions,
        "episodes_started": episodes,
        "training_control_interval": interval,
        "daily_gamma": parameters["gamma"],
        "parameters": sum(value.numel() for value in network.parameters()),
        "final_huber_loss": float(loss.detach()),
        "chosen_action_counts": dict(zip(environment.actions, action_counts.tolist(), strict=True)),
        "daily_action_counts": dict(zip(environment.actions, daily_actions.tolist(), strict=True)),
        "duration_counts": {
            str(index): int(count) for index, count in enumerate(duration_counts) if count
        },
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
