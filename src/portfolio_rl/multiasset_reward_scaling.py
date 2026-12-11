import json
from pathlib import Path

import numpy as np
import torch

from portfolio_rl.multiasset_deep import train_policy


class RewardScaledEnvironment:
    def __init__(self, environment, multiplier):
        if (
            isinstance(multiplier, (bool, np.bool_))
            or not np.isfinite(multiplier)
            or multiplier <= 0
        ):
            raise ValueError("Reward multiplier must be finite and strictly positive")
        self.environment, self.multiplier = environment, float(multiplier)
        self.raw_rewards = []

    def __getattr__(self, name):
        return getattr(self.environment, name)

    def step(self, action):
        observation, reward, terminal, truncated, info = self.environment.step(action)
        self.raw_rewards.append(reward)
        learning_reward = float(self.multiplier * reward)
        return (
            observation,
            learning_reward,
            terminal,
            truncated,
            {**info, "learning_reward": learning_reward},
        )


def train_scaled_policy(environment, parameters, multiplier, seed, checkpoint):
    scaled = RewardScaledEnvironment(environment, multiplier)
    policy, details = train_policy(scaled, parameters, seed, checkpoint)
    checkpoint = Path(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    saved.update(
        {
            "training_reward_multiplier": scaled.multiplier,
            "environment_reward_scale": environment.reward_scale,
        }
    )
    torch.save(saved, checkpoint)
    rewards = np.asarray(scaled.raw_rewards)
    details.update(
        {
            "training_reward_multiplier": scaled.multiplier,
            "environment_reward_scale": environment.reward_scale,
            "training_reward_count": len(rewards),
            "raw_reward_mean": float(rewards.mean()),
            "raw_reward_std": float(rewards.std()),
            "raw_reward_abs_max": float(np.abs(rewards).max()),
            "learning_reward_mean": float(scaled.multiplier * rewards.mean()),
            "learning_reward_std": float(scaled.multiplier * rewards.std()),
            "learning_reward_abs_max": float(scaled.multiplier * np.abs(rewards).max()),
        }
    )
    checkpoint.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
    return policy, details
