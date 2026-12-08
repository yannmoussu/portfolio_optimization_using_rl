import os
import time

import numpy as np
import torch
from torch import nn

from portfolio_rl.allocation import signal_step
from portfolio_rl.features import FEATURE_COLUMNS, FeatureScaler


class QNetwork(nn.Module):
    def __init__(self, inputs, actions, hidden=(64, 64)):
        super().__init__()
        layers = []
        for width in hidden:
            layers.extend([nn.Linear(inputs, width), nn.ReLU()])
            inputs = width
        layers.append(nn.Linear(inputs, actions))
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.layers(inputs)


class DeepAllocationPolicy:
    def __init__(self, network, scaler, actions):
        self.network, self.scaler, self.actions = network.cpu().eval(), scaler, actions

    def __call__(self, row, weight):
        values = row[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        market = np.clip((values - self.scaler.mean) / self.scaler.scale, -10, 10)
        inputs = np.r_[market, 2 * weight - 1].astype(np.float32)
        with torch.no_grad():
            action = int(self.network(torch.from_numpy(inputs)).argmax())
        return action / (self.actions - 1)


def build_replay(training, actions, costs, scaler):
    market, next_market = scaler.transform(training), scaler.transform(training, "next_")
    returns = training["return"].to_numpy()
    states, successors, chosen, rewards = [], [], [], []
    for q in range(actions):
        weight = q / (actions - 1)
        current = np.column_stack([market, np.full(len(training), 2 * weight - 1)])
        for action in range(actions):
            net, next_weight, _, _ = signal_step(
                weight,
                action / (actions - 1),
                training.opening_gap.to_numpy(),
                training.session_return.to_numpy(),
                returns,
                costs,
            )
            states.append(current)
            successors.append(np.column_stack([next_market, 2 * next_weight - 1]))
            chosen.append(np.full(len(training), action, dtype=np.int64))
            rewards.append(10000 * (np.log1p(net) - np.log1p(returns)))
    return (
        np.concatenate(states).astype(np.float32),
        np.concatenate(successors).astype(np.float32),
        np.concatenate(chosen),
        np.concatenate(rewards).astype(np.float32),
    )


@torch.no_grad()
def double_dqn_targets(network, target, successors, rewards, gamma):
    next_actions = network(successors).argmax(dim=1, keepdim=True)
    continuation = target(successors).gather(1, next_actions).squeeze(1)
    return rewards + gamma * continuation


def train_double_dqn(training, actions, costs, seed, parameters, checkpoint):
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(os.environ.get("PORTFOLIO_RL_DEVICE", "cpu"))
    scaler = FeatureScaler.fit(training)
    replay = build_replay(training, actions, costs, scaler)
    states, successors, chosen, rewards = [
        torch.as_tensor(array, device=device) for array in replay
    ]
    network = QNetwork(states.shape[1], actions, parameters["hidden"]).to(device)
    target = QNetwork(states.shape[1], actions, parameters["hidden"]).to(device)
    target.load_state_dict(network.state_dict())
    target.eval()
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=parameters["learning_rate"],
        weight_decay=parameters["weight_decay"],
    )
    criterion = nn.SmoothL1Loss()
    losses = []
    for update in range(parameters["updates"]):
        indices = torch.as_tensor(
            rng.integers(len(states), size=parameters["batch_size"]), device=device
        )
        desired = double_dqn_targets(
            network, target, successors[indices], rewards[indices], parameters["gamma"]
        )
        actual = network(states[indices]).gather(1, chosen[indices, None]).squeeze(1)
        loss = criterion(actual, desired)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), parameters["gradient_clip"])
        optimizer.step()
        if (update + 1) % parameters["target_update_interval"] == 0:
            target.load_state_dict(network.state_dict())
            losses.append((update + 1, float(loss.detach().cpu())))
    network.cpu().eval()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": network.state_dict(),
            "scaler_mean": scaler.mean.tolist(),
            "scaler_scale": scaler.scale.tolist(),
            "hidden": parameters["hidden"],
            "actions": actions,
            "feature_columns": list(FEATURE_COLUMNS),
            "seed": seed,
        },
        checkpoint,
    )
    np.savetxt(
        checkpoint.with_suffix(".csv"),
        np.array(losses),
        delimiter=",",
        header="update,huber_loss",
        comments="",
    )
    policy = DeepAllocationPolicy(network, scaler, actions)
    return policy, {
        "elapsed_seconds": time.perf_counter() - started,
        "parameters": sum(value.numel() for value in network.parameters()),
        "replay_transitions": len(states),
        "device": str(device),
        "final_training_loss": losses[-1][1] if losses else float(loss.detach()),
    }


def load_deep_policy(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["feature_columns"] != list(FEATURE_COLUMNS):
        raise ValueError("Checkpoint feature schema differs from the current implementation")
    scaler = FeatureScaler(
        np.array(saved["scaler_mean"], dtype=np.float32),
        np.array(saved["scaler_scale"], dtype=np.float32),
    )
    network = QNetwork(len(FEATURE_COLUMNS) + 1, saved["actions"], saved["hidden"])
    network.load_state_dict(saved["state_dict"])
    return DeepAllocationPolicy(network, scaler, saved["actions"])
