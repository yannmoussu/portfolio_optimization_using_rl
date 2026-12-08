from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 350000
    episode_length: int = 250
    alpha: float = 0.1
    epsilon_start: float = 0.8
    epsilon_end: float = 0.02

    def __post_init__(self):
        if self.steps < 1 or self.episode_length < 1 or not 0 < self.alpha <= 1:
            raise ValueError("Invalid training duration or learning rate")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Invalid exploration schedule")


def epsilon_greedy(values, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(len(values)))
    best = np.flatnonzero(values == values.max())
    return int(best[rng.integers(len(best))])


def td_update(table, state, action, reward, successor, gamma, alpha, next_action=None):
    continuation = table[successor].max() if next_action is None else table[successor, next_action]
    error = reward + gamma * continuation - table[state, action]
    table[state, action] += alpha * error


def train(model, algorithm, seed=0, config=None):
    if algorithm not in {"q_learning", "sarsa"}:
        raise ValueError("Choose q_learning or sarsa")
    config = config or TrainingConfig()
    rng = np.random.default_rng(seed)
    table = np.zeros((model.space.states, model.space.actions))
    visits = np.zeros_like(table, dtype=int)
    trace = []
    state = int(rng.integers(model.space.states))
    action = epsilon_greedy(table[state], config.epsilon_start, rng)
    for step in range(config.steps):
        fraction = min((step + 1) / max(1, config.steps * 0.8), 1)
        epsilon = config.epsilon_start + fraction * (config.epsilon_end - config.epsilon_start)
        successor, reward = model.sample(state, action, rng)
        next_action = epsilon_greedy(table[successor], epsilon, rng)
        td_update(
            table,
            state,
            action,
            reward,
            successor,
            model.gamma,
            config.alpha,
            next_action if algorithm == "sarsa" else None,
        )
        visits[state, action] += 1
        state, action = successor, next_action
        if (step + 1) % config.episode_length == 0:
            state = int(rng.integers(model.space.states))
            action = epsilon_greedy(table[state], epsilon, rng)
        if (step + 1) % max(1, config.steps // 20) == 0:
            residual = np.max(abs(model.action_values(table.max(axis=1)) - table))
            trace.append((step + 1, epsilon, residual, (visits > 0).mean()))
    return {
        "policy": table.argmax(axis=1),
        "q_values": table,
        "visits": visits,
        "trace": np.array(trace),
    }


def heuristic_policies(space, sigma_low=0.01, sigma_high=0.02):
    policies = {
        name: np.empty(space.states, dtype=int)
        for name in ("buy_hold", "cash", "no_trade", "threshold", "vol_target")
    }
    for state in range(space.states):
        q, p, v, _ = space.decode(state)
        policies["buy_hold"][state] = space.inventory_cap
        policies["cash"][state] = 0
        policies["no_trade"][state] = q
        policies["threshold"][state] = (
            space.inventory_cap
            if p < space.price_bins / 3
            else 0
            if p >= space.price_bins * 2 / 3
            else q
        )
        ratio = sigma_low / max((sigma_low, sigma_high)[v], 1e-12)
        policies["vol_target"][state] = np.clip(
            round(space.inventory_cap * ratio), 0, space.inventory_cap
        )
    return policies


def policy_diagnostics(model, policy, optimal_values, optimal_policy):
    values = model.evaluate(policy)
    occupancy = model.occupancy(policy)
    stationary = model.occupancy(policy, stationary=True)
    _, rewards = model.policy_transition(policy)
    decoded = np.array([model.space.decode(s) for s in range(model.space.states)])
    q, _, v, m = decoded.T
    initial_value = values[: model.space.market_states].mean()
    optimal_value = optimal_values[: model.space.market_states].mean()
    conditional = {}
    for name, mask in (
        ("reward_low_vol", v == 0),
        ("reward_high_vol", v == 1),
        ("reward_up", m == 2),
        ("reward_down", m == 0),
    ):
        mass = stationary[mask].sum()
        conditional[name] = float(stationary[mask] @ rewards[mask] / mass) if mass else None
    return {
        "discounted_reward": float(initial_value),
        "optimality_gap": float(optimal_value - initial_value),
        "weighted_agreement": float(occupancy @ (policy == optimal_policy)),
        "mean_inventory": float(stationary @ q),
        "trade_frequency": float(stationary @ (policy != q)),
        "mean_trade_size": float(stationary @ abs(policy - q)),
        "cash_fraction": float(stationary @ (q == 0)),
        "full_fraction": float(stationary @ (q == model.space.inventory_cap)),
        **conditional,
    }
