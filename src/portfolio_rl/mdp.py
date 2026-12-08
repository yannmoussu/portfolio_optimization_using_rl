from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class StateSpace:
    inventory_cap: int = 5
    price_bins: int = 10

    def __post_init__(self):
        if self.inventory_cap < 1 or self.price_bins < 2:
            raise ValueError("Require positive inventory and at least two price bins")

    @property
    def market_states(self):
        return self.price_bins * 6

    @property
    def states(self):
        return (self.inventory_cap + 1) * self.market_states

    @property
    def actions(self):
        return self.inventory_cap + 1

    def encode(self, q, p, v, m):
        return ((q * self.price_bins + p) * 2 + v) * 3 + m

    def decode(self, state):
        q, market = divmod(int(state), self.market_states)
        p, vm = divmod(market, 6)
        v, m = divmod(vm, 3)
        return q, p, v, m


@dataclass(frozen=True)
class Reward:
    proportional: float = 0.0005
    quadratic: float = 0.01
    risk: float = 0.001
    carrying: float = 0.0

    def __post_init__(self):
        if any(not np.isfinite(x) or x < 0 for x in vars(self).values()):
            raise ValueError("Reward coefficients must be finite and nonnegative")

    def cost(self, delta, price):
        return self.proportional * price * abs(delta) + self.quadratic * delta**2

    def penalty(self, action, price, sigma):
        return 0.5 * self.risk * (action * price * sigma) ** 2

    def value(self, q, action, price, change, sigma):
        return (
            action * change
            - self.cost(action - q, price)
            - self.penalty(action, price, sigma)
            - self.carrying * action * price
        )


@dataclass
class TabularMDP:
    space: StateSpace
    outcomes: list
    gamma: float = 0.95

    def __post_init__(self):
        if not 0 <= self.gamma < 1:
            raise ValueError("Discount must be in [0, 1)")
        if len(self.outcomes) != self.space.states * self.space.actions:
            raise ValueError("One outcome distribution is required per state-action pair")
        rows, columns, masses = [], [], []
        self.expected_reward = np.empty(len(self.outcomes))
        self.cumulative = []
        for row, (successors, probabilities, rewards) in enumerate(self.outcomes):
            if (
                len(successors) == 0
                or not len(successors) == len(probabilities) == len(rewards)
                or not np.isfinite(probabilities).all()
                or not np.isfinite(rewards).all()
                or (probabilities < 0).any()
                or not np.isclose(probabilities.sum(), 1)
                or (successors < 0).any()
                or (successors >= self.space.states).any()
            ):
                raise ValueError("Invalid transition distribution")
            rows.extend([row] * len(successors))
            columns.extend(successors)
            masses.extend(probabilities)
            self.expected_reward[row] = probabilities @ rewards
            cdf = probabilities.cumsum()
            cdf[-1] = 1.0
            self.cumulative.append(cdf)
        self.transition = sparse.csr_matrix(
            (masses, (rows, columns)),
            shape=(len(self.outcomes), self.space.states),
        )

    def sample(self, state, action, rng):
        row = state * self.space.actions + action
        index = np.searchsorted(self.cumulative[row], rng.random(), side="right")
        successors, _, rewards = self.outcomes[row]
        return int(successors[index]), float(rewards[index])

    def action_values(self, values):
        return (self.expected_reward + self.gamma * (self.transition @ values)).reshape(
            self.space.states, self.space.actions
        )

    def policy_transition(self, policy):
        rows = np.arange(self.space.states) * self.space.actions + policy
        return self.transition[rows], self.expected_reward[rows]

    def evaluate(self, policy):
        transition, reward = self.policy_transition(policy)
        return spsolve(sparse.eye(self.space.states) - self.gamma * transition, reward)

    def occupancy(self, policy, stationary=False):
        transition, _ = self.policy_transition(policy)
        initial = np.zeros(self.space.states)
        initial[: self.space.market_states] = 1 / self.space.market_states
        if stationary:
            weights = initial
            for _ in range(10000):
                updated = 0.5 * (weights + transition.T @ weights)
                if np.max(abs(updated - weights)) < 1e-12:
                    return updated / updated.sum()
                weights = updated
            raise RuntimeError("Stationary distribution did not converge")
        weights = spsolve(
            sparse.eye(self.space.states) - self.gamma * transition.T,
            (1 - self.gamma) * initial,
        )
        return np.maximum(weights, 0) / np.maximum(weights, 0).sum()


def value_iteration(model, tolerance=1e-9, max_iterations=10000):
    values = np.zeros(model.space.states)
    for iteration in range(1, max_iterations + 1):
        action_values = model.action_values(values)
        updated = action_values.max(axis=1)
        if np.max(abs(updated - values)) < tolerance:
            policy = model.action_values(updated).argmax(axis=1)
            return policy, updated, iteration
        values = updated
    raise RuntimeError("Value iteration did not converge")


@dataclass(frozen=True)
class SyntheticConfig:
    price_min: float = 95.0
    price_max: float = 104.0
    sigma_low: float = 0.02
    sigma_high: float = 0.05
    momentum: float = 0.005
    impact: float = 0.0
    low_to_high: float = 0.05
    high_to_low: float = 0.20


def synthetic_model(space=None, reward=None, config=None, gamma=0.95):
    space = space or StateSpace()
    reward = reward or Reward()
    config = config or SyntheticConfig()
    prices = np.linspace(config.price_min, config.price_max, space.price_bins)
    shocks = np.arange(-5, 6) / 100
    regimes = np.array(
        [[1 - config.low_to_high, config.low_to_high], [config.high_to_low, 1 - config.high_to_low]]
    )
    outcomes = []
    for state in range(space.states):
        q, p, v, m = space.decode(state)
        price = prices[p]
        sigma = (config.sigma_low, config.sigma_high)[v]
        probabilities = np.exp(-0.5 * (shocks / sigma) ** 2)
        probabilities /= probabilities.sum()
        for action in range(space.actions):
            raw = price * (1 + shocks + (m - 1) * config.momentum)
            raw += config.impact * (action - q)
            new_p = np.abs(raw[:, None] - prices).argmin(axis=1)
            new_m = np.sign(new_p - p).astype(int) + 1
            successors = np.array(
                [
                    space.encode(action, pp, vv, mm)
                    for vv in range(2)
                    for pp, mm in zip(new_p, new_m, strict=True)
                ]
            )
            masses = np.concatenate([probabilities * regimes[v, vv] for vv in range(2)])
            realized = reward.value(q, action, price, prices[new_p] - price, sigma)
            outcomes.append((successors, masses, np.tile(realized, 2)))
    return TabularMDP(space, outcomes, gamma)


def grid_diagnostics(model):
    flat = boundary = 0.0
    for state in range(model.space.states):
        q, p, _, _ = model.space.decode(state)
        successors, probabilities, _ = model.outcomes[state * model.space.actions + q]
        next_p = np.array([model.space.decode(s)[1] for s in successors])
        flat += probabilities[next_p == p].sum() / model.space.states
        boundary += probabilities[(next_p == 0) | (next_p == model.space.price_bins - 1)].sum()
    return {"flat_probability": flat, "boundary_probability": boundary / model.space.states}
