import time

import numpy as np


def train_balanced(model, algorithm, seed=0, steps=1000000, exponent=0.6, batch_size=128):
    if algorithm not in {"q_learning", "sarsa"} or steps < 1 or not 0.5 < exponent <= 1:
        raise ValueError("Invalid balanced TD configuration")
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    actions = model.space.actions
    rows_count = model.space.states * actions
    lengths = np.array([len(successors) for successors, _, _ in model.outcomes])
    offsets = np.r_[0, lengths.cumsum()[:-1]]
    successors = np.concatenate([outcome[0] for outcome in model.outcomes])
    rewards = np.concatenate([outcome[2] for outcome in model.outcomes])
    uniform = all(np.allclose(p, 1 / len(p)) for _, p, _ in model.outcomes)
    if not uniform:
        cumulative = np.ones((rows_count, lengths.max()))
        for row, (_, probabilities, _) in enumerate(model.outcomes):
            cumulative[row, : lengths[row]] = probabilities.cumsum()
    table = np.zeros((model.space.states, actions))
    visits = np.zeros(rows_count, dtype=int)
    trace = []
    completed, next_trace = 0, 0
    while completed < steps:
        order = rng.permutation(rows_count)
        for start in range(0, rows_count, batch_size):
            rows = order[start : start + min(batch_size, steps - completed)]
            if not len(rows):
                break
            epsilon = max(0.01, 0.8 - 0.79 * completed / max(1, steps * 0.8))
            if uniform:
                draws = rng.integers(lengths[rows])
            else:
                draws = (cumulative[rows] < rng.random((len(rows), 1))).sum(axis=1)
                draws = np.minimum(draws, lengths[rows] - 1)
            sampled = offsets[rows] + draws
            next_states = successors[sampled]
            next_values = table[next_states]
            if algorithm == "q_learning":
                continuation = next_values.max(axis=1)
            else:
                greedy = (
                    rng.random(next_values.shape)
                    * (next_values == next_values.max(axis=1, keepdims=True))
                ).argmax(axis=1)
                next_actions = np.where(
                    rng.random(len(rows)) < epsilon, rng.integers(actions, size=len(rows)), greedy
                )
                continuation = next_values[np.arange(len(rows)), next_actions]
            visits[rows] += 1
            alpha = visits[rows].astype(float) ** -exponent
            flat = table.reshape(-1)
            flat[rows] += alpha * (rewards[sampled] + model.gamma * continuation - flat[rows])
            completed += len(rows)
            if completed >= next_trace or completed == steps:
                policy = table.argmax(axis=1)
                value = model.evaluate(policy)[: model.space.market_states].mean()
                trace.append(
                    (
                        completed,
                        epsilon,
                        float(value),
                        float(visits.min()),
                        float((visits > 0).mean()),
                    )
                )
                next_trace = completed + max(1, steps // 20)
            if completed >= steps:
                break
    return {
        "q_values": table,
        "policy": table.argmax(axis=1),
        "visits": visits.reshape(table.shape),
        "trace": np.array(trace),
        "elapsed_seconds": time.perf_counter() - started,
    }
