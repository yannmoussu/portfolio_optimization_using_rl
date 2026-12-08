import numpy as np
import pytest

from portfolio_rl.learning import TrainingConfig, td_update, train
from portfolio_rl.mdp import StateSpace, TabularMDP


def test_sarsa_and_q_learning_use_different_bootstraps():
    q_learning = np.array([[0.0, 0.0], [2.0, 8.0]])
    sarsa = q_learning.copy()
    td_update(q_learning, 0, 1, 1, 1, 0.9, 0.5)
    td_update(sarsa, 0, 1, 1, 1, 0.9, 0.5, next_action=0)
    assert q_learning[0, 1] == pytest.approx(4.1)
    assert sarsa[0, 1] == pytest.approx(1.4)


@pytest.mark.parametrize("algorithm", ["q_learning", "sarsa"])
def test_learning_recovers_known_optimal_action_and_reproduces(algorithm):
    space = StateSpace(1, 2)
    outcomes = [
        (np.array([s]), np.array([1.0]), np.array([float(a)]))
        for s in range(space.states)
        for a in range(space.actions)
    ]
    model = TabularMDP(space, outcomes, gamma=0.5)
    config = TrainingConfig(steps=12000, episode_length=10)
    first = train(model, algorithm, seed=42, config=config)
    second = train(model, algorithm, seed=42, config=config)
    assert np.all(first["policy"] == 1)
    assert np.array_equal(first["q_values"], second["q_values"])
    assert first["visits"].sum() == config.steps
