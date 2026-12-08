import numpy as np
import pytest

from portfolio_rl.balanced import train_balanced
from portfolio_rl.mdp import StateSpace, TabularMDP


@pytest.mark.parametrize("algorithm", ["q_learning", "sarsa"])
def test_balanced_td_visits_all_pairs_and_recovers_known_optimum(algorithm):
    space = StateSpace(1, 2)
    outcomes = [
        (np.array([state]), np.ones(1), np.array([float(action)]))
        for state in range(space.states)
        for action in range(space.actions)
    ]
    model = TabularMDP(space, outcomes, gamma=0.5)
    learned = train_balanced(model, algorithm, seed=4, steps=12000)
    assert learned["visits"].sum() == 12000
    assert learned["visits"].max() - learned["visits"].min() <= 1
    assert np.all(learned["policy"] == 1)
    duplicate = train_balanced(model, algorithm, seed=4, steps=12000)
    assert np.array_equal(learned["q_values"], duplicate["q_values"])
