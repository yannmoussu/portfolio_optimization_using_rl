import numpy as np
import pytest

from portfolio_rl.mdp import (
    Reward,
    StateSpace,
    SyntheticConfig,
    grid_diagnostics,
    synthetic_model,
    value_iteration,
)


def test_transition_mass_inventory_and_momentum():
    model = synthetic_model()
    assert np.allclose(np.asarray(model.transition.sum(axis=1)), 1)
    for state in range(model.space.states):
        _, p, _, _ = model.space.decode(state)
        for action in range(model.space.actions):
            successors, _, _ = model.outcomes[state * model.space.actions + action]
            for successor in successors:
                q2, p2, _, m2 = model.space.decode(successor)
                assert q2 == action
                assert m2 == np.sign(p2 - p) + 1


def test_exact_solution_satisfies_bellman_equation():
    model = synthetic_model(StateSpace(2, 4))
    policy, values, _ = value_iteration(model)
    assert np.max(abs(model.action_values(values).max(axis=1) - values)) < 1e-8
    assert np.allclose(model.evaluate(policy), values, atol=1e-7)
    assert model.occupancy(policy).sum() == pytest.approx(1)
    stationary = model.occupancy(policy, stationary=True)
    transition, _ = model.policy_transition(policy)
    assert np.allclose(transition.T @ stationary, stationary, atol=1e-9)


def test_reference_grid_freezes_without_impact():
    reference = synthetic_model(config=SyntheticConfig(price_min=1, price_max=10))
    refined = synthetic_model()
    assert grid_diagnostics(reference)["flat_probability"] > 0.98
    assert grid_diagnostics(refined)["flat_probability"] < 0.5


def test_reward_accounting_and_invalid_coefficients():
    reward = Reward(proportional=0.001, quadratic=0.2, risk=0.01, carrying=0.0001)
    assert reward.value(1, 3, 100, 2, 0.02) == pytest.approx(6 - 0.2 - 0.8 - 0.18 - 0.03)
    assert reward.value(0, 0, 100, -20, 0.1) == 0
    with pytest.raises(ValueError):
        Reward(risk=-1)
