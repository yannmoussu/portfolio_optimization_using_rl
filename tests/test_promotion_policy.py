import pytest

from portfolio_rl.promotion import assess_promotion, validate_frozen_screen


def screen():
    return {
        "require_positive_aggregate_excess_vs_spy": True,
        "require_each_seed_positive_aggregate_excess_vs_spy": True,
        "require_ensemble_beats_each_passive_reference_in_aggregate": True,
        "minimum_positive_windows_vs_spy": 3,
    }


@pytest.mark.parametrize(
    "field,aggregate,seeds,references",
    [
        (
            "require_positive_aggregate_excess_vs_spy",
            {"excess": -1, "growth": 2, "wins": 3},
            [1],
            [1],
        ),
        (
            "require_each_seed_positive_aggregate_excess_vs_spy",
            {"excess": 1, "growth": 2, "wins": 3},
            [-1],
            [1],
        ),
        (
            "require_ensemble_beats_each_passive_reference_in_aggregate",
            {"excess": 1, "growth": 2, "wins": 3},
            [1],
            [3],
        ),
    ],
)
def test_optional_promotion_gates_have_an_observable_effect(field, aggregate, seeds, references):
    original = screen()
    assert not assess_promotion(aggregate, seeds, references, original, 1)[
        "eligible_for_development_promotion"
    ]
    changed = {**original, field: False}
    assert assess_promotion(aggregate, seeds, references, changed, 1)[
        "eligible_for_development_promotion"
    ]
    with pytest.raises(ValueError, match="Frozen legacy"):
        validate_frozen_screen(changed)
