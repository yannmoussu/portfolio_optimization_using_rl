import math


def assess_promotion(aggregate, seed_excess, references, screen, expected_seeds):
    flags = {
        gate: "require_" + gate
        for gate in (
            "positive_aggregate_excess_vs_spy",
            "each_seed_positive_aggregate_excess_vs_spy",
            "beats_each_passive_reference_in_aggregate",
        )
    }
    flags["beats_each_passive_reference_in_aggregate"] = (
        "require_ensemble_beats_each_passive_reference_in_aggregate"
    )
    for field in flags.values():
        if type(screen.get(field)) is not bool:
            raise ValueError(f"{field} must be an explicit boolean")
    minimum = screen["minimum_positive_windows_vs_spy"]
    if type(minimum) is not int or minimum < 0:
        raise ValueError("The minimum winning-window count must be a nonnegative integer")
    values = [aggregate["excess"], aggregate["growth"], *seed_excess, *references]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("Promotion scores must be finite")
    gates = {
        "positive_aggregate_excess_vs_spy": aggregate["excess"] > 0,
        "enough_positive_windows_vs_spy": aggregate["wins"] >= minimum,
        "each_seed_positive_aggregate_excess_vs_spy": (
            len(seed_excess) == expected_seeds and all(value > 0 for value in seed_excess)
        ),
        "beats_each_passive_reference_in_aggregate": (
            bool(references) and aggregate["growth"] > max(references)
        ),
    }
    required = {"enough_positive_windows_vs_spy": True}
    required.update({gate: screen[field] for gate, field in flags.items()})
    return {
        "gates": gates,
        "required": required,
        "eligible_for_development_promotion": all(
            gates[gate] for gate, enabled in required.items() if enabled
        ),
    }


def validate_frozen_screen(screen):
    fields = (
        "require_positive_aggregate_excess_vs_spy",
        "require_each_seed_positive_aggregate_excess_vs_spy",
        "require_ensemble_beats_each_passive_reference_in_aggregate",
    )
    if any(screen.get(field) is not True for field in fields):
        raise ValueError("Frozen legacy studies support only their original mandatory gates")
