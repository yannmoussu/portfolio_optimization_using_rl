import numpy as np
import pandas as pd
import pytest
from test_environment import price_frames

from portfolio_rl.data import file_hash
from portfolio_rl.environment import MultiAssetEnvironment
from portfolio_rl.multiasset import align_prices

torch = pytest.importorskip("torch")
cadence = pytest.importorskip("portfolio_rl.multiasset_cadence")
research = pytest.importorskip("portfolio_rl.multiasset_research")


@pytest.mark.parametrize("interval", [0, -1, 1.5, True])
def test_invalid_cadence_is_rejected(interval):
    with pytest.raises(ValueError, match="positive integer"):
        cadence.CadencedPolicy(lambda observation: 2, interval)


def test_five_session_cadence_uses_current_weights_and_preserves_units():
    environment = MultiAssetEnvironment(align_prices(price_frames()))
    seen = []

    def alternating(observation):
        seen.append(observation.copy())
        return 2 if len(seen) % 2 else 3

    policy = cadence.CadencedPolicy(alternating, 5)
    history = research.rollout(environment, policy, 20, 32)
    assert len(seen) == 3
    assert np.array_equal(seen[0][-4:], [0, 0, 0, 1])
    assert seen[1][-4] == pytest.approx(1)
    assert seen[2][-3] == pytest.approx(1)
    assert history.action.tolist() == [
        "SPY",
        *(["hold"] * 4),
        "QQQ",
        *(["hold"] * 4),
        "SPY",
        "hold",
        "hold",
    ]
    for index in range(1, len(history)):
        if index % 5:
            assert history.cost.iloc[index] == 0
            for asset in environment.panel.assets:
                assert (
                    history[f"shares_{asset}"].iloc[index]
                    == history[f"shares_{asset}"].iloc[index - 1]
                )
    assert history.cost.gt(1e-8).sum() == 3
    policy.reset()
    assert policy.signals == 0
    assert policy(environment.reset()[0]) == 3


def test_daily_cadence_exactly_reproduces_the_underlying_policy():
    environment = MultiAssetEnvironment(align_prices(price_frames()))

    def choose(observation):
        return 3 if observation[-3] < 0.5 else 0

    expected = research.rollout(environment, choose, 20, 40)
    actual = research.rollout(environment, cadence.CadencedPolicy(choose, 1), 20, 40)
    assert cadence.verify_daily_control(actual, expected) == 0
    altered = expected.copy()
    altered.loc[3, "action"] = "cash"
    with pytest.raises(ValueError, match="action"):
        cadence.verify_daily_control(actual, altered)
    altered = expected.copy()
    altered.loc[3, "equity"] += 1
    with pytest.raises(AssertionError):
        cadence.verify_daily_control(actual, altered)


def test_frozen_model_checksum_and_complete_seed_coverage_are_required(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"frozen")
    protocol = {
        "windows": [{"name": "first"}],
        "seeds": [0],
        "frozen_models": [
            {"window": "first", "seed": 0, "path": str(model), "sha256": file_hash(model)}
        ],
    }
    cadence.validate_frozen_models(protocol)
    with pytest.raises(ValueError, match="Exactly one"):
        cadence.validate_frozen_models({**protocol, "seeds": [0, 1]})
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        cadence.validate_frozen_models(protocol)


def test_daily_comparison_requires_matching_controls():
    original = pd.DataFrame(
        [
            {
                "window": "one",
                "strategy": "ensemble",
                "seed": -1,
                "total_return": 0.1,
                "net_log_growth": np.log(1.1),
                "costs": 100,
                "turnover": 20,
            }
        ]
    )
    changed = original.copy()
    changed["total_return"] = 0.2
    changed["costs"] = 30
    compared = cadence.compare_to_daily(changed, original)
    assert compared.total_return_difference.iloc[0] == pytest.approx(0.1)
    assert compared.costs_difference.iloc[0] == -70
    with pytest.raises(ValueError, match="daily control"):
        cadence.compare_to_daily(changed, original.iloc[:0])
