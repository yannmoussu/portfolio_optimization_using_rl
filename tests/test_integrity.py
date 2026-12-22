import copy
import hashlib
import json
import math
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from portfolio_rl.integrity import economic_path, main, verify


def enrolled(root, paths, studies=None, inputs=None):
    return {
        "schema_version": 1,
        "baseline_revision": "fixture",
        "artifacts": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths
        },
        "inputs": inputs or {},
        "studies": studies or [],
    }


@pytest.fixture
def evidence(tmp_path):
    names = [
        "metrics.csv",
        "summary.csv",
        "decision.json",
        "paths/history.csv",
        "models/network.pt",
        "protocol.json",
        "source.py",
    ]
    for name in names:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"Recorded content for {name}\n")
    return tmp_path, enrolled(tmp_path, names)


def test_verification_is_read_only_and_does_not_replace_the_registry(evidence):
    root, registry = evidence
    original = copy.deepcopy(registry)
    contents = {name: (root / name).read_bytes() for name in registry["artifacts"]}
    result = verify(root, registry)
    assert result["artifacts_verified"] == 7
    assert result["verification_changes_evidence"] is False
    assert registry == original
    assert contents == {name: (root / name).read_bytes() for name in registry["artifacts"]}


@pytest.mark.parametrize(
    "name", ["metrics.csv", "summary.csv", "decision.json", "paths/history.csv"]
)
@pytest.mark.parametrize("mutation", ["remove", "modify"])
def test_missing_or_changed_economic_output_is_rejected(evidence, name, mutation):
    root, registry = evidence
    path = root / name
    if mutation == "remove":
        path.unlink()
    else:
        path.write_text("Accidental replacement\n")
    with pytest.raises(ValueError, match="Missing evidence|checksum mismatch"):
        verify(root, registry)


@pytest.mark.parametrize("name", ["models/network.pt", "source.py", "protocol.json"])
def test_altered_model_source_and_protocol_are_rejected(evidence, name):
    root, registry = evidence
    with (root / name).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify(root, registry)


@pytest.mark.parametrize(
    "name", ["../escape", "/absolute", "paths/../metrics.csv", "./metrics.csv"]
)
def test_registry_cannot_escape_the_project(evidence, name):
    root, registry = evidence
    registry["artifacts"][name] = "0" * 64
    with pytest.raises(ValueError, match="Unsafe registry path"):
        verify(root, registry)


@pytest.mark.parametrize("parent_link", [False, True])
def test_symbolic_link_files_and_directories_are_rejected(evidence, tmp_path, parent_link):
    root, registry = evidence
    if parent_link:
        (root / "alias").symlink_to(root / "models", target_is_directory=True)
        registry["artifacts"]["alias/network.pt"] = registry["artifacts"]["models/network.pt"]
    else:
        content = (root / "metrics.csv").read_bytes()
        (root / "actual.csv").write_bytes(content)
        (root / "metrics.csv").unlink()
        (root / "metrics.csv").symlink_to(root / "actual.csv")
    with pytest.raises(ValueError, match="Symbolic links"):
        verify(root, registry)


def test_local_input_snapshots_are_optional_but_checked_when_requested(evidence):
    root, registry = evidence
    registry["inputs"] = {"data/prices.csv": hashlib.sha256(b"prices").hexdigest()}
    assert verify(root, registry)["inputs_verified"] == 0
    with pytest.raises(ValueError, match="Missing evidence"):
        verify(root, registry, inputs=True)
    (root / "data").mkdir()
    (root / "data/prices.csv").write_bytes(b"prices")
    assert verify(root, registry, inputs=True)["inputs_verified"] == 1
    (root / "data/prices.csv").write_bytes(b"revised prices")
    with pytest.raises(ValueError, match="Input checksum"):
        verify(root, registry, inputs=True)


@pytest.fixture
def study(tmp_path):
    protocol = "experiments/multiasset_double_dqn.json"
    output = "results/multiasset_dqn"
    for name in [
        protocol,
        *[
            f"{output}/{value}"
            for value in ("manifest.json", "metrics.csv", "summary.csv", "decision.json")
        ],
    ]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, target)
    metrics = pd.read_csv(tmp_path / output / "metrics.csv")
    for row in metrics.itertuples(index=False):
        path = tmp_path / output / "paths" / f"{row.window}_{row.strategy}_{row.seed}.csv"
        path.parent.mkdir(exist_ok=True)
        path.write_text("Fixture trajectory; economic verification is tested separately\n")
    names = [
        path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()
    ]
    description = {"id": "fixture", "protocol": protocol, "output": output}
    return tmp_path, enrolled(tmp_path, names, [description])


def test_study_summary_and_decision_are_derived_from_complete_metrics(study):
    root, registry = study
    assert verify(root, registry)["studies_verified"] == 1


@pytest.mark.parametrize("target", ["summary", "decision", "metrics"])
def test_semantic_inconsistency_is_rejected_even_with_matching_hashes(study, target):
    root, registry = study
    relative = f"results/multiasset_dqn/{target}.{'json' if target == 'decision' else 'csv'}"
    path = root / relative
    if target == "summary":
        frame = pd.read_csv(path)
        frame.loc[0, "annualized_relative_growth_vs_spy"] += 0.1
        frame.to_csv(path, index=False)
    elif target == "decision":
        decision = json.loads(path.read_text())
        decision["eligible_for_development_promotion"] = True
        path.write_text(json.dumps(decision))
    else:
        frame = pd.read_csv(path)
        pd.concat([frame, frame.iloc[:1]]).to_csv(path, index=False)
    registry["artifacts"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Inconsistent|Decision|duplicate metric"):
        verify(root, registry)


def test_unregistered_files_in_a_frozen_study_are_rejected(study):
    root, registry = study
    (root / "results/multiasset_dqn/extra.csv").write_text("unregistered\n")
    with pytest.raises(ValueError, match="Unregistered study output"):
        verify(root, registry)


def test_frozen_protocol_cannot_silently_disable_a_required_gate(study):
    root, registry = study
    protocol_path = root / "experiments/multiasset_double_dqn.json"
    protocol = json.loads(protocol_path.read_text())
    protocol["promotion"]["require_ensemble_beats_each_passive_reference_in_aggregate"] = False
    protocol_path.write_text(json.dumps(protocol))
    manifest_path = root / "results/multiasset_dqn/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["protocol_sha256"] = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    for path in (protocol_path, manifest_path):
        registry["artifacts"][path.relative_to(root).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    with pytest.raises(ValueError, match="Frozen legacy studies"):
        verify(root, registry)


def test_study_scope_is_checked_before_directory_enumeration(evidence):
    root, registry = evidence
    registry["studies"] = [{"output": "../outside", "protocol": "protocol.json"}]
    with pytest.raises(ValueError, match="Unsafe registry path"):
        verify(root, registry)


def test_economic_check_includes_overnight_moves_and_rejects_bad_accounting(tmp_path):
    history = pd.DataFrame(
        {
            "signal_date": ["2024-01-02", "2024-01-03"],
            "execution_date": ["2024-01-03", "2024-01-04"],
            "valuation_date": ["2024-01-03", "2024-01-05"],
            "valuation_price": ["close", "open"],
            "shares_SPY": [100.0, 100.0],
            "value_SPY": [10500.0, 13000.0],
            "equity": [10500.0, 13000.0],
            "benchmark_equity": [10500.0, 13000.0],
            "cash": [0.0, 0.0],
            "cost": [0.0, 0.0],
            "benchmark_cost": [0.0, 0.0],
            "net_pnl": [500.0, 2500.0],
            "reward": [0.0, 0.0],
            "turnover_fraction": [1.0, 0.0],
        }
    )
    history.to_csv(tmp_path / "history.csv", index=False)
    prices = {
        "SPY": pd.DataFrame(
            {
                "Open": [99.0, 100.0, 120.0, 130.0],
                "Close": [99.0, 105.0, 125.0, 131.0],
            },
            index=["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        )
    }
    protocol = {
        "assets": {"SPY": "unused"},
        "initial_capital": 10000,
        "benchmark": "SPY",
        "costs": {"proportional": 0, "quadratic": 0},
    }
    returns = np.array([0.05, 2500 / 10500])
    row = SimpleNamespace(
        observations=2,
        total_return=0.3,
        costs=0.0,
        turnover=1.0,
        max_drawdown=0.0,
        sharpe=returns.mean() / returns.std(ddof=1) * math.sqrt(252),
        reward_sum_bps=0.0,
        mean_weight_SPY=1.0,
        mean_weight_cash=0.0,
    )
    economic_path(tmp_path, "history.csv", row, protocol, prices)
    history.loc[1, "cash"] = 1.0
    history.to_csv(tmp_path / "history.csv", index=False)
    with pytest.raises(ValueError, match="Inconsistent evidence"):
        economic_path(tmp_path, "history.csv", row, protocol, prices)


def test_cli_failure_has_nonzero_status_and_does_not_repair_files(evidence, capsys):
    root, registry = evidence
    path = root / "registry.json"
    path.write_text(json.dumps(registry))
    (root / "decision.json").unlink()
    with pytest.raises(SystemExit) as failure:
        main(["verify", "--root", str(root), "--registry", "registry.json"])
    assert failure.value.code == 1
    assert "Missing evidence" in capsys.readouterr().err
    assert not (root / "decision.json").exists()
