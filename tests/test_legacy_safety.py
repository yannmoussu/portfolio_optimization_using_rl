import json
import shutil
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from test_data_backtest import prices_fixture

from portfolio_rl import cli, experiments, research, snapshots


def tree_hashes(directory):
    return {
        str(path.relative_to(directory)): sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.fixture
def validation_case(tmp_path):
    protocol = json.loads(Path("experiments/protocol_v2.json").read_text())
    protocol["candidate_families"] = ["buy_hold", "cash"]
    protocol["validation_windows"] = [["2013-01-01", "2014-12-31"]]
    protocol["holdout"] = ["2015-01-01", "2016-06-30"]
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    prices_path = tmp_path / "prices.csv"
    prices_fixture().to_csv(prices_path, index_label="Date")
    return protocol, protocol_path, prices_path, tmp_path / "output"


def make_legacy(output):
    (output / "validation_provenance.json").unlink()
    shutil.rmtree(output / "provenance")
    run_path = output / "validation_run.json"
    manifest = json.loads(run_path.read_text())
    manifest["implementation_revision"] = "historical-training-revision"
    run_path.write_text(json.dumps(manifest))


@pytest.mark.parametrize("occupied_file", [False, True])
def test_inventory_refuses_occupied_destination_before_training(
    tmp_path, monkeypatch, occupied_file
):
    output = tmp_path / "recorded"
    if occupied_file:
        output.write_bytes(b"preserved")
    else:
        output.mkdir()
        (output / "models.npz").write_bytes(b"preserved")
    fit = Mock(side_effect=AssertionError("Training must not start"))
    monkeypatch.setattr(experiments, "synthetic_experiment", fit)
    with pytest.raises(ValueError, match="occupied"):
        experiments.run_experiments(output)
    fit.assert_not_called()
    assert (output if occupied_file else output / "models.npz").read_bytes() == b"preserved"


def test_inventory_default_cli_uses_an_isolated_local_destination(monkeypatch):
    run = Mock(return_value={})
    monkeypatch.setattr(cli, "run_experiments", run)
    cli.main(["synthetic"])
    assert run.call_args.args[0] == Path("tmp/inventory-run")


def test_download_cli_preserves_existing_snapshot_without_network(tmp_path, monkeypatch):
    destination = tmp_path / "prices.csv"
    destination.write_bytes(b"frozen snapshot")
    network = Mock(side_effect=AssertionError("Network must not be used"))
    monkeypatch.setattr(snapshots, "download_prices", network)
    with pytest.raises(SystemExit) as error:
        cli.main(["download", "--output", str(destination)])
    assert error.value.code == 2
    network.assert_not_called()
    assert destination.read_bytes() == b"frozen snapshot"


def test_cached_fits_keep_their_origin_when_aggregation_revision_changes(
    validation_case, monkeypatch
):
    _, protocol, prices, output = validation_case
    research.validate(protocol, prices, output, ["buy_hold"])
    metadata = output / "provenance/validation_fold0_buy_hold.json"
    before = metadata.read_bytes()
    old_training_revision = json.loads(before)["training_revision"]
    monkeypatch.setattr(research.subprocess, "check_output", Mock(return_value="new-aggregation\n"))
    research.validate(protocol, prices, output, ["cash"])
    assert metadata.read_bytes() == before
    manifest = json.loads((output / "validation_run.json").read_text())
    assert manifest["aggregation_revision"] == "new-aggregation"
    assert manifest["reused_folds"] == ["validation_fold0_buy_hold.json"]
    assert manifest["new_folds"] == ["validation_fold0_cash.json"]
    assert json.loads(metadata.read_text())["training_revision"] == old_training_revision
    identity = json.loads(metadata.read_text())["training_identity"]
    assert identity["source_sha256"]["research.py"]
    assert identity["versions"]["numpy"]


def test_changed_training_implementation_cannot_resume_cached_fits(validation_case, monkeypatch):
    _, protocol, prices, output = validation_case
    research.validate(protocol, prices, output, ["buy_hold"])
    before = tree_hashes(output)
    identity = deepcopy(research.training_identity(prices, json.loads(protocol.read_text())))
    identity["source_sha256"]["research.py"] = "changed"
    monkeypatch.setattr(research, "training_identity", Mock(return_value=identity))
    with pytest.raises(ValueError, match="incompatible training"):
        research.validate(protocol, prices, output, ["cash"])
    assert tree_hashes(output) == before


def test_corrupt_cached_fold_is_rejected_without_rewriting_provenance(validation_case):
    _, protocol, prices, output = validation_case
    research.validate(protocol, prices, output, ["buy_hold"])
    fold = output / "validation_fold0_buy_hold.json"
    fold.write_text(fold.read_text() + "\n")
    before = tree_hashes(output)
    with pytest.raises(ValueError, match="records differ"):
        research.validate(protocol, prices, output, ["cash"])
    assert tree_hashes(output) == before


def test_complete_legacy_validation_is_displayed_without_fit_or_metadata_changes(
    validation_case, monkeypatch
):
    _, protocol, prices, output = validation_case
    research.validate(protocol, prices, output)
    make_legacy(output)
    before = tree_hashes(output)
    monkeypatch.setattr(
        research, "setup_window", Mock(side_effect=AssertionError("No recalculation"))
    )
    monkeypatch.setattr(research, "fit_policy", Mock(side_effect=AssertionError("No fitting")))
    result = research.validate(protocol, prices, output)
    expected = pd.read_csv(output / "validation_summary.csv", index_col="family")
    pd.testing.assert_frame_equal(result, expected)
    assert tree_hashes(output) == before


def test_incomplete_legacy_validation_requires_a_new_destination(validation_case):
    _, protocol, prices, output = validation_case
    research.validate(protocol, prices, output, ["buy_hold"])
    make_legacy(output)
    before = tree_hashes(output)
    with pytest.raises(ValueError, match="Legacy validation is incomplete"):
        research.validate(protocol, prices, output)
    assert tree_hashes(output) == before


def test_unknown_fit_provenance_cannot_open_an_unseen_holdout(validation_case):
    _, protocol, prices, output = validation_case
    research.validate(protocol, prices, output)
    make_legacy(output)
    before = tree_hashes(output)
    with pytest.raises(ValueError, match="training provenance is unknown"):
        research.finalize(protocol, prices, output)
    assert tree_hashes(output) == before
    assert not (output / "selection.json").exists()


def test_reuse_rejects_unproven_legacy_sources(validation_case):
    protocol, protocol_path, prices, output = validation_case
    research.validate(protocol_path, prices, output)
    make_legacy(output)
    before = tree_hashes(output)
    protocol = {
        **protocol,
        "reuse_validation": {"directory": str(output), "protocol": str(protocol_path)},
    }
    with pytest.raises(ValueError, match="unknown training provenance"):
        research.reuse_compatible_validation(protocol, prices, output.parent / "new")
    assert tree_hashes(output) == before


def test_resume_rejects_missing_model_artifact(tmp_path):
    result = tmp_path / "validation_fold0_double_dqn.json"
    result.write_text("[]")
    provenance = tmp_path / "provenance"
    provenance.mkdir()
    identity = {"source_sha256": {"deep.py": "same"}}
    (provenance / result.name).write_text(
        json.dumps(
            {
                "training_identity": identity,
                "records_sha256": sha256(result.read_bytes()).hexdigest(),
                "artifacts_sha256": {"models/model.pt": "missing"},
            }
        )
    )
    with pytest.raises(ValueError, match="Cached model differs"):
        research.check_cached_fold(result, identity)


@pytest.mark.parametrize("remove_all", [False, True])
def test_missing_fold_cannot_freeze_selection_or_start_holdout(
    validation_case, monkeypatch, remove_all
):
    _, protocol, prices, output = validation_case
    research.validate(protocol, prices, output)
    paths = sorted(output.glob("validation_fold*.json"))
    for path in paths if remove_all else paths[:1]:
        path.unlink()
    before = tree_hashes(output)
    fitting = Mock(side_effect=AssertionError("Holdout fitting must not start"))
    monkeypatch.setattr(research, "fit_policy", fitting)
    with pytest.raises(ValueError, match="Complete every registered family and fold"):
        research.finalize(protocol, prices, output)
    fitting.assert_not_called()
    assert not (output / "selection.json").exists()
    assert tree_hashes(output) == before


@pytest.mark.parametrize("artifact", ["validation_summary.csv", "validation_metrics.csv"])
@pytest.mark.parametrize("update_hash", [False, True])
def test_modified_aggregation_cannot_change_selection_or_open_holdout(
    validation_case, monkeypatch, artifact, update_hash
):
    _, protocol, prices, output = validation_case
    research.validate(protocol, prices, output)
    path = output / artifact
    frame = pd.read_csv(path)
    frame.loc[frame.family == "cash", "log_return"] = 100.0
    frame.to_csv(path, index=False)
    if update_hash:
        manifest_path = output / "validation_run.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["aggregation_sha256"][artifact] = sha256(path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
    before = tree_hashes(output)
    fitting = Mock(side_effect=AssertionError("Holdout fitting must not start"))
    monkeypatch.setattr(research, "fit_policy", fitting)
    with pytest.raises(ValueError, match="aggregation"):
        research.finalize(protocol, prices, output)
    fitting.assert_not_called()
    assert not (output / "selection.json").exists()
    assert tree_hashes(output) == before


def test_nested_fit_metadata_survives_csv_verification_before_finalization(
    validation_case, monkeypatch
):
    _, protocol, prices, output = validation_case
    original = research.fit_policy

    def fit_with_nested_metadata(*args, **kwargs):
        policy, information = original(*args, **kwargs)
        return policy, {**information, "training_rows_by_asset": {"SPY": 100, "QQQ": 50}}

    monkeypatch.setattr(research, "fit_policy", fit_with_nested_metadata)
    research.validate(protocol, prices, output)
    result = research.finalize(protocol, prices, output)
    assert set(result.strategy) == {"selected", "buy_hold"}
