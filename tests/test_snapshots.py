import io
import json
import tarfile
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from portfolio_rl import snapshots


def data_pair(root, name="spy"):
    folder = root / "data"
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "Open": [100, 101],
            "High": [102, 103],
            "Low": [99, 100],
            "Close": [101, 102],
            "Volume": [1000, 1200],
        },
        index=pd.date_range("2024-01-02", periods=2),
    )
    path = folder / f"{name}.csv"
    frame.to_csv(path, index_label="Date")
    path.with_suffix(".json").write_text(
        json.dumps({"sha256": sha256(path.read_bytes()).hexdigest()})
    )
    return path


def bundle_payloads(archive):
    with tarfile.open(archive, "r:gz") as bundle:
        return {member.name: bundle.extractfile(member).read() for member in bundle}


def write_bundle(archive, payloads, extra=None):
    with tarfile.open(archive, "w:gz") as bundle:
        for name, content in payloads.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            bundle.addfile(member, io.BytesIO(content))
        if extra is not None:
            bundle.addfile(extra)


def test_snapshot_roundtrip_preserves_every_original_byte(tmp_path):
    source = tmp_path / "source"
    data_pair(source)
    data_pair(source, "qqq")
    original = {
        p.relative_to(source).as_posix(): p.read_bytes() for p in (source / "data").iterdir()
    }
    archive = tmp_path / "snapshot.tar.gz"
    inventory = snapshots.create_snapshot(source, archive)
    restored = tmp_path / "restored"
    assert snapshots.restore_snapshot(archive, restored) == inventory
    assert len(inventory["files"]) == 4
    for name, content in original.items():
        assert (source / name).read_bytes() == content
        assert (restored / name).read_bytes() == content


def test_create_refuses_existing_archive_without_changing_it(tmp_path):
    source = tmp_path / "source"
    data_pair(source)
    archive = tmp_path / "archive.tar.gz"
    archive.write_bytes(b"preserved")
    with pytest.raises(FileExistsError, match="already exists"):
        snapshots.create_snapshot(source, archive)
    assert archive.read_bytes() == b"preserved"


def test_create_rejects_provenance_mismatch_before_creating_archive(tmp_path):
    source = tmp_path / "source"
    path = data_pair(source)
    path.with_suffix(".json").write_text(json.dumps({"sha256": "0" * 64}))
    archive = tmp_path / "archive.tar.gz"
    with pytest.raises(ValueError, match="provenance checksum"):
        snapshots.create_snapshot(source, archive)
    assert not archive.exists()


def test_create_rejects_source_symlink(tmp_path):
    source = tmp_path / "source"
    path = data_pair(source)
    elsewhere = tmp_path / "original.csv"
    path.rename(elsewhere)
    path.symlink_to(elsewhere)
    with pytest.raises(ValueError, match="symlinks"):
        snapshots.create_snapshot(source, tmp_path / "archive.tar.gz")


def test_restore_refuses_existing_target_before_writing_other_files(tmp_path):
    source = tmp_path / "source"
    data_pair(source)
    archive = tmp_path / "archive.tar.gz"
    snapshots.create_snapshot(source, archive)
    destination = tmp_path / "destination"
    (destination / "data").mkdir(parents=True)
    protected = destination / "data/spy.json"
    protected.write_bytes(b"protected")
    with pytest.raises(FileExistsError, match="cannot replace"):
        snapshots.restore_snapshot(archive, destination)
    assert protected.read_bytes() == b"protected"
    assert not (destination / "data/spy.csv").exists()


@pytest.mark.parametrize("name", ["../outside.csv", "/outside.csv", "data/../x.csv", "data\\x.csv"])
def test_restore_rejects_unsafe_member_paths_without_writes(tmp_path, name):
    archive = tmp_path / "archive.tar.gz"
    write_bundle(archive, {name: b"content", "snapshot.json": b"{}"})
    destination = tmp_path / "destination"
    with pytest.raises(ValueError, match="relative data file paths"):
        snapshots.restore_snapshot(archive, destination)
    assert not destination.exists()


@pytest.mark.parametrize("member_type", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.DIRTYPE])
def test_restore_rejects_nonregular_members(tmp_path, member_type):
    archive = tmp_path / "archive.tar.gz"
    extra = tarfile.TarInfo("data/spy.csv")
    extra.type = member_type
    extra.linkname = "../../outside.csv"
    write_bundle(archive, {"snapshot.json": b"{}"}, extra)
    destination = tmp_path / "destination"
    with pytest.raises(ValueError, match="regular bounded"):
        snapshots.restore_snapshot(archive, destination)
    assert not destination.exists()


def test_restore_rejects_duplicate_members(tmp_path):
    archive = tmp_path / "archive.tar.gz"
    extra = tarfile.TarInfo("data/spy.csv")
    write_bundle(archive, {"data/spy.csv": b"x", "snapshot.json": b"{}"}, extra)
    with pytest.raises(ValueError, match="duplicate"):
        snapshots.restore_snapshot(archive, tmp_path / "destination")


@pytest.mark.parametrize(
    "alteration", ["content", "missing_hash", "missing_member", "extra_member"]
)
def test_restore_verifies_entire_manifest_before_any_write(tmp_path, alteration):
    source = tmp_path / "source"
    data_pair(source)
    original = tmp_path / "original.tar.gz"
    snapshots.create_snapshot(source, original)
    payloads = bundle_payloads(original)
    manifest = json.loads(payloads["snapshot.json"])
    if alteration == "content":
        payloads["data/spy.csv"] += b"\n"
    elif alteration == "missing_hash":
        del manifest["files"][0]["sha256"]
    elif alteration == "missing_member":
        del payloads["data/spy.csv"]
    else:
        payloads["data/extra.json"] = b"{}"
    payloads["snapshot.json"] = json.dumps(manifest).encode()
    modified = tmp_path / "modified.tar.gz"
    write_bundle(modified, payloads)
    destination = tmp_path / "destination"
    with pytest.raises(ValueError, match="Snapshot"):
        snapshots.restore_snapshot(modified, destination)
    assert not destination.exists()


def test_restore_rejects_destination_symlink(tmp_path):
    source = tmp_path / "source"
    data_pair(source)
    archive = tmp_path / "archive.tar.gz"
    snapshots.create_snapshot(source, archive)
    destination = tmp_path / "destination"
    destination.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (destination / "data").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        snapshots.restore_snapshot(archive, destination)
    assert not list(outside.iterdir())


@pytest.mark.parametrize("suffix", [".csv", ".json"])
def test_safe_download_rejects_existing_file_before_network(tmp_path, monkeypatch, suffix):
    path = tmp_path / "data/demo.csv"
    path.parent.mkdir()
    protected = path.with_suffix(suffix)
    protected.write_bytes(b"preserved")
    network = Mock(side_effect=AssertionError("network must not run"))
    monkeypatch.setattr(snapshots, "download_prices", network)
    with pytest.raises(FileExistsError, match="cannot replace"):
        snapshots.safe_download(path)
    network.assert_not_called()
    assert protected.read_bytes() == b"preserved"


def test_safe_download_publishes_valid_pair(tmp_path, monkeypatch):
    source = tmp_path / "fixture"
    fixture = data_pair(source)

    def fake_download(path, ticker, start, end):
        Path(path).write_bytes(fixture.read_bytes())
        Path(path).with_suffix(".json").write_bytes(fixture.with_suffix(".json").read_bytes())
        return pd.read_csv(path)

    monkeypatch.setattr(snapshots, "download_prices", fake_download)
    destination = tmp_path / "download/demo.csv"
    assert len(snapshots.safe_download(destination)) == 2
    assert destination.read_bytes() == fixture.read_bytes()
    assert (
        destination.with_suffix(".json").read_bytes() == fixture.with_suffix(".json").read_bytes()
    )


def test_snapshot_cli_roundtrip(tmp_path, capsys):
    source = tmp_path / "source"
    data_pair(source)
    archive = tmp_path / "archive.tar.gz"
    snapshots.main(["create", "--root", str(source), "--archive", str(archive)])
    assert json.loads(capsys.readouterr().out)["schema_version"] == 1
    destination = tmp_path / "destination"
    snapshots.main(["restore", "--archive", str(archive), "--destination", str(destination)])
    assert json.loads(capsys.readouterr().out)["schema_version"] == 1
    assert (destination / "data/spy.csv").exists()
