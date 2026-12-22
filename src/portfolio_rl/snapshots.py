import argparse
import io
import json
import re
import tarfile
import tempfile
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path, PurePosixPath

import pandas as pd

from portfolio_rl.data import download_prices, validate_prices
from portfolio_rl.future_validation import check_reserved_access

MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024


def checked_path(name):
    if not isinstance(name, str) or "\\" in name:
        raise ValueError("Snapshot paths must be relative data file paths")
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or path.as_posix() != name
        or len(path.parts) != 2
        or path.parts[0] != "data"
        or path.suffix not in {".csv", ".json"}
        or ".." in path.parts
    ):
        raise ValueError("Snapshot paths must be relative data file paths")
    return path


def reject_symlinks(path):
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Snapshot paths must not use symlinks")


def check_payloads(payloads):
    csv_names = {name for name in payloads if name.endswith(".csv")}
    if not csv_names or set(payloads) != csv_names | {
        str(PurePosixPath(name).with_suffix(".json")) for name in csv_names
    }:
        raise ValueError("Every snapshot CSV requires exactly one provenance sidecar")
    for name in csv_names:
        prices = pd.read_csv(io.BytesIO(payloads[name]), index_col="Date", parse_dates=True)
        validate_prices(prices)
        sidecar = json.loads(payloads[str(PurePosixPath(name).with_suffix(".json"))])
        if sidecar.get("sha256") != sha256(payloads[name]).hexdigest():
            raise ValueError("Snapshot CSV does not match its provenance checksum")


def write_exclusive(payloads):
    created = []
    try:
        for path, content in payloads.items():
            reject_symlinks(path)
            with path.open("xb") as stream:
                created.append(path)
                stream.write(content)
    except BaseException:
        for path in reversed(created):
            path.unlink()
        raise


def create_snapshot(root, archive, sources=None):
    root, archive = Path(root).absolute(), Path(archive).absolute()
    reject_symlinks(root)
    reject_symlinks(archive)
    if archive.exists():
        raise FileExistsError("Snapshot archive already exists")
    sources = list(sources) if sources is not None else sorted((root / "data").glob("*.csv"))
    payloads = {}
    for source in sources:
        source = Path(source)
        source = source if source.is_absolute() else root / source
        reject_symlinks(source)
        try:
            name = source.relative_to(root).as_posix()
        except ValueError as error:
            raise ValueError("Snapshot source must belong to the selected root") from error
        checked_path(name)
        if source.suffix != ".csv" or name in payloads:
            raise ValueError("Provide each source CSV once")
        for path in (source, source.with_suffix(".json")):
            reject_symlinks(path)
            if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError("Snapshot sources must be regular bounded data files")
            payloads[path.relative_to(root).as_posix()] = path.read_bytes()
    if sum(map(len, payloads.values())) > MAX_TOTAL_BYTES or len(payloads) > 62:
        raise ValueError("Snapshot exceeds the allowed size")
    check_payloads(payloads)
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Existing local adjusted data; no provider download",
        "files": [
            {"path": name, "bytes": len(content), "sha256": sha256(content).hexdigest()}
            for name, content in sorted(payloads.items())
        ],
    }
    payloads["snapshot.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    archive.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with archive.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as bundle:
            created = True
            for name, content in sorted(payloads.items()):
                info = tarfile.TarInfo(name)
                info.size = len(content)
                info.mode = 0o600
                bundle.addfile(info, io.BytesIO(content))
    except BaseException:
        if created:
            archive.unlink()
        raise
    return manifest


def read_snapshot(archive):
    reject_symlinks(archive)
    with tarfile.open(archive, mode="r:gz") as bundle:
        payloads = {}
        for index, member in enumerate(bundle):
            if index >= 63 or member.name in payloads:
                raise ValueError("Snapshot contains too many or duplicate members")
            if member.name != "snapshot.json":
                checked_path(member.name)
            if not member.isfile() or not 0 <= member.size <= MAX_FILE_BYTES:
                raise ValueError("Snapshot members must be regular bounded files")
            if sum(map(len, payloads.values())) + member.size > MAX_TOTAL_BYTES:
                raise ValueError("Snapshot exceeds the allowed size")
            payloads[member.name] = bundle.extractfile(member).read()
    if "snapshot.json" not in payloads:
        raise ValueError("Snapshot manifest is missing")
    manifest = json.loads(payloads.pop("snapshot.json"))
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), list):
        raise ValueError("Unsupported snapshot manifest")
    records = manifest["files"]
    names = [str(checked_path(record["path"])) for record in records]
    if len(set(names)) != len(names) or set(names) != set(payloads):
        raise ValueError("Snapshot members do not match the manifest")
    for record in records:
        content = payloads[record["path"]]
        if (
            not isinstance(record.get("bytes"), int)
            or record["bytes"] != len(content)
            or not isinstance(record.get("sha256"), str)
            or re.fullmatch("[0-9a-f]{64}", record["sha256"]) is None
            or sha256(content).hexdigest() != record["sha256"]
        ):
            raise ValueError("Snapshot member checksum or size mismatch")
    check_payloads(payloads)
    return manifest, payloads


def restore_snapshot(archive, destination):
    manifest, payloads = read_snapshot(archive)
    destination = Path(destination).absolute()
    reject_symlinks(destination)
    targets = {destination / name: content for name, content in payloads.items()}
    for path in targets:
        reject_symlinks(path)
        if path.exists():
            raise FileExistsError("Snapshot restoration cannot replace an existing data file")
    (destination / "data").mkdir(parents=True, exist_ok=True)
    write_exclusive(targets)
    return manifest


def safe_download(path, ticker="SPY", start="2010-01-01", end="2026-01-01"):
    check_reserved_access(start, end)
    path = Path(path).absolute()
    if path.suffix != ".csv":
        raise ValueError("Downloaded prices require a CSV destination")
    targets = (path, path.with_suffix(".json"))
    for target in targets:
        reject_symlinks(target)
        if target.exists():
            raise FileExistsError("Download cannot replace existing prices or provenance")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="portfolio-download-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        prices = download_prices(staged, ticker, start, end)
        payloads = {
            "data/" + path.name: staged.read_bytes(),
            "data/" + path.with_suffix(".json").name: staged.with_suffix(".json").read_bytes(),
        }
        check_payloads(payloads)
        write_exclusive(
            {
                path: payloads["data/" + path.name],
                path.with_suffix(".json"): payloads["data/" + path.with_suffix(".json").name],
            }
        )
    return prices


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Preserve and restore exact local market snapshots"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("--root", type=Path, default=Path("."))
    create.add_argument("--archive", type=Path, default=Path("tmp/snapshots/market-data.tar.gz"))
    create.add_argument("--source", type=Path, action="append")
    restore = commands.add_parser("restore")
    restore.add_argument("--archive", type=Path, required=True)
    restore.add_argument("--destination", type=Path, required=True)
    download = commands.add_parser("download")
    download.add_argument("--output", type=Path, required=True)
    download.add_argument("--ticker", default="SPY")
    download.add_argument("--start", default="2010-01-01")
    download.add_argument("--end", default="2026-01-01")
    args = parser.parse_args(argv)
    if args.command == "create":
        result = create_snapshot(args.root, args.archive, args.source)
    elif args.command == "restore":
        result = restore_snapshot(args.archive, args.destination)
    else:
        result = {"rows": len(safe_download(args.output, args.ticker, args.start, args.end))}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
