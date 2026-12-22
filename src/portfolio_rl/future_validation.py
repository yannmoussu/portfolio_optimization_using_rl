import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from portfolio_rl.data import file_hash


def clock_time(now=None):
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        raise ValueError("Validation timestamps require a timezone")
    return value.astimezone(timezone.utc)


def check_reserved_access(start, end, protocol="experiments/future_validation.json", now=None):
    path = Path(protocol)
    if not path.exists():
        return
    config = json.loads(path.read_text())
    overlap = str(start) <= config["evaluation_end"] and str(end) > config["evaluation_start"]
    if overlap and clock_time(now) < datetime.fromisoformat(config["release_not_before_utc"]):
        raise ValueError("Reserved future prices cannot be accessed before the registered release")


def reserve(protocol, registry, now=None):
    config = json.loads(Path(protocol).read_text())
    if clock_time(now) > datetime.fromisoformat(config["freeze_deadline_utc"]):
        raise ValueError("The reservation deadline passed; register a new unobserved period")
    record = {
        "status": "reserved_without_candidate",
        "created_at_utc": clock_time(now).isoformat(),
        "protocol_path": str(protocol),
        "protocol_sha256": file_hash(protocol),
        "candidate": None,
        "external_inspection_invalidates_independence": True,
    }
    registry = Path(registry)
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("x") as stream:
        stream.write(json.dumps(record, indent=2) + "\n")
    return record


def checked_registry(registry):
    record = json.loads(Path(registry).read_text())
    if file_hash(record["protocol_path"]) != record["protocol_sha256"]:
        raise ValueError("Reserved protocol changed")
    return record, json.loads(Path(record["protocol_path"]).read_text())


def freeze(registry, checkpoint, sources, configuration, now=None):
    record, config = checked_registry(registry)
    if record["candidate"] is not None:
        raise ValueError("A frozen candidate cannot be replaced")
    if clock_time(now) > datetime.fromisoformat(config["freeze_deadline_utc"]):
        raise ValueError("Candidate freeze deadline passed")
    if not sources or not isinstance(configuration, dict) or not configuration:
        raise ValueError("Freeze requires explicit inference sources and full policy configuration")
    paths = [Path(checkpoint), Path("uv.lock"), *map(Path, sources)]
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("Frozen artifacts must be regular files")
    record["candidate"] = {
        "frozen_at_utc": clock_time(now).isoformat(),
        "artifacts": {str(path): file_hash(path) for path in paths},
        "configuration": configuration,
    }
    record["status"] = "frozen_awaiting_release"
    Path(registry).write_text(json.dumps(record, indent=2) + "\n")
    return record


def release(registry, now=None):
    record, config = checked_registry(registry)
    if record["candidate"] is None:
        raise ValueError("No candidate was frozen for this reservation")
    if clock_time(now) < datetime.fromisoformat(config["release_not_before_utc"]):
        raise ValueError("Reserved evaluation cannot be opened before release")
    for path, digest in record["candidate"]["artifacts"].items():
        if not Path(path).is_file() or file_hash(path) != digest:
            raise ValueError("Frozen inference artifact changed")
    return {**record, "release_permitted": True, "independence_requires_actual_noninspection": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reserve and freeze genuinely future validation")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("reserve")
    create.add_argument("--protocol", default="experiments/future_validation.json")
    create.add_argument("--registry", default="tmp/future_validation/registration.json")
    lock = commands.add_parser("freeze")
    lock.add_argument("--registry", default="tmp/future_validation/registration.json")
    lock.add_argument("--checkpoint", required=True)
    lock.add_argument("--source", nargs="+", required=True)
    lock.add_argument("--configuration", required=True)
    opened = commands.add_parser("release")
    opened.add_argument("--registry", default="tmp/future_validation/registration.json")
    args = parser.parse_args(argv)
    if args.command == "reserve":
        result = reserve(args.protocol, args.registry)
    elif args.command == "freeze":
        result = freeze(
            args.registry,
            args.checkpoint,
            args.source,
            json.loads(Path(args.configuration).read_text()),
        )
    else:
        result = release(args.registry)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
