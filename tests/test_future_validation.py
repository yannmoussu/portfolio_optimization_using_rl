import json
from datetime import date, datetime, timezone

import pytest

from portfolio_rl.future_validation import check_reserved_access, freeze, release, reserve


def test_future_access_and_candidate_replacement_are_blocked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(
        json.dumps(
            {
                "evaluation_start": "2027-01-04",
                "evaluation_end": "2027-12-31",
                "freeze_deadline_utc": "2026-12-31T23:59:59+00:00",
                "release_not_before_utc": "2028-01-01T00:00:00+00:00",
            }
        )
    )
    now = datetime(2026, 12, 22, tzinfo=timezone.utc)
    registry = tmp_path / "registry.json"
    reserve(protocol, registry, now)
    with pytest.raises(ValueError, match="Reserved future prices"):
        check_reserved_access("2026-01-01", "2027-12-31", protocol, now)
    check_reserved_access("2002-01-01", "2026-01-01", protocol, now)
    for name in ("model.pt", "policy.py", "uv.lock"):
        (tmp_path / name).write_text("fixed")
    freeze(registry, "model.pt", ["policy.py"], {"cadence": 5}, now)
    with pytest.raises(ValueError, match="cannot be replaced"):
        freeze(registry, "model.pt", ["policy.py"], {"cadence": 5}, now)
    with pytest.raises(ValueError, match="before release"):
        release(registry, now)
    later = datetime(2028, 1, 1, tzinfo=timezone.utc)
    assert release(registry, later)["release_permitted"]
    (tmp_path / "model.pt").write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        release(registry, later)


def test_late_candidate_requires_a_new_reserved_period(tmp_path):
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"freeze_deadline_utc": "2026-12-31T23:59:59+00:00"}))
    with pytest.raises(ValueError, match="deadline passed"):
        reserve(protocol, tmp_path / "registry.json", datetime(2027, 1, 5, tzinfo=timezone.utc))
    assert not (tmp_path / "registry.json").exists()


@pytest.fixture
def reserved_protocol(tmp_path):
    path = tmp_path / "reservation.json"
    path.write_text(
        json.dumps(
            {
                "evaluation_start": "2027-01-04",
                "evaluation_end": "2027-12-31",
                "freeze_deadline_utc": "2026-12-31T23:59:59+00:00",
                "release_not_before_utc": "2028-01-01T00:00:00+00:00",
            }
        )
    )
    return path


def test_reserved_access_respects_exclusive_download_end_and_inclusive_reserved_end(
    reserved_protocol,
):
    now = datetime(2026, 12, 22, tzinfo=timezone.utc)
    check_reserved_access(date(2026, 1, 1), date(2027, 1, 4), reserved_protocol, now)
    check_reserved_access("2028-01-01", "2028-01-02", reserved_protocol, now)
    for start, end in [("2027-01-04", "2027-01-05"), ("2027-12-31", "2028-01-01")]:
        with pytest.raises(ValueError, match="Reserved future prices"):
            check_reserved_access(start, end, reserved_protocol, now)
    check_reserved_access(
        "2027-01-04",
        "2028-01-01",
        reserved_protocol,
        datetime(2028, 1, 1, tzinfo=timezone.utc),
    )


def test_reservation_rejects_misordered_boundaries_before_creating_a_registry(
    reserved_protocol,
    tmp_path,
):
    config = json.loads(reserved_protocol.read_text())
    config["freeze_deadline_utc"] = "2027-01-04T00:00:00+00:00"
    reserved_protocol.write_text(json.dumps(config))
    registry = tmp_path / "invalid.json"
    with pytest.raises(ValueError, match="freeze before evaluation"):
        reserve(reserved_protocol, registry, datetime(2026, 12, 22, tzinfo=timezone.utc))
    assert not registry.exists()


def test_naive_release_timestamps_are_rejected(reserved_protocol):
    config = json.loads(reserved_protocol.read_text())
    config["release_not_before_utc"] = "2028-01-01T00:00:00"
    reserved_protocol.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="explicit timezone"):
        check_reserved_access(
            "2027-01-04",
            "2028-01-01",
            reserved_protocol,
            datetime(2026, 12, 22, tzinfo=timezone.utc),
        )
