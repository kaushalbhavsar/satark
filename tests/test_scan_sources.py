"""Tests for the Windows, Okta, and CloudTrail adapters and the sign-in signal."""

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from satark.core.events import EventCategory
from satark.ingestion import ocsf_to_event
from satark.ingestion.cloudtrail import cloudtrail_to_event
from satark.ingestion.m365 import m365_to_event
from satark.ingestion.okta import okta_to_event
from satark.ingestion.windows import windows_to_events
from satark.scan import scan
from satark.scan.sources import load_file

AUTH = EventCategory.AUTHENTICATION


def _windows(event_id: int, record_id: int = 1, hour: int = 9, **data: Any) -> dict[str, Any]:
    """The layout produced by the evtx parser."""
    return {
        "Event": {
            "System": {
                "EventID": event_id,
                "TimeCreated": {
                    "#attributes": {"SystemTime": f"2024-01-01T{hour:02}:24:36.6860000Z"}
                },
                "EventRecordID": record_id,
                "Channel": "Security",
                "Computer": "ws1",
            },
            "EventData": data,
        }
    }


# Taken from Security_short_selected.evtx in the MIT-licensed evtx package (IP replaced).
REAL_4625: dict[str, Any] = {
    "SubjectUserSid": "S-1-5-18",
    "SubjectUserName": "TEMPORAL$",
    "SubjectDomainName": "WORKGROUP",
    "TargetUserName": "Administrator",
    "TargetDomainName": "TEMPORAL",
    "Status": "0xc000006d",
    "SubStatus": "0xc000006a",
    "LogonType": 10,
    "IpAddress": "192.0.2.1",
}


def _okta(number: int = 1, hour: int = 9, result: str = "FAILURE", **extra: Any) -> dict[str, Any]:
    return {
        "uuid": f"00000000-0000-0000-0000-{number:012}",
        "published": f"2024-01-01T{hour:02}:00:00.000Z",
        "eventType": "user.session.start",
        "actor": {"type": "User", "alternateId": "Alice@Example.com"},
        "client": {"ipAddress": "192.0.2.1"},
        "outcome": {"result": result, "reason": "INVALID_CREDENTIALS"},
        "target": None,
        **extra,
    }


def _cloudtrail(name: str, source: str = "s3", **extra: Any) -> dict[str, Any]:
    return {
        "eventID": "00000000-0000-0000-0000-000000000001",
        "eventTime": "2024-01-01T09:00:00Z",
        "eventSource": f"{source}.amazonaws.com",
        "eventName": name,
        "userIdentity": {"type": "IAMUser", "userName": "alice"},
        **extra,
    }


def test_windows_failed_logon() -> None:
    (event,) = windows_to_events(_windows(4625, **REAL_4625))
    assert (event.category, event.actor, event.host) == (AUTH, "administrator", "ws1")
    assert event.attributes["outcome"] == "failure"
    assert event.timestamp.isoformat() == "2024-01-01T09:24:36.686000+00:00"


def test_winlogbeat_layout() -> None:
    record = {
        "@timestamp": "2024-01-01T09:00:00.000Z",
        "winlog": {
            "event_id": "4624",
            "channel": "Security",
            "computer_name": "ws1",
            "record_id": 5,
            "event_data": {"TargetUserName": "Alice"},
        },
    }
    (event,) = windows_to_events(record)
    assert (event.category, event.actor) == (AUTH, "alice")
    assert event.attributes["outcome"] == "success"


@pytest.mark.parametrize(
    ("event_id", "data", "expected"),
    [
        (4663, {"ObjectType": "File", "AccessMask": "0x1"}, EventCategory.FILE_READ),
        (4663, {"ObjectType": "File", "AccessMask": "0x6"}, EventCategory.FILE_WRITE),
        (4663, {"ObjectType": "File", "AccessMask": "0x10000"}, None),
        (4663, {"ObjectType": "Key", "AccessMask": "0x1"}, None),
        (4663, {"ObjectType": "File", "AccessMask": "0x1", "SubjectUserName": "WS1$"}, None),
        (
            6416,
            {"ClassName": "DiskDrive", "DeviceId": "USBSTOR\\Disk"},
            EventCategory.USB_INSERTION,
        ),
        (6416, {"ClassName": "DiskDrive", "DeviceId": "SCSI\\Disk"}, None),
        (6416, {"ClassName": "Volume", "DeviceId": "USBSTOR\\Disk"}, None),
        (5152, {}, None),
    ],
)
def test_windows_event_selection(
    event_id: int, data: dict[str, Any], expected: EventCategory | None
) -> None:
    events = windows_to_events(_windows(event_id, **{"SubjectUserName": "alice", **data}))
    assert [event.category for event in events] == ([expected] if expected else [])


def test_windows_ids_from_other_channels_are_ignored() -> None:
    record = _windows(4625, **REAL_4625)
    record["Event"]["System"]["Channel"] = "Application"
    assert windows_to_events(record) == []


def test_okta_mapping() -> None:
    event = okta_to_event(_okta())
    assert (event.category, event.actor) == (AUTH, "alice@example.com")
    assert event.attributes["outcome"] == "failure"
    assert okta_to_event(_okta(result="SUCCESS")).attributes["outcome"] == "success"
    other = okta_to_event(_okta(eventType="policy.evaluate_sign_on"))
    assert other.category is EventCategory.CUSTOM


def test_cloudtrail_mapping() -> None:
    read = cloudtrail_to_event(
        _cloudtrail("GetObject", requestParameters={"bucketName": "b", "key": "k/v"})
    )
    assert (read.category, read.target) == (EventCategory.FILE_READ, "b/k/v")
    denied = cloudtrail_to_event(_cloudtrail("GetObject", errorCode="AccessDenied"))
    assert denied.category is EventCategory.CLOUD_API_CALL
    login = cloudtrail_to_event(
        _cloudtrail("ConsoleLogin", "signin", responseElements={"ConsoleLogin": "Failure"})
    )
    assert (login.category, login.attributes["outcome"]) == (AUTH, "failure")


@pytest.mark.parametrize(
    ("identity", "expected"),
    [
        (
            {"type": "AssumedRole", "arn": "arn:aws:sts::1:assumed-role/Admin/alice@example.com"},
            "Admin/alice@example.com",
        ),
        ({"type": "Root", "accountId": "1"}, "root (1)"),
        ({"type": "AWSService", "invokedBy": "x.amazonaws.com"}, "x.amazonaws.com"),
        ({"type": "IAMUser", "userName": "HIDDEN_DUE_TO_SECURITY_REASONS"}, None),
    ],
)
def test_cloudtrail_actors(identity: dict[str, Any], expected: str | None) -> None:
    assert cloudtrail_to_event(_cloudtrail("GetObject", userIdentity=identity)).actor == expected


def test_other_formats_report_failed_sign_ins() -> None:
    m365 = {"CreationTime": "2024-01-01T09:00:00", "Operation": "UserLoginFailed", "UserId": "a"}
    assert m365_to_event(m365).attributes["outcome"] == "failure"
    ocsf = {"class_uid": 3002, "category_uid": 3, "activity_id": 1, "severity_id": 1}
    event = ocsf_to_event({**ocsf, "status_id": 2, "time": 0, "metadata": {}})
    assert event.attributes["outcome"] == "failure"


def test_containers_and_gzip(tmp_path: Path) -> None:
    record = _cloudtrail("GetObject")
    log = tmp_path / "trail.json.gz"
    log.write_bytes(gzip.compress(json.dumps({"Records": [record]}).encode()))
    lookup = tmp_path / "lookup.json"
    lookup.write_text(json.dumps({"Events": [{"CloudTrailEvent": json.dumps(record)}]}))
    for path in (log, lookup):
        source = load_file(path)
        assert (source.format, len(source.events)) == ("AWS CloudTrail", 1)
    result = scan(tmp_path)
    assert (result.events, result.duplicates) == (1, 1)

    log.write_bytes(log.read_bytes()[:40])
    assert "cannot read" in (load_file(log).problem or "")


def test_evtx_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def records() -> Any:
        return iter(
            [
                {"data": json.dumps(_windows(4625, **REAL_4625))},
                {"data": json.dumps(_windows(5152))},
            ]
        )

    parser = SimpleNamespace(records_json=records)
    monkeypatch.setitem(sys.modules, "evtx", SimpleNamespace(PyEvtxParser=lambda data: parser))
    path = tmp_path / "Security.evtx"
    path.write_bytes(b"ElfFile\x00rest")
    source = load_file(path)
    assert (source.format, source.records, source.skipped) == ("Windows event log", 2, 0)
    assert len(source.events) == 1

    monkeypatch.setitem(sys.modules, "evtx", None)
    assert "satark[windows]" in (load_file(path).problem or "")


def _write_okta(path: Path, per_hour: list[int], result: str = "FAILURE") -> Path:
    hours = [hour for hour, count in enumerate(per_hour) for _ in range(count)]
    records = [_okta(n, hour, result) for n, hour in enumerate(hours)]
    records += [_okta(1000 + hour, hour, "SUCCESS") for hour in range(len(per_hour))]
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_failed_sign_in_spike_is_found(tmp_path: Path) -> None:
    (person,) = scan(_write_okta(tmp_path / "o.json", [1, 0, 2, 25])).people
    (hour,) = person.unusual_hours
    assert (hour.signal.unit, hour.observed, hour.baseline) == ("failed sign-ins", 25, 1)
    assert person.findings[0].detection.knowledge[0].identifier == "T1110"
    assert len(person.findings[0].detection.event_ids) == 25


def test_ordinary_sign_ins_are_quiet(tmp_path: Path) -> None:
    assert scan(_write_okta(tmp_path / "few.json", [0, 1, 0, 6])).people == []
    assert scan(_write_okta(tmp_path / "ok.json", [1, 1, 1, 50], "SUCCESS")).people == []


def test_sign_ins_do_not_lower_the_file_baseline(tmp_path: Path) -> None:
    sign_ins = [_okta(hour, hour, "SUCCESS") for hour in range(10)]
    reads = [
        {
            "timestamp": f"2024-01-01T{hour:02}:00:00Z",
            "category": "file_read",
            "user": "alice@example.com",
            "count": 20,
        }
        for hour in (8, 9)
    ]
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(sign_ins + reads), encoding="utf-8")
    assert scan(path).people == []
