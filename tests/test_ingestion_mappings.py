"""Regression tests for timestamps, severities, and OCSF categories."""

from datetime import UTC, datetime
from typing import Any

import pytest

from satark.core.events import EventCategory, parse_timestamp
from satark.ingestion import ocsf_to_event, parse_cef, parse_leef, parse_syslog, to_ocsf

Y2020 = datetime(2020, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    "value",
    [
        "2020-01-01T00:00:00Z",
        "2020-01-01T05:30:00+05:30",
        "2020-01-01T00:00:00",
        1577836800,
        "1577836800",
        1577836800000,
        "1577836800000",
    ],
)
def test_parse_timestamp(value: Any) -> None:
    assert parse_timestamp(value) == Y2020


@pytest.mark.parametrize("value", [None, "", "nope", True, "20200101000000"])
def test_parse_timestamp_rejects(value: Any) -> None:
    with pytest.raises(ValueError):
        parse_timestamp(value)


@pytest.mark.parametrize("time", ["1577836800000", "Jan 01 2020 00:00:00"])
def test_device_times_survive_to_ocsf(time: str) -> None:
    cef = parse_cef(f"CEF:0|A|B|1|1|n|8|rt={time} src=10.0.0.1")
    leef = parse_leef(f"LEEF:1.0|A|B|1|1|devTime={time}\tsrc=10.0.0.1")
    assert to_ocsf(cef)["time"] == to_ocsf(leef)["time"] == 1577836800000


def test_unreadable_time_is_not_replaced() -> None:
    with pytest.raises(ValueError):
        to_ocsf(parse_cef("CEF:0|A|B|1|1|n|8|rt=whenever"))


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        *(
            ({"format": "syslog", "severity": level}, ocsf)
            for level, ocsf in enumerate([6, 5, 5, 4, 3, 2, 1, 1])
        ),
        ({"format": "cef", "severity": "0"}, 2),
        ({"format": "cef", "severity": "5"}, 3),
        ({"format": "cef", "severity": "8"}, 4),
        ({"format": "cef", "severity": "10"}, 5),
        ({"format": "cef", "severity": "Very-High"}, 5),
        ({"format": "cef", "severity": None}, 0),
    ],
)
def test_severity_scales(record: dict[str, Any], expected: int) -> None:
    assert to_ocsf(record)["severity_id"] == expected


def test_rfc5424_nil_fields_and_brackets() -> None:
    record = parse_syslog("<8>1 - host app - - - started [worker] ok")
    assert record["timestamp"] is None
    assert record["process_id"] is None
    assert record["message"] == "started [worker] ok"

    record = parse_syslog(r'<8>1 - h a - - [x@1 k="a \"b\" \] c"][y@1 z="1"] saw [this]')
    assert record["structured_data"] == {"x@1": {"k": 'a "b" ] c'}, "y@1": {"z": "1"}}
    assert record["message"] == "saw [this]"


def test_rfc3164_leap_day() -> None:
    record = parse_syslog("<13>Feb 29 12:00:00 host app: hi", year=2024)
    assert record["timestamp"].startswith("2024-02-29")


@pytest.mark.parametrize(
    ("class_uid", "class_name", "expected"),
    [
        (4002, "HTTP Activity", EventCategory.WEB_REQUEST),
        (3002, None, EventCategory.AUTHENTICATION),
        (6003, "API Activity", EventCategory.CLOUD_API_CALL),
        (4003, "DNS Activity", EventCategory.DNS_QUERY),
        (0, "Profile Change", EventCategory.CUSTOM),
        (0, "Login", EventCategory.LOGIN),
    ],
)
def test_ocsf_category(class_uid: int, class_name: str | None, expected: EventCategory) -> None:
    event = ocsf_to_event(
        {
            "class_uid": class_uid,
            "class_name": class_name,
            "category_uid": 0,
            "activity_id": 1,
            "severity_id": 1,
            "time": 0,
            "metadata": {},
            "message": "network file profile updated",
        }
    )
    assert event.category is expected
