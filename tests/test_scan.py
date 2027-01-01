"""Tests for format detection, ranking, and the HTML report."""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from satark.core.cli.app import app
from satark.core.events import EventCategory
from satark.ingestion.m365 import m365_to_event
from satark.scan import scan
from satark.scan.report import render_report
from satark.scan.sources import find_files, load_file

HEADER = "timestamp,user,host,usb_events,file_reads,file_writes\n"


def _csv(user: str, spike: int = 12, hours: int = 6) -> str:
    rows = [f"2024-01-01T{h:02}:00:00Z,{user},ws1,1,5,2" for h in range(hours - 1)]
    return "\n".join([*rows, f"2024-01-01T{hours - 1:02}:00:00Z,{user},ws1,{spike},5,2"]) + "\n"


def _m365(number: int, operation: str = "FileDownloaded") -> dict[str, Any]:
    return {
        "Id": f"00000000-0000-0000-0000-{number:012}",
        "CreationTime": "2024-01-01T09:00:00",
        "Operation": operation,
        "Workload": "SharePoint",
        "UserId": "Alice@Example.com",
    }


def _ocsf() -> dict[str, Any]:
    return {
        "class_uid": 1001,
        "category_uid": 1,
        "activity_id": 2,
        "severity_id": 1,
        "time": 1704099600000,
        "metadata": {},
    }


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("text", "expected", "events"),
    [
        (HEADER + _csv("alice"), "SATARK records", 18),
        ("\ufeff" + HEADER + _csv("alice"), "SATARK records", 18),
        (json.dumps([_ocsf(), _ocsf()]), "OCSF", 2),
        (json.dumps(_ocsf()), "OCSF", 1),
        (json.dumps(_ocsf()) + "\n" + json.dumps(_m365(1)), "Microsoft 365 audit, OCSF", 2),
    ],
)
def test_format_comes_from_content(tmp_path: Path, text: str, expected: str, events: int) -> None:
    source = load_file(_write(tmp_path / "data.txt", text))
    assert (source.format, len(source.events), source.skipped) == (expected, events, 0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("CEF:0|A|B|1|1|n|8|src=1.1.1.1\n" * 3, "CEF"),
        ("LEEF:1.0|A|B|1|1|src=1.1.1.1\n" * 3, "LEEF"),
        ("<13>Sep 14 12:34:56 host sshd[99]: accepted\n" * 3, "syslog"),
    ],
)
def test_unsupported_logs_are_reported_not_ignored(
    tmp_path: Path, text: str, expected: str
) -> None:
    source = load_file(_write(tmp_path / "a.log", text))
    assert (source.format, source.records, source.skipped) == (expected, 3, 3)
    assert source.problem


def test_bad_records_do_not_stop_the_scan(tmp_path: Path) -> None:
    good = {"timestamp": "2024-01-01T00:00:00Z", "category": "file_read", "user": "a"}
    lines = [
        json.dumps(good),
        "{broken",
        json.dumps({**good, "timestamp": "never"}),
        json.dumps({**good, "count": "inf"}),
        json.dumps({**good, "count": None}),
        json.dumps({"something": "else"}),
        "42",
    ]
    source = load_file(_write(tmp_path / "a.jsonl", "\n".join(lines)))
    assert (source.records, source.skipped, len(source.events)) == (7, 6, 1)
    assert source.problem == "line 2 is not valid JSON"


def test_unreadable_files_are_noted(tmp_path: Path) -> None:
    binary = tmp_path / "a.log"
    binary.write_bytes(b"\x80\x81\x82")
    assert "cannot read" in (load_file(binary).problem or "")
    assert load_file(_write(tmp_path / "b.log", "  \n")).problem == "file is empty"


def test_find_files_skips_hidden_and_other_types(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / ".hidden").mkdir()
    for name in ("sub/a.CSV", "b.json", "c.html", ".hidden/d.csv", ".e.csv"):
        _write(tmp_path / name, "x")
    assert [f.name for f in find_files(tmp_path)] == ["b.json", "a.CSV"]


def test_m365_mapping() -> None:
    event = m365_to_event(_m365(1))
    assert event.category is EventCategory.FILE_READ
    assert event.actor == "alice@example.com"
    assert event.timestamp.isoformat() == "2024-01-01T09:00:00+00:00"
    assert m365_to_event(_m365(1, "FileUploaded")).category is EventCategory.FILE_WRITE
    assert m365_to_event(_m365(1, "Other")).category is EventCategory.CUSTOM


def test_overlapping_m365_exports_count_once(tmp_path: Path) -> None:
    _write(tmp_path / "a.json", json.dumps([_m365(1), _m365(2)]))
    row = json.dumps(_m365(2)).replace('"', '""')
    _write(tmp_path / "b.csv", f'RecordId,AuditData\n2,"{row}"\n')
    result = scan(tmp_path)
    assert (result.events, result.duplicates) == (2, 1)
    assert result.people_without_history == 1


def test_people_are_ranked_with_evidence(tmp_path: Path) -> None:
    for user, spike in (("low", 3), ("quiet", 1), ("high", 12)):
        _write(tmp_path / f"{user}.csv", HEADER + _csv(user, spike))
    result = scan(tmp_path)
    assert [person.name for person in result.people] == ["high", "low"]
    assert result.people_seen == 3
    peak = result.people[0].unusual_hours[0]
    assert (peak.signal.unit, peak.observed, peak.baseline) == ("USB events", 12, 1)
    assert result.people[0].hosts == ["ws1"]


def test_report_escapes_log_content_and_hides_local_paths(tmp_path: Path) -> None:
    attack = "<script>alert(1)</script>"
    _write(tmp_path / "a.csv", HEADER + _csv(attack))
    html = render_report(scan(tmp_path))
    assert attack not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert html.count("<script>") == 1
    assert "default-src 'none'" in html
    assert str(tmp_path) not in html


@pytest.mark.parametrize("last", ["2024-01-01T05:30:00Z", "2024-03-09T00:00:00Z", "2060-01-01"])
def test_report_covers_any_time_span(tmp_path: Path, last: str) -> None:
    text = HEADER + _csv("alice") + f"{last},alice,ws1,50,500,0\n"
    html = render_report(scan(_write(tmp_path / "a.csv", text)))
    assert "1 of 1 person had unusual activity" in html
    assert 0 < html.count("data-tip=") <= 180


def test_cli_writes_report(tmp_path: Path) -> None:
    _write(tmp_path / "a.csv", HEADER + _csv("[red]eve\x1b[2J"))
    output = tmp_path / "out.html"
    result = CliRunner().invoke(app, ["scan", str(tmp_path), "-o", str(output)])
    assert result.exit_code == 0, result.output
    assert "[red]eve" in result.output
    assert "\x1b[2J" not in result.output
    assert output.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_cli_exit_codes(tmp_path: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["scan", str(tmp_path)]).exit_code == 1
    assert runner.invoke(app, ["scan", str(tmp_path / "missing")]).exit_code == 2
    source = _write(tmp_path / "a.csv", HEADER + _csv("alice"))
    bad_output = str(tmp_path / "no" / "r.html")
    assert runner.invoke(app, ["scan", str(source), "-o", bad_output]).exit_code == 2
