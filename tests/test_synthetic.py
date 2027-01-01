"""Tests for the synthetic dataset and the host agent log format."""

import csv
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from satark.core.cli.app import app
from satark.core.events import EventCategory
from satark.ingestion.hmon import hmon_to_event, is_hmon_record
from satark.scan import scan
from satark.scan.report import render_report
from satark.scan.sources import load_file
from satark.synthetic import Dataset, generate, write_dataset


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return generate(users=10, days=42, seed=7)


def _record(event: str) -> dict[str, str]:
    return {
        "timestamp": "2026-03-02T10:04:00Z",
        "event": event,
        "user": "user01",
        "computer": "C01",
        "description": "E:\\plan.docx",
    }


@pytest.mark.parametrize(
    ("event", "category"),
    [
        ("File Read", EventCategory.FILE_READ),
        ("File Write", EventCategory.FILE_WRITE),
        ("To USB", EventCategory.USB_WRITE),
        ("From USB", EventCategory.USB_READ),
        ("USB Connected", EventCategory.USB_INSERTION),
        ("USB Disconnected", EventCategory.USB_REMOVAL),
        ("Logout", EventCategory.LOGOUT),
        ("Something new", EventCategory.CUSTOM),
    ],
)
def test_hmon_event_mapping(event: str, category: EventCategory) -> None:
    result = hmon_to_event(_record(event))

    assert result.category is category
    assert (result.actor, result.host, result.target) == ("user01", "C01", "E:\\plan.docx")
    assert result.timestamp.isoformat() == "2026-03-02T10:04:00+00:00"


def test_nested_event_is_not_hmon() -> None:
    assert not is_hmon_record({**_record("x"), "event": {"kind": "event"}})


def test_bad_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "C01.jsonl"
    bad_time = {**_record("To USB"), "timestamp": "yesterday"}
    lines = [json.dumps(_record("To USB")), json.dumps(bad_time), '{"timestamp": "2026-']
    path.write_text("\n".join(lines))

    source = load_file(path)

    assert source.format == "HMON activity log"
    assert (len(source.events), source.skipped) == (1, 2)


def test_same_seed_gives_same_dataset(dataset: Dataset) -> None:
    assert generate(users=10, days=42, seed=7) == dataset
    assert generate(users=10, days=42, seed=8) != dataset


def test_labels_match_planted_activity(dataset: Dataset) -> None:
    malicious = Counter(label.scenario for label in dataset.labels if label.malicious)
    assert malicious == {"usb_theft": 1, "after_hours_theft": 1, "slow_theft": 1, "shared_usb": 2}
    assert {x.scenario for x in dataset.labels if not x.malicious} == {"busy_day", "night_shift"}
    for label in dataset.labels:
        assert any(
            a.user == label.user and label.start <= a.time <= label.end for a in dataset.activities
        )


def test_shared_disk_moves_between_two_people(dataset: Dataset) -> None:
    labels = [label for label in dataset.labels if label.scenario == "shared_usb"]
    disks = {
        label.user: {
            a.description
            for a in dataset.activities
            if a.user == label.user
            and a.event == "USB Connected"
            and label.start <= a.time <= label.end
        }
        for label in labels
    }
    assert len(disks) == 2
    assert set.intersection(*disks.values())


@pytest.mark.parametrize("size", [{"users": 6}, {"days": 20}])
def test_too_small_dataset_is_rejected(size: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="at least"):
        generate(**size)


def test_scan_reads_everything_and_finds_bulk_copying(dataset: Dataset, tmp_path: Path) -> None:
    write_dataset(dataset, tmp_path / "out")

    result = scan(tmp_path / "out" / "logs")

    assert sum(source.skipped for source in result.files) == 0
    assert sum(len(source.events) for source in result.files) == len(dataset.activities)
    for label in dataset.labels:
        if label.scenario in {"usb_theft", "after_hours_theft"}:
            person = next(p for p in result.people if p.name == label.user)
            assert any(
                hour.signal.unit == "files copied to USB"
                and label.start - timedelta(hours=1) < hour.start <= label.end
                for hour in person.unusual_hours
            )


def test_scan_tells_the_shared_disk_story(dataset: Dataset, tmp_path: Path) -> None:
    write_dataset(dataset, tmp_path / "out")
    users = [label.user for label in dataset.labels if label.scenario == "shared_usb"]

    result = scan(tmp_path / "out" / "logs")
    html = render_report(result)

    for user, other in (users, reversed(users)):
        person = next(p for p in result.people if p.name == user)
        steps = dict(person.shared_disks)[other]
        assert {step.person for step in steps} == set(users)
        assert f"USB disk shared with {other}" in html


def test_generate_command(tmp_path: Path) -> None:
    output = tmp_path / "out"
    args = ["generate", str(output), "--users", "7", "--days", "21"]

    assert CliRunner().invoke(app, args).exit_code == 0
    assert len(list((output / "logs").glob("*.jsonl"))) == 7
    with (output / "labels.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 7
    # An existing dataset is never overwritten.
    assert CliRunner().invoke(app, args).exit_code == 2
