"""Find log files, detect their format from content, and load them as events."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

from satark.core.events import Event
from satark.core.plugin import PluginContext
from satark.ingestion import ParseError, ocsf_to_event, parse_syslog
from satark.ingestion.m365 import is_m365_record, m365_to_event
from satark.plugins.insider import InsiderThreatPlugin

LOG_SUFFIXES = {".csv", ".json", ".jsonl", ".ndjson", ".log", ".txt"}
_COUNT_FIELDS = {"usb_events", "file_reads", "file_writes"}


@dataclass
class SourceFile:
    """What happened when one file was read."""

    path: Path
    format: str = "unknown"
    events: list[Event] = field(default_factory=list)
    records: int = 0
    skipped: int = 0
    problem: str | None = None

    def skip(self, reason: str, count: int = 1) -> None:
        """Count unusable records, keeping the first reason for the user."""
        self.skipped += count
        self.problem = self.problem or reason


def find_files(path: Path) -> list[Path]:
    """Return the file itself, or the log files below a directory (hidden ones excluded)."""
    if path.is_file():
        return [path]
    return sorted(
        item
        for item in path.rglob("*")
        if item.suffix.lower() in LOG_SUFFIXES
        and not any(part.startswith(".") for part in item.relative_to(path).parts)
        and item.is_file()
    )


def load_file(path: Path) -> SourceFile:
    """Load one file. Bad records are counted and skipped, never fatal to the scan."""
    source = SourceFile(path)
    try:
        text = _read_text(path)
    except (OSError, UnicodeError) as exc:
        source.problem = f"cannot read as text: {exc}"
        return source

    stripped = text.lstrip()
    first_line = stripped.split("\n", 1)[0]
    if not stripped:
        source.problem = "file is empty"
        return source
    if stripped[0] in "[{":
        records = _json_records(text, source)
    elif log_format := _log_line_format(first_line):
        source.format = log_format
        source.records = sum(1 for line in text.splitlines() if line.strip())
        source.skip(f"{log_format} is not supported by scan yet", source.records)
        return source
    else:
        records = _csv_records(text, source)

    formats: set[str] = set()
    for record in records:
        source.records += 1
        name, convert = _converter(record)
        if convert is None:
            source.skip("unrecognized record layout")
            continue
        formats.add(name)
        try:
            events = convert(record)
            for event in events:
                _check_count(event)
        except (TypeError, ValueError) as exc:
            source.skip(str(exc).split("\n", 1)[0])
            continue
        source.events.extend(events)
    if formats:
        source.format = ", ".join(sorted(formats))
    return source


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return data.decode(encoding)


def _log_line_format(line: str) -> str | None:
    for name in ("CEF", "LEEF"):
        if f"{name}:" in line and line.count("|") >= 5:
            return name
    try:
        parse_syslog(line.rstrip())
    except (ParseError, ValueError):
        return None
    return "syslog"


def _json_records(text: str, source: SourceFile) -> Iterator[Any]:
    """Yield records from a JSON array, a single object, or one object per line."""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, RecursionError):
                source.records += 1
                source.skip(f"line {number} is not valid JSON")
                continue
            yield record
        return
    yield from payload if isinstance(payload, list) else [payload]


def _csv_records(text: str, source: SourceFile) -> Iterator[Any]:
    try:
        yield from csv.DictReader(io.StringIO(text, newline=""))
    except csv.Error as exc:
        source.records += 1
        source.skip(f"invalid CSV: {exc}")


def _converter(record: Any) -> tuple[str, Callable[[dict[str, Any]], list[Event]] | None]:
    if not isinstance(record, dict):
        return "unknown", None
    if "class_uid" in record and "metadata" in record:
        return "OCSF", lambda item: [ocsf_to_event(item)]
    if is_m365_record(record):
        return "Microsoft 365 audit", lambda item: [m365_to_event(item)]
    if "timestamp" in record and ("category" in record or _COUNT_FIELDS & record.keys()):
        return "SATARK records", _from_insider_record
    return "unknown", None


_INSIDER = InsiderThreatPlugin()


def _from_insider_record(record: dict[str, Any]) -> list[Event]:
    try:
        return _INSIDER.normalize([record], PluginContext())
    except ValueError as exc:
        # The plugin numbers records within a batch, which is always 1 here.
        raise ValueError(str(exc).removeprefix("Insider record 1: ")) from exc


def _check_count(event: Event) -> None:
    count = float(event.attributes.get("count", 1))
    if not isfinite(count) or count < 0:
        raise ValueError(f"invalid activity count: {count}")
