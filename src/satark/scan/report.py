"""Render a scan as one self-contained HTML file that works offline."""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib.resources import files
from math import ceil, floor, log10
from pathlib import Path

from jinja2 import Environment, StrictUndefined
from markupsafe import Markup

from satark import __version__
from satark.plugins.insider import BASE_RISK, EVENT_RISK_RULE, SHARED_DISK_RULE, Signal, SignalHour
from satark.scan import Person, ScanResult
from satark.scan.sources import SourceFile

MAX_PEOPLE = 50
MAX_HOURS = 10
MAX_EVENTS = 30
_MAX_BARS = 90
_HOUR = 3600
_BAR_SECONDS = [_HOUR * hours for hours in (1, 3, 6, 12, 24, 24 * 7, 24 * 28)]
_WIDTH, _HEIGHT, _LEFT, _TOP = 880, 96, 56, 24
_BAR_NAMES = {1: "hour", 24: "day", 24 * 7: "week", 24 * 28: "4 weeks"}


@dataclass(frozen=True)
class _Bar:
    path: str
    hit_x: float
    hit_width: float
    center: float
    top: float
    unusual: bool
    tooltip: str
    label: str | None


@dataclass(frozen=True)
class _Chart:
    title: str
    bars: list[_Bar]
    ticks: list[tuple[float, str]]
    maximum: str


def render_report(result: ScanResult) -> str:
    """Return the report as an HTML document. All log content is escaped."""
    assets = files("satark.scan")
    script = assets.joinpath("report.js").read_text(encoding="utf-8")
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    environment = Environment(
        autoescape=True, undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True
    )
    environment.filters["num"] = _number
    environment.filters["when"] = _when
    environment.filters["short_path"] = _short_path
    template = environment.from_string(
        assets.joinpath("report.html.j2").read_text(encoding="utf-8")
    )
    shown = result.people[:MAX_PEOPLE]
    return template.render(
        result=result,
        people=[(person, _charts(person, result)) for person in shown],
        hidden_people=len(result.people) - len(shown),
        elevated=sum(person.elevated for person in result.people),
        max_hours=MAX_HOURS,
        base_risk=BASE_RISK,
        point_rules=(EVENT_RISK_RULE, SHARED_DISK_RULE),
        max_events=MAX_EVENTS,
        script=Markup(script),  # a packaged file, never log content
        script_digest=digest,
        version=__version__,
        generated=datetime.now(UTC),
    )


def _short_path(source: SourceFile, root: Path) -> str:
    """Path relative to the scanned folder, which also keeps local paths out of the report."""
    return source.path.name if source.path == root else str(source.path.relative_to(root))


def _number(value: float) -> str:
    return f"{value:,.1f}".removesuffix(".0")


def _when(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%d %b %Y, %H:%M")


def _charts(person: Person, result: ScanResult) -> list[_Chart]:
    """Draw every person over the whole scan period so that charts can be compared."""
    assert result.first_event is not None and result.last_event is not None
    first, last = result.first_event.timestamp(), result.last_event.timestamp()
    seconds = next(
        (size for size in _BAR_SECONDS if last // size - first // size < _MAX_BARS),
        _BAR_SECONDS[-1] * ceil((last - first) / (_BAR_SECONDS[-1] * (_MAX_BARS - 1))),
    )
    origin = int(first // seconds)
    count = int(last // seconds) - origin + 1
    return [
        _chart(person, signal, hours, origin, count, seconds)
        for signal, hours in person.activity
        if any(hour.value for hour in hours)
    ]


def _chart(
    person: Person,
    signal: Signal,
    hours: list[SignalHour],
    origin: int,
    count: int,
    seconds: int,
) -> _Chart:
    totals = [0.0] * count
    for measured in hours:
        totals[_index(measured.start, origin, seconds)] += measured.value
    unusual = [0] * count
    for hour in person.unusual_hours:
        if hour.signal is signal:
            unusual[_index(hour.start, origin, seconds)] += 1

    maximum = _round_up(max(totals))
    peak = max((i for i in range(count) if unusual[i]), key=totals.__getitem__, default=None)
    slot = (_WIDTH - _LEFT) / count
    width = min(24.0, max(1.0, slot - 2))
    bars = []
    for index, total in enumerate(totals):
        if not total:
            continue
        center = _LEFT + slot * (index + 0.5)
        height = max(2.0, total / maximum * _HEIGHT)
        note = ""
        if unusual[index]:
            flagged = unusual[index]
            note = " · unusual" if seconds == _HOUR else f" · {flagged} unusual hour(s)"
        bars.append(
            _Bar(
                path=_bar_path(center - width / 2, width, height),
                hit_x=round(_LEFT + slot * index, 2),
                hit_width=round(slot, 2),
                center=round(center, 2),
                top=round(_TOP + _HEIGHT - height, 2),
                unusual=bool(unusual[index]),
                tooltip=f"{_number(total)} {signal.unit}|"
                f"{_when(_start(origin + index, seconds))} UTC{note}",
                label=_number(total) if index == peak else None,
            )
        )
    step = max(1, ceil(count / 6))
    pattern = "%d %b %H:%M" if count * seconds <= 4 * 24 * _HOUR else "%d %b %Y"
    ticks = [
        (
            round(_LEFT + slot * (index + 0.5), 2),
            _start(origin + index, seconds).strftime(pattern),
        )
        for index in range(0, count, step)
    ]
    bar_hours = seconds // _HOUR
    bar_name = _BAR_NAMES.get(bar_hours, f"{bar_hours} hours")
    return _Chart(
        title=f"{signal.unit[0].upper()}{signal.unit[1:]} per {bar_name}",
        bars=bars,
        ticks=ticks,
        maximum=_number(maximum),
    )


def _index(moment: datetime, origin: int, seconds: int) -> int:
    # The first hour can begin just before the first event; clamp it into the chart.
    return max(0, int(moment.timestamp() // seconds) - origin)


def _start(index: int, seconds: int) -> datetime:
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=index * seconds)


def _round_up(value: float) -> float:
    """Round an axis maximum up to 1, 2, or 5 times a power of ten."""
    if value <= 1:
        return 1.0
    power = 10.0 ** floor(log10(value))
    return next(step * power for step in (1, 2, 5, 10) if value <= step * power)


def _bar_path(x: float, width: float, height: float) -> str:
    """A bar with a rounded top and a square base."""
    radius = min(4.0, width / 2, height)
    base = _TOP + _HEIGHT
    return (
        f"M{x:.2f} {base}v{-(height - radius):.2f}q0 {-radius:.2f} {radius:.2f} {-radius:.2f}"
        f"h{width - 2 * radius:.2f}q{radius:.2f} 0 {radius:.2f} {radius:.2f}"
        f"v{height - radius:.2f}z"
    )
