"""Scan local log files for unusual activity and rank the people involved."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from satark.core.config import SatarkSettings, load_settings
from satark.core.engine import AnalysisEngine
from satark.core.models.finding import Finding
from satark.plugins.insider import (
    EVENT_RISK_RULE,
    SHARED_DISK_RULE,
    InsiderThreatPlugin,
    Signal,
    SignalHour,
)
from satark.plugins.insider.event_risk import RiskPolicy
from satark.scan.sources import SourceFile, find_files, load_file
from satark.scoring.prioritization import prioritize

INTERVAL = timedelta(hours=1)


@dataclass(frozen=True)
class UnusualHour:
    """One hour in which a signal was far above the person's earlier activity."""

    signal: Signal
    start: datetime
    observed: float
    baseline: float
    ratio: float


@dataclass(frozen=True)
class RiskyEvent:
    """One kind of risky activity on one day."""

    time: datetime
    label: str
    count: int
    example: str
    note: str


@dataclass(frozen=True)
class SharedDiskStep:
    """One step in the story of a USB disk that two people used."""

    time: datetime
    person: str
    label: str
    example: str


@dataclass(frozen=True)
class Person:
    """A person with at least one finding, and the activity behind it."""

    name: str
    findings: list[Finding]
    unusual_hours: list[UnusualHour]
    risky_events: list[RiskyEvent]
    shared_disks: list[tuple[str, list[SharedDiskStep]]]  # other person, steps
    hosts: list[str]
    activity: list[tuple[Signal, list[SignalHour]]]
    elevated: bool

    @property
    def risk(self) -> float:
        """Highest risk score among this person's findings."""
        return max(finding.score.value for finding in self.findings)

    @property
    def reason(self) -> tuple[datetime, str]:
        """When and why this person ranks where they do, from their riskiest finding."""
        top = max(self.findings, key=lambda finding: finding.score.value)
        if top.detection.rule_id == SHARED_DISK_RULE:
            step = top.detection.evidence[0].details
            return datetime.fromisoformat(step["time"]), f"Shared a USB disk with {step['other']}"
        if top.detection.rule_id == EVENT_RISK_RULE:
            kind = top.score.factors[0].name
            details = [e.details for e in top.detection.evidence if e.details["kind"] == kind]
            others = len(top.score.factors) - 1
            more = f", and {others} other kind{'s' * (others > 1)} of activity" if others else ""
            return datetime.fromisoformat(details[0]["time"]), details[0]["label"] + more
        hour = next(h for h in self.unusual_hours if h.signal.rule_id == top.detection.rule_id)
        return hour.start, f"{hour.observed:,g} {hour.signal.unit}, usually {hour.baseline:,g}"


@dataclass
class ScanResult:
    """Everything a scan learned, ready for display."""

    root: Path
    threshold: float
    files: list[SourceFile] = field(default_factory=list)
    people: list[Person] = field(default_factory=list)
    people_seen: int = 0
    people_without_history: int = 0
    events: int = 0
    duplicates: int = 0
    first_event: datetime | None = None
    last_event: datetime | None = None

    @property
    def records_skipped(self) -> int:
        """Records that could not be used, across all files."""
        return sum(source.skipped for source in self.files)


def scan(
    path: Path,
    settings: SatarkSettings | None = None,
    policy: RiskPolicy | None = None,
) -> ScanResult:
    """Load every log file under ``path`` and rank people by unusual activity."""
    settings = settings or load_settings()
    plugin = InsiderThreatPlugin(interval=INTERVAL, policy=policy)
    engine = AnalysisEngine([plugin], settings=settings)
    result = ScanResult(root=path, threshold=settings.risk_threshold)
    for file in find_files(path):
        source = load_file(file)
        result.files.append(source)
        engine.ingest(source.events)

    events = engine.store.list_events()
    result.events = len(events)
    result.duplicates = sum(len(source.events) for source in result.files) - len(events)
    if not events:
        return result
    result.first_event, result.last_event = events[0].timestamp, events[-1].timestamp

    activity = plugin.measure(events)
    signals = {signal.rule_id: signal for signal in plugin.signals}
    names = {event.actor or "unknown" for event in events}
    result.people_seen = len(names)
    result.people_without_history = sum(
        all(len(hours) < 2 for hours in by_signal.values()) for by_signal in activity.values()
    )

    by_person: dict[str, list[Finding]] = {}
    for finding in prioritize(engine.analyze(plugin_name="insider", events=events).findings):
        name = str(finding.detection.evidence[0].details["actor"])
        by_person.setdefault(name, []).append(finding)
    hosts: dict[str, set[str]] = {name: set() for name in by_person}
    for event in events:
        name = event.actor or "unknown"
        if event.host and name in hosts:
            hosts[name].add(event.host)

    result.people = [
        Person(
            name=name,
            findings=findings,
            unusual_hours=_unusual_hours(findings, signals),
            risky_events=_risky_events(findings),
            shared_disks=_shared_disks(findings),
            hosts=sorted(hosts[name]),
            activity=[
                (s, activity[name][s.rule_id])
                for s in plugin.signals
                if s.rule_id in activity.get(name, {})
            ],
            elevated=any(f.score.value >= settings.risk_threshold for f in findings),
        )
        for name, findings in by_person.items()
    ]
    result.people.sort(key=lambda p: (-p.risk, -len(p.findings), p.name))
    return result


def _unusual_hours(findings: list[Finding], signals: dict[str, Signal]) -> list[UnusualHour]:
    hours = [
        UnusualHour(
            signal=signals[str(finding.detection.rule_id)],
            start=datetime.fromisoformat(item.details["bucket_start"]),
            observed=item.details["observed"],
            baseline=item.details["baseline"],
            ratio=item.details["ratio"],
        )
        for finding in findings
        if finding.detection.rule_id in signals
        for item in finding.detection.evidence
    ]
    return sorted(hours, key=lambda hour: -hour.ratio)


def _risky_events(findings: list[Finding]) -> list[RiskyEvent]:
    return [
        RiskyEvent(
            time=datetime.fromisoformat(item.details["time"]),
            label=item.details["label"],
            count=item.details["count"],
            example=item.details["example"],
            note=item.details["note"],
        )
        for finding in findings
        if finding.detection.rule_id == EVENT_RISK_RULE
        for item in finding.detection.evidence
    ]


def _shared_disks(findings: list[Finding]) -> list[tuple[str, list[SharedDiskStep]]]:
    return [
        (
            finding.detection.evidence[0].details["other"],
            [
                SharedDiskStep(
                    time=datetime.fromisoformat(item.details["time"]),
                    person=item.details["person"],
                    label=item.details["label"],
                    example=item.details["example"],
                )
                for item in finding.detection.evidence
            ],
        )
        for finding in findings
        if finding.detection.rule_id == SHARED_DISK_RULE
    ]
