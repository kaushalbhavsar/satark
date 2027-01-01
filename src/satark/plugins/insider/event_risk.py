"""Score individual risky events against what is usual for each person.

The scores come from the threat score matrix in the SATARK research, which rates
activities from 0 to 100 with the DREAD framework. The research averaged them. Here
they are added up, because an average lets routine work hide a few serious events,
and only activity above the person's own habits counts.
"""

from __future__ import annotations

import re
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date
from enum import StrEnum
from math import sqrt
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from satark.core.events import Event, EventCategory

WINDOW_DAYS = 14
MIN_HISTORY_DAYS = 5
# This many points move the risk halfway from its current value to 1.
HALF_RISK_POINTS = 200.0
MIN_POINTS = 150.0
# Standard deviations of ordinary day-to-day variation that are not scored.
VARIATION = 1.0
_USUAL_HOURS = 2.0
_USUAL_SHARE = 0.05
# Windows logon types that mean a person signed in: console, unlock, remote, cached.
_PERSONAL_LOGONS = {"2", "7", "10", "11"}
_REMOTE_LOGON = "10"


class RiskKind(StrEnum):
    """Kinds of scored activity. Each event counts as the highest-scoring one it matches."""

    FILE_ACCESS = "file_access"
    PROGRAM = "program"
    NETWORK_SHARE = "network_share"
    USB_DISK = "usb_disk"
    REMOTE_SIGN_IN = "remote_sign_in"
    NEW_USB_DISK = "new_usb_disk"
    OFF_HOURS_SIGN_IN = "off_hours_sign_in"
    CONFIDENTIAL_FILE = "confidential_file"
    BLOCKED_PROGRAM = "blocked_program"
    PROGRAM_FROM_USB = "program_from_usb"
    CONFIDENTIAL_TO_USB = "confidential_to_usb"
    SHARED_DISK = "shared_disk"  # only used for shared disks, never for one event


# Everything except the last three is in the published matrix.
DEFAULT_SCORES = {
    RiskKind.FILE_ACCESS: 15.0,
    RiskKind.PROGRAM: 15.0,
    RiskKind.NETWORK_SHARE: 20.0,
    RiskKind.USB_DISK: 50.0,
    RiskKind.REMOTE_SIGN_IN: 60.0,
    RiskKind.NEW_USB_DISK: 75.0,
    RiskKind.OFF_HOURS_SIGN_IN: 80.0,
    RiskKind.CONFIDENTIAL_FILE: 90.0,
    RiskKind.BLOCKED_PROGRAM: 100.0,
    RiskKind.PROGRAM_FROM_USB: 100.0,
    RiskKind.CONFIDENTIAL_TO_USB: 100.0,
    RiskKind.SHARED_DISK: 100.0,
}

LABELS = {
    RiskKind.FILE_ACCESS: "Accessed files",
    RiskKind.PROGRAM: "Ran programs",
    RiskKind.NETWORK_SHARE: "Accessed a network share",
    RiskKind.USB_DISK: "Connected a USB disk",
    RiskKind.REMOTE_SIGN_IN: "Signed in remotely",
    RiskKind.NEW_USB_DISK: "Connected an unfamiliar USB disk",
    RiskKind.OFF_HOURS_SIGN_IN: "Signed in outside their usual hours",
    RiskKind.CONFIDENTIAL_FILE: "Accessed confidential files",
    RiskKind.BLOCKED_PROGRAM: "Ran a blocked program",
    RiskKind.PROGRAM_FROM_USB: "Ran a program from a USB disk",
    RiskKind.CONFIDENTIAL_TO_USB: "Copied confidential files to USB",
    RiskKind.SHARED_DISK: "Two people used the same USB disk",
}

_FILES = {
    EventCategory.FILE_READ,
    EventCategory.FILE_WRITE,
    EventCategory.USB_READ,
    EventCategory.USB_WRITE,
}
_SIGN_INS = {EventCategory.LOGIN, EventCategory.AUTHENTICATION}


class RiskPolicy(BaseModel):
    """What an organization considers risky."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scores: dict[RiskKind, float] = Field(default_factory=dict)
    confidential_words: list[str] = ["confidential", "restricted", "secret"]
    blocked_programs: list[str] = []
    # When empty, a disk is unfamiliar the first time a person uses it.
    registered_disks: list[str] = []

    def score(self, kind: RiskKind) -> float:
        """The configured score, or the default one."""
        return self.scores.get(kind, DEFAULT_SCORES[kind])


def load_policy(path: Path) -> RiskPolicy:
    """Read a policy from a TOML file. Errors raise ValueError."""
    policy = RiskPolicy.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    if any(not 0 <= score <= 100 for score in policy.scores.values()):
        raise ValueError("scores must be between 0 and 100")
    return policy


@dataclass(frozen=True)
class ScoredEvent:
    """An event with its highest-scoring kind, and the USB disk it used if known."""

    event: Event
    actor: str
    kind: RiskKind
    note: str
    disk: str

    @property
    def day(self) -> date:
        """The UTC day of the event."""
        return self.event.timestamp.astimezone(UTC).date()


@dataclass(frozen=True)
class RiskyDay:
    """One kind of activity by one person on one day."""

    kind: RiskKind
    events: tuple[Event, ...]
    note: str = ""


@dataclass(frozen=True)
class KindRisk:
    """How far one kind of activity rose above the person's habit."""

    kind: RiskKind
    days: int
    expected: float
    points: float


@dataclass(frozen=True)
class EventRisk:
    """A person's riskiest period of up to ``WINDOW_DAYS`` calendar days."""

    actor: str
    kinds: tuple[KindRisk, ...]
    days: tuple[RiskyDay, ...]

    @property
    def points(self) -> float:
        """Total points above the person's habits."""
        return sum(item.points for item in self.kinds)

    @property
    def risk(self) -> float:
        """Points as a value from 0 to 1 that never quite saturates."""
        return event_risk(self.points)


def event_risk(points: float) -> float:
    """Turn points into a risk. Every ``HALF_RISK_POINTS`` halve the distance to 1."""
    return float(1 - 0.5 ** (points / HALF_RISK_POINTS))


class _Classifier:
    """Assign a kind to each event. Events must arrive in time order."""

    def __init__(self, policy: RiskPolicy) -> None:
        self.policy = policy
        words = "|".join(re.escape(word) for word in policy.confidential_words if word)
        self.confidential = (
            re.compile(rf"(?<![a-z])(?:{words})(?![a-z])", re.IGNORECASE) if words else None
        )
        self.blocked = {name.lower() for name in policy.blocked_programs}
        self.registered = {disk.lower() for disk in policy.registered_disks}
        self.disks: dict[str, str] = {}  # disk to the first person who used it
        self.known: defaultdict[str, set[str]] = defaultdict(set)
        # Disk serial, or an empty string, by drive letter for each computer.
        self.mounted: defaultdict[str, dict[str, str]] = defaultdict(dict)
        self.sign_ins: defaultdict[str, Counter[int]] = defaultdict(Counter)

    def classify(self, event: Event, actor: str) -> ScoredEvent | None:
        """Return the event with its highest-scoring kind, or None for unscored events."""
        kinds = dict(self._kinds(event, actor))
        if not kinds:
            return None
        kind = max(kinds, key=self.policy.score)
        disk = self._serial(event)
        if not disk and event.category is not EventCategory.USB_INSERTION:
            drive = (event.target or "")[:2].upper()
            disk = self.mounted[event.host or ""].get(drive, "")
        return ScoredEvent(event, actor, kind, kinds[kind], disk)

    @staticmethod
    def _serial(event: Event) -> str:
        return str(event.attributes.get("device") or "").lower()

    def _kinds(self, event: Event, actor: str) -> Iterator[tuple[RiskKind, str]]:
        target = event.target or ""
        if event.category in _FILES:
            yield RiskKind.FILE_ACCESS, ""
            if target.startswith("\\\\"):
                yield RiskKind.NETWORK_SHARE, ""
            if self.confidential and self.confidential.search(target):
                yield RiskKind.CONFIDENTIAL_FILE, ""
                if event.category is EventCategory.USB_WRITE:
                    yield RiskKind.CONFIDENTIAL_TO_USB, ""
        elif event.category is EventCategory.PROCESS_EXECUTION:
            yield RiskKind.PROGRAM, ""
            if re.split(r"[\\/]", target.lower())[-1] in self.blocked:
                yield RiskKind.BLOCKED_PROGRAM, ""
            if target[:2].upper() in self.mounted[event.host or ""]:
                yield RiskKind.PROGRAM_FROM_USB, ""
        elif event.category in (EventCategory.USB_INSERTION, EventCategory.USB_REMOVAL):
            yield from self._usb(event, actor)
        elif event.category in _SIGN_INS and event.attributes.get("outcome") != "failure":
            yield from self._sign_in(event, actor)

    def _usb(self, event: Event, actor: str) -> Iterator[tuple[RiskKind, str]]:
        drives = self.mounted[event.host or ""]
        drive = str(event.attributes.get("drive") or "").upper()
        if event.category is EventCategory.USB_REMOVAL:
            drives.pop(drive, None)
            return
        if drive:
            drives[drive] = self._serial(event)
        yield RiskKind.USB_DISK, ""
        disk = self._serial(event)
        if not disk:
            return
        owner = self.disks.setdefault(disk, actor)
        unfamiliar = (
            disk not in self.registered if self.registered else disk not in self.known[actor]
        )
        self.known[actor].add(disk)
        if unfamiliar:
            note = f"first used by {owner}" if owner != actor else ""
            yield RiskKind.NEW_USB_DISK, note

    def _sign_in(self, event: Event, actor: str) -> Iterator[tuple[RiskKind, str]]:
        logon_type = str(event.attributes.get("logon_type") or "")
        if logon_type and logon_type not in _PERSONAL_LOGONS:
            return
        if logon_type == _REMOTE_LOGON:
            yield RiskKind.REMOTE_SIGN_IN, ""
        time = event.timestamp.astimezone(UTC)
        minute = time.hour * 60 + time.minute
        earlier = self.sign_ins[actor]
        near = sum(
            count
            for other, count in earlier.items()
            if min(abs(other - minute), 1440 - abs(other - minute)) <= _USUAL_HOURS * 60
        )
        if earlier and near < _USUAL_SHARE * earlier.total():
            yield RiskKind.OFF_HOURS_SIGN_IN, ""
        earlier[minute] += 1


def classify(events: Sequence[Event], policy: RiskPolicy | None = None) -> list[ScoredEvent]:
    """Score events one by one. Returns them in time order without the unscored ones."""
    classifier = _Classifier(policy or RiskPolicy())
    return [
        scored
        for event in sorted(events, key=lambda item: item.timestamp)
        if event.attributes.get("count", 1) not in (0, "0")
        and (scored := classifier.classify(event, event.actor or "unknown"))
    ]


def active_days(events: Sequence[Event]) -> dict[str, list[date]]:
    """Return the days on which each person did anything at all, in order.

    Ordinary days matter as much as risky ones: they show that something is unusual.
    """
    days: defaultdict[str, set[date]] = defaultdict(set)
    for event in events:
        if event.attributes.get("count", 1) not in (0, "0"):
            days[event.actor or "unknown"].add(event.timestamp.astimezone(UTC).date())
    return {actor: sorted(found) for actor, found in days.items()}


def assess(
    scored: Sequence[ScoredEvent],
    active: Mapping[str, Sequence[date]],
    policy: RiskPolicy | None = None,
) -> list[EventRisk]:
    """Return each person's riskiest period, for those with at least ``MIN_POINTS``.

    ``active`` comes from ``active_days`` for the same events.
    """
    policy = policy or RiskPolicy()
    history: dict[str, dict[date, dict[RiskKind, list[Event]]]] = {
        actor: {day: {} for day in days} for actor, days in active.items()
    }
    notes: dict[tuple[str, date, RiskKind], str] = {}
    for item in scored:
        kinds = history[item.actor][item.day]
        kinds.setdefault(item.kind, []).append(item.event)
        if item.note:
            notes.setdefault((item.actor, item.day, item.kind), item.note)

    result = []
    for actor, by_day in history.items():
        best = _riskiest_window(list(by_day.items()), policy)
        if best is None:
            continue
        first, last, risks = best
        total = sum(item.points for item in risks)
        if total < MIN_POINTS:
            continue
        risky = {item.kind for item in risks}
        days = tuple(
            RiskyDay(kind, tuple(found_events), notes.get((actor, day, kind), ""))
            for day, kinds in by_day.items()
            if first <= day <= last
            for kind, found_events in kinds.items()
            if kind in risky
        )
        result.append(EventRisk(actor, risks, days))
    return result


def _riskiest_window(
    days: Sequence[tuple[date, dict[RiskKind, list[Event]]]], policy: RiskPolicy
) -> tuple[date, date, tuple[KindRisk, ...]] | None:
    """Find the period with the most points above the habits formed before it."""
    best: tuple[date, date, tuple[KindRisk, ...]] | None = None
    best_points = 0.0
    before: Counter[RiskKind] = Counter()
    for start, (first, kinds_then) in enumerate(days):
        if start >= MIN_HISTORY_DAYS:
            seen: Counter[RiskKind] = Counter()
            for end in range(start, len(days)):
                last, kinds_now = days[end]
                if (last - first).days >= WINDOW_DAYS:
                    break
                seen.update(kinds_now.keys())
                length = end - start + 1
                risks = []
                for kind, count in seen.items():
                    # Laplace's rule: with little history, unseen does not mean impossible.
                    share = (before[kind] + 1) / (start + 2)
                    variation = sqrt(length * share * (1 - share))
                    expected = length * share + VARIATION * variation
                    points = policy.score(kind) * (count - expected)
                    if points > 0:
                        risks.append(KindRisk(kind, count, expected, points))
                points = sum(item.points for item in risks)
                if points > best_points:
                    best_points = points
                    risks.sort(key=lambda item: -item.points)
                    best = (first, last, tuple(risks))
        before.update(kinds_then.keys())
    return best
