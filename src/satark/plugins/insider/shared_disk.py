"""Find USB disks that carry something risky from one person to another.

Each side alone looks minor: a few files copied, or an unfamiliar disk connected.
Together they can be a handover of data, or a way for malware to spread.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from satark.plugins.insider.event_risk import (
    MIN_HISTORY_DAYS,
    MIN_POINTS,
    WINDOW_DAYS,
    RiskKind,
    RiskPolicy,
    ScoredEvent,
)

# What the first person put on the disk, and what the second person did with it.
_GIVEN = {RiskKind.CONFIDENTIAL_TO_USB}
_RECEIVED = {RiskKind.CONFIDENTIAL_FILE, RiskKind.PROGRAM_FROM_USB, RiskKind.BLOCKED_PROGRAM}
_CONNECTED = {RiskKind.USB_DISK, RiskKind.NEW_USB_DISK}


@dataclass(frozen=True)
class SharedDisk:
    """A disk used by one person and then by another."""

    disk: str
    giver: str
    receiver: str
    points: dict[RiskKind, float]
    events: tuple[ScoredEvent, ...]

    @property
    def total(self) -> float:
        """Total points."""
        return sum(self.points.values())


def find_shared_disks(
    scored: Sequence[ScoredEvent], policy: RiskPolicy | None = None
) -> list[SharedDisk]:
    """Return risky handovers. ``scored`` must be in time order.

    Borrowing a disk is common, so it is only reported when confidential files or a
    program came with it.
    """
    policy = policy or RiskPolicy()
    by_disk: defaultdict[str, list[ScoredEvent]] = defaultdict(list)
    active_days: defaultdict[str, set[date]] = defaultdict(set)
    # Days on which a person did a kind of thing, or used a given disk.
    habit_days: defaultdict[tuple[str, str], set[date]] = defaultdict(set)
    for item in scored:
        active_days[item.actor].add(item.day)
        habit_days[item.actor, item.kind].add(item.day)
        if item.disk:
            by_disk[item.disk].append(item)
            habit_days[item.actor, f"disk {item.disk}"].add(item.day)

    def rarity(actor: str, habit: str, today: date) -> float:
        """Close to 1 for something the person never did before, and 0 for a habit."""
        active = sum(day < today for day in active_days[actor])
        seen = sum(day < today for day in habit_days[actor, habit])
        return 1 - (seen + 1) / (active + 2)

    window = timedelta(days=WINDOW_DAYS)
    result: dict[tuple[str, frozenset[str]], SharedDisk] = {}
    for disk, uses in by_disk.items():
        for index in range(1, len(uses)):
            first, receiver = uses[index], uses[index].actor
            if receiver == uses[index - 1].actor:
                continue  # the disk did not change hands
            start = first.event.timestamp
            before = [
                use
                for use in uses[:index]
                if use.actor != receiver and start - use.event.timestamp <= window
            ]
            history = sum(day < first.day for day in active_days[receiver])
            if not before or history < MIN_HISTORY_DAYS:
                continue
            # With several earlier users, the one who put confidential files on it matters.
            given = [use for use in before if use.kind in _GIVEN]
            giver = (given or before)[-1].actor
            received = [
                use
                for use in uses[index:]
                if use.actor == receiver
                and use.kind in _RECEIVED
                and use.event.timestamp - start <= window
            ]
            risky = [use for use in given if use.actor == giver] + received
            if not risky:
                continue
            points = {
                RiskKind.SHARED_DISK: policy.score(RiskKind.SHARED_DISK)
                * rarity(receiver, f"disk {disk}", first.day)
            }
            if first.kind is RiskKind.NEW_USB_DISK:
                points[first.kind] = policy.score(first.kind)
            for use in risky:
                value = policy.score(use.kind) * rarity(use.actor, use.kind, use.day)
                points[use.kind] = max(points.get(use.kind, 0.0), value)
            connected = [use for use in before if use.actor == giver and use.kind in _CONNECTED]
            events = sorted([*connected[-1:], first, *risky], key=lambda use: use.event.timestamp)
            shared = SharedDisk(disk, giver, receiver, points, tuple(events))
            # Two people may pass a disk back and forth; keep their riskiest exchange.
            key = disk, frozenset((giver, receiver))
            if key not in result or shared.total > result[key].total:
                result[key] = shared
    return [shared for shared in result.values() if shared.total >= MIN_POINTS]
