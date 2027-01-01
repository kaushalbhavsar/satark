"""Tests for USB disks that carry something risky between two people."""

from datetime import UTC, datetime, timedelta

import pytest

from satark.core.events import Event, EventCategory
from satark.core.plugin import PluginContext
from satark.plugins.insider import SHARED_DISK_RULE, InsiderThreatPlugin
from satark.plugins.insider.event_risk import RiskKind, active_days, classify
from satark.plugins.insider.shared_disk import SharedDisk, find_shared_disks

SECRET = "E:\\Confidential\\plan.docx"
ORDINARY = "E:\\Sales\\a.docx"


def _event(actor: str, day: float, category: EventCategory, target: str = "") -> Event:
    usb = category in (EventCategory.USB_INSERTION, EventCategory.USB_REMOVAL)
    return Event(
        category=category,
        source="test",
        timestamp=datetime(2026, 1, 1, 9, tzinfo=UTC) + timedelta(days=day),
        actor=actor,
        host=f"{actor}-pc",
        target=target,
        attributes={"device": "D1", "drive": "E:"} if usb else {},
    )


def _work(days: int = 40) -> list[Event]:
    return [
        _event(actor, day, EventCategory.FILE_READ, "D:\\Sales\\a.docx")
        for actor in ("alice", "bob")
        for day in range(days)
    ]


def _session(actor: str, day: float, category: EventCategory, target: str) -> list[Event]:
    return [
        _event(actor, day, EventCategory.USB_INSERTION),
        _event(actor, day + 0.01, category, target),
        _event(actor, day + 0.02, EventCategory.USB_REMOVAL),
    ]


def _find(events: list[Event]) -> list[SharedDisk]:
    return find_shared_disks(classify(events), active_days(events))


def _handover(gap: float = 0.1) -> list[Event]:
    return [
        *_work(),
        *_session("alice", 20, EventCategory.USB_WRITE, SECRET),
        *_session("bob", 20 + gap, EventCategory.PROCESS_EXECUTION, "E:\\setup.exe"),
    ]


def test_handover_links_both_people_in_one_story() -> None:
    (shared,) = _find(_handover())

    assert (shared.giver, shared.receiver) == ("alice", "bob")
    assert set(shared.points) == {
        RiskKind.SHARED_DISK,
        RiskKind.NEW_USB_DISK,
        RiskKind.CONFIDENTIAL_TO_USB,
        RiskKind.PROGRAM_FROM_USB,
    }
    assert [use.actor for use in shared.events] == ["alice", "alice", "bob", "bob"]


def test_each_person_gets_an_elevated_finding() -> None:
    plugin = InsiderThreatPlugin()
    events = _handover()
    found = [d for d in plugin.detect(events, PluginContext()) if d.rule_id == SHARED_DISK_RULE]

    assert [d.evidence[0].details["actor"] for d in found] == ["alice", "bob"]
    for detection in found:
        score = plugin.score(detection, events, PluginContext())
        assert score.value >= 0.7
        assert sum(f.contribution for f in score.factors) == pytest.approx(score.value)


def test_ordinary_borrowing_is_not_reported() -> None:
    events = [
        *_work(),
        *_session("alice", 20, EventCategory.USB_WRITE, ORDINARY),
        *_session("bob", 21, EventCategory.USB_READ, ORDINARY),
    ]
    assert _find(events) == []


def test_earlier_harmless_borrowing_does_not_hide_a_handover() -> None:
    borrowed = _session("bob", 2, EventCategory.USB_READ, ORDINARY)
    (shared,) = _find(_handover() + borrowed)
    assert (shared.giver, shared.receiver) == ("alice", "bob")
    assert RiskKind.NEW_USB_DISK not in shared.points


def test_regular_sharing_stops_being_scored() -> None:
    shared = [
        event
        for day in range(40)
        for event in (
            *_session("alice", day, EventCategory.USB_WRITE, SECRET),
            *_session("bob", day + 0.1, EventCategory.USB_READ, SECRET),
        )
    ]
    assert all(
        use.event.timestamp < datetime(2026, 1, 20, tzinfo=UTC)
        for found in _find(_work() + shared)
        for use in found.events[:1]
    )


def test_old_use_of_the_disk_is_not_a_handover() -> None:
    assert _find(_handover(gap=15)) == []


def test_one_person_on_their_own_disk_is_not_shared() -> None:
    events = [
        *_work(),
        *_session("alice", 20, EventCategory.USB_WRITE, SECRET),
        *_session("alice", 21, EventCategory.PROCESS_EXECUTION, "E:\\setup.exe"),
    ]
    assert _find(events) == []


def test_receiver_needs_some_history() -> None:
    events = [event for event in _handover() if event.actor != "bob" or event.target == ""]
    events += _session("bob", 20.1, EventCategory.PROCESS_EXECUTION, "E:\\setup.exe")
    assert _find(events) == []


def test_habits_lower_the_points() -> None:
    habit = [
        event
        for day in range(1, 20)
        for event in _session("alice", day, EventCategory.USB_WRITE, SECRET)
    ]
    (usual,), (unusual,) = _find(_handover() + habit), _find(_handover())
    kind = RiskKind.CONFIDENTIAL_TO_USB
    assert usual.points[kind] < 30 < 90 < unusual.points[kind]
