"""Tests for scoring risky events against personal habits."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from satark.core.events import Event, EventCategory
from satark.core.plugin import PluginContext
from satark.plugins.insider import EVENT_RISK_RULE, InsiderThreatPlugin
from satark.plugins.insider.event_risk import (
    EventRisk,
    RiskKind,
    RiskPolicy,
    active_days,
    classify,
    load_policy,
)
from satark.plugins.insider.event_risk import assess as assess_scored


def assess(events: list[Event], policy: RiskPolicy | None = None) -> list[EventRisk]:
    return assess_scored(classify(events, policy), active_days(events), policy)


SECRET = "D:\\Confidential\\plan.docx"


def _event(
    day: int, category: EventCategory, target: str = "", hour: float = 9, **attributes: Any
) -> Event:
    return Event(
        category=category,
        source="test",
        timestamp=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=day, hours=hour),
        actor="alice",
        host="C01",
        target=target,
        attributes=attributes,
    )


def _work(days: int, hour: float = 9) -> list[Event]:
    return [
        event
        for day in range(days)
        for event in (
            _event(day, EventCategory.LOGIN, hour=hour),
            _event(day, EventCategory.FILE_READ, "D:\\Sales\\a.docx", hour=hour),
        )
    ]


def _kinds(events: list[Event], policy: RiskPolicy | None = None) -> dict[RiskKind, int]:
    return {item.kind: item.days for risk in assess(events, policy) for item in risk.kinds}


def test_slow_theft_adds_up() -> None:
    theft = [_event(day, EventCategory.USB_WRITE, SECRET) for day in range(20, 30)]
    assert _kinds(_work(30) + theft) == {RiskKind.CONFIDENTIAL_TO_USB: 10}
    # Input order does not matter.
    assert _kinds(theft + _work(30)) == {RiskKind.CONFIDENTIAL_TO_USB: 10}


def test_ordinary_days_count_as_history() -> None:
    # Normal sign-ins score nothing, but they show that late-night USB use is new.
    quiet = [_event(day, EventCategory.LOGIN) for day in range(60)]
    nights = [
        _event(day, category, hour=26)
        for day in (60, 62, 64)
        for category in (EventCategory.LOGIN, EventCategory.USB_INSERTION)
    ]
    detections = InsiderThreatPlugin().detect(quiet + nights, PluginContext())
    assert [d.rule_id for d in detections] == [EVENT_RISK_RULE]
    assert _kinds(quiet + nights) == {RiskKind.OFF_HOURS_SIGN_IN: 3, RiskKind.USB_DISK: 3}


def test_habits_are_not_risky() -> None:
    habit = [_event(day, EventCategory.USB_WRITE, SECRET) for day in range(30)]
    assert assess(_work(30) + habit) == []


@pytest.mark.parametrize("usual", [9, 23.5])
def test_off_hours_are_learned_per_person(usual: float) -> None:
    unusual = [_event(day, EventCategory.LOGIN, hour=(usual + 8) % 24) for day in range(31, 33)]
    assert assess(_work(33, usual)) == []
    strict = RiskPolicy(scores={RiskKind.OFF_HOURS_SIGN_IN: 100})
    assert _kinds(_work(33, usual) + unusual, strict) == {RiskKind.OFF_HOURS_SIGN_IN: 2}


def test_failed_and_service_sign_ins_are_not_off_hours() -> None:
    late = [
        _event(day, EventCategory.LOGIN, hour=2, **attributes)
        for day in range(30, 33)
        for attributes in ({"outcome": "failure"}, {"logon_type": "3"})
    ]
    assert assess(_work(33) + late) == []


def test_disk_from_someone_else_and_program_on_it() -> None:
    other = _event(1, EventCategory.USB_INSERTION, device="D1", drive="E:")
    events = [
        *_work(30),
        other.model_copy(update={"actor": "bob", "host": "C02"}),
        _event(30, EventCategory.USB_INSERTION, device="D1", drive="E:", hour=10),
        _event(30, EventCategory.PROCESS_EXECUTION, "E:\\setup.exe", hour=10.1),
        _event(30, EventCategory.USB_REMOVAL, device="D1", drive="E:", hour=10.2),
        # A different disk, or network drive, may use the letter later.
        _event(30, EventCategory.PROCESS_EXECUTION, "E:\\other.exe", hour=10.3),
    ]
    low_bar = RiskPolicy(scores={RiskKind.PROGRAM_FROM_USB: 100, RiskKind.NEW_USB_DISK: 100})

    (risk,) = assess(events, low_bar)

    days = {day.kind: day for day in risk.days}
    assert days[RiskKind.NEW_USB_DISK].note == "first used by bob"
    assert [e.target for e in days[RiskKind.PROGRAM_FROM_USB].events] == ["E:\\setup.exe"]


def test_registered_disks_replace_familiarity() -> None:
    events = _work(33) + [
        _event(day, EventCategory.USB_INSERTION, device="D1") for day in range(30, 33)
    ]
    assert RiskKind.NEW_USB_DISK in _kinds(events, RiskPolicy(registered_disks=["d2"]))
    assert RiskKind.NEW_USB_DISK not in _kinds(events, RiskPolicy(registered_disks=["d1"]))


def test_short_history_is_not_scored() -> None:
    assert assess([_event(day, EventCategory.USB_WRITE, SECRET) for day in range(5)]) == []


def test_finding_explains_its_score() -> None:
    plugin = InsiderThreatPlugin()
    events = _work(30) + [_event(day, EventCategory.USB_WRITE, SECRET) for day in range(20, 30)]
    (detection,) = plugin.detect(events, PluginContext())
    assert detection.rule_id == EVENT_RISK_RULE

    score = plugin.score(detection, events, PluginContext())

    assert score.value == pytest.approx(assess(events)[0].risk)
    assert sum(factor.contribution for factor in score.factors) == pytest.approx(score.value)
    assert "on 10 day(s)" in score.factors[0].description
    assert [ref.identifier for ref in score.references] == ["T1052.001"]


def test_policy_file(tmp_path: Path) -> None:
    path = tmp_path / "policy.toml"
    path.write_text('blocked_programs = ["bad.exe"]\n[scores]\nusb_disk = 5\n')
    policy = load_policy(path)
    assert policy.score(RiskKind.USB_DISK) == 5
    assert policy.score(RiskKind.NETWORK_SHARE) == 20
    runs = [_event(day, EventCategory.PROCESS_EXECUTION, "C:\\x\\BAD.exe") for day in range(30, 32)]
    assert _kinds(_work(32) + runs, policy) == {RiskKind.BLOCKED_PROGRAM: 2}


@pytest.mark.parametrize(
    "text", ["[scores]\nusb_disk = 500\n", "[scores]\ntypo = 5\n", "typo = 1\n", "not toml"]
)
def test_bad_policy_is_rejected(tmp_path: Path, text: str) -> None:
    path = tmp_path / "policy.toml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_policy(path)
