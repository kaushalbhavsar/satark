"""Tests for tokenizing events before they are analyzed."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from satark.core.events import Event, EventCategory
from satark.core.plugin import PluginContext
from satark.plugins.insider import InsiderThreatPlugin
from satark.plugins.insider.event_risk import RiskPolicy, active_days, assess, classify
from satark.privacy import EventTokenizer, keyed_tokens
from satark.scan.sources import find_files, load_file
from satark.synthetic import generate, write_dataset

TOKENS = keyed_tokens(b"a key for testing only")


def _event(target: str) -> Event:
    return Event(
        category=EventCategory.USB_WRITE,
        source="test",
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        actor="alice",
        host="ALICE-PC",
        target=target,
        attributes={"device": "SERIAL1", "count": 3, "command": "run by alice"},
        raw={"user": "alice"},
        tags=["alice"],
    )


def test_analysis_gives_the_same_results(tmp_path: Path) -> None:
    dataset = generate(seed=41)
    write_dataset(dataset, tmp_path)
    events = [e for path in find_files(tmp_path / "logs") for e in load_file(path).events]
    tokenizer = EventTokenizer(TOKENS)
    hidden = [tokenizer(event) for event in events]

    def results(found: list[Event]) -> list[tuple[str, float]]:
        plugin, context = InsiderThreatPlugin(), PluginContext()
        detections = plugin.detect(found, context)
        return sorted((d.rule_id, plugin.score(d, found, context).value) for d in detections)

    def risks(found: list[Event], rename: bool) -> list[tuple]:
        scored = classify(found)
        return sorted(
            (TOKENS("user", r.actor) if rename else r.actor, r.points)
            for r in assess(scored, active_days(found))
        )

    assert results(events) == results(hidden) != []
    assert risks(events, True) == risks(hidden, False) != []
    text = "".join(event.model_dump_json() for event in hidden)
    names = {a.user for a in dataset.activities} | {a.computer for a in dataset.activities}
    assert not [name for name in names if name in text]


def test_only_what_the_policy_needs_survives() -> None:
    policy = RiskPolicy(blocked_programs=["nmap.exe"], registered_disks=["Serial1"])
    tokenizer = EventTokenizer(TOKENS, policy)
    hidden = tokenizer(_event("E:\\Secret\\alice plan.docx"))
    text = hidden.model_dump_json().lower()
    assert "alice" not in text and "serial1" not in text and "plan" not in text
    assert hidden.target is not None and hidden.target.startswith("E:\\confidential\\file-")
    assert hidden.attributes["device"] in tokenizer.policy.registered_disks
    assert tokenizer(_event("\\\\server\\x.docx")).target.startswith("\\\\file-")
    assert tokenizer(_event("C:\\Tools\\NMAP.exe")).target == "C:\\NMAP.exe"
    assert tokenizer(_event("D:\\a.txt")).target != tokenizer(_event("D:\\b.txt")).target


def test_short_keys_are_refused() -> None:
    with pytest.raises(ValueError, match="16 bytes"):
        keyed_tokens(b"short")
