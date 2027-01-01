"""Experimental plugins must stay quiet on ordinary activity."""

from datetime import UTC, datetime

import pytest

from satark.core.events import EventCategory
from satark.core.plugin import PluginContext
from satark.plugins import builtin_plugins, create_plugin

EXPERIMENTAL = [name for name in builtin_plugins() if name != "insider"]


@pytest.mark.parametrize("name", EXPERIMENTAL)
def test_untagged_events_are_not_flagged(name: str) -> None:
    plugin = create_plugin(name)
    assert plugin.meta.experimental
    events = plugin.normalize([{"category": c.value} for c in EventCategory], PluginContext())
    assert plugin.detect(events, PluginContext()) == []


def test_insider_is_supported() -> None:
    assert not create_plugin("insider").meta.experimental


def test_timestamp_is_kept_and_tags_ignore_case() -> None:
    plugin = create_plugin("email")
    record = {"category": "email_received", "timestamp": "2020-01-01T00:00:00Z", "tags": "BEC"}
    events = plugin.normalize([record], PluginContext())
    assert events[0].timestamp == datetime(2020, 1, 1, tzinfo=UTC)
    assert len(plugin.detect(events, PluginContext())) == 1
