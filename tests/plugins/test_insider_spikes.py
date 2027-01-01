"""Regression tests for insider spike detection."""

from typing import Any

import pytest

from satark.core.engine import AnalysisEngine
from satark.core.models.detection import Detection
from satark.core.plugin import PluginContext
from satark.ingestion import ocsf_to_event
from satark.plugins.insider import InsiderThreatPlugin


def _row(hour: int, usb: float = 1, reads: float = 5, writes: float = 2) -> dict[str, Any]:
    return {
        "timestamp": f"2024-01-01T{hour:02}:00:00Z",
        "user": "alice",
        "usb_events": usb,
        "file_reads": reads,
        "file_writes": writes,
    }


def _detect(rows: list[dict[str, Any]]) -> dict[str | None, Detection]:
    plugin = InsiderThreatPlugin()
    context = PluginContext()
    events = plugin.normalize(rows, context)
    return {d.rule_id: d for d in plugin.detect(events, context)}


BASELINE = [_row(hour) for hour in range(5)]
SPIKE = _row(5, usb=12, reads=80, writes=40)


@pytest.mark.parametrize(
    "rows",
    [[*BASELINE, SPIKE], [*BASELINE, SPIKE, _row(6)], [SPIKE, *reversed(BASELINE)]],
    ids=["last", "followed-by-normal", "unsorted"],
)
def test_spike_found_regardless_of_position_or_order(rows: list[dict[str, Any]]) -> None:
    found = _detect(rows)
    assert set(found) == {"insider.usb_spike", "insider.file_spike"}
    usb = found["insider.usb_spike"]
    assert len(usb.event_ids) == 1
    assert usb.evidence[0].details["observed"] == 12
    assert usb.evidence[0].details["baseline"] == 1


def test_read_only_spike_is_found() -> None:
    assert set(_detect([*BASELINE, _row(5, reads=500)])) == {"insider.file_spike"}


def test_earlier_spike_does_not_mask_later_one() -> None:
    usb = _detect([*BASELINE, _row(5, usb=50), _row(6), _row(7, usb=12)])["insider.usb_spike"]
    assert [item.details["observed"] for item in usb.evidence] == [50, 12]


@pytest.mark.parametrize(
    "rows",
    [
        BASELINE,
        [SPIKE],
        [_row(hour, reads=1, writes=9) for hour in range(4)],
        [_row(0, reads=1, writes=0), _row(1, reads=3, writes=0)],
    ],
    ids=["steady", "no-history", "uneven-read-write-mix", "tiny-counts"],
)
def test_normal_activity_is_quiet(rows: list[dict[str, Any]]) -> None:
    assert _detect(rows) == {}


def test_score_reflects_deviation_not_history_length() -> None:
    plugin = InsiderThreatPlugin()
    context = PluginContext()
    rows = [_row(hour) for hour in range(20)] + [_row(20, usb=3)]
    events = plugin.normalize(rows, context)
    (detection,) = plugin.detect(events, context)
    score = plugin.score(detection, events, context)
    assert score.value == pytest.approx(0.8)
    assert len(score.evidence) == 1


@pytest.mark.parametrize("timestamp", [None, "", "yesterday"])
def test_bad_timestamp_is_an_error(timestamp: str | None) -> None:
    with pytest.raises(ValueError, match="record 1"):
        _detect([{**_row(0), "timestamp": timestamp}])


def test_run_plugin_stores_and_counts_events() -> None:
    class Collecting(InsiderThreatPlugin):
        def collect(self, context: PluginContext) -> list[dict[str, Any]]:
            return [*BASELINE, SPIKE]

    engine = AnalysisEngine([Collecting()])
    result = engine.run_plugin("insider")
    assert result.events_processed == len(engine.store.list_events()) == 18
    assert len(result.elevated) == 2


def test_ocsf_file_reads_reach_the_insider_detector() -> None:
    def read(hour: int) -> dict[str, Any]:
        return {
            "class_uid": 1001,
            "category_uid": 1,
            "activity_id": 2,
            "severity_id": 1,
            "time": f"2024-01-01T{hour:02}:00:00Z",
            "metadata": {},
            "actor": {"user": {"name": "alice"}},
        }

    events = [ocsf_to_event(read(hour)) for hour in [0, 1, 2, *[3] * 40]]
    (detection,) = InsiderThreatPlugin().detect(events, PluginContext())
    assert detection.rule_id == "insider.file_spike"
    assert len(detection.event_ids) == 40
