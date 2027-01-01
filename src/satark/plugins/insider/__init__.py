"""Insider-threat analytics plugin.

Purpose
-------
Detect anomalous endpoint behaviors associated with insider threats — USB
activity spikes, unusual file access, and related behavioral patterns. The
optional ``satark.plugins.insider.lstm`` backend provides ML enrichment.

Architecture
------------
Implements the SATARK plugin contract. Detection is statistical and rule-based
(reproducible without AI). Optional ML backends can be layered later.
"""

from __future__ import annotations

from bisect import insort
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from satark.core.events import Event, EventCategory, parse_timestamp
from satark.core.models.detection import Detection, DetectionSeverity
from satark.core.models.evidence import Evidence, EvidenceKind
from satark.core.models.knowledge_ref import KnowledgeReference, KnowledgeSource
from satark.core.models.score import ScoreBreakdown, ScoreFactor
from satark.core.plugin import Plugin, PluginContext, PluginMeta
from satark.knowledge.mitre_attack import default_attack_provider
from satark.scoring.confidence import evidence_confidence
from satark.scoring.risk import aggregate_score
from satark.timeseries import TimeSeriesPoint, build_time_series

# Every insider score starts here before its factors are added.
BASE_RISK = 0.1
_FILE_CATEGORIES = (EventCategory.FILE_READ, EventCategory.FILE_WRITE)
_USB_CATEGORIES = (EventCategory.USB_INSERTION,)


@dataclass(frozen=True)
class _Spike:
    """One time bucket whose activity is far above the actor's earlier activity."""

    bucket_start: datetime
    observed: float
    baseline: float
    ratio: float


class InsiderThreatPlugin(Plugin):
    """Detect insider-threat patterns from normalized endpoint events."""

    def __init__(
        self,
        *,
        usb_spike_threshold: float = 3.0,
        file_spike_threshold: float = 3.0,
        min_file_activity: float = 10.0,
        interval: timedelta = timedelta(hours=1),
    ) -> None:
        if usb_spike_threshold <= 0 or file_spike_threshold <= 0:
            raise ValueError("spike thresholds must be positive")
        self.usb_spike_threshold = usb_spike_threshold
        self.file_spike_threshold = file_spike_threshold
        self.min_file_activity = min_file_activity
        self.interval = interval
        self._attack = default_attack_provider()

    @property
    def meta(self) -> PluginMeta:
        return PluginMeta(
            name="insider",
            version="0.1.0",
            domain="insider",
            description="Behavioral analytics for insider threat and data exfiltration signals",
            author="SATARK",
        )

    def collect(self, context: PluginContext) -> Iterable[dict[str, Any]]:
        path = context.config.get("data_path")
        if not path:
            return []
        import csv
        from pathlib import Path

        records: list[dict[str, Any]] = []
        with Path(path).open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            records.extend(dict(row) for row in reader)
        return records

    def normalize(
        self,
        records: Sequence[dict[str, Any]],
        context: PluginContext,
    ) -> list[Event]:
        events: list[Event] = []
        for index, record in enumerate(records, start=1):
            # Detection compares activity over time, so a made-up time is worse than an error.
            try:
                ts = parse_timestamp(record.get("timestamp"))
            except ValueError as exc:
                raise ValueError(f"Insider record {index}: {exc}") from exc
            # Support both wide (feature columns) and long (category) formats
            if "category" in record:
                category = EventCategory(str(record["category"]))
                events.append(
                    Event(
                        category=category,
                        source=str(record.get("source", "insider.collector")),
                        timestamp=ts,
                        actor=record.get("actor") or record.get("user"),
                        target=record.get("target"),
                        host=record.get("host"),
                        action=record.get("action"),
                        attributes={
                            k: v
                            for k, v in record.items()
                            if k
                            not in {
                                "category",
                                "source",
                                "timestamp",
                                "actor",
                                "user",
                                "target",
                                "host",
                                "action",
                            }
                        },
                        raw=dict(record),
                    )
                )
                continue

            # Wide format: usb_events / file_reads / file_writes counts per row
            actor = record.get("actor") or record.get("user")
            host = record.get("host")
            source = str(record.get("source", "insider.collector"))

            usb_count = float(record.get("usb_events") or 0)
            if usb_count > 0:
                events.append(
                    Event(
                        category=EventCategory.USB_INSERTION,
                        source=source,
                        timestamp=ts,
                        actor=actor,
                        host=host,
                        action="usb_activity",
                        attributes={"count": usb_count},
                        tags=["insider", "usb"],
                        raw=dict(record),
                    )
                )
            file_reads = float(record.get("file_reads") or 0)
            if file_reads > 0:
                events.append(
                    Event(
                        category=EventCategory.FILE_READ,
                        source=source,
                        timestamp=ts,
                        actor=actor,
                        host=host,
                        action="file_read",
                        attributes={"count": file_reads},
                        tags=["insider", "file"],
                        raw=dict(record),
                    )
                )
            file_writes = float(record.get("file_writes") or 0)
            if file_writes > 0:
                events.append(
                    Event(
                        category=EventCategory.FILE_WRITE,
                        source=source,
                        timestamp=ts,
                        actor=actor,
                        host=host,
                        action="file_write",
                        attributes={"count": file_writes},
                        tags=["insider", "file"],
                        raw=dict(record),
                    )
                )
        return events

    def detect(self, events: Sequence[Event], context: PluginContext) -> list[Detection]:
        # Gaps are not filled: daily exports would otherwise gain 23 empty hours a day,
        # which would drag every baseline to zero.
        series = build_time_series(
            events,
            interval=self.interval,
            categories=(*_USB_CATEGORIES, *_FILE_CATEGORIES),
            fill_gaps=False,
        )
        detections: list[Detection] = []
        for actor, points in series.items():
            usb_spikes = self._find_spikes(points, _USB_CATEGORIES, self.usb_spike_threshold)
            if usb_spikes:
                detections.append(
                    self._detection(
                        actor,
                        points,
                        usb_spikes,
                        events,
                        categories=_USB_CATEGORIES,
                        threshold=self.usb_spike_threshold,
                        rule_id="insider.usb_spike",
                        label="USB",
                        severity=DetectionSeverity.HIGH,
                        technique_id="T1091",
                        evidence_kind=EvidenceKind.BEHAVIORAL,
                        weight=0.9,
                    )
                )
            file_spikes = self._find_spikes(
                points, _FILE_CATEGORIES, self.file_spike_threshold, self.min_file_activity
            )
            if file_spikes:
                detections.append(
                    self._detection(
                        actor,
                        points,
                        file_spikes,
                        events,
                        categories=_FILE_CATEGORIES,
                        threshold=self.file_spike_threshold,
                        rule_id="insider.file_spike",
                        label="file",
                        severity=DetectionSeverity.MEDIUM,
                        technique_id="T1020",
                        evidence_kind=EvidenceKind.STATISTIC,
                        weight=0.8,
                    )
                )
        return detections

    def _detection(
        self,
        actor: str,
        points: Sequence[TimeSeriesPoint],
        spikes: Sequence[_Spike],
        events: Sequence[Event],
        *,
        categories: Sequence[EventCategory],
        threshold: float,
        rule_id: str,
        label: str,
        severity: DetectionSeverity,
        technique_id: str,
        evidence_kind: EvidenceKind,
        weight: float,
    ) -> Detection:
        """Build one detection covering every spike of a signal for an actor."""
        spike_starts = {spike.bucket_start for spike in spikes}
        candidates = {
            event_id
            for point in points
            if point.bucket_start in spike_starts
            for event_id in point.event_ids
        }
        technique = self._attack.get(technique_id)
        return Detection(
            plugin=self.meta.name,
            rule_id=rule_id,
            title=f"Anomalous {label} activity for {actor}",
            description=(
                f"{label[0].upper()}{label[1:]} activity for actor '{actor}' reached at least "
                f"{threshold:g}× the actor's baseline in {len(spikes)} time bucket(s)."
            ),
            severity=severity,
            event_ids=[e.id for e in events if e.id in candidates and e.category in categories],
            evidence=[
                Evidence(
                    kind=evidence_kind,
                    summary=(
                        f"{spike.bucket_start.isoformat()}: {label} activity {spike.observed:g} "
                        f"vs baseline {spike.baseline:g} ({spike.ratio:.1f}×)"
                    ),
                    details={
                        "actor": actor,
                        "bucket_start": spike.bucket_start.isoformat(),
                        "observed": spike.observed,
                        "baseline": spike.baseline,
                        "ratio": spike.ratio,
                        "threshold": threshold,
                    },
                    weight=weight,
                )
                for spike in spikes
            ],
            knowledge=[technique.as_reference()] if technique else [],
            tags=["insider", label.lower(), "exfiltration"],
        )

    def score(
        self,
        detection: Detection,
        events: Sequence[Event],
        context: PluginContext,
    ) -> ScoreBreakdown:
        # 0.25 at the detection threshold, rising to 0.5 at twice the threshold.
        peak = max(
            detection.evidence,
            key=lambda item: float(item.details.get("ratio", 0.0)),
            default=None,
        )
        ratio = float(peak.details.get("ratio", 0.0)) if peak else 0.0
        threshold = float(peak.details.get("threshold", 1.0)) if peak else 1.0
        deviation_factor = ScoreFactor(
            name="baseline_deviation",
            contribution=min(0.5, 0.25 * ratio / threshold),
            description=f"Peak activity was {ratio:.1f}× the actor's baseline",
            evidence=list(detection.evidence),
        )
        severity_boost = {
            DetectionSeverity.INFO: 0.05,
            DetectionSeverity.LOW: 0.15,
            DetectionSeverity.MEDIUM: 0.3,
            DetectionSeverity.HIGH: 0.45,
            DetectionSeverity.CRITICAL: 0.6,
        }[detection.severity]
        severity_factor = ScoreFactor(
            name="severity",
            contribution=severity_boost,
            description=f"Detection severity={detection.severity.value}",
        )
        references = list(detection.knowledge) or [
            KnowledgeReference(
                source=KnowledgeSource.MITRE_ATTACK,
                identifier="T1020",
                name="Automated Exfiltration",
            )
        ]
        confidence = evidence_confidence(detection.evidence)
        return aggregate_score(
            [deviation_factor, severity_factor],
            confidence=max(confidence, 0.5),
            reasoning=(
                f"Insider-threat rule '{detection.rule_id}' fired with "
                f"supporting behavioral evidence for elevated risk."
            ),
            evidence=detection.evidence,
            references=references,
            baseline=BASE_RISK,
        )

    @staticmethod
    def _find_spikes(
        points: Sequence[TimeSeriesPoint],
        categories: Sequence[EventCategory],
        threshold: float,
        min_activity: float = 0.0,
    ) -> list[_Spike]:
        """Compare each bucket with the median of the actor's earlier buckets.

        The median keeps one spike from hiding the next, while a lasting change in
        behavior eventually becomes the new baseline. The first bucket has no
        history and is never flagged. Ratios use a baseline of at least one.
        """
        values = [sum(point.values[category] for category in categories) for point in points]
        spikes: list[_Spike] = []
        earlier = values[:1]  # kept sorted so that long histories stay fast
        for index in range(1, len(values)):
            observed = values[index]
            middle = len(earlier) // 2
            baseline = (earlier[middle] + earlier[~middle]) / 2
            insort(earlier, observed)
            ratio = observed / max(baseline, 1.0)
            if ratio >= threshold and observed >= min_activity:
                spikes.append(_Spike(points[index].bucket_start, observed, baseline, ratio))
        return spikes
