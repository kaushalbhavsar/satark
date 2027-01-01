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
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from satark.core.events import Event, EventCategory, parse_timestamp
from satark.core.models.detection import Detection, DetectionSeverity
from satark.core.models.evidence import Evidence, EvidenceKind
from satark.core.models.knowledge_ref import KnowledgeReference, KnowledgeSource
from satark.core.models.score import ScoreBreakdown, ScoreFactor
from satark.core.plugin import Plugin, PluginContext, PluginMeta
from satark.knowledge.mitre_attack import default_attack_provider
from satark.plugins.insider.event_risk import (
    HALF_RISK_POINTS,
    LABELS,
    EventRisk,
    RiskKind,
    RiskPolicy,
    active_days,
    assess,
    classify,
    event_risk,
)
from satark.plugins.insider.shared_disk import SharedDisk, find_shared_disks
from satark.scoring.confidence import evidence_confidence
from satark.scoring.risk import aggregate_score
from satark.timeseries import build_time_series

# Every insider score starts here before its factors are added.
BASE_RISK = 0.1
EVENT_RISK_RULE = "insider.event_risk"
SHARED_DISK_RULE = "insider.shared_disk"
_USB_KINDS = {
    RiskKind.USB_DISK,
    RiskKind.NEW_USB_DISK,
    RiskKind.CONFIDENTIAL_TO_USB,
}
_SIGN_IN_KINDS = {RiskKind.OFF_HOURS_SIGN_IN, RiskKind.REMOTE_SIGN_IN}
_FILE_CATEGORIES = (EventCategory.FILE_READ, EventCategory.FILE_WRITE)
_USB_CATEGORIES = (EventCategory.USB_INSERTION,)
_USB_COPY_CATEGORIES = (EventCategory.USB_WRITE,)
_ENDPOINT_CATEGORIES = (
    *_USB_CATEGORIES,
    *_FILE_CATEGORIES,
    *_USB_COPY_CATEGORIES,
    EventCategory.USB_READ,
)
_SIGN_IN_CATEGORIES = (EventCategory.AUTHENTICATION, EventCategory.LOGIN)


@dataclass(frozen=True)
class Signal:
    """One kind of activity that is compared with an actor's own history.

    ``categories`` decide which hours count as history. ``failures_only`` then
    limits what is measured in them: an hour of successful sign-ins is an hour
    with zero failures.
    """

    rule_id: str
    name: str
    unit: str
    categories: tuple[EventCategory, ...]
    threshold: float
    min_activity: float
    severity: DetectionSeverity
    technique_id: str
    evidence_kind: EvidenceKind
    weight: float
    tags: tuple[str, ...]
    failures_only: bool = False

    def measures(self, event: Event) -> bool:
        """Whether an event in one of the categories adds to the measured activity."""
        return not self.failures_only or event.attributes.get("outcome") == "failure"


@dataclass(frozen=True)
class SignalHour:
    """Measured activity of one signal for one actor in one time bucket."""

    start: datetime
    value: float
    event_ids: tuple[UUID, ...]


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
        usb_copy_spike_threshold: float = 3.0,
        min_usb_copies: float = 10.0,
        sign_in_spike_threshold: float = 3.0,
        min_failed_sign_ins: float = 10.0,
        interval: timedelta = timedelta(hours=1),
        policy: RiskPolicy | None = None,
    ) -> None:
        thresholds = (
            usb_spike_threshold,
            file_spike_threshold,
            usb_copy_spike_threshold,
            sign_in_spike_threshold,
        )
        if min(thresholds) <= 0:
            raise ValueError("spike thresholds must be positive")
        self.signals = (
            Signal(
                rule_id="insider.usb_spike",
                name="USB activity",
                unit="USB events",
                categories=_USB_CATEGORIES,
                threshold=usb_spike_threshold,
                min_activity=0.0,
                severity=DetectionSeverity.HIGH,
                technique_id="T1091",
                evidence_kind=EvidenceKind.BEHAVIORAL,
                weight=0.9,
                tags=("usb", "exfiltration"),
            ),
            Signal(
                rule_id="insider.file_spike",
                name="file activity",
                unit="file events",
                categories=_FILE_CATEGORIES,
                threshold=file_spike_threshold,
                min_activity=min_file_activity,
                # Ordinary workloads vary a lot, so volume alone is weak evidence.
                severity=DetectionSeverity.LOW,
                technique_id="T1020",
                evidence_kind=EvidenceKind.STATISTIC,
                weight=0.8,
                tags=("file", "exfiltration"),
            ),
            Signal(
                rule_id="insider.usb_copy_spike",
                name="copying to USB",
                unit="files copied to USB",
                categories=_USB_COPY_CATEGORIES,
                threshold=usb_copy_spike_threshold,
                min_activity=min_usb_copies,
                severity=DetectionSeverity.HIGH,
                technique_id="T1052.001",
                evidence_kind=EvidenceKind.BEHAVIORAL,
                weight=0.9,
                tags=("usb", "exfiltration"),
            ),
            Signal(
                rule_id="insider.failed_sign_in_spike",
                name="failed sign-ins",
                unit="failed sign-ins",
                categories=_SIGN_IN_CATEGORIES,
                threshold=sign_in_spike_threshold,
                min_activity=min_failed_sign_ins,
                severity=DetectionSeverity.MEDIUM,
                technique_id="T1110",
                evidence_kind=EvidenceKind.STATISTIC,
                weight=0.8,
                tags=("sign-in", "credential-access"),
                failures_only=True,
            ),
        )
        self.interval = interval
        self.policy = policy or RiskPolicy()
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

    def measure(self, events: Sequence[Event]) -> dict[str, dict[str, list[SignalHour]]]:
        """Return each actor's hourly activity, keyed by actor and then by rule ID.

        USB and file activity share the same hours as history, because an hour of
        file work without a USB device is informative. Sign-ins are kept apart so
        that signing in does not count as an hour of reading zero files.
        """
        result: dict[str, dict[str, list[SignalHour]]] = {}
        for history in (_ENDPOINT_CATEGORIES, _SIGN_IN_CATEGORIES):
            signals = [s for s in self.signals if s.categories[0] in history]
            relevant = {event.id: event for event in events if event.category in history}
            # Gaps are not filled: daily exports would otherwise gain 23 empty hours a
            # day, which would drag every baseline to zero.
            series = build_time_series(
                list(relevant.values()),
                interval=self.interval,
                categories=history,
                fill_gaps=False,
            )
            for actor, points in series.items():
                for signal in signals:
                    hours = []
                    for point in points:
                        measured = [
                            event
                            for event_id in point.event_ids
                            if (event := relevant[event_id]).category in signal.categories
                            and signal.measures(event)
                        ]
                        value = sum(float(e.attributes.get("count", 1)) for e in measured)
                        ids = tuple(event.id for event in measured)
                        hours.append(SignalHour(point.bucket_start, value, ids))
                    result.setdefault(actor, {})[signal.rule_id] = hours
        return result

    def detect(self, events: Sequence[Event], context: PluginContext) -> list[Detection]:
        detections: list[Detection] = []
        for actor, activity in self.measure(events).items():
            for signal in self.signals:
                hours = activity.get(signal.rule_id, [])
                spikes = self._find_spikes(hours, signal.threshold, signal.min_activity)
                if spikes:
                    detections.append(self._detection(actor, signal, hours, spikes))
        scored, active = classify(events, self.policy), active_days(events)
        risks = assess(scored, active, self.policy)
        detections.extend(self._event_risk(risk) for risk in risks)
        for shared in find_shared_disks(scored, active, self.policy):
            # Both people need a look, so each gets the whole story.
            detections.append(self._shared_disk(shared, shared.giver, shared.receiver))
            detections.append(self._shared_disk(shared, shared.receiver, shared.giver))
        return detections

    def _shared_disk(self, shared: SharedDisk, actor: str, other: str) -> Detection:
        """Build one person's detection for a disk that two people used."""
        risk = event_risk(shared.total)
        technique = self._attack.get("T1052.001")
        return Detection(
            plugin=self.meta.name,
            rule_id=SHARED_DISK_RULE,
            title=f"USB disk shared by {shared.giver} and {shared.receiver}",
            description=(
                f"'{shared.receiver}' used USB disk {shared.disk} "
                f"after '{shared.giver}' had used it."
            ),
            severity=DetectionSeverity.HIGH if risk >= 0.7 else DetectionSeverity.MEDIUM,
            event_ids=[use.event.id for use in shared.events],
            evidence=_shared_disk_evidence(shared, actor, other),
            knowledge=[technique.as_reference()] if technique else [],
            tags=["insider", "usb", "shared-disk"],
        )

    def _event_risk(self, risk: EventRisk) -> Detection:
        """Build one detection for a person's riskiest period."""
        kinds = {item.kind for item in risk.kinds}
        techniques = [
            reference
            for identifier, related in (("T1052.001", _USB_KINDS), ("T1078", _SIGN_IN_KINDS))
            if kinds & related and (reference := self._attack.get(identifier))
        ]
        return Detection(
            plugin=self.meta.name,
            rule_id=EVENT_RISK_RULE,
            title=f"Risky events for {risk.actor}",
            description=(
                f"Activity by '{risk.actor}' scored {risk.points:.0f} points above their "
                "usual behavior."
            ),
            severity=DetectionSeverity.HIGH if risk.risk >= 0.7 else DetectionSeverity.MEDIUM,
            event_ids=[event.id for day in risk.days for event in day.events],
            evidence=_event_evidence(risk),
            knowledge=[technique.as_reference() for technique in techniques],
            tags=["insider", "event-risk"],
        )

    def _detection(
        self,
        actor: str,
        signal: Signal,
        hours: Sequence[SignalHour],
        spikes: Sequence[_Spike],
    ) -> Detection:
        """Build one detection covering every spike of a signal for an actor."""
        spike_starts = {spike.bucket_start for spike in spikes}
        technique = self._attack.get(signal.technique_id)
        return Detection(
            plugin=self.meta.name,
            rule_id=signal.rule_id,
            title=f"Anomalous {signal.name} for {actor}",
            description=(
                f"{signal.name[0].upper()}{signal.name[1:]} for actor '{actor}' reached at least "
                f"{signal.threshold:g}× the actor's baseline in {len(spikes)} time bucket(s)."
            ),
            severity=signal.severity,
            event_ids=[i for hour in hours if hour.start in spike_starts for i in hour.event_ids],
            evidence=[
                Evidence(
                    kind=signal.evidence_kind,
                    summary=(
                        f"{spike.bucket_start.isoformat()}: {spike.observed:g} {signal.unit} "
                        f"vs baseline {spike.baseline:g} ({spike.ratio:.1f}×)"
                    ),
                    details={
                        "actor": actor,
                        "bucket_start": spike.bucket_start.isoformat(),
                        "observed": spike.observed,
                        "baseline": spike.baseline,
                        "ratio": spike.ratio,
                        "threshold": signal.threshold,
                    },
                    weight=signal.weight,
                )
                for spike in spikes
            ],
            knowledge=[technique.as_reference()] if technique else [],
            tags=["insider", *signal.tags],
        )

    def score(
        self,
        detection: Detection,
        events: Sequence[Event],
        context: PluginContext,
    ) -> ScoreBreakdown:
        if detection.rule_id in (EVENT_RISK_RULE, SHARED_DISK_RULE):
            return self._event_score(detection)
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

    def _event_score(self, detection: Detection) -> ScoreBreakdown:
        """Split the risk between the kinds of activity in proportion to their points."""
        kinds: dict[str, dict[str, Any]] = detection.evidence[0].details["kinds"]
        points = sum(kind["points"] for kind in kinds.values())
        risk = event_risk(points)
        factors = [
            ScoreFactor(
                name=name,
                contribution=risk * kind["points"] / points if points else 0.0,
                description=f"{kind['text']}: {kind['points']:.0f} points",
            )
            for name, kind in kinds.items()
        ]
        factors.sort(key=lambda factor: -factor.contribution)
        return aggregate_score(
            factors,
            confidence=evidence_confidence(detection.evidence),
            reasoning=(
                f"{points:.0f} points above usual behavior; every "
                f"{HALF_RISK_POINTS:.0f} points close half of the remaining distance to 1."
            ),
            evidence=detection.evidence,
            references=detection.knowledge,
        )

    @staticmethod
    def _find_spikes(
        hours: Sequence[SignalHour],
        threshold: float,
        min_activity: float = 0.0,
    ) -> list[_Spike]:
        """Compare each bucket with the median of the actor's earlier buckets.

        The median keeps one spike from hiding the next, while a lasting change in
        behavior eventually becomes the new baseline. The first bucket has no
        history and is never flagged. Ratios use a baseline of at least one.
        """
        values = [hour.value for hour in hours]
        spikes: list[_Spike] = []
        earlier = values[:1]  # kept sorted so that long histories stay fast
        for index in range(1, len(values)):
            observed = values[index]
            middle = len(earlier) // 2
            baseline = (earlier[middle] + earlier[~middle]) / 2
            insort(earlier, observed)
            ratio = observed / max(baseline, 1.0)
            if ratio >= threshold and observed >= min_activity:
                spikes.append(_Spike(hours[index].start, observed, baseline, ratio))
        return spikes


def _event_evidence(risk: EventRisk) -> list[Evidence]:
    """One evidence item per kind of activity per day."""
    kinds = {
        item.kind.value: {
            "points": item.points,
            "text": (
                f"{LABELS[item.kind]} on {item.days} day(s), " f"up to {item.expected:.1f} is usual"
            ),
        }
        for item in risk.kinds
    }
    result = []
    for day in risk.days:
        first = day.events[0]
        time = first.timestamp.astimezone(UTC)
        example = first.target or ""
        details = {
            "actor": risk.actor,
            "kind": day.kind.value,
            "label": LABELS[day.kind],
            "time": time.isoformat(),
            "count": len(day.events),
            "example": example,
            "note": day.note,
            "kinds": kinds,
        }
        summary = f"{time.isoformat()}: {LABELS[day.kind]} ({len(day.events)})"
        for extra in (example, day.note):
            summary += f", {extra}" if extra else ""
        result.append(
            Evidence(
                kind=EvidenceKind.BEHAVIORAL,
                summary=summary,
                source_event_id=str(first.id),
                details=details,
                weight=0.8,
            )
        )
    return result


def _shared_disk_evidence(shared: SharedDisk, actor: str, other: str) -> list[Evidence]:
    """The steps of a handover in time order."""
    kinds = {
        kind.value: {"points": points, "text": LABELS[kind]}
        for kind, points in shared.points.items()
    }
    result = []
    for use in shared.events:
        time = use.event.timestamp.astimezone(UTC).isoformat()
        example = use.event.target or ""
        result.append(
            Evidence(
                kind=EvidenceKind.BEHAVIORAL,
                summary=f"{time}: {use.actor}: {LABELS[use.kind]}, {example}",
                source_event_id=str(use.event.id),
                details={
                    "actor": actor,
                    "other": other,
                    "disk": shared.disk,
                    "person": use.actor,
                    "kind": use.kind.value,
                    "label": LABELS[use.kind],
                    "time": time,
                    "example": example,
                    "kinds": kinds,
                },
                weight=0.8,
            )
        )
    return result
