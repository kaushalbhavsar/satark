# Insider threats

The `insider` plugin detects anomalous USB and file activity volumes per actor, maps findings to MITRE ATT&CK techniques such as T1091 and T1020 when available, and produces explainable scores.

## Status

Implemented behavioral spike detection (framework-native). An optional LSTM
backend is available for model-derived, per-actor anomaly evidence; it does
not replace deterministic detections or their transparent scoring.

## Usage

```bash
uv run satark analyze -p insider -d examples/data/sample_insider.csv
```

```python
from satark.plugins import create_plugin
from satark.core.plugin import PluginContext

plugin = create_plugin("insider")
events = plugin.normalize(records, PluginContext())
detections = plugin.detect(events, PluginContext())
```

## Deterministic spike detector

The detector adds up each actor's activity per hour (configurable with
`interval`) and evaluates USB and file activity separately. File reads and
writes are combined. Every bucket is compared with the median of that actor's
earlier buckets, so input order does not matter and a spike is still reported
when normal activity follows it.

A bucket is suspicious when it reaches the configured multiple of its baseline,
`3.0` by default for both signals. Baselines below one are treated as one. File
activity must also reach `min_file_activity` (default `10`) so that a change
from one file to three is ignored. Hours without any activity are not counted
as zero.

An actor's first bucket has no history and is never flagged. Supply earlier
telemetry so that the period you care about has a baseline.

Each actor gets at most one detection per signal, with one evidence item
per suspicious bucket showing the observed value, baseline, and ratio. USB
detections are high severity and map to ATT&CK T1091 where available; file
detections are medium severity and map to T1020.

Files copied to USB (`usb_write` events) are a separate signal, because copying
data out matters more than connecting a disk. It needs at least `min_usb_copies`
(default `10`) in a bucket, is high severity, and maps to T1052.001. Each bucket is
compared with the actor's earlier hours of USB and file activity, so the usual level is
often zero. Files read from USB and disconnections are recorded but not scored.

Failed sign-ins are a fourth signal: events in the `authentication` or `login`
category whose `outcome` attribute is `failure`. They need at least
`min_failed_sign_ins` (default `10`) in a bucket, are compared only with other
hours that had sign-ins, are medium severity, and map to T1110.

The score starts from `0.1`, adds a baseline-deviation factor (`0.25` at the
threshold, up to `0.5` at twice the threshold), and adds a severity factor. It
is capped at `1.0`. This makes the score easy to trace, but it is a
prioritization policy rather than a probability of insider malice.

```python
from satark.plugins.insider import InsiderThreatPlugin

plugin = InsiderThreatPlugin(usb_spike_threshold=4.0, file_spike_threshold=2.5)
```

Every record needs a valid timestamp; a missing or unreadable one is an error.
Timestamps without a timezone are treated as UTC.

## Optional LSTM anomaly evidence

Install the ML dependencies, then fit on a known-normal baseline before
evaluating later telemetry. The detector aggregates USB insertion, file-read,
and file-write counts by actor and timestamp. Its scaler is fit only on the
training portion of the baseline, and its threshold is calibrated against the
held-out baseline tail.

The split is performed on timestamp buckets separately for every actor before
windows are constructed, so training and calibration share no observations.
Both partitions must contain at least `sequence_length` buckets. With the
defaults (20 steps and 20% validation), supply at least 100 buckets per actor.
Inference requires at least 20 buckets per actor and scores each window's final
bucket, including the final bucket in the dataset. The model and scaler are
shared across actors, but windows never cross actor boundaries. Use consistent
time intervals; this backend does not resample or fill missing intervals.
The current insider wide-record normalizer omits entirely zero-activity rows;
represent those explicitly as zero-count Events if they should be time steps.
Risk and confidence are heuristic review aids, not calibrated probabilities.

```bash
uv sync --extra ml
```

```python
from satark.plugins import LstmInsiderDetector

detector = LstmInsiderDetector(sequence_length=20)
detector.fit(known_normal_events)
ml_findings = detector.analyze(new_events)
```

`ml_findings` are standard SATARK `Finding` objects with event IDs,
reconstruction-error evidence, and a deliberately moderate explainable score.

## Choosing between detectors

Use the deterministic detector first when you have a clear activity policy and
need an immediately inspectable answer. Use the LSTM only with a sufficiently
large, trusted normal baseline and measure its false-positive behavior against
held-out telemetry. Run both approaches side by side during evaluation; their
agreement and disagreement are useful investigation signals.

Neither detector establishes intent or proves exfiltration. Preserve the event
IDs, review the original telemetry, and correlate with host, identity, network,
and case-management context before taking action.
