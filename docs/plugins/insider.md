# Insider threats

Insiders already have access, so SATARK looks for the change in behavior that gives them
away. The `insider` plugin compares people with their own past and catches three things:

- **Sudden volume:** far more USB, file, or failed sign-in activity than usual.
- **Risky events:** actions that are serious and out of character, even in small numbers.
- **Shared USB disks:** one disk linking two people.

Every finding shows its evidence, and maps to MITRE ATT&CK where a technique fits.

## Status

Ready to use, and [tested on simulated data](../synthetic-data.md#what-the-detector-finds-today)
only. An optional, experimental LSTM adds a second opinion. It does not replace the detectors
above.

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

## Sudden volume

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
detections are low severity, because ordinary workloads vary a lot, and map to T1020.
On its own, file volume reaches elevated risk at about 5.4 times the baseline.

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

## Event risk

Volume misses someone who takes a few files every day. Event risk looks at what
people do instead of how much. Each event gets the highest score it matches:

| Event | Key | Score |
| --- | --- | --- |
| Accessed a file | `file_access` | 15 |
| Ran a program | `program` | 15 |
| Accessed a network share | `network_share` | 20 |
| Connected a USB disk | `usb_disk` | 50 |
| Signed in remotely | `remote_sign_in` | 60 |
| Connected an unfamiliar USB disk | `new_usb_disk` | 75 |
| Signed in outside their usual hours | `off_hours_sign_in` | 80 |
| Accessed a confidential file | `confidential_file` | 90 |
| Ran a blocked program | `blocked_program` | 100 |
| Ran a program from a USB disk | `program_from_usb` | 100 |
| Copied a confidential file to USB | `confidential_to_usb` | 100 |
| Two people used the same USB disk | `shared_disk` | 100 |

The first nine come from the threat score matrix in the [original
research](../research/origins.md), which rates events with the DREAD framework. The last
three are additions, and `shared_disk` is only used for [shared
disks](#shared-usb-disks). The matrix also scores new and unrecognized networks, which
SATARK does not collect yet.

Two things differ from the research:

- **Scores are added, not averaged.** In an average, routine events hide serious ones.
- **Only behavior above a person's habits counts.** Each kind of event counts once per
  day. SATARK takes the share of earlier active days on which the person did it, and
  works out how many such days to expect, plus one standard deviation for ordinary
  variation. Days beyond that earn the score.

The result covers the period of up to 14 days with the most points. Every 200 points
close half of the remaining distance to a risk of 1, and 150 points are needed for a
detection. These constants are judgment calls, not calibrated probabilities.

Usual hours are learned from each person's sign-ins, so night-shift staff are not
flagged for working at night. A time is usual when at least 5% of earlier sign-ins were
within two hours of it, so repeated late sign-ins soon become usual. A file is
confidential when its path contains `confidential`, `restricted`, or `secret`.

A person's first five active days are never scored, and anything risky in their early
history becomes part of what is usual for them.

### Shared USB disks

Two people can each do something minor that matters together: one copies confidential
files to a disk, and another then uses that disk. SATARK follows each disk by its serial
number and reports both people, with the steps of the exchange in order, when:

- a disk changes hands within 14 days, and
- the first person had put confidential files on it, or the second person opened
  confidential files or ran a program from it.

Borrowing a disk for ordinary files is not reported. The points are the sum of
`shared_disk`, `new_usb_disk` when the second person had never used the disk, and each
kind of risky event in the exchange. Except for `new_usb_disk`, each is reduced by how
often the person did the same before, so regular sharing soon stops counting. All parts
together come to about 0.72, just above the default threshold; an exchange with only
one risky side stays below it.

This needs logs that show the disk's serial number and drive letter, which today means
HMON logs. Copies made on a computer without logs are not seen.

### Your own policy

Every setting is optional. Save a file such as `policy.toml` and pass it with
`satark scan logs --policy policy.toml`:

```toml
confidential_words = ["confidential", "payroll", "board"]
blocked_programs = ["mimikatz.exe"]
registered_disks = ["4C530001230101117392"]  # every other disk is unfamiliar

[scores]
off_hours_sign_in = 40
```

Without `registered_disks`, a disk is unfamiliar the first time a person uses it. Disk
identity needs HMON logs with a serial number, or Windows event 6416.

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
shared across actors, but windows never cross actor boundaries. Activity is
counted [per hour](../time-series.md), and hours without activity between the first and last
event count as zero.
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

Start with the standard detectors: you can check their answers by hand. Use the LSTM
only with a sufficiently large, trusted normal baseline and measure its false-positive
behavior against held-out telemetry. Run both approaches side by side during evaluation;
their agreement and disagreement are useful investigation signals.

No detector can read intent or prove theft. Preserve the event
IDs, review the original telemetry, and correlate with host, identity, network,
and case-management context before taking action.
