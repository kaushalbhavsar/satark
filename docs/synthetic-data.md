# Synthetic data

`satark generate` simulates the activity of an office and plants labelled insider
scenarios in it. Use it to try SATARK without real logs, and to measure what a
detector finds and misses.

```bash
uv run satark generate data/synthetic --users 20 --days 60 --seed 1
uv run satark scan data/synthetic/logs
```

The command writes one log per computer to `logs/` and the answers to
`labels.csv`, which a scan of `logs/` does not see. The same options always give
the same data. The output folder must be new or empty.

## Log format

The logs use the format of the host monitoring agent (HMON), a separate client
that watches disks and file operations on each computer. SATARK reads its
decrypted output: JSON Lines, one activity per line.

```json
{"timestamp": "2026-03-02T10:04:00Z", "event": "To USB", "user": "user01", "computer": "C01", "description": "E:\\Finance\\document001.xlsx"}
```

| Field | Meaning |
| --- | --- |
| `timestamp` | ISO 8601 time. Without a timezone it is read as UTC |
| `event` | `Login`, `Logout`, `File Read`, `File Write`, `File Created`, `USB Connected`, `USB Disconnected`, `To USB`, `From USB`, or `Application Started` |
| `user` | The signed-in account |
| `computer` | The computer that recorded the activity |
| `description` | The file, program, or device. Optional |

Other event names are kept but not analyzed. The synthetic USB events include the
serial number of the disk in `description`.

## Scenarios

| Scenario | Malicious | What happens |
| --- | --- | --- |
| `usb_theft` | Yes | Copies 60 to 140 files to a USB disk during work |
| `after_hours_theft` | Yes | Signs in late at night, reads confidential files, and copies some to USB |
| `slow_theft` | Yes | Copies 2 to 4 confidential files a day for two weeks |
| `shared_usb` | Yes | One person copies confidential files, then a colleague runs a program from the same disk. Both are labelled |
| `busy_day` | No | Writes far more files than usual before a deadline |
| `night_shift` | No | Always works at night |

Everyone else does ordinary work, with busy and quiet days, breaks, absences, and
occasional use of a USB disk or a colleague's computer.

## What the detector finds today

Ten datasets with the default size (seeds 1 to 10), counting a scenario as found
when copying to USB was flagged during it:

| Scenario | Found |
| --- | --- |
| `usb_theft` | 10 of 10 |
| `after_hours_theft` | 10 of 10 |
| `slow_theft` | 0 of 10 |
| `shared_usb` | 0 of 20 people |

Copying to USB was never flagged for the harmless scenarios or for people doing
ordinary work. The file activity signal is much noisier: it flagged 119 of the 130
people doing ordinary work at least once in 60 days.

These figures describe simulated behavior. They show where the detector is weak,
not how it performs on real people.
