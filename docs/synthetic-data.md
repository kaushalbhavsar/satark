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
occasional use of a USB disk or a colleague's computer. Some of them handle
confidential files, work late now and then, replace a disk, or borrow one.

## What the detector finds today

Thirty datasets with the default size (seeds 11 to 40), which were not used while the
detector was being developed. "Elevated" means a risk of 0.7 or more because of activity
during the scenario. "Before" is the same data without event risk and with file volume
at medium severity.

| Scenario | Elevated | Before |
| --- | --- | --- |
| `usb_theft` | 30 of 30 | 30 of 30 |
| `after_hours_theft` | 30 of 30 | 30 of 30 |
| `slow_theft` | 30 of 30 | 12 of 30 |
| `shared_usb` | 1 of 60 people | 2 of 60 people |
| `busy_day` (harmless) | 30 of 30 | 30 of 30 |
| `night_shift` (harmless) | 2 of 30 | 16 of 30 |
| Ordinary people | 41 of 390 | 259 of 390 |

- Shared disks are still missed: the risky events appear in the report for only 11 of
  the 60 people, and almost always below the elevated threshold.
- Of the 41 ordinary people, 36 are there because of file volume.
- Most people still appear in the report with something unusual below the threshold.

These figures describe simulated behavior. They show where the detector is weak,
not how it performs on real people. In particular, the simulation marks confidential
files by folder name, which real logs may not.
