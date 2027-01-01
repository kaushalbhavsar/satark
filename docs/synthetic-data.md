# Synthetic data

No logs to hand? Make some. `satark generate` simulates an office and plants labelled
insiders in it, so you can try SATARK safely and measure exactly what a detector finds and
misses.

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
confidential files, work late now and then, replace a disk, borrow one, or
run a portable program from it.

## What the detector finds today

We publish the misses and false alarms along with the hits. These results come from
thirty datasets with the default size (seeds 41 to 70), which were not used while the
detector was being developed. "Elevated" means a risk of 0.7 or more for someone with
unusual activity during the scenario.

| Scenario | Elevated |
| --- | --- |
| `usb_theft` | 30 of 30 |
| `after_hours_theft` | 30 of 30 |
| `slow_theft` | 30 of 30 |
| `shared_usb` | 58 of 60 people |
| `busy_day` (harmless) | 30 of 30 |
| `night_shift` (harmless) | 7 of 30 |
| Ordinary people | 40 of 390 |

- The shared disk score alone is elevated for 29 of the 30 pairs, but most are close to
  the threshold. It also reported 19 pairs who were not planted, all below the threshold.
- Of the 40 ordinary people, 33 are there because of file volume.
- Most people still appear in the report with something unusual below the threshold.

These figures describe simulated behavior. They show where the detector is weak,
not how it performs on real people. In particular, the simulation marks confidential
files by folder name, which real logs may not.
