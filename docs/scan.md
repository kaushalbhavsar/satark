# Scanning logs

`satark scan` reads local log files, finds people whose USB or file activity is
far above their own earlier activity, and writes one HTML report. Nothing leaves
your machine, and the report works offline.

```bash
uv run satark scan path/to/logs --output report.html
```

Give it a file or a folder. Folders are searched for `.csv`, `.json`, `.jsonl`,
`.ndjson`, `.log`, and `.txt` files; hidden files are ignored. The format is
detected from the content, so file names do not matter.

## Supported formats

| Format | Layout | What is analyzed |
| --- | --- | --- |
| SATARK records | CSV, JSON, or JSON Lines with the [insider columns](data-onboarding.md#insider-wide-records) | USB and file activity |
| OCSF | JSON or JSON Lines | File System Activity: reads, creates, and updates |
| Microsoft 365 audit | Management API JSON, or a CSV export with an `AuditData` column | SharePoint and OneDrive file operations |

CEF, LEEF, and Syslog files are recognized but not analyzed yet. The scan lists
them as skipped. The Microsoft 365 adapter follows the documented schema and has
not yet been checked against a wide range of real exports.

Records that cannot be read are counted and skipped, and the report shows the
first reason for each file. Microsoft 365 records that appear in several exports
are counted once. Duplicates in other formats are not detected.

## Reading the report

- **Who to look at first** ranks people by their highest risk score.
- **Evidence** shows each person's activity over the whole scan, the unusual
  hours with the usual level beside them, and how the score was calculated.
- **What was scanned** lists every file and anything that was skipped.

All times are UTC. Scores come from the [insider detector](plugins/insider.md);
they set an order for review and are not probabilities. A person's first active
hour is never flagged, so include earlier logs as history.

Long scans draw several hours per bar. Detection is always hourly, and a red bar
contains at least one unusual hour.

The report names people and describes their activity. Store and share it
accordingly.

## Options

| Option | Meaning |
| --- | --- |
| `--output`, `-o` | Report path. Defaults to `satark-report.html` and replaces an existing file |
| `--threshold`, `-t` | Elevated-risk cutoff. Defaults to `SATARK_RISK_THRESHOLD`, or `0.7` |

The command exits with `1` when it finds no usable events. Finding unusual
activity does not change the exit code.
