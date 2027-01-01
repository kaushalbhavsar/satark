# Scanning logs

Point `satark scan` at your logs and find out who to look at first. It spots people who did
far more than usual, or something risky and out of character, and puts the evidence in one
HTML report. Nothing leaves your machine, and the report works offline.

```bash
uv run satark scan path/to/logs --output report.html
```

Give it a file or a whole folder, and don't worry about file names: SATARK detects the
format from the content. Folders are searched for `.csv`, `.json`, `.jsonl`,
`.ndjson`, `.log`, `.txt`, and `.evtx` files, optionally compressed as `.gz`;
hidden files are ignored.

## Supported formats

| Format | Layout | What is analyzed |
| --- | --- | --- |
| SATARK records | CSV, JSON, or JSON Lines with the [insider columns](data-onboarding.md#insider-wide-records) | USB and file activity, and sign-ins with an `outcome` of `failure` |
| [HMON](synthetic-data.md#log-format) activity log | JSON Lines | USB disks, files copied to USB, file activity, programs, and sign-ins |
| OCSF | JSON or JSON Lines | File System Activity and failed Authentication events |
| Microsoft 365 audit | Management API JSON, or a CSV export with an `AuditData` column | SharePoint and OneDrive file operations, files copied to removable media, and failed sign-ins |
| Windows Security log | `.evtx`, or JSON from `evtx_dump` or Winlogbeat | Failed sign-ins (4625, 4771), file access (4663), and USB storage (6416) |
| Okta System Log | JSON from the System Log API | Failed sign-ins |
| AWS CloudTrail | Log files, or `aws cloudtrail lookup-events` output | S3 object reads and writes, and failed console sign-ins |

Reading `.evtx` files needs an extra package: `uv sync --extra windows`.

Check your logging first. Some of this activity is recorded only when it is switched on:
Windows file access (4663) and USB events (6416) need audit policies, and S3 object
events need CloudTrail data events. Windows records USB events under the computer
account.

CEF, LEEF, and Syslog files are recognized but not analyzed yet. The scan lists
them as skipped. The Microsoft 365, Okta, and CloudTrail adapters have only been tested
with synthetic records. For Windows, only the 4625 layout has been checked against
a real log.

Records that cannot be read are counted and skipped, and the report shows the
first reason for each file. Microsoft 365, Windows, Okta, and CloudTrail records
that appear in several exports are counted once. Duplicates in other formats are
not detected.

Accounts are not linked across sources: `alice` in Windows and
`alice@example.com` in Okta are reported as two people.

## Reading the report

- **Who to look at first** ranks people by their highest risk score.
- **Evidence** shows any [USB disk shared](plugins/insider.md#shared-usb-disks) with
  someone else, each person's [risky events](plugins/insider.md#event-risk),
  their activity over the whole scan, the unusual hours with the usual level beside them, and how the score was calculated.
- **What was scanned** lists every file and anything that was skipped.

All times are UTC. Scores come from the [insider detector](plugins/insider.md);
they tell you where to look first and are not probabilities. A person's first active
hour is never flagged, so include earlier logs as history.

Long scans draw several hours per bar. Detection is always hourly, and a red bar
contains at least one unusual hour.

Unusual activity is a reason to look closer, not proof of wrongdoing. The report names
people, so store and share it with care.

## Options

| Option | Meaning |
| --- | --- |
| `--output`, `-o` | Report path. Defaults to `satark-report.html` and replaces an existing file |
| `--policy`, `-p` | TOML file with [your own risk scores](plugins/insider.md#your-own-policy) |
| `--threshold`, `-t` | Elevated-risk cutoff. Defaults to `SATARK_RISK_THRESHOLD`, or `0.7` |

The command exits with `1` when it finds no usable events. Finding unusual
activity does not change the exit code.
