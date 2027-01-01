# Getting started

Go from a fresh checkout to your first findings in a few commands.

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/) (recommended)

## Install

```bash
git clone https://github.com/kaushalbhavsar/satark.git
cd satark
uv sync --group dev
```

Add the machine-learning packages only if you want the LSTM detector:

```bash
uv sync --extra ml
```

Prefer a standard virtual environment?

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## Check that it works

```bash
uv run satark version
uv run satark list-plugins
uv run pytest
```

`list-plugins` shows the built-in plugins. Only `insider` is a full detector. The
[others](plugins/index.md#experimental-plugins) are examples to build on.

## Get your first report

```bash
uv run satark generate demo --seed 2
uv run satark scan demo/logs
```

Open `satark-report.html` to see who ranks first and why. Ready for real data? Point
`satark scan` at [your own logs](scan.md).

## Run the insider plugin directly

```bash
uv run python examples/run_insider_analysis.py
```

The script takes sample hourly activity all the way to ranked findings, with their risk and
ATT&CK references.

Or run sample data from the command line:

```bash
uv run satark analyze --plugin insider --data examples/data/sample_insider.csv
```

Use `--threshold 0.5` to change the engine's elevated-risk cutoff (it defaults to
`SATARK_RISK_THRESHOLD`, or `0.7`), and
`--explain/--no-explain` to control explanation output. Supported CLI input
formats are CSV, JSON (a list of records), and JSONL (one object per line).

## Use it from Python

```python
from satark.core.engine import AnalysisEngine
from satark.core.plugin import PluginContext
from satark.plugins import create_plugin

records = [
    {"timestamp": "2026-09-14T09:00:00+00:00", "user": "alice", "usb_events": 1},
    {"timestamp": "2026-09-14T10:00:00+00:00", "user": "alice", "usb_events": 8},
]

engine = AnalysisEngine(plugins=[create_plugin("insider")])
events = engine.ingest_raw("insider", records, PluginContext())
result = engine.analyze(plugin_name="insider", events=events)

for finding in result.findings:
    print(finding.detection.title, finding.score.value)
```

Before you use real data this way, read [data onboarding](data-onboarding.md).
