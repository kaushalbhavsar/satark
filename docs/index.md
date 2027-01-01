# SATARK Documentation

**Catch insider threats hiding in your logs.** SATARK learns how each person normally
works, flags what changed, and shows you the evidence. It's open source and runs
entirely on your computer.

```bash
git clone https://github.com/kaushalbhavsar/satark.git
cd satark
uv sync
uv run satark generate demo --seed 2
uv run satark scan demo/logs
```

Two commands after the install, you have a simulated office and a report that ranks who
to look at first. Then [scan your own logs](scan.md).

## Find your way

| You want to | Read |
| --- | --- |
| Install SATARK and try it | [Getting started](getting-started.md) |
| Find unusual activity in your logs | [Scanning logs](scan.md) |
| Understand a score, or set your own | [Insider threats](plugins/insider.md) |
| See what it catches, misses, and gets wrong | [Synthetic data](synthetic-data.md#what-the-detector-finds-today) |
| See how it does on a public benchmark | [CERT benchmark](benchmark.md) |
| Prepare your own data | [Data onboarding](data-onboarding.md) |
| Build on SATARK | [Architecture](architecture.md) and [Plugin contract](concepts/plugins.md) |

## How it works

```text
Raw logs → Events → Detections → Scores → Findings
```

Plugins turn each source into the same kind of event and decide what stands out. The core
runs every plugin the same way, and every score arrives with its evidence.

## What's ready

SATARK is an alpha release, and its APIs may change. The insider plugin is the real
detector. The other built-in plugins are small examples to build on, not finished products.

| Area | Current capability | Maturity |
| --- | --- | --- |
| Event ingestion and storage | Canonical Pydantic events; memory and JSONL stores | Usable for research/prototypes |
| Log scanning | Seven log formats, ranked people, offline HTML report | Implemented |
| Insider analytics | Activity spikes, event risk, and shared USB disks | Implemented; tested on [simulated data](synthetic-data.md) and the [CERT benchmark](benchmark.md) |
| LSTM anomaly detection | Optional sequence model with baseline calibration | Experimental |
| Malware, phishing, web, email, cloud, identity | Category/tag heuristics | Extension scaffolding |
| Scoring and explanations | Factors, evidence, confidence, knowledge references | Implemented |
| Graph utilities | Entity graph, timeline, simple path discovery | Implemented utility layer |
| AI | Optional summaries and recommendations | No model provider included |

## What we stand by

- **Same logs, same answer.** A plugin's `detect()` method must run without an LLM.
- **Scores show their work.** A number without factors, evidence, and reasoning
  is not a SATARK score.
- **Rules use normalized fields.** Keep the raw record for investigation, but never
  build reusable logic on it.
- **AI assists, and you decide.** It may summarize a finding or suggest next steps. It
  never changes a detection or a score.

Look up the Python classes in the [API reference](api/index.md), or read the
[research](research/origins.md) behind SATARK.
