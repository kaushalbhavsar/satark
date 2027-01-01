# SATARK

**Scalable Automated Technology for Analysis and Ranking of Known Threats**

**Catch insider threats hiding in your logs.** SATARK learns how each person normally works, flags what changed, and shows you the evidence. It's open source and runs entirely on your computer.

## Try it now

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/kaushalbhavsar/satark.git
cd satark
uv sync
uv run satark generate demo --seed 2
uv run satark scan demo/logs
```

`generate` simulates an office with a few planted insiders. `scan` finds who stands out and writes `satark-report.html`, a single offline file with the evidence for every score.

![SATARK report ranking simulated people by risk, with the main reason for each](website/assets/images/demo/report-ranking.png)

## Scan your own logs

```bash
uv run satark scan path/to/logs
```

SATARK reads Microsoft 365, Windows, Okta, AWS CloudTrail, OCSF, and SATARK host agent logs, and detects the format for you. See [Scanning logs](docs/scan.md) for supported formats and their limits.

## Know before you rely on it

- SATARK is an **alpha** release. APIs and packaging may change.
- In simulated tests it finds the planted thefts, and it also raises false alarms. See [the full results](docs/synthetic-data.md#what-the-detector-finds-today).
- Unusual activity is a reason to look closer, not proof of wrongdoing.
- The `insider` plugin is the supported detector. The malware, phishing, web, email, cloud, and identity plugins are **experimental** placeholders that only match events already tagged as suspicious.

## Backed by research

This repository is an example implementation of the PhD thesis *Prediction of Insider Cyber Threats using Behavioral Analysis*. See [Research origins](docs/research/origins.md).

## Links

- Website: [https://satark.org/](https://satark.org/)
- Documentation: [https://satark.org/docs/](https://satark.org/docs/)
- History: [https://satark.org/history/](https://satark.org/history/)
- Research: [https://satark.org/research/](https://satark.org/research/)
- Community: [https://satark.org/community/](https://satark.org/community/)
- Repository: [https://github.com/kaushalbhavsar/satark](https://github.com/kaushalbhavsar/satark)

## Repository structure

```text
satark/
├── src/satark/          # Python package (core, scoring, graph, rules, ai, knowledge, plugins)
├── website/             # Static site for satark.org
├── docs/                # MkDocs Material documentation (published under /docs/)
├── examples/
├── tests/
├── mkdocs.yml
└── pyproject.toml
```

## Install for development

```bash
git clone https://github.com/kaushalbhavsar/satark.git
cd satark
uv sync --group dev --group docs
```

## Local development

### Documentation only

```bash
uv sync --group docs
uv run mkdocs serve
```

### Complete website (site + docs)

```bash
rm -rf public
mkdir -p public
cp -R website/. public/
uv run mkdocs build --site-dir public/docs
uv run python scripts/generate_sitemap.py --public-dir public --base-url https://satark.org
python -m http.server 8000 --directory public
```

Then visit:

- http://localhost:8000/
- http://localhost:8000/docs/
- http://localhost:8000/sitemap.xml

### Quick demo (insider plugin)

```bash
uv sync --group dev
uv run satark list-plugins
uv run satark analyze -p insider -d examples/data/sample_insider.csv --threshold 0.5
```

Or run the scripted demo:

```bash
./scripts/demo_insider.sh
```

### Tests

```bash
uv sync --group dev
uv run pytest
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [community page](https://satark.org/community/).

## Security

Please follow [SECURITY.md](SECURITY.md) for private vulnerability disclosure.

## Creator

Created by **Kaushal Bhavsar**.

## License

MIT — see [LICENSE](LICENSE).
