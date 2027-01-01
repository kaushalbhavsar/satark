# SATARK

**Scalable Automated Technology for Analysis and Ranking of Known Threats**

SATARK is an open-source security analytics framework focused on **explainable insider-threat detection**. It compares each person's activity with their own history and shows the evidence behind every score.

The `insider` plugin is the supported detector. The malware, phishing, web, email, cloud, and identity plugins are **experimental** placeholders that only match events already tagged as suspicious.

This repository is an example implementation of the research in the PhD thesis *Prediction of Insider Cyber Threats using Behavioral Analysis*. See [Research origins](docs/research/origins.md).

> Current status: **early open-source rebuild (alpha)**. APIs and packaging may change.

The official SATARK website and documentation are published at [https://satark.org](https://satark.org).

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

## Installation

Requires Python 3.12+.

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

### Scan your logs

```bash
uv sync
uv run satark scan path/to/logs
```

This finds people with unusual activity or risky events, such as copying confidential files to USB, and writes `satark-report.html`, a single offline file with the evidence for every score. See [Scanning logs](docs/scan.md) for supported formats.

### Try it on synthetic logs

```bash
uv run satark generate data/synthetic
uv run satark scan data/synthetic/logs
```

`generate` simulates an office and plants labelled insider scenarios in it. See [Synthetic data](docs/synthetic-data.md).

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

Screenshots from this run are embedded on the website ([architecture page](https://satark.org/architecture/) and homepage) under `website/assets/images/demo/`.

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
