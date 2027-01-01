# Roadmap

SATARK is an early open-source rebuild. Near-term priorities (subject to change):

## Focus: insider threat

- [x] Evaluate every time bucket against the actor's earlier baseline
- [x] `satark scan` with format detection and a self-contained HTML report
- [x] Source adapters for Windows Security, Okta, CloudTrail, and Microsoft 365
- [ ] Check every adapter against real exports
- [ ] Link one person's accounts across sources
- [ ] Peer-group baselines and a combined risk score per person
- [ ] Reproducible benchmark on a public insider-threat dataset

## Framework

- [ ] Stabilize the Event / Detection / Finding public API
- [ ] Expand storage backends beyond in-memory / JSONL
- [ ] Optional FastAPI service surface
- [ ] Stronger rule-engine integrations (Sigma/YARA depth)

## Plugins

- [ ] Replace domain stubs (malware, phishing, web, email, cloud, identity) with research-backed detectors
- [ ] Plugin packaging / discovery conventions

## Knowledge & explainability

- [ ] Versioned knowledge dataset loaders (ATT&CK, CAPEC, CWE, CVE)
- [ ] Richer explanation templates and analyst workflows

## Website & docs

- [ ] Verify and publish historical research references on satark.org
- [ ] Custom domain DNS + TLS for https://satark.org

## Community

- [ ] Issue / PR templates
- [ ] Example notebooks and datasets with clear licensing
