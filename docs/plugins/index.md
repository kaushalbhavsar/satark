# Plugins

Start with [`insider`](insider.md): it is the detector SATARK is built around. The others
show how to take the same approach to a new area.

Plugins live under `src/satark/plugins/` and are registered in `satark.plugins.registry`.
Each one takes raw records all the way to explained findings.

## Built-in plugins

| Plugin | Domain | Docs |
|--------|--------|------|
| `insider` | Insider threats | [insider](insider.md) |
| `malware` | Malware | [malware](malware.md) |
| `phishing` | Phishing | [phishing](phishing.md) |
| `web` | Web | [web](web.md) |
| `email` | Email | [email](email.md) |
| `cloud` | Cloud | [cloud](cloud.md) |
| `identity` | Identity | [identity](identity.md) |

## Build your own

See [Plugin contract](../concepts/plugins.md) for the `collect → normalize → detect →
score → explain` lifecycle and independence rules.

## Experimental plugins

The non-insider plugins share `HeuristicDomainPlugin` and are marked
`experimental`. They emit one detection when an event matches both a configured
category and a configured tag, add evidence for each
matched event, and produce a medium-confidence heuristic score. They do not
parse vendor-native formats, correlate sequences, or inspect payload content.

Use them to try the framework or as a starting point for your own detector. Do not rely on
them for coverage.
