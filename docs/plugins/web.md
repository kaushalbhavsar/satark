# Web

!!! note "An example to build on"
    This plugin is experimental. It shows how a web application detector fits into SATARK. It is not
    protection.

The `web` plugin produces one medium-severity finding when an event category is
`web_request` and its tags contain `xss`, `sqli`, or `web-attack`.

It does not parse HTTP access logs, decode requests, perform signature matching, or
distinguish scanners from exploitation. A practical extension should retain method,
route, response status, source IP, user agent, and sanitized request features in
`attributes`, then attach exact matched evidence to each detection.
