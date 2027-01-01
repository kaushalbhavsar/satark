# Cloud

!!! note "An example to build on"
    This plugin is experimental. It shows how a cloud audit detector fits into SATARK. It is not
    protection.

The `cloud` plugin produces one high-severity finding when an event is `cloud_api_call`
and its tags include `iam-abuse` or `exfil`.

It does not parse CloudTrail, Azure Activity Logs, or Google Cloud Audit Logs. Extend it
by normalizing principal, API operation, resource, result, source IP, and region into
stable fields; then add rules for actions such as access-key creation, policy changes,
unusual data export, or disabled logging.
