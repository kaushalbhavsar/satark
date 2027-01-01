# Phishing

!!! note "An example to build on"
    This plugin is experimental. It shows how a phishing detector fits into SATARK. It is not
    protection.

The `phishing` plugin produces one high-severity finding when an event is
`email_received` or `web_request` and has the tag `phishing` or `spearphish`.

It does not inspect message headers, URLs, attachments, sender authentication, or page
content. A fuller implementation should normalize those details into attributes, attach
specific evidence such as SPF/DKIM results or URL matches, and make deterministic
decisions before any optional AI summarization.
