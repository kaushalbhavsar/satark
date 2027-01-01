# Email

!!! note "An example to build on"
    This plugin is experimental. It shows how an email detector fits into SATARK. It is not
    protection.

The `email` plugin produces one medium-severity finding when an event is
`email_received` and its tags include `bec` or `spoof`. Tag comparisons ignore case.

It does not verify sender authentication, inspect attachment content, analyze links, or
model user-reported messages. Those additions should surface their specific signals as
evidence so the resulting score remains auditable.
