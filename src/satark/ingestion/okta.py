"""Conversion of Okta System Log records to SATARK events."""

from __future__ import annotations

from contextlib import suppress
from typing import Any
from uuid import UUID

from satark.core.events import Event, EventCategory, parse_timestamp

# One sign-in also logs policy and app events; counting only these avoids inflation.
_SIGN_INS = {"user.session.start", "user.authentication.auth_via_mfa"}


def is_okta_record(record: dict[str, Any]) -> bool:
    """Whether a record looks like an Okta System Log entry."""
    return {"eventType", "published", "outcome"} <= record.keys()


def okta_to_event(record: dict[str, Any]) -> Event:
    """Map one System Log entry to an event."""
    actor, client = _mapping(record.get("actor")), _mapping(record.get("client"))
    result = str(_mapping(record.get("outcome")).get("result") or "").upper()
    event_type = str(record["eventType"])
    targets = record.get("target")
    target = _mapping(targets[0]) if isinstance(targets, list) and targets else {}
    fields: dict[str, Any] = {}
    with suppress(ValueError):
        fields["id"] = UUID(str(record.get("uuid")))
    name = actor.get("alternateId") or actor.get("displayName")
    return Event(
        category=EventCategory.AUTHENTICATION if event_type in _SIGN_INS else EventCategory.CUSTOM,
        source="okta",
        timestamp=parse_timestamp(record["published"]),
        actor=str(name).lower() if name else None,
        target=str(target.get("alternateId") or target.get("displayName") or "") or None,
        action=event_type,
        attributes={
            "source_ip": client.get("ipAddress"),
            "outcome": "failure" if result in {"FAILURE", "DENY"} else "success",
        },
        tags=["okta"],
        raw=record,
        **fields,
    )


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
