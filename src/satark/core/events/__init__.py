"""Normalized security event model.

Purpose
-------
All security data entering SATARK is normalized into :class:`Event` before
analysis. Plugins must never pass vendor-specific formats to the engine.

Architecture
------------
Events are immutable Pydantic models with a stable schema. Domain-specific
details live in ``attributes`` and ``raw`` (quarantined, never used for
scoring directly by the engine).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

# Epoch values at or above this are milliseconds; as seconds it is the year 5138.
_EPOCH_MILLIS_CUTOFF = 1e11


def parse_timestamp(value: Any) -> datetime:
    """Parse a datetime, ISO-8601 string, or epoch value into an aware datetime.

    Values without a timezone are treated as UTC. Numeric epochs (including
    digit-only strings) may be seconds or milliseconds. Anything else raises
    ``ValueError`` so that bad times are never silently replaced.
    """
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = value / 1000 if abs(value) >= _EPOCH_MILLIS_CUTOFF else value
        try:
            return datetime.fromtimestamp(seconds, tz=UTC)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError(f"Invalid epoch timestamp: {value!r}") from exc
    else:
        text = str(value).strip() if value is not None else ""
        if re.fullmatch(r"-?\d{9,13}(\.\d+)?", text):
            return parse_timestamp(float(text))
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"Invalid timestamp: {value!r}") from exc
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


class EventCategory(StrEnum):
    """High-level event categories spanning security domains."""

    FILE_ACCESS = "file_access"
    LOGIN = "login"
    LOGOUT = "logout"
    PROCESS_EXECUTION = "process_execution"
    NETWORK_CONNECTION = "network_connection"
    EMAIL_RECEIVED = "email_received"
    WEB_REQUEST = "web_request"
    DNS_QUERY = "dns_query"
    GIT_COMMIT = "git_commit"
    CLOUD_API_CALL = "cloud_api_call"
    USB_INSERTION = "usb_insertion"
    USB_REMOVAL = "usb_removal"
    USB_READ = "usb_read"
    USB_WRITE = "usb_write"
    AUTHENTICATION = "authentication"
    FILE_WRITE = "file_write"
    FILE_READ = "file_read"
    CUSTOM = "custom"


class Event(BaseModel):
    """Canonical security event consumed by the SATARK engine.

    Examples
    --------
    >>> from datetime import datetime, UTC
    >>> Event(
    ...     category=EventCategory.USB_INSERTION,
    ...     source="endpoint.agent",
    ...     actor="alice",
    ...     timestamp=datetime.now(UTC),
    ...     attributes={"device_id": "USB-42"},
    ... )
    Event(...)
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    category: EventCategory
    source: str = Field(description="Logical source or collector name")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    actor: str | None = Field(default=None, description="User, service, or process identity")
    target: str | None = Field(default=None, description="Resource acted upon")
    host: str | None = None
    action: str | None = Field(default=None, description="Verb describing what happened")
    attributes: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    raw: dict[str, Any] | None = Field(
        default=None,
        description="Original vendor payload quarantined from scoring logic",
    )

    def with_attribute(self, key: str, value: Any) -> Event:
        """Return a copy with an additional attribute (immutability-friendly)."""
        merged = {**self.attributes, key: value}
        return self.model_copy(update={"attributes": merged})
