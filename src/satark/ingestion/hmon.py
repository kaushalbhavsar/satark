"""Conversion of host monitoring agent (HMON) activity logs to SATARK events.

HMON is a separate client that records file, USB, program, and login activity on
each computer. It writes JSON Lines: one activity per line, with the fields
``timestamp``, ``event``, ``user``, ``computer``, and ``description``. This
adapter expects the decrypted log.
"""

from __future__ import annotations

import re
from typing import Any

from satark.core.events import Event, EventCategory, parse_timestamp

_FIELDS = {"timestamp", "event", "user", "computer"}
# For example: Removable Media E: (serial 0123ABCD)
_DISK = re.compile(
    r"Removable Media (?P<drive>[A-Z]:)(?: \(serial (?P<device>[^)]+)\))?", re.IGNORECASE
)
_EVENTS = {
    "application started": EventCategory.PROCESS_EXECUTION,
    "file created": EventCategory.FILE_WRITE,
    "file read": EventCategory.FILE_READ,
    "file write": EventCategory.FILE_WRITE,
    "from usb": EventCategory.USB_READ,
    "login": EventCategory.LOGIN,
    "logout": EventCategory.LOGOUT,
    "read from usb": EventCategory.USB_READ,
    "to usb": EventCategory.USB_WRITE,
    "usb connect": EventCategory.USB_INSERTION,
    "usb connected": EventCategory.USB_INSERTION,
    "usb disconnect": EventCategory.USB_REMOVAL,
    "usb disconnected": EventCategory.USB_REMOVAL,
    "write to usb": EventCategory.USB_WRITE,
}


def is_hmon_record(record: dict[str, Any]) -> bool:
    """Whether a record has the HMON activity layout."""
    return record.keys() >= _FIELDS and isinstance(record["event"], str)


def hmon_to_event(record: dict[str, Any]) -> Event:
    """Map one activity to an event. Times without a timezone are UTC."""
    action = record["event"].strip()
    description = str(record.get("description") or "")
    disk = _DISK.search(description) if "usb" in action.lower() else None
    return Event(
        category=_EVENTS.get(action.lower(), EventCategory.CUSTOM),
        source="hmon",
        timestamp=parse_timestamp(record["timestamp"]),
        actor=record["user"] or None,
        target=description or None,
        host=record["computer"] or None,
        action=action or None,
        attributes={k: v for k, v in disk.groupdict().items() if v} if disk else {},
        tags=["hmon"],
        raw=record,
    )
