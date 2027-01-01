"""Conversion of Windows Security log records to SATARK events.

Accepts records as JSON from the ``evtx`` parser (and its ``evtx_dump`` tool) or
from Winlogbeat. Only event IDs that describe sign-ins, file access, and new USB
storage are converted; the Security log is mostly noise for this purpose.
"""

from __future__ import annotations

from typing import Any
from uuid import NAMESPACE_URL, uuid5

from satark.core.events import Event, EventCategory, parse_timestamp

_SYSTEM_ACCOUNTS = {"", "-", "system", "local service", "network service", "anonymous logon"}
_READ_DATA = 0x1
_WRITE_DATA = 0x2 | 0x4  # WriteData, AppendData


def is_windows_record(record: dict[str, Any]) -> bool:
    """Whether a record looks like a Windows event in a supported JSON layout."""
    return _fields(record) is not None


def windows_to_events(record: dict[str, Any]) -> list[Event]:
    """Map a Security log record to zero or one events."""
    fields = _fields(record)
    if fields is None:
        raise ValueError("not a Windows event record")
    event_id, channel, computer, record_id, time, data = fields
    if channel != "Security":
        return []

    attributes: dict[str, Any] = {"event_id": event_id, "source_ip": data.get("IpAddress")}
    target = None
    actor = str(data.get("SubjectUserName") or "")
    if event_id in {4624, 4625, 4771}:
        # 4771 is a failed Kerberos sign-in, recorded by domain controllers.
        category, action = EventCategory.AUTHENTICATION, "sign_in"
        actor = str(data.get("TargetUserName") or "")
        attributes["outcome"] = "success" if event_id == 4624 else "failure"
        attributes["logon_type"] = data.get("LogonType")
    elif event_id == 4663 and data.get("ObjectType") == "File":
        access = _integer(data.get("AccessMask"))
        target = data.get("ObjectName")
        if access & _WRITE_DATA:
            category, action = EventCategory.FILE_WRITE, "file_write"
        elif access & _READ_DATA:
            category, action = EventCategory.FILE_READ, "file_read"
        else:
            return []
    elif event_id == 6416 and data.get("ClassName") == "DiskDrive":
        # One insertion logs several device classes; the disk appears once.
        category, action = EventCategory.USB_INSERTION, "usb_storage_connected"
        target = data.get("DeviceDescription")
        attributes["device"] = data.get("DeviceId")
        if not str(data.get("DeviceId") or "").upper().startswith("USBSTOR"):
            return []
    else:
        return []

    # Device events are logged by the computer account, so keep that one as the actor.
    if event_id != 6416 and _is_system_account(actor):
        return []
    return [
        Event(
            # The same record in two exports gets the same ID and is counted once.
            id=uuid5(NAMESPACE_URL, f"windows:{computer}:{channel}:{record_id}:{time}"),
            category=category,
            source="windows.security",
            timestamp=parse_timestamp(time),
            actor=actor.lower() or None,
            target=str(target) if target else None,
            host=str(computer) if computer else None,
            action=action,
            attributes=attributes,
            tags=["windows"],
            raw=record,
        )
    ]


def _fields(record: dict[str, Any]) -> tuple[int, Any, Any, Any, Any, dict[str, Any]] | None:
    """Return event ID, channel, computer, record ID, time, and event data."""
    winlog = record.get("winlog")
    if isinstance(winlog, dict) and "event_id" in winlog:
        return (
            _integer(winlog["event_id"]),
            winlog.get("channel"),
            winlog.get("computer_name"),
            winlog.get("record_id"),
            record.get("@timestamp"),
            _mapping(winlog.get("event_data")),
        )
    event = record.get("Event")
    if not isinstance(event, dict) or not isinstance(event.get("System"), dict):
        return None
    system = event["System"]
    event_id = system.get("EventID")
    if isinstance(event_id, dict):  # has attributes
        event_id = event_id.get("#text")
    created = _mapping(system.get("TimeCreated"))
    # evtx_dump can write attributes beside the element instead of inside it.
    attributes = _mapping(created.get("#attributes") or system.get("TimeCreated_attributes"))
    return (
        _integer(event_id),
        system.get("Channel"),
        system.get("Computer"),
        system.get("EventRecordID"),
        attributes.get("SystemTime"),
        _mapping(event.get("EventData")),
    )


def _is_system_account(name: str) -> bool:
    lowered = name.lower()
    return (
        lowered in _SYSTEM_ACCOUNTS
        or lowered.endswith("$")
        or lowered.startswith(("dwm-", "umfd-"))
    )


def _integer(value: Any) -> int:
    try:
        return int(value, 0) if isinstance(value, str) else int(value)
    except (TypeError, ValueError):
        return 0


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
