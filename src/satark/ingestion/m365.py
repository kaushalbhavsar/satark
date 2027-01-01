"""Conversion of Microsoft 365 unified audit records to SATARK events.

Accepts Management Activity API objects and rows of a Purview audit search CSV
export, whose ``AuditData`` column holds the same object as JSON.
"""

from __future__ import annotations

import json
from contextlib import suppress
from typing import Any
from uuid import UUID

from satark.core.events import Event, EventCategory, parse_timestamp

_OPERATIONS = {
    **dict.fromkeys(
        (
            "fileaccessed",
            "fileaccessedextended",
            "filedownloaded",
            "filepreviewed",
            "filesyncdownloadedfull",
            "filesyncdownloadedpartial",
        ),
        EventCategory.FILE_READ,
    ),
    **dict.fromkeys(
        (
            "filecheckedin",
            "filecopied",
            "filemodified",
            "filemodifiedextended",
            "filesyncuploadedfull",
            "filesyncuploadedpartial",
            "fileuploaded",
        ),
        EventCategory.FILE_WRITE,
    ),
    "filecopiedtoremovablemedia": EventCategory.USB_WRITE,
    **dict.fromkeys(("userloggedin", "userloginfailed"), EventCategory.AUTHENTICATION),
}


def is_m365_record(record: dict[str, Any]) -> bool:
    """Whether a record looks like a Microsoft 365 audit object or export row."""
    return "AuditData" in record or (
        {"CreationTime", "Operation"} <= record.keys()
        and bool({"Workload", "RecordType"} & record.keys())
    )


def m365_to_event(record: dict[str, Any]) -> Event:
    """Map one audit record to an event. Times without a zone are UTC, as documented."""
    if "AuditData" in record:
        record = json.loads(record["AuditData"])
        if not isinstance(record, dict):
            raise ValueError("AuditData must be a JSON object")
    operation = str(record.get("Operation") or "")
    fields: dict[str, Any] = {}
    # Keeping the record's own ID lets overlapping exports be de-duplicated.
    with suppress(ValueError):
        fields["id"] = UUID(str(record.get("Id")))
    return Event(
        category=_OPERATIONS.get(operation.lower(), EventCategory.CUSTOM),
        source=f"m365.{str(record.get('Workload') or 'unknown').lower()}",
        timestamp=parse_timestamp(record.get("CreationTime")),
        actor=str(record["UserId"]).lower() if record.get("UserId") else None,
        target=str(record["ObjectId"]) if record.get("ObjectId") else None,
        action=operation or None,
        attributes={
            "source_ip": record.get("ClientIP"),
            "outcome": "failure" if operation.lower() == "userloginfailed" else "success",
        },
        tags=["m365"],
        raw=record,
        **fields,
    )
