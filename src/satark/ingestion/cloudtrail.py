"""Conversion of AWS CloudTrail records to SATARK events.

S3 object reads and writes are treated as file activity. They appear only when
the trail has S3 data events enabled.
"""

from __future__ import annotations

import json
from contextlib import suppress
from typing import Any
from uuid import UUID

from satark.core.events import Event, EventCategory, parse_timestamp

_S3_OPERATIONS = {
    "GetObject": EventCategory.FILE_READ,
    "CompleteMultipartUpload": EventCategory.FILE_WRITE,
    "CopyObject": EventCategory.FILE_WRITE,
    "PutObject": EventCategory.FILE_WRITE,
}


def is_cloudtrail_record(record: dict[str, Any]) -> bool:
    """Whether a record is a CloudTrail event or an item from ``aws lookup-events``."""
    return "CloudTrailEvent" in record or (
        {"eventSource", "eventName", "eventTime", "userIdentity"} <= record.keys()
    )


def cloudtrail_to_event(record: dict[str, Any]) -> Event:
    """Map one CloudTrail record to an event."""
    if "CloudTrailEvent" in record:
        record = json.loads(record["CloudTrailEvent"])
        if not isinstance(record, dict):
            raise ValueError("CloudTrailEvent must be a JSON object")
    name = str(record.get("eventName") or "")
    failed = bool(record.get("errorCode"))
    category = EventCategory.CLOUD_API_CALL
    if name == "ConsoleLogin":
        category = EventCategory.AUTHENTICATION
        failed = _mapping(record.get("responseElements")).get("ConsoleLogin") == "Failure"
    elif record.get("eventSource") == "s3.amazonaws.com" and not failed:
        category = _S3_OPERATIONS.get(name, category)
    parameters = _mapping(record.get("requestParameters"))
    target = "/".join(str(parameters[k]) for k in ("bucketName", "key") if parameters.get(k))
    fields: dict[str, Any] = {}
    with suppress(ValueError):
        fields["id"] = UUID(str(record.get("eventID")))
    return Event(
        category=category,
        source=f"aws.{str(record.get('eventSource') or '').removesuffix('.amazonaws.com')}",
        timestamp=parse_timestamp(record.get("eventTime")),
        actor=_actor(_mapping(record.get("userIdentity"))),
        target=target or None,
        action=name or None,
        attributes={
            "source_ip": record.get("sourceIPAddress"),
            "region": record.get("awsRegion"),
            "outcome": "failure" if failed else "success",
        },
        tags=["cloudtrail"],
        raw=record,
        **fields,
    )


def _actor(identity: dict[str, Any]) -> str | None:
    kind = identity.get("type")
    if kind == "AWSService":
        return str(identity.get("invokedBy") or "aws service")
    if kind == "Root":
        return f"root ({identity.get('accountId') or 'unknown account'})"
    arn = str(identity.get("arn") or "")
    if kind == "AssumedRole" and ":assumed-role/" in arn:
        # Role/session; single sign-on puts the person's name in the session.
        return arn.split(":assumed-role/", 1)[1]
    name = identity.get("userName")
    if name == "HIDDEN_DUE_TO_SECURITY_REASONS":  # the typed user name does not exist
        return None
    return str(name or arn or identity.get("principalId") or "") or None


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
