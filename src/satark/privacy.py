"""Replace names in events with tokens before they are analyzed.

The same name always gets the same token, so habits can still be learned. Times, event
types, and counts stay readable because the scores depend on them, and together they can
still identify someone to a person who knows their hours.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Callable

from satark.core.events import Event
from satark.plugins.insider.event_risk import RiskPolicy

Tokenize = Callable[[str, str], str]
"""Takes what a value is ("user", "computer", "file", or "disk") and the value."""

# Values the detectors need, none of which is a name.
_SAFE_ATTRIBUTES = ("count", "outcome", "logon_type", "drive")


def keyed_tokens(key: bytes) -> Tokenize:
    """Return a simple tokenizer for tests and demos. Its tokens cannot be turned back."""
    if len(key) < 16:
        raise ValueError("the key must have at least 16 bytes")

    def tokenize(kind: str, value: str) -> str:
        digest = hmac.new(key, f"{kind}\0{value}".encode(), hashlib.sha256).hexdigest()
        return f"{kind}-{digest[:16]}"

    return tokenize


class EventTokenizer:
    """Tokenize events where they are collected, so the analyzer never sees a name.

    Any service that gives equal values equal tokens can be used as ``tokenize``. File paths
    keep only what the policy needs: the drive, whether the file is confidential, and the
    name of a program if the policy blocks it.
    """

    def __init__(self, tokenize: Tokenize, policy: RiskPolicy | None = None) -> None:
        policy = policy or RiskPolicy()
        self._tokenize = tokenize
        self._blocked = {name.lower() for name in policy.blocked_programs}
        words = [word for word in policy.confidential_words if word]
        self._label = words[0] if words else ""
        pattern = "|".join(map(re.escape, words))
        self._confidential = (
            re.compile(rf"(?<![a-z])(?:{pattern})(?![a-z])", re.IGNORECASE) if words else None
        )
        # The analyzer needs this policy, whose registered disks are tokens too.
        self.policy = policy.model_copy(
            update={"registered_disks": [self._disk(disk) for disk in policy.registered_disks]}
        )

    def _disk(self, serial: str) -> str:
        return self._tokenize("disk", serial.lower())

    def _path(self, path: str) -> str:
        parts = []
        if path.startswith("\\\\"):
            parts.append("\\")  # joined below into the "\\" that starts a network path
        elif path[1:2] == ":":
            parts.append(path[:2])
        if self._confidential and self._confidential.search(path):
            parts.append(self._label)
        name = re.split(r"[\\/]", path)[-1]
        parts.append(name if name.lower() in self._blocked else self._tokenize("file", path))
        return "\\".join(parts)

    def __call__(self, event: Event) -> Event:
        """Return a tokenized copy. Everything not known to be safe is dropped."""
        attributes = {k: event.attributes[k] for k in _SAFE_ATTRIBUTES if k in event.attributes}
        if event.attributes.get("device"):
            attributes["device"] = self._disk(str(event.attributes["device"]))
        return Event(
            category=event.category,
            source=event.source,
            timestamp=event.timestamp,
            actor=self._tokenize("user", event.actor) if event.actor else event.actor,
            host=self._tokenize("computer", event.host) if event.host else event.host,
            target=self._path(event.target) if event.target else event.target,
            attributes=attributes,
        )
