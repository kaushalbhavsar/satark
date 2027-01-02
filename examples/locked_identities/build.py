"""Build the private threat log demo from the CERT r4.2 dataset.

    uv run --with cryptography python examples/locked_identities/build.py CERT_FOLDER

Each simulated computer scores its own user against that user's own habits. The log shows a
random token in place of the name. The name is encrypted with a fresh key every month, and the
key is split into 70 pieces. A threat score of 41 releases 41 pieces. A score of 70, SATARK's
normal alert level, releases all of them. Fewer than 70 pieces say nothing about the key.

``data.js`` holds only what a security team would receive: log rows with tokens, encrypted
names, and released pieces. Computer and file names are left out, as they can identify people.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from base64 import b64encode
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from math import sqrt
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from satark.core.events import Event, EventCategory
from satark.plugins.insider.event_risk import (
    MIN_HISTORY_DAYS,
    MIN_POINTS,
    VARIATION,
    WINDOW_DAYS,
    RiskKind,
    RiskPolicy,
    active_days,
    classify,
    event_risk,
)

sys.path.insert(0, str(Path(__file__).parents[2] / "benchmarks"))
from cert import Insider, Row, event_risk_by_day, load_activity, load_answers, to_event

MONTHS = ("2010-07", "2011-01")  # January includes the one person exposed by mistake
PIECES = 70
SEALED_SIZE = 120  # every box has the same size, so its length gives nothing away
NONCE = bytes(12)  # safe only because every key encrypts exactly one message


def _multiply(a: int, b: int) -> int:
    """Multiply in GF(256), the field AES uses."""
    result = 0
    while b:
        if b & 1:
            result ^= a
        a = (a << 1) ^ (0x11B if a & 0x80 else 0)
        b >>= 1
    return result


_PRODUCTS = [[_multiply(a, b) for b in range(256)] for a in range(256)]
_INVERSE = [0] + [row.index(1) for row in _PRODUCTS[1:]]


def split(key: bytes) -> list[bytes]:
    """Split a key with Shamir's secret sharing. All ``PIECES`` are needed to rebuild it."""
    polynomials = [bytes([byte]) + secrets.token_bytes(PIECES - 1) for byte in key]
    pieces = []
    for x in range(1, PIECES + 1):
        row, piece = _PRODUCTS[x], bytearray()
        for polynomial in polynomials:
            value = 0
            for coefficient in reversed(polynomial):
                value = row[value] ^ coefficient
            piece.append(value)
        pieces.append(bytes(piece))
    return pieces


def join(pieces: Sequence[bytes]) -> bytes:
    """Rebuild a key from its pieces. Too few pieces give a wrong key, not an error."""
    key = bytearray(len(pieces[0]))
    for i, piece in enumerate(pieces, 1):
        weight = 1
        for j in range(1, len(pieces) + 1):
            if j != i:
                weight = _PRODUCTS[weight][_PRODUCTS[j][_INVERSE[i ^ j]]]
        for position, value in enumerate(piece):
            key[position] ^= _PRODUCTS[weight][value]
    return bytes(key)


def seal(message: dict, released: int) -> tuple[str, str]:
    """Encrypt a message and return it with the released pieces of its key."""
    key = AESGCM.generate_key(128)
    text = json.dumps(message, separators=(",", ":")).encode().ljust(SEALED_SIZE)
    if len(text) != SEALED_SIZE:
        raise ValueError("message does not fit in a box")
    box, pieces = AESGCM(key).encrypt(NONCE, text, None), split(key)
    if released:  # check the lock itself on every box that releases anything
        assert join(pieces) == key
        try:
            AESGCM(join(pieces[:-1])).decrypt(NONCE, box, None)
        except InvalidTag:
            pass
        else:
            raise AssertionError("a box opened with a piece missing")
    return b64encode(box).decode(), b64encode(b"".join(pieces[:released])).decode()


def score_history(
    days: list[date], kinds: dict[date, set[RiskKind]]
) -> Iterator[tuple[date, Callable[[set[RiskKind]], float]]]:
    """Yield each day with a function that scores it, given the kinds seen so far that day."""
    policy = RiskPolicy()
    before: list[Counter[RiskKind]] = [Counter()]
    for day in days:
        before.append(before[-1] + Counter(kinds.get(day, ())))

    for end, day in enumerate(days):

        def score(today: set[RiskKind], end: int = end, day: date = day) -> float:
            best = 0.0
            for start in range(end, MIN_HISTORY_DAYS - 1, -1):
                if (day - days[start]).days >= WINDOW_DAYS:
                    break
                seen = before[end] - before[start] + Counter(today)
                length, points = end - start + 1, 0.0
                for kind, count in seen.items():
                    share = (before[start][kind] + 1) / (start + 2)
                    expected = length * share + VARIATION * sqrt(length * share * (1 - share))
                    points += max(0.0, policy.score(kind) * (count - expected))
                best = max(best, points)
            return best

        yield day, score


def run_computer(item: tuple[str, list[Row], Insider | None]) -> list[tuple[str, dict, list]]:
    """Everything one person's computer does. Only what it returns leaves it."""
    user, rows, insider = item
    events = sorted((to_event(user, row) for row in rows), key=lambda event: event.timestamp)
    risk = event_risk_by_day(events)
    kind_of = {id(s.event): s.kind for s in classify(events)}
    by_day: defaultdict[date, list[Event]] = defaultdict(list)
    kinds: defaultdict[date, set[RiskKind]] = defaultdict(set)
    for event in events:
        day = event.timestamp.date()
        by_day[day].append(event)
        if id(event) in kind_of:
            kinds[day].add(kind_of[id(event)])

    logs: dict[str, list[list[int]]] = {}
    evidence: dict[str, Counter[str]] = {}
    for day, score in score_history(active_days(events)[user], kinds):
        month = day.isoformat()[:7]
        if month not in MONTHS:
            continue
        log = logs.setdefault(month, [])
        today: set[RiskKind] = set()
        points = score(today)
        for event in by_day[day]:
            kind = kind_of.get(id(event))
            if kind and kind not in today:
                today.add(kind)
                points = score(today)
            threat = int(100 * event_risk(points) + 1e-9)
            time = event.timestamp
            minute = (time.day - 1) * 1440 + time.hour * 60 + time.minute
            action = {
                EventCategory.LOGIN: 1 if kind is RiskKind.OFF_HOURS_SIGN_IN else 0,
                EventCategory.USB_INSERTION: 2,
                EventCategory.USB_WRITE: 3,
            }[event.category]
            last = log[-1] if log else None
            if action == 3 and last and last[1] == 3 and minute - last[0] < 60:
                last[2] += 1  # one row per burst of copies
                last[3] = threat
            else:
                log.append([minute, action, 1, threat])
            if threat >= PIECES and month not in evidence:
                recent = [d for d in kinds if 0 < (day - d).days < WINDOW_DAYS]
                evidence[month] = Counter(k.value for d in recent for k in kinds[d])
                evidence[month].update(k.value for k in today)
        # The running score must agree with the detector at the end of every day.
        expected = risk.get(day, 0.0)
        assert abs((event_risk(points) if points >= MIN_POINTS else 0.0) - expected) < 1e-6

    result = []
    for month, log in logs.items():
        # "s" is the answer key's scenario, or 0. It is here only to judge the demo.
        message = {"u": user, "s": insider.scenario if insider else 0}
        message["e"] = evidence.get(month, {})
        box, pieces = seal(message, min(PIECES, max(row[3] for row in log)))
        result.append((month, {"id": secrets.token_hex(3), "box": box, "pieces": pieces}, log))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the private threat log demo")
    parser.add_argument("folder", type=Path, help="folder with r4.2/ and answers/")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data.js"))
    args = parser.parse_args()

    insiders = load_answers(args.folder / "answers", "4.2")
    work = [(u, rows, insiders.get(u)) for u, rows in load_activity(args.folder / "r4.2").items()]
    months: dict[str, list[tuple[dict, list]]] = {month: [] for month in MONTHS}
    with ProcessPoolExecutor() as pool:
        for computer in pool.map(run_computer, work, chunksize=10):
            for month, token, log in computer:
                months[month].append((token, log))
    data = {}
    for month, people in months.items():
        secrets.SystemRandom().shuffle(people)  # position must not reveal a person
        rows = sorted([row[0], i, *row[1:]] for i, (_, log) in enumerate(people) for row in log)
        data[month] = {"users": [token for token, _ in people], "rows": rows}
        print(f"{month}: {len(people)} people, {len(rows)} log rows")
    text = json.dumps(data, separators=(",", ":"))
    args.output.write_text(f"const MONTHS = {text};\n", encoding="utf-8")


if __name__ == "__main__":
    main()
