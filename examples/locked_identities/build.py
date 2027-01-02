"""Build the locked identities demo from the CERT r4.2 dataset.

    uv run --with cryptography python examples/locked_identities/build.py CERT_FOLDER

Each simulated computer scores its own user against that user's own habits. It encrypts the
user's name with a fresh key every month and splits the key into 70 pieces. A risk of 0.41
releases 41 pieces, and a risk of 0.70, SATARK's normal alert level, releases all of them.
Fewer than 70 pieces say nothing about the key.

``data.js`` holds only what a security team would receive: encrypted boxes and released pieces.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from base64 import b64encode
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from satark.plugins.insider.event_risk import WINDOW_DAYS, classify

sys.path.insert(0, str(Path(__file__).parents[2] / "benchmarks"))
from cert import Insider, Row, event_risk_by_day, load_activity, load_answers, to_event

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


def run_computer(item: tuple[str, list[Row], Insider | None]) -> list[tuple[str, dict]]:
    """Everything one person's computer does. Only the returned boxes leave it."""
    user, rows, insider = item
    events = [to_event(user, row) for row in rows]
    risk = event_risk_by_day(events)
    scored = classify(events)
    months: defaultdict[str, list[date]] = defaultdict(list)
    for day in sorted({event.timestamp.date() for event in events}):
        months[day.isoformat()[:7]].append(day)

    boxes = []
    for month, days in months.items():
        released, steps = 0, []
        peak = max(days, key=lambda day: risk.get(day, 0.0))
        for day in days:
            pieces = min(PIECES, int(100 * risk.get(day, 0.0) + 1e-9))
            if pieces > released:
                released = pieces
                steps.append([day.isoformat(), released])
                if released == PIECES:
                    peak = day
                    break
        evidence: Counter[str] = Counter()
        if steps:
            recent = {
                (s.kind.value, s.day) for s in scored if 0 <= (peak - s.day).days < WINDOW_DAYS
            }
            evidence.update(kind for kind, _ in recent)
        # "s" is the answer key's scenario, or 0. It is here only to judge the demo.
        message = {"u": user, "s": insider.scenario if insider else 0, "e": evidence}
        box, pieces_out = seal(message, released)
        boxes.append(
            (month, {"id": secrets.token_hex(3), "box": box, "steps": steps, "pieces": pieces_out})
        )
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the locked identities demo")
    parser.add_argument("folder", type=Path, help="folder with r4.2/ and answers/")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data.js"))
    args = parser.parse_args()

    insiders = load_answers(args.folder / "answers", "4.2")
    work = [(u, rows, insiders.get(u)) for u, rows in load_activity(args.folder / "r4.2").items()]
    months: defaultdict[str, list[dict]] = defaultdict(list)
    with ProcessPoolExecutor() as pool:
        for boxes in pool.map(run_computer, work, chunksize=10):
            for month, box in boxes:
                months[month].append(box)
    for boxes in months.values():
        secrets.SystemRandom().shuffle(boxes)  # position must not reveal a person
    data = json.dumps(dict(sorted(months.items())), separators=(",", ":"))
    args.output.write_text(f"const MONTHS = {data};\n", encoding="utf-8")
    print(f"{args.output}: {sum(map(len, months.values()))} boxes in {len(months)} months")


if __name__ == "__main__":
    main()
