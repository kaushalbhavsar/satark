"""Build the tokenized threat table demo from the CERT r4.2 dataset.

    uv run --with cryptography python examples/locked_identities/build.py CERT_FOLDER

There are three parts, and only the first knows any names:

1. The gateway replaces user, computer, and file names with tokens. A product such as
   Protegrity would do this. Here it is ``satark.privacy`` plus an encrypted name per user.
2. The analyzer reads only tokenized events, and scores people against their own habits.
3. The gateway releases the key to a name only if the analyzer's score reached 70, SATARK's
   normal alert level.

``data.js`` holds only what a security team would receive: tokens, scores, activity, encrypted
names, and the keys of people who reached 70. Computer names appear as tokens, and file
names are left out. Hours and habits can still give someone away to a colleague.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from base64 import b64decode, b64encode
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from math import sqrt
from pathlib import Path
from typing import Any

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
from satark.privacy import EventTokenizer, keyed_tokens

sys.path.insert(0, str(Path(__file__).parents[2] / "benchmarks"))
from cert import Insider, Row, event_risk_by_day, load_activity, load_answers, to_event

FIRST, LAST = date(2010, 1, 2), date(2011, 5, 17)
THRESHOLD = 70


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


def pack_activity(events: list[Event], kind_of: dict[int, RiskKind], computers: list[str]) -> bytes:
    """Pack events into 5 bytes: 20 bits of minute, 2 of action, 10 of count, 8 of computer."""
    rows: list[list[int]] = []
    for event in sorted(events, key=lambda event: event.timestamp):
        time = event.timestamp
        minute = (time.date() - FIRST).days * 1440 + time.hour * 60 + time.minute
        late = kind_of.get(id(event)) is RiskKind.OFF_HOURS_SIGN_IN
        action = {
            EventCategory.LOGIN: int(late),
            EventCategory.USB_INSERTION: 2,
            EventCategory.USB_WRITE: 3,
        }[event.category]
        place = computers.index(event.host or "")
        if (
            action == 3
            and rows
            and rows[-1][1] == 3
            and rows[-1][3] == place
            and minute - rows[-1][0] < 60
        ):
            rows[-1][2] = min(1023, rows[-1][2] + 1)  # one row per burst of copies
        else:
            rows.append([minute, action, 1, place])
    return b"".join((m << 20 | a << 18 | n << 8 | c).to_bytes(5, "big") for m, a, n, c in rows)


def analyze(events: list[Event]) -> dict[str, Any]:
    """Score one tokenized user for every day. No name ever reaches this function."""
    user = events[0].actor or ""
    risk = event_risk_by_day(events)
    kinds: defaultdict[date, set[RiskKind]] = defaultdict(set)
    scored = classify(events)
    for entry in scored:
        kinds[entry.day].add(entry.kind)

    found: dict[date, int] = {}
    for day, score in score_history(active_days(events)[user], kinds):
        points = score(kinds.get(day, set()))
        # The score must agree with the detector on every day.
        expected = event_risk(points) if points >= MIN_POINTS else 0.0
        assert abs(expected - risk.get(day, 0.0)) < 1e-6
        found[day] = int(100 * event_risk(points) + 1e-9)

    scores, last = bytearray(), FIRST
    for number in range((LAST - FIRST).days + 1):
        day = FIRST + timedelta(days=number)
        if day in found:
            last = day
        # Days off keep the last score until nothing recent is left to score.
        scores.append(found.get(last, 0) if (day - last).days < WINDOW_DAYS else 0)

    # Most used first. Nobody in this dataset uses more than 255 computers.
    computers = [host for host, _ in Counter(e.host or "" for e in events).most_common()]
    activity = pack_activity(events, {id(s.event): s.kind for s in scored}, computers)
    return {
        "token": user,
        "scores": b64encode(scores).decode(),
        "computers": computers,
        "activity": b64encode(activity).decode(),
    }


def protect(item: tuple[bytes, str, list[Row], Insider | None]) -> dict[str, Any]:
    """The gateway: tokenize, have the result analyzed, and release a key if it may."""
    secret, user, rows, insider = item
    tokenize = EventTokenizer(keyed_tokens(secret))
    result = analyze([tokenize(to_event(user, row)) for row in rows])
    # The answer key's scenario, or 0, is here only to judge the demo.
    name = user.encode() + bytes([insider.scenario if insider else 0])
    key = AESGCM.generate_key(128)  # encrypts only this name, so a fixed nonce is safe
    result["name"] = b64encode(AESGCM(key).encrypt(bytes(12), name, None)).decode()
    if max(b64decode(result["scores"])) >= THRESHOLD:
        result["key"] = b64encode(key).decode()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the tokenized threat table demo")
    parser.add_argument("folder", type=Path, help="folder with r4.2/ and answers/")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data.js"))
    args = parser.parse_args()

    insiders = load_answers(args.folder / "answers", "4.2")
    secret = secrets.token_bytes(32)  # thrown away afterwards
    people = load_activity(args.folder / "r4.2")
    work = [(secret, user, rows, insiders.get(user)) for user, rows in people.items()]
    with ProcessPoolExecutor() as pool:
        users = sorted(pool.map(protect, work, chunksize=10), key=lambda u: u["token"])
    text = json.dumps(users, separators=(",", ":"))
    args.output.write_text(f"const USERS = {text};\n", encoding="utf-8")
    print(f"{len(users)} users, {sum('key' in u for u in users)} reached {THRESHOLD}")


if __name__ == "__main__":
    main()
