"""Build the private threat log demo from the CERT r4.2 dataset.

    uv run --with cryptography python examples/locked_identities/build.py CERT_FOLDER

Each simulated computer scores its own user against that user's own habits. At the end of
every day, days off included, it sends one report: a token, an encrypted log, and a key. The
key is the right one only if the threat score has reached 70, SATARK's normal alert level.
Otherwise it is random. Reports are the same size and carry no readable name, time, activity,
or score, so nobody can tell a quiet person from a busy or a risky one until a key fits.

``data.js`` holds only what a security team would receive.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from base64 import b64encode
from calendar import monthrange
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from math import sqrt
from pathlib import Path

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

YEAR, MONTH = 2011, 1  # the month with the one ordinary person exposed by mistake
UNLOCK = 70
ROWS = 28  # log rows that fit in a report
REPORT_SIZE = 10 + 4 * ROWS  # name (7), scenario, score, number of rows, rows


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


def write_log(
    events: list[Event], kind_of: dict[int, RiskKind], score: Callable[[set[RiskKind]], float]
) -> tuple[list[list[int]], float]:
    """Turn a day's events into rows of minute, action, count, and score so far."""
    log: list[list[int]] = []
    today: set[RiskKind] = set()
    points = score(today)
    for event in events:
        kind = kind_of.get(id(event))
        if kind and kind not in today:
            today.add(kind)
            points = score(today)
        minute = event.timestamp.hour * 60 + event.timestamp.minute
        action = {
            EventCategory.LOGIN: 1 if kind is RiskKind.OFF_HOURS_SIGN_IN else 0,
            EventCategory.USB_INSERTION: 2,
            EventCategory.USB_WRITE: 3,
        }[event.category]
        threat = int(100 * event_risk(points) + 1e-9)
        if action == 3 and log and log[-1][1] == 3 and minute - log[-1][0] < 60:
            log[-1][2:] = [min(63, log[-1][2] + 1), threat]  # one row per burst of copies
        else:
            log.append([minute, action, 1, threat])
    return log, points


def run_computer(item: tuple[str, list[Row], Insider | None]) -> tuple[str, str] | None:
    """Everything one person's computer does. Only the returned token and reports leave it."""
    user, rows, insider = item
    events = sorted((to_event(user, row) for row in rows), key=lambda event: event.timestamp)
    risk = event_risk_by_day(events)
    kind_of = {id(s.event): s.kind for s in classify(events)}
    by_day: defaultdict[date, list[Event]] = defaultdict(list)
    kinds: defaultdict[date, set[RiskKind]] = defaultdict(set)
    for event in events:
        by_day[event.timestamp.date()].append(event)
        if id(event) in kind_of:
            kinds[event.timestamp.date()].add(kind_of[id(event)])

    logs: dict[date, tuple[list[list[int]], int]] = {}
    for day, score in score_history(active_days(events)[user], kinds):
        if (day.year, day.month) == (YEAR, MONTH):
            log, points = write_log(by_day[day], kind_of, score)
            # The score must agree with the detector at the end of every day.
            found = event_risk(points) if points >= MIN_POINTS else 0.0
            assert abs(found - risk.get(day, 0.0)) < 1e-6
            logs[day] = log, int(100 * event_risk(points) + 1e-9)
    if not logs:
        return None  # this person no longer works here

    key, reports = AESGCM.generate_key(128), b""
    for number in range(1, monthrange(YEAR, MONTH)[1] + 1):
        log, threat = logs.get(date(YEAR, MONTH, number), ([], 0))
        # The answer key's scenario, or 0, is here only to judge the demo.
        report = user.encode() + bytes([insider.scenario if insider else 0, threat, len(log)])
        for minute, action, count, points_so_far in log[:ROWS]:
            report += minute.to_bytes(2, "big") + bytes([action << 6 | count, points_so_far])
        nonce = number.to_bytes(12, "big")  # never repeats, as each key lasts one month
        reports += AESGCM(key).encrypt(nonce, report.ljust(REPORT_SIZE, b"\0"), None)
        reports += key if threat >= UNLOCK else AESGCM.generate_key(128)
    return secrets.token_hex(4), b64encode(reports).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the private threat log demo")
    parser.add_argument("folder", type=Path, help="folder with r4.2/ and answers/")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data.js"))
    args = parser.parse_args()

    insiders = load_answers(args.folder / "answers", "4.2")
    work = [(u, rows, insiders.get(u)) for u, rows in load_activity(args.folder / "r4.2").items()]
    with ProcessPoolExecutor() as pool:
        computers = [c for c in pool.map(run_computer, work, chunksize=10) if c]
    computers.sort()  # by random token, so the order reveals nothing
    text = json.dumps(computers, separators=(",", ":"))
    args.output.write_text(
        f"const REPORT_SIZE = {REPORT_SIZE}, COMPUTERS = {text};\n", encoding="utf-8"
    )
    print(f"{len(computers)} computers, {args.output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
