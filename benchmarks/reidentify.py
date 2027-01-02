"""Measure how easily tokens in a log can be traced back to people by their hours.

    uv run python benchmarks/reidentify.py cert --release 4.2

Two attacks, both against a log in which every name is a token that changes each month:

- A colleague knows someone's usual sign-in hours from January to March, and looks for the
  token in April whose hours fit best.
- Someone saw a person sign in a few times in April, and looks for tokens with sign-ins at
  the same moments.

The last figure covers a log that shows only tokens and daily alerts, without activity.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from math import log
from pathlib import Path

from cert import event_risk_by_day, load_activity, parse_time, to_event

BINS = 48  # half hours


def profile(minutes: list[int]) -> list[float]:
    """Log-probability of each half hour, smoothed so that nothing is impossible."""
    counts = Counter(minute * BINS // 1440 for minute in minutes)
    spread = [
        counts[b] + 0.5 * (counts[(b - 1) % BINS] + counts[(b + 1) % BINS]) + 0.1
        for b in range(BINS)
    ]
    total = sum(spread)
    return [log(value / total) for value in spread]


def main() -> None:
    parser = argparse.ArgumentParser(description="Try to trace tokens back to people")
    parser.add_argument("folder", type=Path, help="folder with the release and answers/")
    parser.add_argument("--release", choices=("4.2", "5.2"), default="4.2")
    args = parser.parse_args()

    known: defaultdict[str, list[int]] = defaultdict(list)
    april: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
    activity = load_activity(args.folder / f"r{args.release}")
    for user, rows in activity.items():
        for row in rows:
            if row[0] != "logon":
                continue
            time = parse_time(row[1])
            minute = time.hour * 60 + time.minute
            if time.year == 2010 and time.month <= 3:
                known[user].append(minute)
            elif time.year == 2010 and time.month == 4:
                april[user].append((time.day, minute))
    people = sorted(known.keys() & april.keys())

    profiles = {user: profile(known[user]) for user in people}
    bins = {user: Counter(minute * BINS // 1440 for _, minute in april[user]) for user in people}
    ranks = []
    for user in people:
        scores = {
            token: sum(n * profiles[user][b] for b, n in hours.items()) / hours.total()
            # Without this, the token with the most predictable hours would fit everyone.
            - sum(n * log(n / hours.total()) for n in hours.values()) / hours.total()
            for token, hours in bins.items()
        }
        ranks.append(sum(score > scores[user] for score in scores.values()) + 1)
    result: dict[str, object] = {
        "people": len(people),
        "known_hours": {
            "first_guess_right": sum(rank == 1 for rank in ranks),
            "in_first_10": sum(rank <= 10 for rank in ranks),
            "median_rank": sorted(ranks)[len(ranks) // 2],
        },
    }

    generator = random.Random(1)
    sightings: dict[str, dict[str, float]] = {}
    for name, size in (("to the minute", 1), ("to 15 minutes", 15), ("to the hour", 60)):
        seen = {user: {(d, m // size) for d, m in april[user]} for user in people}
        where: defaultdict[tuple[int, int], set[str]] = defaultdict(set)
        for user, moments in seen.items():
            for moment in moments:
                where[moment].add(user)
        sightings[name] = {}
        for number in (1, 2, 3, 5):
            unique = tries = 0
            for user in people:
                if len(seen[user]) < number:
                    continue
                for _ in range(20):
                    sample = generator.sample(sorted(seen[user]), number)
                    unique += len(set.intersection(*(where[m] for m in sample))) == 1
                    tries += 1
            sightings[name][str(number)] = round(unique / tries, 3)
    result["share_unique_after_sightings"] = sightings

    lines = Counter()
    for user in people:
        risk = event_risk_by_day([to_event(user, row) for row in activity[user]])
        month = (
            (d.day, int(100 * r + 1e-9)) for d, r in risk.items() if (d.year, d.month) == (2010, 4)
        )
        lines[tuple(sorted(month))] += 1
    result["alerts_only"] = {
        "look_exactly_like_someone_else": sum(n for n in lines.values() if n > 1),
        "largest_group": max(lines.values()),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
