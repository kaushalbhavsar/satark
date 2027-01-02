"""Compare hidden identities with simpler rules on the CERT dataset.

    uv run python benchmarks/baselines.py cert

Each rule gets the threshold that exposes at most the given number of ordinary people on
release 4.2, and is then applied unchanged to release 5.2. These rules were written after
both releases had been used for the detector, so they only give context.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from cert import load_activity, load_answers, parse_time

RULES = ("Nights with USB use in 14 days", "Same, new to the person", "Files copied in 14 days")


def daily_values(rows: Sequence[tuple[str, str, str, str]]) -> tuple[dict[date, int], ...]:
    """Return each rule's value for every day on which it is not zero."""
    nights: set[date] = set()
    copies: Counter[date] = Counter()
    for log, when, _, _ in rows:
        time = parse_time(when)
        if log == "device" and not 7 <= time.hour < 19:
            nights.add(time.date())
        elif log == "file":
            copies[time.date()] += 1

    def recent(day: date, other: date) -> bool:
        return 0 <= (day - other).days < 14

    used = {day: sum(recent(day, other) for other in nights) for day in nights}
    new = {day: n for day, n in used.items() if not any((day - o).days >= 14 for o in nights)}
    copied = {day: sum(n for other, n in copies.items() if recent(day, other)) for day in copies}
    return used, new, copied


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare with simpler rules")
    parser.add_argument("folder", type=Path, help="folder with both releases and answers/")
    args = parser.parse_args()
    answers = {r: load_answers(args.folder / "answers", r) for r in ("4.2", "5.2")}
    people = {
        r: {u: daily_values(rows) for u, rows in load_activity(args.folder / f"r{r}").items()}
        for r in answers
    }
    for index, rule in enumerate(RULES):

        def exposed(release: str, threshold: int, index: int = index) -> int:
            return sum(
                max(values[index].values(), default=0) >= threshold
                for user, values in people[release].items()
                if user not in answers[release]
            )

        for limit in (1, 9):
            threshold = 1
            while exposed("4.2", threshold) > limit:
                threshold += 1
            for release, insiders in answers.items():
                caught = Counter(
                    insider.scenario
                    for user, insider in insiders.items()
                    if any(
                        people[release][user][index].get(d, 0) >= threshold for d in insider.days
                    )
                )
                print(
                    f"{rule}, at least {threshold}, r{release}: "
                    f"exposed {exposed(release, threshold)}, in time {dict(sorted(caught.items()))}"
                )


if __name__ == "__main__":
    main()
