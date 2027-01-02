"""Measure the insider detector on the CERT Insider Threat Test Dataset.

The dataset is synthetic: 1,000 people over 17 months, 70 of them planted insiders.
Results and download steps are in docs/benchmark.md.

    uv run python benchmarks/cert.py FOLDER_WITH_R4.2_AND_ANSWERS

Rules, fixed before the first run:

- The detector runs with its default settings. Nothing is tuned on this data.
- It sees sign-ins, USB connections, and files copied to USB. It does not read the web
  and email logs, so insider days that only show there count as misses.
- A day's risk uses only that day and earlier ones, as it would in real use.
- Insider days are the days of the insider's own events in the answer key.

Release 5.2 is the unseen test. These rules were committed before its first run:

- The detector and the identity lock are exactly as they were for release 4.2. The lock
  uses only the personal habits rule and opens at a risk of 0.7.
- Release 5.2 logs every file action. Only files written to removable media are used, which
  is what the file log of release 4.2 contains, and without the folder names it lacks.
- The lock holds up if it exposes at most 1% of ordinary people and identifies at least half
  of the scenario 1 insiders on a day when they did something malicious.
- Whatever the outcome, it is reported, and this release is no longer unseen afterwards.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from math import sqrt
from pathlib import Path

from satark.core.events import Event, EventCategory
from satark.core.plugin import PluginContext
from satark.plugins.insider import InsiderThreatPlugin
from satark.plugins.insider.event_risk import (
    MIN_HISTORY_DAYS,
    MIN_POINTS,
    VARIATION,
    WINDOW_DAYS,
    RiskPolicy,
    _riskiest_window,
    active_days,
    classify,
    event_risk,
)

THRESHOLD = 0.7
BUDGETS = (1, 5, 10, 20)  # people an analyst can review per day
_CATEGORIES = {
    ("logon", "Logon"): EventCategory.LOGIN,
    ("device", "Connect"): EventCategory.USB_INSERTION,
}
Row = tuple[str, str, str, str]  # log, time, computer, file


@dataclass
class Insider:
    """What the answer key says about one insider."""

    scenario: int
    days: set[date] = field(default_factory=set)
    visible_days: set[date] = field(default_factory=set)


@dataclass
class UserResult:
    """Risk of one person over the whole dataset and on each active day."""

    user: str
    scan_risk: float
    daily: dict[date, float]
    lock: dict[date, float]  # risk by the personal habits rule alone
    copies: Counter[date]


def parse_time(text: str) -> datetime:
    """CERT times have no timezone. UTC keeps days and hours as written."""
    return datetime.strptime(text, "%m/%d/%Y %H:%M:%S").replace(tzinfo=UTC)


def load_answers(folder: Path, release: str) -> dict[str, Insider]:
    """Read the insiders and the days on which they did something malicious."""
    insiders: dict[str, Insider] = {}
    with (folder / "insiders.csv").open(newline="", encoding="utf-8") as handle:
        for entry in csv.DictReader(handle):
            if entry["dataset"] != release:
                continue
            insider = insiders[entry["user"]] = Insider(int(entry["scenario"]))
            path = folder / f"r{release}-{entry['scenario']}" / entry["details"]
            with path.open(newline="", encoding="utf-8", errors="replace") as details:
                for row in csv.reader(details):
                    if row[3] != entry["user"]:
                        continue
                    day = parse_time(row[2]).date()
                    insider.days.add(day)
                    if row[0] in ("logon", "device", "file"):
                        insider.visible_days.add(day)
    return insiders


def load_activity(folder: Path) -> dict[str, list[Row]]:
    """Read the logs the detector can use, grouped by person."""
    by_user: defaultdict[str, list[Row]] = defaultdict(list)
    for log in ("logon", "device", "file"):
        with (folder / f"{log}.csv").open(newline="", encoding="utf-8", errors="replace") as handle:
            for row in csv.DictReader(handle):
                if log != "file" and (log, row["activity"]) not in _CATEGORIES:
                    continue  # signing out and unplugging are not scored
                if row.get("to_removable_media", "True") != "True":
                    continue  # release 4.2 has no such column, as every row is a copy to USB
                name = row.get("filename", "").rpartition("\\")[2]
                by_user[row["user"]].append((log, row["date"], row["pc"], name))
    return dict(by_user)


def to_event(user: str, row: Row) -> Event:
    """Map a row to an event. Every row in the file log is a copy to removable media."""
    log, time, computer, name = row
    category = {
        "logon": EventCategory.LOGIN,
        "device": EventCategory.USB_INSERTION,
        "file": EventCategory.USB_WRITE,
    }[log]
    return Event(
        category=category,
        source="cert",
        timestamp=parse_time(time),
        actor=user,
        host=computer,
        target=name or None,
    )


def event_risk_by_day(events: Sequence[Event]) -> dict[date, float]:
    """Risk of the worst period ending on each day, using only what came before it."""
    history: dict[date, dict] = {day: {} for days in active_days(events).values() for day in days}
    for item in classify(events):
        history[item.day].setdefault(item.kind, []).append(item.event)
    return window_risk(list(history.items()))


def window_risk(days: list[tuple[date, dict]]) -> dict[date, float]:
    """Mirror of the detector's search that keeps the best period for every end day."""
    policy = RiskPolicy()
    best: defaultdict[date, float] = defaultdict(float)
    before: Counter = Counter()
    for start, (first, kinds_then) in enumerate(days):
        if start >= MIN_HISTORY_DAYS:
            seen: Counter = Counter()
            for end in range(start, len(days)):
                last, kinds_now = days[end]
                if (last - first).days >= WINDOW_DAYS:
                    break
                seen.update(kinds_now.keys())
                length, points = end - start + 1, 0.0
                for kind, count in seen.items():
                    share = (before[kind] + 1) / (start + 2)
                    expected = length * share + VARIATION * sqrt(length * share * (1 - share))
                    points += max(0.0, policy.score(kind) * (count - expected))
                best[last] = max(best[last], points)
        before.update(kinds_then.keys())
    # The mirror must agree with the detector, or the daily figures mean nothing.
    found = _riskiest_window(days, policy)
    top = sum(risk.points for risk in found[2]) if found else 0.0
    if abs(top - max(best.values(), default=0.0)) > 1e-6:
        raise AssertionError("daily risk no longer matches the detector")
    return {day: event_risk(points) for day, points in best.items() if points >= MIN_POINTS}


def evaluate_user(item: tuple[str, list[Row]]) -> UserResult:
    """Run the unmodified detector on one person, then score every day on its own."""
    user, rows = item
    plugin, context = InsiderThreatPlugin(), PluginContext()
    events = [to_event(user, row) for row in rows]
    detections = plugin.detect(events, context)
    scores = {d.rule_id: plugin.score(d, events, context).value for d in detections}

    daily = {event.timestamp.date(): 0.0 for event in events}
    lock = event_risk_by_day(events)
    for day, risk in lock.items():
        daily[day] = max(daily[day], risk)
    for actor, activity in plugin.measure(events).items():
        for signal in plugin.signals:
            hours = activity.get(signal.rule_id, [])
            for spike in plugin._find_spikes(hours, signal.threshold, signal.min_activity):
                detection = plugin._detection(actor, signal, hours, [spike])
                day = spike.bucket_start.date()
                daily[day] = max(daily[day], plugin.score(detection, events, context).value)
    highest = max(scores.values(), default=0.0)
    if abs(highest - max(daily.values(), default=0.0)) > 1e-6:
        raise AssertionError(f"{user}: daily risk {max(daily.values())} is not {highest}")
    copies = Counter(e.timestamp.date() for e in events if e.category is EventCategory.USB_WRITE)
    return UserResult(user, highest, daily, lock, copies)


def auc(positive: Iterable[float], negative: Iterable[float]) -> float:
    """Chance that a random positive scores above a random negative. Ties count half."""
    high, low = Counter(positive), Counter(negative)
    below, wins = 0, 0.0
    for value in sorted(high.keys() | low.keys()):
        wins += high[value] * (below + low[value] / 2)
        below += low[value]
    return wins / (high.total() * low.total())


def caught_by_budget(
    scores: dict[str, dict[date, float]], insiders: dict[str, Insider], budget: int
) -> dict[int, int]:
    """Insiders who reach the day's top ``budget`` on a day they did something malicious."""
    by_day: defaultdict[date, list[tuple[float, str]]] = defaultdict(list)
    for user, daily in scores.items():
        for day, risk in daily.items():
            if risk > 0:
                by_day[day].append((-risk, user))
    caught = {
        user
        for day, people in by_day.items()
        for _, user in sorted(people)[:budget]
        if user in insiders and day in insiders[user].days
    }
    return dict(Counter(insiders[user].scenario for user in caught))


def summarize(results: list[UserResult], insiders: dict[str, Insider]) -> dict:
    """Every figure we report, including the unflattering ones."""
    scenarios = sorted({i.scenario for i in insiders.values()})
    ordinary = [r for r in results if r.user not in insiders]
    planted = [r for r in results if r.user in insiders]
    daily = {r.user: r.daily for r in results}
    copies = {r.user: {d: float(r.copies[d]) for d in r.daily} for r in results}

    def day_auc(scores: dict[str, dict[date, float]], scenario: int | None = None) -> float:
        bad = [
            scores[u].get(d, 0.0)
            for u, i in insiders.items()
            if scenario in (None, i.scenario)
            for d in i.days
        ]
        good = [
            s
            for u, by_day in scores.items()
            for d, s in by_day.items()
            if u not in insiders or d not in insiders[u].days
        ]
        return round(auc(bad, good), 3)

    def per_scenario(match) -> dict[str, str]:
        out = {}
        for scenario in scenarios:
            group = [r for r in planted if insiders[r.user].scenario == scenario]
            out[str(scenario)] = f"{sum(map(match, group))} of {len(group)}"
        return out

    def lock_opens(result: UserResult) -> bool:
        return max(result.lock.values(), default=0.0) >= THRESHOLD

    def lock_opens_in_time(result: UserResult) -> bool:
        return any(result.lock.get(d, 0.0) >= THRESHOLD for d in insiders[result.user].days)

    def in_time(result: UserResult) -> bool:
        days = insiders[result.user].days
        return any(result.daily.get(d, 0.0) >= THRESHOLD for d in days)

    alerts = sum(
        s >= THRESHOLD
        for r in results
        for d, s in r.daily.items()
        if r.user not in insiders or d not in insiders[r.user].days
    )
    all_days = {d for r in results for d in r.daily}
    ranked = sorted(results, key=lambda r: -r.scan_risk)
    return {
        "people": len(results),
        "insiders": len(planted),
        "insider_days": sum(len(i.days) for i in insiders.values()),
        "insider_days_visible": sum(len(i.visible_days) for i in insiders.values()),
        "scan": {
            "insiders_elevated": per_scenario(lambda r: r.scan_risk >= THRESHOLD),
            "ordinary_elevated": f"{sum(r.scan_risk >= THRESHOLD for r in ordinary)}"
            f" of {len(ordinary)}",
            "auc": round(auc([r.scan_risk for r in planted], [r.scan_risk for r in ordinary]), 3),
            "insiders_in_top_70": sum(r.user in insiders for r in ranked[:70]),
        },
        "daily": {
            "insiders_elevated_in_time": per_scenario(in_time),
            "false_alerts_per_day": round(alerts / len(all_days), 1),
            "ordinary_ever_elevated": f"{sum(max(r.daily.values()) >= THRESHOLD for r in ordinary)}"
            f" of {len(ordinary)}",
            "auc": day_auc(daily),
            "auc_by_scenario": {str(s): day_auc(daily, s) for s in scenarios},
            "caught_by_budget": {str(b): caught_by_budget(daily, insiders, b) for b in BUDGETS},
        },
        "lock": {
            "insiders_identified": per_scenario(lock_opens),
            "insiders_identified_in_time": per_scenario(lock_opens_in_time),
            "ordinary_exposed": f"{sum(map(lock_opens, ordinary))} of {len(ordinary)}",
            "people_who_never_release_a_piece": sum(not r.lock for r in results),
        },
        "baseline_files_copied": {
            "auc": day_auc(copies),
            "auc_by_scenario": {str(s): day_auc(copies, s) for s in scenarios},
            "caught_by_budget": {str(b): caught_by_budget(copies, insiders, b) for b in BUDGETS},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SATARK on CERT")
    parser.add_argument("folder", type=Path, help="folder with the release and answers/")
    parser.add_argument("--release", choices=("4.2", "5.2"), default="4.2")
    parser.add_argument("--details", type=Path, help="also write every score to this JSON file")
    args = parser.parse_args()

    insiders = load_answers(args.folder / "answers", args.release)
    activity = load_activity(args.folder / f"r{args.release}")
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(evaluate_user, activity.items(), chunksize=10))
    if args.details:
        rows = [
            {
                "user": r.user,
                "scan_risk": r.scan_risk,
                "daily": {d.isoformat(): s for d, s in r.daily.items() if s},
                "lock": {d.isoformat(): s for d, s in r.lock.items()},
                "copies": {d.isoformat(): n for d, n in r.copies.items()},
            }
            for r in results
        ]
        args.details.write_text(json.dumps(rows), encoding="utf-8")
    print(json.dumps(summarize(results, insiders), indent=2))


if __name__ == "__main__":
    main()
