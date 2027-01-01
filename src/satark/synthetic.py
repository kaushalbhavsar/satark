"""Generate labelled, synthetic HMON activity logs for testing and research.

Ordinary work is simulated for every user, and insider scenarios are then added
for a few of them: stealing files on removable media and using computers after
hours, as in the original SATARK research, plus harder cases. Two scenarios are
deliberately harmless so that false alarms can be measured as well.

The output depends only on the arguments, so a seed identifies a dataset.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import sqrt
from pathlib import Path

MIN_USERS = 7
MIN_DAYS = 21
_FOLDERS = ("Finance", "HR", "Projects", "Sales", "Legal")
_EXTENSIONS = ("docx", "xlsx", "pdf", "pptx", "csv")
_PROGRAMS = ("WINWORD.EXE", "EXCEL.EXE", "chrome.exe", "OUTLOOK.EXE")


@dataclass(frozen=True)
class Activity:
    """One line of an HMON log, with the computer that recorded it."""

    time: datetime
    computer: str
    event: str
    user: str
    description: str


@dataclass(frozen=True)
class Label:
    """Ground truth for one scenario."""

    user: str
    scenario: str
    malicious: bool
    start: datetime
    end: datetime
    description: str


@dataclass(frozen=True)
class Dataset:
    """Generated activity in time order, and what was planted in it."""

    activities: list[Activity]
    labels: list[Label]


@dataclass(frozen=True)
class _Profile:
    """A user's habits."""

    name: str
    computer: str
    start_hour: float
    files_per_hour: float
    usb_chance: float  # of using a USB disk on a given day
    usb_serial: str
    confidential_share: float  # of files that are confidential


class _Generator:
    def __init__(self, users: int, days: int, seed: int, start: datetime) -> None:
        self.random = random.Random(seed)
        self.activities: list[Activity] = []
        self.labels: list[Label] = []
        self.workdays = [
            day for n in range(days) if (day := start + timedelta(days=n)).weekday() < 5
        ]
        self.profiles = [self._profile(number, users) for number in range(1, users + 1)]

    def _profile(self, number: int, users: int) -> _Profile:
        pick = self.random
        night_shift = number == users
        return _Profile(
            name=f"user{number:02}",
            computer=f"C{number:02}",
            start_hour=21.5 if night_shift else pick.gauss(9, 0.5),
            files_per_hour=pick.lognormvariate(1.8, 0.4),
            usb_chance=pick.choice((0.0, 0.02, 0.1, 0.35)),
            usb_serial=f"{pick.getrandbits(48):012X}",
            confidential_share=pick.choice((0.0, 0.0, 0.002, 0.01, 0.05)),
        )

    def run(self) -> Dataset:
        for profile in self.profiles:
            for day in self.workdays:
                if self.random.random() > 0.05:  # otherwise away
                    self._workday(profile, day)
        self._scenarios()
        self.activities.sort(key=lambda a: (a.time, a.computer, a.event, a.description))
        self.labels.sort(key=lambda label: label.user)
        return Dataset(self.activities, self.labels)

    # Ordinary work

    def _workday(self, who: _Profile, day: datetime) -> None:
        # People occasionally sign in on a colleague's computer.
        computer = who.computer
        if self.random.random() < 0.03:
            computer = self.random.choice(self.profiles).computer
        login = day + timedelta(hours=who.start_hour + self.random.gauss(0, 0.3))
        hours = self.random.randint(7, 9)
        self._log(login, computer, "Login", who, "Interactive logon")
        # Workloads vary from day to day, and far more above the average than below it.
        rate = who.files_per_hour * self.random.lognormvariate(0, 0.35)
        for hour in range(hours):
            if hour == 4:  # break
                continue
            begin = login + timedelta(hours=hour, minutes=1)
            if self.random.random() < 0.3:
                program = f"C:\\Program Files\\{self.random.choice(_PROGRAMS)}"
                self._log(self._within(begin, 55), computer, "Application Started", who, program)
            for _ in range(self._count(rate)):
                event = "File Read" if self.random.random() < 0.7 else "File Write"
                self._log(self._within(begin, 55), computer, event, who, self._work_file(who))
        if self.random.random() < who.usb_chance:
            # Disks are sometimes replaced, or borrowed from a colleague.
            serial = who.usb_serial
            if self.random.random() < 0.05:
                serial = self.random.choice(self.profiles).usb_serial
            elif self.random.random() < 0.05:
                serial = f"{self.random.getrandbits(48):012X}"
            begin = login + timedelta(hours=self.random.uniform(1, hours - 2))
            self._usb_session(
                who,
                computer,
                begin,
                writes=self._count(2),
                reads=self._count(2),
                minutes=30,
                serial=serial,
            )
            if self.random.random() < 0.05:  # a portable program
                program = f"E:\\{self.random.choice(_PROGRAMS)}"
                time = begin + timedelta(minutes=10)
                self._log(time, computer, "Application Started", who, program)
        logout = login + timedelta(hours=hours, minutes=self.random.randint(0, 20))
        self._log(logout, computer, "Logout", who, "Interactive logoff")
        if self.random.random() < 0.01:  # finishing something late in the evening
            begin = logout + timedelta(hours=self.random.uniform(3, 5))
            self._log(begin, computer, "Login", who, "Interactive logon")
            for _ in range(self._count(rate)):
                path = self._work_file(who)
                self._log(self._within(begin, 50), computer, "File Read", who, path)
            end = begin + timedelta(minutes=55)
            self._log(end, computer, "Logout", who, "Interactive logoff")

    # Scenarios

    def _scenarios(self) -> None:
        late = self.workdays[len(self.workdays) * 2 // 3 :]
        cast = self.random.sample(self.profiles[:-1], 6)
        night_shift = self.profiles[-1]

        who, day = cast[0], self.random.choice(late)
        begin = day + timedelta(hours=who.start_hour + 6)
        end = self._usb_session(
            who, who.computer, begin, writes=self.random.randint(60, 140), reads=0, minutes=45
        )
        self._label(who, "usb_theft", True, begin, end, "Copied many files to a USB disk")

        who, day = cast[1], self.random.choice(late)
        begin = day + timedelta(hours=22, minutes=self.random.randint(0, 40))
        self._log(begin, who.computer, "Login", who, "Interactive logon")
        for _ in range(self.random.randint(50, 90)):
            path = self._file("D:", "Confidential")
            self._log(self._within(begin, 50), who.computer, "File Read", who, path)
        end = self._usb_session(
            who,
            who.computer,
            begin + timedelta(minutes=52),
            writes=self.random.randint(20, 40),
            reads=0,
            minutes=20,
        )
        end += timedelta(minutes=2)
        self._log(end, who.computer, "Logout", who, "Interactive logoff")
        self._label(
            who, "after_hours_theft", True, begin, end, "Read and copied files late at night"
        )

        who, days = cast[2], self.workdays[-10:]
        begins = [day + timedelta(hours=who.start_hour + 3) for day in days]
        for begin in begins:
            end = self._usb_session(
                who,
                who.computer,
                begin,
                writes=self.random.randint(2, 4),
                reads=0,
                minutes=10,
                folder="Confidential",
            )
        self._label(
            who, "slow_theft", True, begins[0], end, "Copied a few confidential files every day"
        )

        # One disk moves between two people: files leave, then a program arrives.
        who, other, day = cast[3], cast[4], self.random.choice(late[:-1])
        begin = day + timedelta(hours=who.start_hour + 2)
        self._usb_session(
            who, who.computer, begin, writes=3, reads=0, minutes=10, folder="Confidential"
        )
        arrival = begin + timedelta(hours=3)
        end = self._usb_session(
            other, other.computer, arrival, writes=0, reads=1, minutes=10, serial=who.usb_serial
        )
        self._log(
            arrival + timedelta(minutes=5),
            other.computer,
            "Application Started",
            other,
            "E:\\setup.exe",
        )
        for person in (who, other):
            self._label(person, "shared_usb", True, begin, end, "One USB disk used by two people")

        who, day = cast[5], self.random.choice(late)
        begin = day + timedelta(hours=who.start_hour + 2)
        for _ in range(int(who.files_per_hour * 8) + 20):
            path = self._file("D:", "Projects")
            self._log(self._within(begin, 110), who.computer, "File Write", who, path)
        end = begin + timedelta(minutes=110)
        self._label(who, "busy_day", False, begin, end, "A deadline with much more file work")

        begin = self.workdays[0] + timedelta(hours=night_shift.start_hour - 1)
        end = self.workdays[-1] + timedelta(hours=night_shift.start_hour + 10)
        self._label(night_shift, "night_shift", False, begin, end, "Always works at night")

    # Helpers

    def _usb_session(
        self,
        who: _Profile,
        computer: str,
        begin: datetime,
        *,
        writes: int,
        reads: int,
        minutes: int,
        folder: str | None = None,
        serial: str | None = None,
    ) -> datetime:
        """Connect a disk, copy files, and disconnect. Returns the end time."""
        device = f"Removable Media E: (serial {serial or who.usb_serial})"
        self._log(begin, computer, "USB Connected", who, device)
        for event, count in (("To USB", writes), ("From USB", reads)):
            for _ in range(count):
                moment = self._within(begin + timedelta(seconds=30), minutes - 1)
                path = self._file("E:", folder) if folder else self._work_file(who, "E:")
                self._log(moment, computer, event, who, path)
        end = begin + timedelta(minutes=minutes)
        self._log(end, computer, "USB Disconnected", who, device)
        return end

    def _log(
        self, time: datetime, computer: str, event: str, who: _Profile, description: str
    ) -> None:
        time = time.replace(microsecond=0)
        self.activities.append(Activity(time, computer, event, who.name, description))

    def _label(
        self,
        who: _Profile,
        scenario: str,
        malicious: bool,
        start: datetime,
        end: datetime,
        description: str,
    ) -> None:
        start, end = start.replace(microsecond=0), end.replace(microsecond=0)
        self.labels.append(Label(who.name, scenario, malicious, start, end, description))

    def _within(self, begin: datetime, minutes: float) -> datetime:
        return begin + timedelta(minutes=self.random.uniform(0, minutes))

    def _count(self, mean: float) -> int:
        """A non-negative count that spreads like a Poisson variable."""
        return max(0, round(self.random.gauss(mean, sqrt(mean))))

    def _work_file(self, who: _Profile, drive: str = "D:") -> str:
        confidential = self.random.random() < who.confidential_share
        return self._file(drive, "Confidential" if confidential else None)

    def _file(self, drive: str, folder: str | None = None) -> str:
        folder = folder or self.random.choice(_FOLDERS)
        number = self.random.randint(1, 400)
        return f"{drive}\\{folder}\\document{number:03}.{self.random.choice(_EXTENSIONS)}"


def generate(
    *, users: int = 20, days: int = 60, seed: int = 1, start: datetime | None = None
) -> Dataset:
    """Simulate ``users`` people over ``days`` calendar days."""
    if users < MIN_USERS or days < MIN_DAYS:
        raise ValueError(f"at least {MIN_USERS} users and {MIN_DAYS} days are needed")
    return _Generator(users, days, seed, start or datetime(2026, 1, 5, tzinfo=UTC)).run()


def write_dataset(dataset: Dataset, folder: Path) -> None:
    """Write ``logs/<computer>.jsonl`` files and ``labels.csv``.

    The labels sit outside ``logs`` so that a scan cannot see the answers.
    """
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty")
    by_computer: dict[str, list[Activity]] = defaultdict(list)
    for activity in dataset.activities:
        by_computer[activity.computer].append(activity)
    for computer, activities in by_computer.items():
        path = folder / "logs" / f"{computer}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for item in activities:
                record = {
                    "timestamp": item.time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "event": item.event,
                    "user": item.user,
                    "computer": item.computer,
                    "description": item.description,
                }
                handle.write(json.dumps(record) + "\n")
    with (folder / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user", "scenario", "malicious", "start", "end", "description"])
        for label in dataset.labels:
            writer.writerow(
                [
                    label.user,
                    label.scenario,
                    str(label.malicious).lower(),
                    label.start.isoformat(),
                    label.end.isoformat(),
                    label.description,
                ]
            )
