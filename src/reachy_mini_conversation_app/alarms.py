"""Alarms and reminders: kept on disk, announced out loud when due; an alarm rings until it is stopped or snoozed.

They are kept in ``alarms.json`` in the instance directory, rewritten whole on every change (a temporary file
renamed over it), so they survive a restart of the app and a write cut short leaves the last good file. The writes
wait on the disk, so they run off the event loop, one at a time and in order; ``close`` writes any still pending.
Without an instance directory they live in memory only.

Times are the robot's local time (``TZ``, else the system's zone; see local_time.py), resolved through zoneinfo
when needed: a repeating alarm keeps its wall time ("07:00 on weekdays") and each next ring is computed from it, so
it rings at 07:00 on either side of a daylight saving change. A wall time that does not exist that day (skipped
when the clocks go forward) rings an hour later, at the same instant as the hour before the change; one that
happens twice (when they go back) rings the first time only. A one-off alarm or a reminder is kept as an instant.

The scheduler checks about every second (``AlarmClock.run``, on the app's event loop). When something is due:

- it waits for the conversation turn under way to end (``IDLE_WAIT_S`` at most), so it never cuts in;
- a napping robot gets up first, through ``NapController.wake``: the only way the alarms move the robot;
- the chime rings and the conversation handler announces it (its ``announce``, as for timers);
- a reminder is said once. An alarm rings again every ``RING_INTERVAL_S`` (once the reply has played and nobody
  speaks) until ``stop_alarm`` or ``snooze_alarm``, or for ``ALARM_RING_MAX_S`` at most. A snooze rings it again
  some minutes later. A repeating alarm has its next ring scheduled as soon as it starts ringing.

Due items fire one at a time, in order. While one fires (from when it is due until its ringing ends), it counts as
interaction for the idle routine (``last_active_at``): the robot does not fidget or doze off meanwhile.

Missed: an item more than ``REMINDER_MISSED_GRACE_MIN`` late is dropped with a log line (a repeating alarm keeps
its next ring), whether the app was down or the clock jumped forward. At start, anything missed by less is
announced once, as late, and a repeating alarm just takes its next ring. A clock set back recomputes the next ring
of repeating alarms; one-off items keep their instant.

No real-time clock: a robot without one starts with a stale clock until network time sets it. Until the clock looks
right (``clock_looks_synced``), nothing fires and nothing missed is handled, for ``SYNC_WAIT_MAX_S`` at most, and
the tools refuse to set anything, since every time they are given is read from the clock.

A one-off is kept in the file, marked ``firing``, from when it goes off until it has been said (a reminder) or its
ring has ended (an alarm), so neither a stop nor a crash meanwhile loses it. One not said by then (the
conversation's backend was down, or the app stopped first) is announced once more, as missed, within the grace
period: again every ``RETRY_S`` while the app runs, or at the next start. It never rings again.
"""

from __future__ import annotations
import os
import re
import json
import math
import time
import shutil
import asyncio
import logging
import threading
import subprocess
from typing import Any, Callable, Iterable, Awaitable
from pathlib import Path
from datetime import UTC, date, tzinfo, datetime, timedelta
from dataclasses import field, dataclass

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.timers import Announcer, describe_duration
from reachy_mini_conversation_app.local_time import local_timezone


logger = logging.getLogger(__name__)

ALARMS_FILE_NAME = "alarms.json"
ALARMS_FILE_VERSION = 1
MAX_ENTRIES = 50
MAX_AHEAD = timedelta(days=366)
MAX_TEXT_CHARS = 200
# A time of day that passed less than this long ago is checked with the user before it is set for tomorrow.
RECENTLY_PASSED = timedelta(hours=2)
# A single-digit hour with no am or pm ("1:16") this far off is checked with the user: they may have meant pm.
AM_OR_PM_AFTER = timedelta(hours=11)
TICK_S = 1.0
POLL_S = 0.2
# A due item waits at most this long for the conversation turn under way to end; then it is said anyway.
IDLE_WAIT_S = 30.0
# Getting up from a nap takes a few seconds; past this the alarm rings anyway.
WAKE_TIMEOUT_S = 20.0
# An alarm rings again this long after its last round began, once that reply has played and nobody speaks.
RING_INTERVAL_S = 12.0
# Fired this late, an item is announced as late (the app was down, or the conversation held it up).
LATE_AFTER_S = 120.0
# The wall clock moved this much more (or less) than the time that passed: it was set, not just ticking.
CLOCK_JUMP_S = 30.0
# "Snooze" just after an alarm stopped ringing on its own still snoozes it.
SNOOZE_AFTER_RING_S = 300.0
# A one-off that went off but could not be said is tried again, as missed, this long after.
RETRY_S = 30.0
# Network time: systemd-timesyncd leaves this file once it has set the clock.
SYNCED_FLAG = Path("/run/systemd/timesync/synchronized")
# Without network time to ask, a clock before this year is stale (the robot has no real-time clock).
MIN_PLAUSIBLE_YEAR = 2026
# Until the clock looks right, it is checked this often, and waited for this long at most: then it is gone by.
SYNC_CHECK_S = 5.0
SYNC_WAIT_MAX_S = 300.0

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
EVERY_DAY = (0, 1, 2, 3, 4, 5, 6)
WORKDAYS = (0, 1, 2, 3, 4)
WEEKEND = (5, 6)

_sleep = asyncio.sleep  # tests make time pass faster


def _utc_now() -> datetime:
    return datetime.now(UTC)


def local_zone() -> tzinfo:
    """Return the robot's local time zone now (``TZ`` from the instance ``.env`` included); UTC if none is known."""
    zone, _name = local_timezone()
    return zone if zone is not None else UTC


def _ntp_synchronized() -> bool | None:
    """Return whether network time has set the clock (``timedatectl``); None if that cannot be told."""
    command = shutil.which("timedatectl")
    if command is None:
        return None
    try:
        result = subprocess.run(
            [command, "show", "-p", "NTPSynchronized", "--value"], capture_output=True, text=True, timeout=2.0
        )
    except (OSError, subprocess.SubprocessError):
        return None
    answer = result.stdout.strip().lower() if result.returncode == 0 else ""
    return {"yes": True, "no": False}.get(answer)


def clock_looks_synced(now: datetime, kept: Path | None) -> bool:
    """Return True if the clock looks right: set by network time; else (none to ask) plausible.

    Plausible: not before ``MIN_PLAUSIBLE_YEAR``, nor before the alarms file ``kept`` was last written. Blocks for
    up to a couple of seconds (it asks ``timedatectl``): keep it off the event loop.
    """
    if SYNCED_FLAG.exists():
        return True
    synced = _ntp_synchronized()
    if synced is not None:
        return synced
    if now.year < MIN_PLAUSIBLE_YEAR:
        return False
    try:
        written = None if kept is None else datetime.fromtimestamp(kept.stat().st_mtime, UTC)
    except OSError:
        written = None
    return written is None or now >= written


# --- parsing the tools' arguments -----------------------------------------------------------------------------------

_CLOCK_RE = re.compile(r"^(\d{1,2})(?:[:.h](\d{2}))?(?::\d{2})?\s*(?:([ap])\.?\s*m\.?)?$")
_WORDS_FOR_CLOCKS = {"noon": (12, 0), "midday": (12, 0), "midnight": (0, 0)}


def parse_clock(text: str) -> tuple[int, int]:
    """Return the (hour, minute) of a time of day: "07:30", "7:30", "19.30", "7", "7am", "7:30 p.m.", "noon"."""
    raw = text.strip().lower()
    if raw in _WORDS_FOR_CLOCKS:
        return _WORDS_FOR_CLOCKS[raw]
    match = _CLOCK_RE.match(raw)
    if match is None:
        raise ValueError(f"{text!r} is not a time of day; give it as HH:MM, e.g. 07:30 or 19:00")
    hour, minute, half = int(match.group(1)), int(match.group(2) or 0), match.group(3)
    if half is not None:
        if not 1 <= hour <= 12:
            raise ValueError(f"{text!r} is not a time of day: with am or pm the hour runs from 1 to 12")
        hour = hour % 12 + (12 if half == "p" else 0)
    if hour > 23 or minute > 59:
        raise ValueError(f"{text!r} is not a time of day: hours run from 0 to 23, minutes from 0 to 59")
    return hour, minute


def _weekday(word: str) -> int | None:
    """Return the weekday (0 for Monday) a word names, "mon", "Tuesday", "thurs" or "fridays" alike; None if none."""
    text = word.strip().lower().rstrip(".")
    if text.endswith("s") and text[:-1] in WEEKDAYS:
        text = text[:-1]
    if len(text) < 2:
        return None
    matches = [index for index, name in enumerate(WEEKDAYS) if name.startswith(text)]
    return matches[0] if len(matches) == 1 else None


def parse_repeat(value: object) -> tuple[int, ...]:
    """Return the weekdays (0 for Monday) an alarm repeats on; () for none.

    ``value`` is "none", "daily", "weekdays", "weekends", weekday names ("mon, wed, fri") or a list of them.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "none", "once", "no", "never", "one-off", "one off"):
            return ()
        if text in ("daily", "every day", "everyday", "all"):
            return EVERY_DAY
        if text in ("weekdays", "every weekday", "workdays", "working days"):
            return WORKDAYS
        if text in ("weekends", "weekend", "every weekend"):
            return WEEKEND
        words: list[str] = [part for part in re.split(r"[,;/&\s]+|\band\b", text) if part and part.strip()]
    elif isinstance(value, (list, tuple)):
        words = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("repeat days are weekday names, e.g. ['mon', 'wed']")
            group = parse_repeat(item) if item.strip().lower() in ("weekdays", "weekends", "daily") else None
            if group is not None:
                words.extend(WEEKDAYS[day] for day in group)
            else:
                words.append(item)
    else:
        raise ValueError("repeat is none, daily, weekdays, weekends or a list of weekdays")
    days: set[int] = set()
    for word in words:
        day = _weekday(word)
        if day is None:
            raise ValueError(f"{word!r} is not a weekday; repeat is none, daily, weekdays, weekends or weekday names")
        days.add(day)
    return tuple(sorted(days))


def wall_time(day: date, clock: tuple[int, int], zone: tzinfo) -> datetime:
    """Return the instant (UTC) the clocks in ``zone`` show ``clock`` on ``day``.

    A wall time that does not exist that day (the clocks go forward over it) is read with the offset before the
    change, an hour later; one that happens twice (they go back) is the first.
    """
    local = datetime(day.year, day.month, day.day, clock[0], clock[1], tzinfo=zone)  # fold=0: the first
    return local.astimezone(UTC)


def next_occurrence(clock: tuple[int, int], days: Iterable[int], zone: tzinfo, after: datetime) -> datetime:
    """Return the first instant (UTC) after ``after`` the clocks show ``clock`` on one of ``days`` (any day if none)."""
    allowed = set(days) or set(EVERY_DAY)
    start = after.astimezone(zone).date()
    for offset in range(9):  # a week and a bit covers any set of days, even across a time change
        day = start + timedelta(days=offset)
        if day.weekday() not in allowed:
            continue
        candidate = wall_time(day, clock, zone)
        if candidate > after:
            return candidate
    raise ValueError(f"no {clock[0]:02d}:{clock[1]:02d} after {after.isoformat()}")  # never: some day matches


def _in_reach(day: date, today: date, text: str) -> None:
    """Refuse a day surely more than ``MAX_AHEAD`` away, or gone, before any instant is computed from it.

    Near the calendar's ends that would overflow. Dates only, a day's margin either way for the time zones: the
    exact limit is checked on the instant, with the same words.
    """
    if day - today > MAX_AHEAD + timedelta(days=1):
        raise ValueError("that is more than a year away")
    if today - day > timedelta(days=1):
        raise ValueError(f"{text!r} has already passed")


def _parse_day(text: str, clock: tuple[int, int], now: datetime, zone: tzinfo) -> datetime:
    """Return when ``clock`` falls on the day ``text`` names: today, tomorrow, a weekday (the next one) or a date.

    A weekday is the next time it comes round, today included; but "next Friday" said on a Friday is a week away.
    """
    raw = text.strip().lower()
    today = now.astimezone(zone).date()
    if raw in ("today", "tonight", "this evening", "this morning", "this afternoon"):
        return wall_time(today, clock, zone)
    if raw == "tomorrow":
        return wall_time(today + timedelta(days=1), clock, zone)
    weekday = _weekday(raw.removeprefix("next ").removeprefix("this ").strip())
    if weekday is not None:
        if raw.startswith("next ") and weekday == today.weekday():
            # "Next Friday" said on a Friday is a week away, even before that time today ("Friday" is today).
            return wall_time(today + timedelta(days=7), clock, zone)
        return next_occurrence(clock, (weekday,), zone, now)
    try:
        named = date.fromisoformat(raw)
    except ValueError:
        pass
    else:
        _in_reach(named, today, text)
        return wall_time(named, clock, zone)
    raise ValueError(f"{text!r} is not a day; give today, tomorrow, a weekday or a date like 2027-01-31")


def resolve_time(time_text: str, day: str | None, now: datetime, zone: tzinfo) -> tuple[datetime, tuple[int, int]]:
    """Return the instant (UTC) a tool's time names, in the future, and its wall time (hour, minute).

    ``time_text`` is a local ISO date and time ("2027-01-31T07:30") or a time of day ("07:30"); a time of day falls
    on ``day`` (today, tomorrow, a weekday or a date), or when it next comes round. An ISO time with an offset is
    taken as that instant. Raises ValueError, with a reason the model can pass on, for anything else.
    """
    try:
        return _resolve_time(time_text, day, now, zone)
    except OverflowError as e:  # a date near the ends of the calendar (year 1 or 9999)
        raise ValueError("that date is out of range; give one within the next year") from e


def _resolve_time(time_text: str, day: str | None, now: datetime, zone: tzinfo) -> tuple[datetime, tuple[int, int]]:
    raw = time_text.strip()
    if not raw:
        raise ValueError("give a time, e.g. 07:30, or a date and time, e.g. 2027-01-31T07:30")
    at: datetime
    if re.match(r"^\d{4}-\d{2}-\d{2}", raw):
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError as e:
            raise ValueError(f"{time_text!r} is not a date and time like 2027-01-31T07:30") from e
        _in_reach(parsed.date(), now.astimezone(zone).date(), time_text)
        if parsed.tzinfo is None:
            clock = (parsed.hour, parsed.minute)
            at = wall_time(parsed.date(), clock, zone)
        else:
            at = parsed.astimezone(UTC)
            local = at.astimezone(zone)
            clock = (local.hour, local.minute)
    else:
        clock = parse_clock(raw)
        if day and day.strip():
            at = _parse_day(day, clock, now, zone)
        else:
            at = next_occurrence(clock, (), zone, now)
    if at <= now:
        raise ValueError(f"{describe_when(at, now, zone)} has already passed")
    if at - now > MAX_AHEAD:
        raise ValueError("that is more than a year away")
    return at, clock


def parse_delay(in_minutes: object, in_hours: object) -> float | None:
    """Return the delay in seconds ``in_minutes`` and ``in_hours`` add up to, or None if neither is given.

    Raises ValueError, with a reason the model can pass on, for a value that is not a number, 0 or more.
    """
    total, given = 0.0, False
    for unit, value, factor in (("in_hours", in_hours, 3600.0), ("in_minutes", in_minutes, 60.0)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{unit} must be a number, 0 or more")
        total += float(value) * factor
        given = True
    return total if given else None


def after_delay(delay_s: float, now: datetime) -> datetime:
    """Return the instant ``delay_s`` seconds after ``now``; raise ValueError if the delay is nothing or too long."""
    if delay_s < 1.0:
        raise ValueError("the delay must be more than 0")
    if delay_s > MAX_AHEAD.total_seconds():
        raise ValueError("that is more than a year away")
    return now + timedelta(seconds=round(delay_s))


def local_clock(at: datetime, zone: tzinfo) -> str:
    """Return the local wall time of ``at``, "HH:MM"."""
    return at.astimezone(zone).strftime("%H:%M")


def passed_just_now(time_text: str, day: str | None, at: datetime, now: datetime, zone: tzinfo) -> str | None:
    """Return why a time of day should be checked with the user before it is set, or None if it need not be.

    A time of day given without a day falls when it next comes round. When it last came round only a little while
    ago (under ``RECENTLY_PASSED``), yesterday evening included, it was more likely worked out from a stale idea of
    the time now, for "in a minute", than meant for a day later. ``at`` is the instant ``resolve_time`` made of it.

    Confirmed, the model calls again with the day that names ``at``: "tomorrow" for a time that passed earlier
    today, "today" for one that passed just before midnight (at 00:05, "23:59" is tonight; "tomorrow" keeps its
    plain meaning, the night after).
    """
    if (day and day.strip()) or re.match(r"^\d{4}-\d{2}-\d{2}", time_text.strip()):
        return None
    clock = parse_clock(time_text.strip())
    today = now.astimezone(zone).date()
    earlier = wall_time(today, clock, zone)
    if earlier > now:
        earlier = wall_time(today - timedelta(days=1), clock, zone)
    if not timedelta(0) <= now - earlier < RECENTLY_PASSED:
        return None
    wanted, clock_now = f"{clock[0]:02d}:{clock[1]:02d}", local_clock(now, zone)
    if earlier.astimezone(zone).date() == today:
        return (
            f"{wanted} already passed today (it is now {clock_now}), so it would be tomorrow at {wanted}. "
            "Nothing is set. Ask the user whether they meant tomorrow; if so, call again with day 'tomorrow'. "
            "For a time from now, like 'in 5 minutes', give in_minutes or in_hours instead of a time."
        )
    hours = round((at - now).total_seconds() / 3600)
    return (
        f"{wanted} already passed last night (it is now {clock_now}, just after midnight), so it would be tonight "
        f"at {wanted}, about {hours} hours from now. Nothing is set. Ask the user whether they meant tonight; if "
        f"so, call again with day 'today' (day 'tomorrow' would be the night after, about {hours + 24} hours away). "
        "For a time from now, like 'in 5 minutes', give in_minutes or in_hours instead of a time."
    )


def _in_minutes(span: timedelta) -> str:
    """Say a span to the minute: "11 hours 46 minutes"."""
    return describe_duration(round(span.total_seconds() / 60) * 60)


def _reading(clock: tuple[int, int], now: datetime, zone: tzinfo) -> tuple[str, str, bool]:
    """Say when one reading of a time of day falls, how to set it, and whether it passed only a little while ago.

    Just passed, it is set with day 'tomorrow', so neither check asks again.
    """
    wanted = f"{clock[0]:02d}:{clock[1]:02d}"
    later = next_occurrence(clock, (), zone, now)
    earlier = wall_time(later.astimezone(zone).date() - timedelta(days=1), clock, zone)
    if now - earlier < RECENTLY_PASSED:
        said = f"{wanted} passed {_in_minutes(now - earlier)} ago (next {describe_when(later, now, zone)})"
        return said, f"'{wanted}' with day 'tomorrow'", True
    return f"{wanted} is {describe_when(later, now, zone)}, in {_in_minutes(later - now)}", f"'{wanted}'", False


def am_or_pm(time_text: str, day: str | None, at: datetime, now: datetime, zone: tzinfo) -> str | None:
    """Return why a time of day should be checked with the user for am or pm, or None if it need not be.

    The tools ask for 24-hour times, so a zero-padded hour ("01:16") or one of two digits is taken as given. A
    single-digit hour from 1 to 9 with no am or pm ("1:16", "9:30") is more likely the user's 12-hour words passed
    on; read as the morning, it is checked when it falls more than ``AM_OR_PM_AFTER`` away or passed under
    ``RECENTLY_PASSED`` ago, as the afternoon or evening reading is then as likely. Checked before
    ``passed_just_now``, so both readings are named. Only without a day: with one the time was thought through.
    ``at`` is the instant ``resolve_time`` made of it.
    """
    if day and day.strip():
        return None
    match = _CLOCK_RE.match(time_text.strip().lower())
    if match is None or match.group(3) is not None or len(match.group(1)) != 1:
        return None
    hour, minute = int(match.group(1)), int(match.group(2) or 0)
    if not 1 <= hour <= 9:
        return None
    morning, set_morning, morning_just_passed = _reading((hour, minute), now, zone)
    if at - now <= AM_OR_PM_AFTER and not morning_just_passed:
        return None
    evening, set_evening, _ = _reading((hour + 12, minute), now, zone)
    return (
        f"{time_text.strip()!r} has no am or pm (it is now {local_clock(now, zone)}). {morning}; {evening}. "
        f"Nothing is set. Ask the user whether they meant am or pm, then call again with {set_morning} or "
        f"{set_evening}. For a time from now, like 'in 5 minutes', give in_minutes or in_hours instead."
    )


def describe_when(at: datetime, now: datetime, zone: tzinfo) -> str:
    """Say when ``at`` is, the way a person would: "today at 07:30", "tomorrow at 07:30", "Friday 2 January at 07:30"."""
    local, today = at.astimezone(zone), now.astimezone(zone).date()
    clock = local.strftime("%H:%M")
    days_away = (local.date() - today).days
    if days_away == 0:
        return f"today at {clock}"
    if days_away == 1:
        return f"tomorrow at {clock}"
    if days_away == -1:
        return f"yesterday at {clock}"
    if 1 < days_away < 7:
        return f"{WEEKDAYS[local.weekday()].capitalize()} at {clock}"
    year = f" {local.year}" if local.year != today.year else ""
    return f"{WEEKDAYS[local.weekday()].capitalize()} {local.day} {local.strftime('%B')}{year} at {clock}"


def describe_days(days: Iterable[int]) -> str:
    """Say which days an alarm repeats on: "every day", "weekdays", "weekends", "Monday, Wednesday and Friday"."""
    chosen = tuple(sorted(set(days)))
    if chosen == EVERY_DAY:
        return "every day"
    if chosen == WORKDAYS:
        return "weekdays"
    if chosen == WEEKEND:
        return "weekends"
    names = [WEEKDAYS[day].capitalize() for day in chosen]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


# --- what is kept --------------------------------------------------------------------------------------------------


def _instant(value: object) -> datetime | None:
    """Read an instant written by ``_written``; None for null."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"not an instant: {value!r}")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"an instant without its offset: {value!r}")
    return parsed.astimezone(UTC)


def _written(value: datetime | None) -> str | None:
    return None if value is None else value.astimezone(UTC).isoformat()


@dataclass
class Entry:
    """One alarm or reminder."""

    id: str
    kind: str  # "alarm" or "reminder"
    text: str  # an alarm's label (may be empty), a reminder's text
    due: datetime | None  # UTC: the next regular ring; None once a one-off has rung (it may still be snoozed)
    clock: tuple[int, int] | None = None  # a repeating alarm's wall time
    days: tuple[int, ...] = ()  # the weekdays (0 for Monday) a repeating alarm rings on; () for a one-off
    snoozed_until: datetime | None = None  # UTC: a snoozed alarm rings again then
    firing: datetime | None = None  # UTC: when a one-off went off, until it has been said (an alarm: rung)
    cancelled: bool = field(default=False, compare=False)  # cancelled while it waited its turn to fire

    @property
    def repeats(self) -> bool:
        """Return True for a repeating alarm."""
        return bool(self.days) and self.clock is not None

    def next_at(self) -> datetime | None:
        """Return when it next fires (UTC): its regular time or the end of a snooze, the sooner; None if never."""
        times = [moment for moment in (self.due, self.snoozed_until) if moment is not None]
        return min(times) if times else None

    def to_json(self) -> dict[str, Any]:
        """Return it as written to the file."""
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "due": _written(self.due),
            "clock": None if self.clock is None else f"{self.clock[0]:02d}:{self.clock[1]:02d}",
            "days": list(self.days),
            "snoozed_until": _written(self.snoozed_until),
            "firing": _written(self.firing),
        }

    @classmethod
    def from_json(cls, raw: object) -> "Entry":
        """Read one written by ``to_json``; raises ValueError (or KeyError, TypeError) on anything else."""
        if not isinstance(raw, dict):
            raise ValueError("not an object")
        kind = raw["kind"]
        if kind not in ("alarm", "reminder"):
            raise ValueError(f"unknown kind {kind!r}")
        clock = None if raw.get("clock") is None else parse_clock(str(raw["clock"]))
        days = tuple(sorted({int(day) for day in raw.get("days") or ()}))
        if any(not 0 <= day <= 6 for day in days):
            raise ValueError(f"bad days {days!r}")
        entry = cls(
            id=str(raw["id"]),
            kind=kind,
            text=str(raw.get("text") or "")[:MAX_TEXT_CHARS],
            due=_instant(raw.get("due")),
            clock=clock,
            days=days if clock is not None else (),
            snoozed_until=_instant(raw.get("snoozed_until")),
            firing=_instant(raw.get("firing")),
        )
        if entry.next_at() is None and not entry.repeats and entry.firing is None:
            raise ValueError("never fires")
        return entry


class AlarmStore:
    """The alarms file: read once at start, rewritten whole on every change; written from any thread."""

    def __init__(self, path: Path | None) -> None:
        """Keep the alarms in ``path``; None keeps them in memory only."""
        self.path = path
        self._lock = threading.Lock()
        self._written = 0  # the number of the last snapshot written

    def load(self) -> tuple[list[Entry], int]:
        """Return the entries kept and the next id number; none from a missing or unreadable file (set aside)."""
        path = self.path
        if path is None or not path.exists():
            return [], 1
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
                raise ValueError("not an alarms file")
        except (OSError, ValueError, UnicodeDecodeError) as e:
            aside = path.with_name(f"{path.name}.unreadable")
            logger.error("Alarms file %s is unreadable (%s): starting with none, the file kept as %s", path, e, aside)
            try:
                path.replace(aside)
            except OSError as move_error:
                logger.warning("Could not set the unreadable alarms file aside: %s", move_error)
            return [], 1
        entries: list[Entry] = []
        for raw in data["entries"]:
            try:
                entries.append(Entry.from_json(raw))
            except (KeyError, TypeError, ValueError) as e:
                logger.warning("Skipping an unreadable entry in %s (%s): %r", path, e, raw)
        numbers = [int(entry.id[1:]) for entry in entries if entry.id[1:].isdigit()]
        try:
            next_id = int(data.get("next_id", 1))
        except (TypeError, ValueError):
            next_id = 1
        return entries, max([next_id, *(number + 1 for number in numbers)])

    @staticmethod
    def snapshot(entries: Iterable[Entry], next_id: int) -> dict[str, Any]:
        """Return the entries as written to the file, taken now (the entries may change before it is written)."""
        return {
            "version": ALARMS_FILE_VERSION,
            "next_id": next_id,
            "entries": [entry.to_json() for entry in entries],
        }

    def write(self, number: int, payload: dict[str, Any]) -> None:
        """Write snapshot ``number``, unless a later one is written already: to a temporary file renamed over it.

        Blocks on the disk (it syncs the file, so a crash or power cut leaves the last good one): keep it off the
        event loop. Writes are serialized, and snapshots are numbered so one that comes late never undoes a newer.
        """
        path = self.path
        if path is None:
            return
        with self._lock:
            if number <= self._written:
                return
            self._written = number
            self._write(path, payload)

    @staticmethod
    def _write(path: Path, payload: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with temporary.open("w", encoding="utf-8") as file:
                file.write(f"{json.dumps(payload, indent=2)}\n")
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(path)
        except OSError as e:
            logger.error("Could not save the alarms to %s: %s", path, e)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


# --- the clock -----------------------------------------------------------------------------------------------------


class AlarmClock:
    """The app's alarms and reminders; use it from the app's event loop, apart from ``last_active_at``."""

    def __init__(self, path: Path | None, nap: Any | None = None, *, now: Callable[[], datetime] = _utc_now) -> None:
        """Keep the alarms in ``path`` (None: in memory only); ``nap`` is the NapController to wake the robot with."""
        self._store = AlarmStore(path)
        self._nap = nap
        self._now = now
        entries, self._next_id = self._store.load()
        self._entries: dict[str, Entry] = {entry.id: entry for entry in entries}
        self._announcer: Announcer | None = None
        self._announcer_ready: Callable[[], bool] | None = None
        self._busy: Callable[[], bool] = lambda: False
        # Rings the chime on the playback path (LocalStream.queue_chime); None: the announcer rings it.
        self._chime: Callable[[], Awaitable[float]] | None = None
        self._announcing: set[asyncio.Task[bool]] = set()
        self._fire_lock: asyncio.Lock | None = None
        self._firing: set[asyncio.Task[None]] = set()
        self._ringing: Entry | None = None
        self._ring_stop: asyncio.Event | None = None
        self._last_rung: tuple[Entry, float] | None = None  # the last alarm that rang out on its own, and when
        self._active = 0  # items firing: waiting their turn, waking the robot, announcing or ringing
        self._active_ids: set[str] = set()  # their ids
        self._retry_after: dict[str, float] = {}  # a one-off not said yet is tried again then (time.monotonic())
        self._active_until = float("-inf")
        self._loop: asyncio.AbstractEventLoop | None = None  # the loop ``run`` runs on
        # Saving: each change takes a numbered snapshot, written in order off the event loop by one writer task.
        self._snapshots = 0
        self._unsaved: tuple[int, dict[str, Any]] | None = None
        # Guards handing ``_unsaved`` over: the loop's writer and close() (any thread) must not both take it. Not the
        # store's lock, which is held through a write: the loop would wait on the disk for it.
        self._unsaved_lock = threading.Lock()
        self._writer: asyncio.Task[None] | None = None
        self._closed = False  # the app is stopping: nothing fires, wakes the robot or rings from now on
        self._clock_ok = True  # False while ``run`` waits for the clock to be set (no real-time clock)
        if nap is not None and callable(getattr(nap, "on_nap", None)):
            nap.on_nap(self._napping)  # a nap stops a ringing alarm, as stop_alarm does
        if path is None:
            logger.warning("No instance directory: alarms and reminders are kept in memory only")
        elif entries:
            logger.info("Loaded %d alarm(s) and reminder(s) from %s", len(entries), path)

    # --- the conversation ---

    def set_announcer(self, announcer: Announcer | None, ready: Callable[[], bool] | None = None) -> None:
        """Make ``announcer`` say the alarms and reminders from now on (the active conversation handler's).

        ``ready()`` is True while it can speak at once (a session is up); a retry is only made then.
        """
        self._announcer = announcer
        self._announcer_ready = ready

    def announces_with(self, announcer: Announcer) -> bool:
        """Return True if ``announcer`` is the one alarms are announced with."""
        return self._announcer == announcer

    def last_active_at(self) -> float:
        """Return the last time (``time.monotonic()``) an alarm or reminder was firing: now while one is.

        Safe from any thread: the idle routine counts it as interaction, so the robot does not fidget or doze off
        while an alarm rings.
        """
        return time.monotonic() if self._active > 0 else self._active_until

    # --- what the tools do ---

    def now(self) -> datetime:
        """Return the time now (UTC), by the clock the alarms go by."""
        return self._now()

    def entries(self) -> list[Entry]:
        """Return the alarms and reminders, the soonest first."""
        far = datetime.max.replace(tzinfo=UTC)
        return sorted(self._entries.values(), key=lambda entry: entry.next_at() or far)

    def add_alarm(self, at: datetime, label: str, clock: tuple[int, int], days: tuple[int, ...] = ()) -> Entry | str:
        """Set an alarm ringing at ``at`` (UTC), then on ``days`` at ``clock`` if it repeats; or say why not."""
        return self._add(
            Entry(self._take_id("a"), "alarm", label.strip()[:MAX_TEXT_CHARS], at, clock if days else None, days)
        )

    def add_reminder(self, at: datetime, text: str) -> Entry | str:
        """Set a reminder of ``text`` at ``at`` (UTC); or say why not."""
        return self._add(Entry(self._take_id("r"), "reminder", text.strip()[:MAX_TEXT_CHARS], at))

    def find(self, query: str) -> list[Entry]:
        """Return the entries ``query`` names: by id, by words of their label or text, or by their time ("07:30")."""
        wanted = query.strip().lower()
        if not wanted:
            return []
        by_id = [entry for entry in self.entries() if entry.id == wanted]
        if by_id:
            return by_id
        by_text = [entry for entry in self.entries() if entry.text and wanted in entry.text.lower()]
        if by_text:
            return by_text
        try:
            clock = parse_clock(wanted.removesuffix("alarm").removesuffix("reminder").strip())
        except ValueError:
            return []
        zone = local_zone()
        return [entry for entry in self.entries() if self._clock_of(entry, zone) == clock]

    def cancel(self, entries: Iterable[Entry]) -> None:
        """Remove ``entries`` for good, a repeating alarm's later rings too; one ringing or waiting to fire stops."""
        for entry in entries:
            entry.cancelled = True
            self._entries.pop(entry.id, None)
            self._retry_after.pop(entry.id, None)
            if entry is self._ringing:
                self._stop_ringing()
            logger.info("%s %s cancelled", entry.kind.capitalize(), entry.id)
        self._save()

    def clock_not_set(self) -> str | None:
        """Say why nothing can be set now (the clock is not set yet after a start), or None if it can."""
        if self._clock_ok:
            return None
        return (
            "the robot's clock is not set yet: it sets itself from the network shortly after starting. Nothing "
            "was set; try again in a minute"
        )

    def ringing(self) -> Entry | None:
        """Return the alarm ringing now, if any."""
        return self._ringing

    def stop(self) -> Entry | None:
        """Stop the alarm ringing now; return it, or None if none rings. A repeating one still rings next time."""
        entry = self._ringing
        if entry is None:
            return None
        self._stop_ringing()
        logger.info("Alarm %s stopped", entry.id)
        return entry

    def _napping(self) -> None:
        """Stop the alarm ringing, the robot is taking a nap (the nap tool, or a doze); from any thread."""

        def stop_for_nap() -> None:
            if self._ringing is not None:
                logger.info("Alarm %s stopped: the robot is taking a nap", self._ringing.id)
                self._stop_ringing()

        self._on_loop(stop_for_nap)

    def snooze(self, minutes: float) -> Entry | str:
        """Stop the alarm ringing (or that just rang out on its own) and ring it again in ``minutes``; or say why not."""
        entry = self._ringing
        if entry is None and self._last_rung is not None:
            rung, stopped_at = self._last_rung
            if time.monotonic() - stopped_at <= SNOOZE_AFTER_RING_S and not rung.cancelled:
                entry = rung
        if entry is None:
            return "no alarm is ringing"
        entry.snoozed_until = self._now() + timedelta(minutes=minutes)
        entry.firing = None  # heard: not said again as missed
        self._retry_after.pop(entry.id, None)
        self._entries[entry.id] = entry  # a one-off that rang is kept until its snooze has rung
        self._stop_ringing()
        self._save()
        logger.info("Alarm %s snoozed for %s", entry.id, describe_duration(minutes * 60.0))
        return entry

    def describe(self, entry: Entry) -> dict[str, object]:
        """Return the entry for the model."""
        now, zone = self._now(), local_zone()
        described: dict[str, object] = {"id": entry.id, "kind": entry.kind}
        if entry.text:
            described["label" if entry.kind == "alarm" else "text"] = entry.text
        at = entry.next_at()
        if at is not None:
            described["when"] = describe_when(at, now, zone)
            described["in"] = describe_duration(max(0.0, (at - now).total_seconds()))
        if entry.repeats:
            described["repeats"] = describe_days(entry.days)
        if entry.snoozed_until is not None:
            described["snoozed_until"] = entry.snoozed_until.astimezone(zone).strftime("%H:%M")
        if entry is self._ringing:
            described["status"] = "ringing now"
        elif entry.firing is not None and at is None:
            described["status"] = "going off now"
        return described

    def close(self) -> None:
        """Stop for good, the app is stopping: nothing fires, wakes the robot or rings from now on; any thread.

        A ring under way stops at once, and an item waiting its turn or for quiet gives up. Call it first when the
        app stops, before the robot is parked or put to sleep, so an alarm due meanwhile cannot get it up again.
        Changes not on disk yet are written before it returns (again on a second call: the last ones).
        """
        if not self._closed:
            self._closed = True
            logger.info("Alarm clock closed: no alarm or reminder goes off until the app starts again")
            self._on_loop(self._stop_ringing)
        self._flush()

    async def saved(self) -> None:
        """Wait until the changes so far are on disk."""
        while (writer := self._writer) is not None and not writer.done():
            await asyncio.shield(writer)

    # --- the scheduler ---

    async def run(
        self, busy: Callable[[], bool] | None = None, chime: Callable[[], Awaitable[float]] | None = None
    ) -> None:
        """Fire what is due, checking about every second, until cancelled; first, what was missed while down.

        ``busy()`` is True while a conversation turn is under way (``LocalStream.conversation_busy``). ``chime()``
        rings the chime (``LocalStream.queue_chime``): the alarms ring it themselves, so an alarm is heard even
        while the conversation's backend is down and nothing can be announced.
        """
        if busy is not None:
            self._busy = busy
        if chime is not None:
            self._chime = chime
        self._loop = asyncio.get_running_loop()
        await self._wait_for_the_clock()
        if self._closed:
            return
        try:
            self._catch_up()
        except Exception:
            logger.exception("Could not catch up on missed alarms")
        last_wall, last_tick = self._now(), time.monotonic()
        while True:
            await _sleep(TICK_S)
            try:
                now, tick = self._now(), time.monotonic()
                drift = (now - last_wall).total_seconds() - (tick - last_tick)
                if drift < -CLOCK_JUMP_S:
                    self._clock_set_back(now, -drift)
                last_wall, last_tick = now, tick
                self._fire_due(now)
            except Exception:
                logger.exception("Alarm check failed")

    async def _wait_for_the_clock(self) -> None:
        """Wait for the clock to look right (``clock_looks_synced``), ``SYNC_WAIT_MAX_S`` at most."""
        started = time.monotonic()
        while not self._closed:
            try:
                synced = await asyncio.to_thread(clock_looks_synced, self._now(), self._store.path)
            except Exception as e:
                logger.warning("Could not tell whether the clock is set (%s); going by it", e)
                synced = True
            if synced:
                if not self._clock_ok:
                    logger.info("The clock is set now: alarms and reminders go by it")
                break
            if self._clock_ok:
                logger.warning(
                    "The clock is not set yet (no network time): holding alarms and reminders until it is, %s at most",
                    describe_duration(SYNC_WAIT_MAX_S),
                )
                self._clock_ok = False
            if time.monotonic() - started >= SYNC_WAIT_MAX_S:
                logger.warning(
                    "The clock is still not set after %s; going by it as it is", describe_duration(SYNC_WAIT_MAX_S)
                )
                break
            await _sleep(SYNC_CHECK_S)
        self._clock_ok = True

    def _catch_up(self) -> None:
        """At start: say once what was missed by less than the grace period, late; drop what is older."""
        now, zone = self._now(), local_zone()
        grace = timedelta(minutes=config.REMINDER_MISSED_GRACE_MIN)
        for entry in self.entries():
            if entry.repeats and entry.clock is not None:
                if entry.snoozed_until is not None and entry.snoozed_until <= now:
                    logger.info("Alarm %s: its snooze ended while the app was not running", entry.id)
                    entry.snoozed_until = None
                # Its next ring, in the zone in force now: a repeating alarm missed is not rung late.
                entry.due = next_occurrence(entry.clock, entry.days, zone, now)
                continue
            # Went off, but the app stopped before it was said (rung): said once now, as missed, if recent enough.
            went_off = entry.firing
            at = entry.next_at()
            if went_off is not None and (at is None or at > now):
                at = went_off
            if at is None or at > now:
                continue
            if now - at > grace:
                logger.info(
                    "Dropping %s %s (%s): due %s, missed while the app was not running",
                    entry.kind,
                    entry.id,
                    entry.text or "no label",
                    describe_when(at, now, zone),
                )
                entry.firing = None
                self._advance(entry, now)
                self._drop_if_done(entry)
                continue
            self._go_off(entry, at, now)
            self._start_firing(entry, at, late=True)
        self._save()

    def _fire_due(self, now: datetime) -> None:
        """Fire what is due by ``now``; drop (or move on) what is later than the grace period."""
        if self._closed:
            return
        # Never less than a moment's hold-up: a grace of 0 turns off announcing what was missed while down only.
        grace = max(timedelta(minutes=config.REMINDER_MISSED_GRACE_MIN), timedelta(seconds=LATE_AFTER_S))
        changed = False
        for entry in self.entries():
            at = entry.next_at()
            if at is None or at > now:
                changed = self._retry(entry, now, grace) or changed
                continue
            changed = True
            if now - at > grace:
                zone = local_zone()
                logger.warning(
                    "%s %s (%s) was due %s, too long ago: the clock jumped or the app stalled; not announcing it",
                    entry.kind.capitalize(),
                    entry.id,
                    entry.text or "no label",
                    describe_when(at, now, zone),
                )
                self._advance(entry, now)
                self._drop_if_done(entry)
                continue
            self._go_off(entry, at, now)
            self._start_firing(entry, at, late=(now - at).total_seconds() > LATE_AFTER_S)
        if changed:
            self._save()

    def _retry(self, entry: Entry, now: datetime, grace: timedelta) -> bool:
        """Say a one-off that went off but was not said, as missed, once its retry is due; True if it changed."""
        went_off = entry.firing
        if went_off is None or entry.id in self._active_ids:
            return False
        if time.monotonic() < self._retry_after.get(entry.id, float("-inf")):
            return False
        self._retry_after.pop(entry.id, None)
        if now - went_off > grace:
            logger.warning(
                "%s %s (%s) went off %s and could not be said since; dropping it",
                entry.kind.capitalize(),
                entry.id,
                entry.text or "no label",
                describe_when(went_off, now, local_zone()),
            )
            entry.firing = None
            self._drop_if_done(entry)
            return True
        self._start_firing(entry, went_off, late=True, retry=True)
        return False

    def _clock_set_back(self, now: datetime, by_s: float) -> None:
        """Reschedule repeating alarms from the new time after the clock went back; one-offs keep their instant."""
        logger.warning("The clock went back %s: rescheduling repeating alarms", describe_duration(by_s))
        zone = local_zone()
        for entry in self._entries.values():
            if entry.repeats and entry.clock is not None:
                entry.due = next_occurrence(entry.clock, entry.days, zone, now)
        self._save()

    def _advance(self, entry: Entry, now: datetime) -> None:
        """Move ``entry`` past ``now``: a repeating alarm to its next ring; a one-off is left with nothing due."""
        if entry.snoozed_until is not None and entry.snoozed_until <= now:
            entry.snoozed_until = None
        if entry.due is not None and entry.due <= now:
            entry.due = (
                next_occurrence(entry.clock, entry.days, local_zone(), now)
                if entry.repeats and entry.clock is not None
                else None
            )

    def _go_off(self, entry: Entry, at: datetime, now: datetime) -> None:
        """Move ``entry``, due ``at``, past ``now`` as it goes off; a one-off is kept, ``firing``, until it is said."""
        self._advance(entry, now)
        if entry.next_at() is None and not entry.repeats:
            entry.firing = at

    def _drop_if_done(self, entry: Entry) -> None:
        """Remove a one-off with nothing left to do: nothing due, nothing snoozed, nothing left to say."""
        if entry.next_at() is None and not entry.repeats and entry.firing is None:
            self._entries.pop(entry.id, None)
            self._retry_after.pop(entry.id, None)

    def _done_firing(self, entry: Entry, said: bool, quietly: bool = False) -> None:
        """After ``entry`` fired: forget a one-off once said (rung); else try again later, as missed."""
        if entry.firing is None or entry.cancelled or self._closed:
            return  # closed: kept as firing, it is said as missed at the next start if still recent
        if said:
            entry.firing = None
            self._drop_if_done(entry)
        else:
            log = logger.debug if quietly else logger.warning
            log(
                "%s %s could not be said; trying again as missed in %.0f s", entry.kind.capitalize(), entry.id, RETRY_S
            )
            self._retry_after[entry.id] = time.monotonic() + RETRY_S
            if quietly:
                return  # nothing changed
        self._save()

    def _start_firing(self, entry: Entry, at: datetime, late: bool, retry: bool = False) -> None:
        """Fire ``entry`` on its own task, after any firing before it; ``retry``: a one-off not said the first time."""
        self._active += 1
        self._active_ids.add(entry.id)
        loop = self._loop = asyncio.get_running_loop()
        task = loop.create_task(self._fire(entry, at, late, retry), name=f"alarm-{entry.id}")
        self._firing.add(task)
        task.add_done_callback(self._firing.discard)

    async def _fire(self, entry: Entry, at: datetime, late: bool, retry: bool = False) -> None:
        """Wait for its turn and a quiet moment, get the robot up, then say it once or ring it.

        A ``retry`` (said once more, as missed) neither wakes the robot, which may have been put down for a nap
        since, nor chimes, unless the conversation can speak right now: else it waits for the next retry.
        """
        said = False
        quiet_retry = False
        try:
            if self._fire_lock is None:
                self._fire_lock = asyncio.Lock()
            async with self._fire_lock:
                if entry.cancelled or self._closed:
                    return
                logger.info(
                    "%s %s due%s: %s", entry.kind.capitalize(), entry.id, " (late)" if late else "", entry.text
                )
                rings = entry.kind == "alarm" and not late
                if rings:
                    # Ringing from now on: "stop" or "snooze" works while it waits for quiet or the robot gets up.
                    self._ringing, self._ring_stop = entry, asyncio.Event()
                try:
                    await self._wait_for_quiet()
                    stop = self._ring_stop
                    if rings and stop is not None and stop.is_set():
                        # Stopped, snoozed or napped through before it began: it does not get the robot up.
                        said = not self._closed
                    elif rings and stop is not None:
                        await self._wake()
                        said = await self._ring(entry, at, stop)
                    elif retry and not self._can_speak():
                        quiet_retry = True  # nobody to say it: no chime, no wake; the next retry tries again
                    elif not entry.cancelled and not self._closed:
                        if not retry:
                            await self._wake()
                        if not entry.cancelled and not self._closed:  # the app may have begun stopping meanwhile
                            await self._ring_chime()
                            said = await self._announce(
                                self._said(entry, at, late), lambda: not entry.cancelled and not self._closed
                            )
                finally:
                    if rings:
                        ended = self._ring_stop
                        self._ringing, self._ring_stop = None, None
                        if ended is not None and not ended.is_set() and not entry.cancelled and not self._closed:
                            self._last_rung = (entry, time.monotonic())  # rang out on its own: still snoozable
        except Exception:
            logger.exception("Firing %s %s failed", entry.kind, entry.id)
        finally:
            self._active -= 1
            self._active_ids.discard(entry.id)
            self._active_until = time.monotonic()
            try:
                self._done_firing(entry, said, quietly=quiet_retry)
            except Exception:
                logger.exception("Could not finish firing %s %s", entry.kind, entry.id)

    async def _wait_for_quiet(self) -> None:
        """Wait for the conversation turn under way to end, ``IDLE_WAIT_S`` at most."""
        deadline = time.monotonic() + IDLE_WAIT_S
        while self._busy() and time.monotonic() < deadline and not self._closed:
            await _sleep(POLL_S)

    async def _wake(self) -> None:
        """Get a napping robot up, through the nap's own safe wake (the motors, then the wake-up move)."""
        nap = self._nap
        if nap is None or not nap.napping or self._closed:
            return
        logger.info("Waking from a nap for an alarm or reminder")
        try:
            result = await asyncio.wait_for(asyncio.to_thread(nap.wake), timeout=WAKE_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning("Still getting up after %.0f s; announcing anyway", WAKE_TIMEOUT_S)
            return
        if isinstance(result, dict) and "error" in result:
            logger.warning("Could not wake from the nap: %s", result["error"])

    async def _ring(self, entry: Entry, at: datetime, stop: asyncio.Event) -> bool:
        """Ring ``entry``: chime and announce, again every ``RING_INTERVAL_S``, until ``stop``, a cancel or time's up.

        The chime rings every round; a new announcement is asked for once the last one is done, so an announcer
        still waiting for the conversation (its backend down) does not silence the alarm. Returns True if it was
        heard: stopped or snoozed by the user, or announced at least once.
        """
        ends = time.monotonic() + config.ALARM_RING_MAX_S
        rounds = 0
        announcing: asyncio.Task[bool] | None = None
        announced = False

        def done_announcing(task: asyncio.Task[bool]) -> None:
            nonlocal announced
            self._announcing.discard(task)
            if not task.cancelled() and task.exception() is None and task.result():
                announced = True

        def still_wanted() -> bool:
            return not stop.is_set() and not entry.cancelled and not self._closed and time.monotonic() < ends

        while still_wanted():
            round_began = time.monotonic()
            await self._ring_chime()
            if not still_wanted():  # stopped (or the app is stopping) while the chime was queued
                break
            if announcing is None or announcing.done():
                text = self._said(entry, at, late=False, again=rounds > 0)
                announcing = asyncio.get_running_loop().create_task(self._announce(text, still_wanted))
                self._announcing.add(announcing)
                announcing.add_done_callback(done_announcing)
            rounds += 1
            # The next round once this one's reply has played and nobody speaks, RING_INTERVAL_S after it began.
            next_round = round_began + RING_INTERVAL_S
            while still_wanted() and (time.monotonic() < next_round or self._busy()):
                try:
                    await asyncio.wait_for(stop.wait(), timeout=POLL_S)
                except asyncio.TimeoutError:
                    pass
        if not stop.is_set() and not entry.cancelled and not self._closed:
            logger.info("Alarm %s rang for %.0f s unanswered; it stops", entry.id, config.ALARM_RING_MAX_S)
        return announced or (stop.is_set() and not self._closed)

    def _can_speak(self) -> bool:
        """Return True if the conversation can say something right now (no ``ready`` known: assume so)."""
        if self._announcer is None:
            return False
        ready = self._announcer_ready
        try:
            return ready is None or bool(ready())
        except Exception as e:
            logger.warning("Could not tell whether the conversation can speak: %s", e)
            return False

    async def _ring_chime(self) -> None:
        """Ring the chime on the playback path, if the clock rings it itself (see ``run``); never once closed."""
        if self._chime is None or self._closed:
            return
        try:
            await self._chime()
        except Exception as e:
            logger.warning("Could not ring the chime: %s", e)

    def _stop_ringing(self) -> None:
        """Stop the ring now: its rounds end, and it no longer counts as ringing (a second "stop" finds none).

        Stopped on purpose, it cannot be snoozed afterwards: only an alarm that rang out on its own can.
        """
        if self._ring_stop is not None:
            self._ring_stop.set()
        self._ringing = None
        self._last_rung = None

    async def _announce(self, text: str, still_wanted: Callable[[], bool]) -> bool:
        """Have the conversation say ``text`` (the announcer rings the chime first, unless the clock does).

        If the announcer gives up because a newer handler took over, that one tries.
        """
        tried: list[Announcer] = []

        def wanted() -> bool:
            return not self._closed and still_wanted()

        while wanted() and (announcer := self._announcer) is not None and announcer not in tried:
            tried.append(announcer)
            try:
                if await announcer(text, wanted, chime=self._chime is None):
                    return True
            except Exception as e:
                logger.error("Announcing failed: %s", e)
        if wanted():
            logger.warning("Could not announce: %s", text)
        return False

    def _said(self, entry: Entry, at: datetime, late: bool, again: bool = False) -> str:
        """Return what the robot is told when ``entry`` fires."""
        zone = local_zone()
        clock = at.astimezone(zone).strftime("%H:%M")
        if entry.kind == "reminder":
            if late:
                return (
                    f"A reminder due {describe_when(at, self._now(), zone)} came due while you could not speak: "
                    f"{entry.text}. Say it was missed earlier."
                )
            return f"Reminder: {entry.text}."
        label = f" ({entry.text})" if entry.text else ""
        if late:
            return (
                f"The {clock} alarm{label} went off {describe_when(at, self._now(), zone)}, while you could not "
                "speak. Tell the user it was missed."
            )
        if again:
            return (
                f"The {clock} alarm{label} is still ringing. Remind the user, in a few words, to say stop or snooze."
            )
        return (
            f"It's {clock}: the alarm{label} is ringing. Tell the user it's time, and that they can say stop or snooze. "
            "Don't move or use other tools while it rings."
        )

    # --- helpers ---

    def _add(self, entry: Entry) -> Entry | str:
        if len(self._entries) >= MAX_ENTRIES:
            return f"there are already {MAX_ENTRIES} alarms and reminders; cancel one first"
        self._entries[entry.id] = entry
        self._save()
        logger.info(
            "%s %s set for %s%s",
            entry.kind.capitalize(),
            entry.id,
            entry.due.isoformat() if entry.due else "?",
            f", repeating {describe_days(entry.days)}" if entry.repeats else "",
        )
        return entry

    def _take_id(self, prefix: str) -> str:
        number, self._next_id = self._next_id, self._next_id + 1
        return f"{prefix}{number}"

    @staticmethod
    def _clock_of(entry: Entry, zone: tzinfo) -> tuple[int, int] | None:
        if entry.clock is not None:
            return entry.clock
        at = entry.next_at() or entry.firing
        if at is None:
            return None
        local = at.astimezone(zone)
        return local.hour, local.minute

    def _on_loop(self, call: Callable[[], None]) -> None:
        """Run ``call`` on the scheduler's loop: now if on it (or it has none), else as soon as the loop can."""
        loop = self._loop
        try:
            here = asyncio.get_running_loop()
        except RuntimeError:
            here = None
        if loop is None or loop is here or loop.is_closed():
            call()
            return
        try:
            loop.call_soon_threadsafe(call)
        except RuntimeError:  # the loop closed meanwhile
            call()

    def _save(self) -> None:
        """Save the entries as they are now: off the event loop when on it (the write waits on the disk), else now."""
        self._snapshots += 1
        snapshot = (self._snapshots, self._store.snapshot(self.entries(), self._next_id))
        with self._unsaved_lock:
            self._unsaved = snapshot
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._flush()
            return
        if self._writer is None or self._writer.done():
            self._writer = loop.create_task(self._write_out(), name="alarm-store")

    async def _write_out(self) -> None:
        """Write the latest snapshot until none is left: one write at a time, so they land in order."""
        while (snapshot := self._take_unsaved()) is not None:
            await asyncio.to_thread(self._store.write, *snapshot)

    def _take_unsaved(self) -> tuple[int, dict[str, Any]] | None:
        """Take the snapshot not written yet, if any, so only one writer writes it; from any thread."""
        with self._unsaved_lock:
            snapshot, self._unsaved = self._unsaved, None
        return snapshot

    def _flush(self) -> None:
        """Write the snapshot not written yet, if any, here and now; from any thread."""
        snapshot = self._take_unsaved()
        if snapshot is not None:
            self._store.write(*snapshot)
