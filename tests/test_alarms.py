"""Alarms and reminders: parsing, DST-safe scheduling, persistence across restarts, firing, ringing, snooze and stop."""

import json
import asyncio
import logging
import threading
from typing import Any
from pathlib import Path
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo
from unittest.mock import MagicMock

import pytest

import reachy_mini_conversation_app.alarms as alarms_module
from reachy_mini_conversation_app.alarms import (
    WORKDAYS,
    EVERY_DAY,
    Entry,
    AlarmClock,
    AlarmStore,
    wall_time,
    parse_clock,
    parse_repeat,
    resolve_time,
    describe_days,
    describe_when,
    next_occurrence,
    clock_looks_synced,
)
from reachy_mini_conversation_app.config import config


NEW_YORK = ZoneInfo("America/New_York")


def _local(text: str) -> datetime:
    """Return the instant (UTC) a New York wall time names, e.g. '2026-12-29 06:00'."""
    return datetime.fromisoformat(text).replace(tzinfo=NEW_YORK).astimezone(UTC)


@pytest.fixture(autouse=True)
def _new_york(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the robot in its time zone, and make alarm rounds and polls take milliseconds."""
    monkeypatch.setenv("TZ", "America/New_York")
    monkeypatch.setattr(alarms_module, "POLL_S", 0.005)
    monkeypatch.setattr(alarms_module, "RING_INTERVAL_S", 0.05)
    monkeypatch.setattr(alarms_module, "clock_looks_synced", lambda now, kept: True)  # set by network time
    monkeypatch.setattr(config, "ALARM_RING_MAX_S", 60.0)
    monkeypatch.setattr(config, "ALARM_SNOOZE_MIN", 9.0)
    monkeypatch.setattr(config, "REMINDER_MISSED_GRACE_MIN", 60.0)


class _Clock:
    """A wall clock the test sets (UTC)."""

    def __init__(self, now: str) -> None:
        """Start at the New York wall time ``now``."""
        self.now = _local(now)

    def __call__(self) -> datetime:
        """Return the time now."""
        return self.now

    def set(self, now: str) -> None:
        """Move to the New York wall time ``now``."""
        self.now = _local(now)


class _Announcer:
    """The conversation handler's announce: records what it is told to say, after the chime."""

    def __init__(self, events: list[Any] | None = None, result: bool = True) -> None:
        """Record into ``events``; answer ``result``."""
        self.said: list[str] = []
        self.chimed: list[bool] = []
        self.events = [] if events is None else events
        self.result = result

    async def __call__(self, text: str, still_wanted: Any, *, chime: bool = False) -> bool:
        """Say ``text`` unless it is no longer wanted."""
        if not still_wanted():
            return False
        self.said.append(text)
        self.chimed.append(chime)
        self.events.append(("said", text))
        return self.result


def _clock(tmp_path: Path, now: str = "2026-12-29 06:00", nap: Any = None) -> tuple[AlarmClock, _Clock, _Announcer]:
    wall = _Clock(now)
    alarm_clock = AlarmClock(tmp_path / "alarms.json", nap, now=wall)
    announcer = _Announcer()
    alarm_clock.set_announcer(announcer)
    return alarm_clock, wall, announcer


async def _settle(alarm_clock: AlarmClock) -> None:
    """Wait for everything firing to finish, and for the file to be written."""
    await asyncio.wait_for(asyncio.gather(*list(alarm_clock._firing)), 5.0)
    await alarm_clock.saved()


async def _until(condition: Any, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "timed out"
        await asyncio.sleep(0.005)


def _stored(tmp_path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((tmp_path / "alarms.json").read_text(encoding="utf-8"))
    return data


# --- parsing ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "clock"),
    [
        ("07:30", (7, 30)),
        ("7:30", (7, 30)),
        ("7", (7, 0)),
        ("19.30", (19, 30)),
        ("7h05", (7, 5)),
        ("07:30:00", (7, 30)),
        ("7am", (7, 0)),
        ("7 AM", (7, 0)),
        ("7:30 p.m.", (19, 30)),
        ("12am", (0, 0)),
        ("12 pm", (12, 0)),
        ("noon", (12, 0)),
        ("midnight", (0, 0)),
        ("0:00", (0, 0)),
        ("23:59", (23, 59)),
    ],
)
def test_times_of_day_parse(text: str, clock: tuple[int, int]) -> None:
    """A time of day in the forms people and models write it."""
    assert parse_clock(text) == clock


@pytest.mark.parametrize("text", ["24:00", "7:60", "13pm", "0am", "soon", "", "7:3", "-1:00", "seven"])
def test_bad_times_of_day_are_refused(text: str) -> None:
    """Out of range or not a time: a clear error for the model, never a guess."""
    with pytest.raises(ValueError):
        parse_clock(text)


@pytest.mark.parametrize(
    ("value", "days"),
    [
        (None, ()),
        ("none", ()),
        ("once", ()),
        ("daily", EVERY_DAY),
        ("Every day", EVERY_DAY),
        ("weekdays", WORKDAYS),
        ("weekends", (5, 6)),
        ("mon, wed and fri", (0, 2, 4)),
        ("Mondays", (0,)),
        ("tues thurs", (1, 3)),
        (["sat", "Sunday"], (5, 6)),
        (["weekdays", "sat"], (0, 1, 2, 3, 4, 5)),
    ],
)
def test_repeats_parse(value: object, days: tuple[int, ...]) -> None:
    """none, daily, weekdays, weekends, or weekday names in a string or a list."""
    assert parse_repeat(value) == days


@pytest.mark.parametrize("value", ["funday", "t", ["mon", 3], 5, "mon, xyz"])
def test_bad_repeats_are_refused(value: object) -> None:
    """An unknown day, an ambiguous abbreviation or a number is an error."""
    with pytest.raises(ValueError):
        parse_repeat(value)


def test_days_are_described_plainly() -> None:
    """Repeats read back as a person says them."""
    assert describe_days(EVERY_DAY) == "every day"
    assert describe_days(WORKDAYS) == "weekdays"
    assert describe_days((5, 6)) == "weekends"
    assert describe_days((0, 2, 4)) == "Monday, Wednesday and Friday"
    assert describe_days((3,)) == "Thursday"


@pytest.mark.parametrize(
    ("time_text", "day", "now", "expected"),
    [
        ("07:00", None, "2026-12-29 06:00", "2026-12-29 07:00"),  # still ahead today
        ("07:00", None, "2026-12-29 08:00", "2026-12-30 07:00"),  # gone today: tomorrow
        ("07:00", "tomorrow", "2026-12-29 06:00", "2026-12-30 07:00"),
        ("19:00", "today", "2026-12-29 06:00", "2026-12-29 19:00"),
        ("07:00", "friday", "2026-12-29 06:00", "2027-01-01 07:00"),
        ("07:00", "next Tuesday", "2026-12-29 08:00", "2027-01-05 07:00"),
        ("07:00", "tuesday", "2026-12-29 06:00", "2026-12-29 07:00"),  # today, still ahead
        ("07:00", "2027-01-15", "2026-12-29 06:00", "2027-01-15 07:00"),
        ("2027-01-15T07:30", None, "2026-12-29 06:00", "2027-01-15 07:30"),
        ("2027-01-15 07:30", "ignored", "2026-12-29 06:00", "2027-01-15 07:30"),
        ("2026-12-29T12:00:00+00:00", None, "2026-12-29 06:00", "2026-12-29 07:00"),  # an instant with its offset
    ],
)
def test_tool_times_resolve_to_the_next_instant(time_text: str, day: str | None, now: str, expected: str) -> None:
    """A time of day with a day, or a local date and time, is the instant it names in New York."""
    at, _clock = resolve_time(time_text, day, _local(now), NEW_YORK)
    assert at == _local(expected)


@pytest.mark.parametrize(
    ("day", "now", "expected"),
    [
        ("next friday", "2027-01-01 06:00", "2027-01-08 07:00"),  # said on a Friday: a week away
        ("next friday", "2027-01-01 08:00", "2027-01-08 07:00"),
        ("friday", "2027-01-01 06:00", "2027-01-01 07:00"),  # plain: today, still ahead
        ("this friday", "2027-01-01 06:00", "2027-01-01 07:00"),
        ("next saturday", "2027-01-01 06:00", "2027-01-02 07:00"),  # another day: its next one
        ("next friday", "2026-12-29 06:00", "2027-01-01 07:00"),
    ],
)
def test_next_weekday_said_on_that_day_is_a_week_away(day: str, now: str, expected: str) -> None:
    """On a Friday, "next Friday" means the Friday after, even before that time; other days are unchanged."""
    at, _clock = resolve_time("07:00", day, _local(now), NEW_YORK)
    assert at == _local(expected)


@pytest.mark.parametrize(
    ("time_text", "day", "message"),
    [
        ("07:00", "today", "already passed"),
        ("2026-12-28T07:00", None, "already passed"),
        ("2028-06-01T07:00", None, "more than a year"),
        ("07:00", "someday", "not a day"),
        ("2026-13-01T07:00", None, "not a date and time"),
        ("", None, "give a time"),
    ],
)
def test_impossible_tool_times_are_refused(time_text: str, day: str | None, message: str) -> None:
    """Past, too far ahead or unreadable: an error that says why."""
    with pytest.raises(ValueError, match=message):
        resolve_time(time_text, day, _local("2026-12-29 08:00"), NEW_YORK)


@pytest.mark.parametrize("zone", ["America/New_York", "Pacific/Kiritimati", "Etc/GMT+12"])
@pytest.mark.parametrize(
    ("time_text", "day"),
    [
        ("9999-12-31T23:59", None),
        ("9999-12-31T23:59-12:00", None),
        ("0001-01-01T00:00", None),
        ("0001-01-01T00:00+14:00", None),
        ("23:59", "9999-12-31"),
        ("00:00", "0001-01-01"),
    ],
)
def test_dates_at_the_ends_of_the_calendar_are_refused(time_text: str, day: str | None, zone: str) -> None:
    """Years away, past or ahead, in any zone: a ValueError that says why, never an OverflowError."""
    with pytest.raises(ValueError, match="already passed|more than a year|out of range"):
        resolve_time(time_text, day, _local("2026-12-29 08:00"), ZoneInfo(zone))


@pytest.mark.parametrize("zone", ["America/New_York", "Pacific/Kiritimati", "Etc/GMT+12"])
def test_more_than_a_year_away_means_just_that(zone: str) -> None:
    """The limit is a year (MAX_AHEAD), as the error says: a year ahead is set, a little over a year is refused."""
    here = ZoneInfo(zone)
    now = datetime(2026, 12, 29, 8, 0, tzinfo=here).astimezone(UTC)
    at, _clock = resolve_time("2027-12-29T08:00", None, now, here)
    assert at - now == alarms_module.MAX_AHEAD - timedelta(days=1)
    for time_text, day in [("2027-12-31T08:00", None), ("08:00", "2027-12-31"), ("2028-06-01T08:00", None)]:
        with pytest.raises(ValueError, match="more than a year away"):
            resolve_time(time_text, day, now, here)


def test_when_is_said_naturally() -> None:
    """Today, tomorrow, a weekday this week, then a date."""
    now = _local("2026-12-29 06:00")
    assert describe_when(_local("2026-12-29 07:00"), now, NEW_YORK) == "today at 07:00"
    assert describe_when(_local("2026-12-30 07:00"), now, NEW_YORK) == "tomorrow at 07:00"
    assert describe_when(_local("2027-01-01 07:00"), now, NEW_YORK) == "Friday at 07:00"
    assert describe_when(_local("2027-01-15 07:00"), now, NEW_YORK) == "Friday 15 January 2027 at 07:00"


# --- daylight saving time -----------------------------------------------------------------------------------------


def test_a_daily_alarm_keeps_its_wall_time_across_both_changes() -> None:
    """07:00 stays 07:00 when the clocks go forward (EST to EDT) and back: the UTC instant moves by an hour."""
    spring = next_occurrence((7, 0), EVERY_DAY, NEW_YORK, datetime(2026, 3, 7, 12, 0, tzinfo=UTC))
    assert spring == datetime(2026, 3, 8, 11, 0, tzinfo=UTC)  # 07:00 EDT
    autumn = next_occurrence((7, 0), EVERY_DAY, NEW_YORK, datetime(2026, 10, 31, 11, 0, tzinfo=UTC))
    assert autumn == datetime(2026, 11, 1, 12, 0, tzinfo=UTC)  # 07:00 EST


def test_a_wall_time_skipped_by_the_change_rings_an_hour_later() -> None:
    """02:30 does not exist on 8 March 2026 in New York: it rings at 03:30 EDT, not never, and not at 01:30."""
    at = wall_time(datetime(2026, 3, 8).date(), (2, 30), NEW_YORK)
    assert at == datetime(2026, 3, 8, 7, 30, tzinfo=UTC)
    assert at.astimezone(NEW_YORK).strftime("%H:%M %Z") == "03:30 EDT"


def test_a_wall_time_that_happens_twice_rings_once() -> None:
    """01:30 happens twice on 1 November 2026: the alarm rings the first time, and next on the 2nd, not an hour later."""
    first = next_occurrence((1, 30), EVERY_DAY, NEW_YORK, datetime(2026, 11, 1, 4, 0, tzinfo=UTC))
    assert first == datetime(2026, 11, 1, 5, 30, tzinfo=UTC)  # 01:30 EDT
    after_it = next_occurrence((1, 30), EVERY_DAY, NEW_YORK, first)
    assert after_it == datetime(2026, 11, 2, 6, 30, tzinfo=UTC)  # 01:30 EST, the next day


def test_weekday_alarms_skip_the_weekend() -> None:
    """A weekday alarm after Friday's ring comes back on Monday."""
    friday = _local("2027-01-01 07:00")
    assert next_occurrence((7, 0), WORKDAYS, NEW_YORK, friday) == _local("2027-01-04 07:00")


@pytest.mark.asyncio
async def test_a_repeating_alarm_rings_at_its_wall_time_after_the_clocks_change(tmp_path: Path) -> None:
    """Set in winter for 07:00 daily, the alarm's next ring after the spring change is 07:00 EDT."""
    alarm_clock, wall, announcer = _clock(tmp_path, "2026-03-07 06:00")
    at, clock = resolve_time("07:00", None, wall.now, NEW_YORK)
    alarm = alarm_clock.add_alarm(at, "", clock, EVERY_DAY)
    assert isinstance(alarm, Entry)
    wall.set("2026-03-07 07:00")
    alarm_clock._fire_due(wall.now)
    assert alarm.due == datetime(2026, 3, 8, 11, 0, tzinfo=UTC)
    await _until(lambda: alarm_clock.ringing() is alarm)
    alarm_clock.stop()
    await _settle(alarm_clock)
    assert announcer.said[0].startswith("It's 07:00")


# --- storage and restarts -----------------------------------------------------------------------------------------


def test_alarms_survive_a_restart(tmp_path: Path) -> None:
    """Written as they are set; a new clock on the same file has them, and its ids carry on."""
    first, wall, _announcer = _clock(tmp_path)
    alarm = first.add_alarm(_local("2026-12-30 07:00"), "gym", (7, 0), WORKDAYS)
    reminder = first.add_reminder(_local("2026-12-29 18:00"), "call mum")
    assert isinstance(alarm, Entry) and isinstance(reminder, Entry)
    assert (alarm.id, reminder.id) == ("a1", "r2")
    stored = _stored(tmp_path)
    assert stored["version"] == 1 and [entry["id"] for entry in stored["entries"]] == ["r2", "a1"]

    second = AlarmClock(tmp_path / "alarms.json", now=wall)
    assert [entry.id for entry in second.entries()] == ["r2", "a1"]
    restored = second.find("a1")[0]
    assert restored == alarm  # due, wall time, days and label alike
    assert restored.due is not None and restored.due.tzinfo is not None
    third = second.add_reminder(_local("2026-12-29 19:00"), "feed the cat")
    assert isinstance(third, Entry) and third.id == "r3"


def test_writes_are_atomic(tmp_path: Path) -> None:
    """A temporary file renamed over the alarms file: no temporary file is left behind, the file is whole JSON."""
    alarm_clock, _wall, _announcer = _clock(tmp_path)
    for minute in range(5):
        alarm_clock.add_reminder(_local(f"2026-12-29 18:0{minute}"), f"thing {minute}")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["alarms.json"]
    assert len(_stored(tmp_path)["entries"]) == 5


def test_a_failed_write_keeps_the_last_good_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The disk fails mid-write: the previous file is untouched, the error logged, no temporary file left."""
    alarm_clock, _wall, _announcer = _clock(tmp_path)
    alarm_clock.add_reminder(_local("2026-12-29 18:00"), "first")
    before = (tmp_path / "alarms.json").read_text(encoding="utf-8")

    def broken_fsync(_fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(alarms_module.os, "fsync", broken_fsync)
    alarm_clock.add_reminder(_local("2026-12-29 19:00"), "second")
    assert (tmp_path / "alarms.json").read_text(encoding="utf-8") == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["alarms.json"]


def test_an_unreadable_file_is_set_aside_not_lost(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A corrupt file starts the clock empty, kept beside it for a person to look at."""
    (tmp_path / "alarms.json").write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.ERROR):
        alarm_clock = AlarmClock(tmp_path / "alarms.json")
    assert alarm_clock.entries() == []
    assert (tmp_path / "alarms.json.unreadable").read_text(encoding="utf-8") == "{not json"
    assert "unreadable" in caplog.text


def test_a_bad_entry_is_skipped_and_the_rest_kept(tmp_path: Path) -> None:
    """One entry broken by hand does not cost the others."""
    good = {"id": "r1", "kind": "reminder", "text": "ok", "due": "2026-12-29T23:00:00+00:00"}
    bad = [
        {"id": "x", "kind": "party", "due": "2026-12-29T23:00:00+00:00"},
        {"id": "x", "kind": "reminder", "due": "2026-12-29T23:00:00"},  # no offset
        {"id": "x", "kind": "reminder", "due": None},  # never fires
        "nonsense",
    ]
    (tmp_path / "alarms.json").write_text(json.dumps({"version": 1, "entries": [good, *bad]}), encoding="utf-8")
    assert [entry.id for entry in AlarmClock(tmp_path / "alarms.json").entries()] == ["r1"]


def test_without_an_instance_directory_alarms_live_in_memory(tmp_path: Path) -> None:
    """No file to keep them in: they still work, for this run."""
    alarm_clock = AlarmClock(None, now=_Clock("2026-12-29 06:00"))
    assert isinstance(alarm_clock.add_reminder(_local("2026-12-29 18:00"), "call mum"), Entry)
    assert len(alarm_clock.entries()) == 1


def test_the_number_of_alarms_is_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Past the cap, setting one says to cancel one first."""
    monkeypatch.setattr(alarms_module, "MAX_ENTRIES", 2)
    alarm_clock, _wall, _announcer = _clock(tmp_path)
    alarm_clock.add_reminder(_local("2026-12-29 18:00"), "a")
    alarm_clock.add_reminder(_local("2026-12-29 19:00"), "b")
    assert "cancel one" in str(alarm_clock.add_reminder(_local("2026-12-29 20:00"), "c"))


@pytest.mark.asyncio
async def test_the_file_is_written_off_the_event_loop_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the loop, a change returns at once: one writer thread writes the latest state, never an older one after it."""
    written: list[tuple[str, list[str]]] = []
    release = threading.Event()
    write = AlarmStore._write

    def slow_write(path: Path, payload: dict[str, Any]) -> None:
        release.wait(5.0)
        written.append((threading.current_thread().name, [entry["id"] for entry in payload["entries"]]))
        write(path, payload)

    monkeypatch.setattr(AlarmStore, "_write", staticmethod(slow_write))
    alarm_clock, _wall, _announcer = _clock(tmp_path)
    alarm_clock.add_reminder(_local("2026-12-29 18:00"), "one")
    await asyncio.sleep(0.02)  # the first write is under way, held up on the disk
    alarm_clock.add_reminder(_local("2026-12-29 19:00"), "two")
    alarm_clock.add_reminder(_local("2026-12-29 20:00"), "three")
    assert written == []  # nothing blocked the loop
    release.set()
    await alarm_clock.saved()
    assert [ids for _thread, ids in written] == [["r1"], ["r1", "r2", "r3"]]  # the two later changes in one write
    assert all(thread != threading.current_thread().name for thread, _ids in written)
    assert [entry["id"] for entry in _stored(tmp_path)["entries"]] == ["r1", "r2", "r3"]


def test_a_late_snapshot_never_undoes_a_newer_one(tmp_path: Path) -> None:
    """Snapshots are numbered: one that reaches the disk after a newer one is skipped."""
    store = AlarmStore(tmp_path / "alarms.json")
    store.write(2, {"version": 1, "next_id": 3, "entries": []})
    store.write(1, {"version": 1, "next_id": 2, "entries": [{"id": "r1"}]})
    assert _stored(tmp_path)["next_id"] == 3


def test_a_snapshot_is_handed_to_one_writer_only(tmp_path: Path) -> None:
    """The loop's writer and close() on another thread race for the pending snapshot: exactly one gets it."""
    alarm_clock, _wall, _announcer = _clock(tmp_path)
    for _round in range(200):
        alarm_clock._unsaved = (1, {"entries": []})
        taken: list[Any] = []
        start = threading.Barrier(4)

        def take() -> None:
            start.wait()
            taken.append(alarm_clock._take_unsaved())

        threads = [threading.Thread(target=take) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sum(snapshot is not None for snapshot in taken) == 1


@pytest.mark.asyncio
async def test_closing_writes_what_is_not_on_disk_yet(tmp_path: Path) -> None:
    """The app stops right after a change, before the writer ran: close() writes it."""
    alarm_clock, _wall, _announcer = _clock(tmp_path)
    alarm_clock.add_reminder(_local("2026-12-29 18:00"), "call mum")
    assert not (tmp_path / "alarms.json").exists()
    alarm_clock.close()
    assert [entry["id"] for entry in _stored(tmp_path)["entries"]] == ["r1"]


# --- firing -------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_reminder_chimes_and_is_said_once(tmp_path: Path) -> None:
    """Due: the chime, then "Reminder: ..." once; it is then gone from the list and the file."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock.add_reminder(_local("2026-12-29 18:00"), "call mum")
    wall.set("2026-12-29 17:59:59")
    alarm_clock._fire_due(wall.now)
    assert announcer.said == []
    wall.set("2026-12-29 18:00:01")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert announcer.said == ["Reminder: call mum."] and announcer.chimed == [True]
    assert alarm_clock.entries() == [] and _stored(tmp_path)["entries"] == []
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert len(announcer.said) == 1


@pytest.mark.asyncio
async def test_an_alarm_rings_until_stopped(tmp_path: Path) -> None:
    """It chimes and is announced, then again every round, until stop_alarm; a one-off is then gone."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "gym", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _until(lambda: len(announcer.said) >= 3)
    assert announcer.said[0].startswith("It's 07:00: the alarm (gym) is ringing.")
    assert "stop or snooze" in announcer.said[0]
    assert all("still ringing" in text for text in announcer.said[1:])
    assert all(announcer.chimed)
    stopped = alarm_clock.stop()
    assert stopped is not None and stopped.id == "a1"
    await _settle(alarm_clock)
    rounds = len(announcer.said)
    await asyncio.sleep(0.15)
    assert len(announcer.said) == rounds
    assert alarm_clock.ringing() is None and alarm_clock.entries() == []
    assert alarm_clock.stop() is None


@pytest.mark.asyncio
async def test_an_unanswered_alarm_stops_after_the_longest_ring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Nobody answers: it rings for ALARM_RING_MAX_S, a round every RING_INTERVAL_S, then stops on its own."""
    monkeypatch.setattr(config, "ALARM_RING_MAX_S", 0.3)
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    with caplog.at_level(logging.INFO):
        alarm_clock._fire_due(wall.now)
        await _settle(alarm_clock)
    assert 3 <= len(announcer.said) <= 7  # 0.3 s of 0.05 s rounds
    assert "unanswered" in caplog.text
    assert alarm_clock.ringing() is None


@pytest.mark.asyncio
async def test_rounds_wait_for_the_reply_and_the_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """While the robot speaks or the user answers, no new round starts over them."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    busy = threading.Event()
    alarm_clock._busy = busy.is_set
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _until(lambda: len(announcer.said) == 1)
    busy.set()  # the reply plays, then the user says "stop"
    await asyncio.sleep(0.2)
    assert len(announcer.said) == 1
    alarm_clock.stop()
    await _settle(alarm_clock)
    assert len(announcer.said) == 1


@pytest.mark.asyncio
async def test_a_repeating_alarm_is_rescheduled_as_it_rings(tmp_path: Path) -> None:
    """A weekday alarm ringing on Friday already has Monday as its next ring, on file; stopping it keeps that."""
    alarm_clock, wall, _announcer = _clock(tmp_path, "2027-01-01 06:00")
    alarm = alarm_clock.add_alarm(_local("2027-01-01 07:00"), "work", (7, 0), WORKDAYS)
    assert isinstance(alarm, Entry)
    wall.set("2027-01-01 07:00")
    alarm_clock._fire_due(wall.now)
    assert alarm.due == _local("2027-01-04 07:00")
    await alarm_clock.saved()
    assert _stored(tmp_path)["entries"][0]["due"] == _local("2027-01-04 07:00").isoformat()
    await _until(lambda: alarm_clock.ringing() is alarm)
    alarm_clock.stop()
    await _settle(alarm_clock)
    assert alarm_clock.entries() == [alarm]


@pytest.mark.asyncio
async def test_snooze_rings_it_again_later(tmp_path: Path) -> None:
    """Snoozed: it stops, is kept (on file too) until the snooze ends, rings again then, and is gone after."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _until(lambda: alarm_clock.ringing() is not None)
    snoozed = alarm_clock.snooze(config.ALARM_SNOOZE_MIN)
    assert isinstance(snoozed, Entry) and snoozed.snoozed_until == _local("2026-12-29 07:09")
    await _settle(alarm_clock)
    assert alarm_clock.ringing() is None
    assert _stored(tmp_path)["entries"][0]["snoozed_until"] == _local("2026-12-29 07:09").isoformat()
    assert AlarmClock(tmp_path / "alarms.json", now=wall).entries()[0].snoozed_until == snoozed.snoozed_until

    said = len(announcer.said)
    wall.set("2026-12-29 07:08")
    alarm_clock._fire_due(wall.now)
    assert len(announcer.said) == said
    wall.set("2026-12-29 07:09")
    alarm_clock._fire_due(wall.now)
    await _until(lambda: len(announcer.said) > said)
    assert announcer.said[said].startswith("It's 07:09: the alarm is ringing.")
    alarm_clock.stop()
    await _settle(alarm_clock)
    assert alarm_clock.entries() == []


@pytest.mark.asyncio
async def test_snooze_just_after_it_stopped_on_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The alarm rang out unanswered; "snooze" a moment later still snoozes it. With no alarm, nothing to snooze."""
    monkeypatch.setattr(config, "ALARM_RING_MAX_S", 0.1)
    alarm_clock, wall, _announcer = _clock(tmp_path)
    assert alarm_clock.snooze(9) == "no alarm is ringing"
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    snoozed = alarm_clock.snooze(5)
    assert isinstance(snoozed, Entry) and snoozed.snoozed_until == _local("2026-12-29 07:05")
    monkeypatch.setattr(alarms_module, "SNOOZE_AFTER_RING_S", 0.0)
    assert alarm_clock.snooze(5) == "no alarm is ringing"  # long after: nothing to snooze


@pytest.mark.asyncio
async def test_no_snooze_after_the_alarm_was_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stopped on purpose, then "snooze": nothing to snooze, even after an earlier alarm that rang out on its own."""
    monkeypatch.setattr(config, "ALARM_RING_MAX_S", 0.1)
    alarm_clock, wall, _announcer = _clock(tmp_path)
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "first", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)  # rang out: snoozable for a while
    monkeypatch.setattr(config, "ALARM_RING_MAX_S", 60.0)
    alarm_clock.add_alarm(_local("2026-12-29 07:01"), "second", (7, 1))
    wall.set("2026-12-29 07:01")
    alarm_clock._fire_due(wall.now)
    await _until(lambda: alarm_clock.ringing() is not None)
    assert alarm_clock.stop() is not None
    await _settle(alarm_clock)
    assert alarm_clock.snooze(5) == "no alarm is ringing"
    assert alarm_clock.entries() == []


@pytest.mark.asyncio
async def test_a_napping_robot_gets_up_first(tmp_path: Path) -> None:
    """Napping when an alarm goes off: the nap's own wake runs (off the loop) before the chime and announcement."""
    events: list[Any] = []
    nap = MagicMock()
    nap.napping = True

    def wake() -> dict[str, str]:
        assert threading.current_thread() is not threading.main_thread()  # blocking: never on the event loop
        events.append(("wake",))
        nap.napping = False
        return {"status": "awake"}

    nap.wake.side_effect = wake
    alarm_clock, wall, _announcer = _clock(tmp_path, nap=nap)
    announcer = _Announcer(events)
    alarm_clock.set_announcer(announcer)
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert events == [("wake",), ("said", "Reminder: stretch.")]
    nap.wake.assert_called_once()
    nap.nap.assert_not_called()


@pytest.mark.asyncio
async def test_an_awake_robot_is_not_moved(tmp_path: Path) -> None:
    """Awake already: the alarm moves nothing."""
    nap = MagicMock()
    nap.napping = False
    alarm_clock, wall, announcer = _clock(tmp_path, nap=nap)
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert announcer.said == ["Reminder: stretch."]
    nap.wake.assert_not_called()


@pytest.mark.asyncio
async def test_a_wake_that_fails_still_announces(tmp_path: Path) -> None:
    """The wake-up move failed: the reminder is still said (lying down), and the failure logged."""
    nap = MagicMock()
    nap.napping = True
    nap.wake.return_value = {"error": "could not wake up"}
    alarm_clock, wall, announcer = _clock(tmp_path, nap=nap)
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert announcer.said == ["Reminder: stretch."]


@pytest.mark.asyncio
async def test_nothing_fires_over_a_busy_turn(tmp_path: Path) -> None:
    """Due while the robot answers the user: it waits for the turn to end, then fires."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    busy = threading.Event()
    busy.set()
    alarm_clock._busy = busy.is_set
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await asyncio.sleep(0.1)
    assert announcer.said == []
    busy.clear()
    await _settle(alarm_clock)
    assert announcer.said == ["Reminder: stretch."]


@pytest.mark.asyncio
async def test_a_turn_that_never_ends_holds_it_up_only_so_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wait for quiet is bounded: past IDLE_WAIT_S it is said anyway."""
    monkeypatch.setattr(alarms_module, "IDLE_WAIT_S", 0.05)
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock._busy = lambda: True
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert announcer.said == ["Reminder: stretch."]


@pytest.mark.asyncio
async def test_due_items_fire_one_at_a_time_in_order(tmp_path: Path) -> None:
    """Two reminders due together are said one after the other, the earlier first."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock.add_reminder(_local("2026-12-29 07:01"), "second")
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "first")
    wall.set("2026-12-29 07:01")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert announcer.said == ["Reminder: first.", "Reminder: second."]


@pytest.mark.asyncio
async def test_an_alarm_counts_as_interaction_while_it_fires(tmp_path: Path) -> None:
    """From due to the end of its ringing, last_active_at is now: the idle routine neither fidgets nor dozes off."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    assert alarm_clock.last_active_at() == float("-inf")
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _until(lambda: len(announcer.said) >= 2)
    first = alarm_clock.last_active_at()
    await asyncio.sleep(0.02)
    assert alarm_clock.last_active_at() > first  # still now, between rounds too
    alarm_clock.stop()
    await _settle(alarm_clock)
    ended = alarm_clock.last_active_at()
    await asyncio.sleep(0.02)
    assert alarm_clock.last_active_at() == ended


@pytest.mark.asyncio
async def test_a_handler_replaced_mid_announcement_hands_it_on(tmp_path: Path) -> None:
    """The handler that was to speak gave up (it was replaced): the one in charge now says it."""
    alarm_clock, wall, _announcer = _clock(tmp_path)
    new = _Announcer()

    async def replaced(text: str, still_wanted: Any, *, chime: bool = False) -> bool:
        alarm_clock.set_announcer(new)
        return False

    alarm_clock.set_announcer(replaced)
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert new.said == ["Reminder: stretch."]


# --- cancelling ---------------------------------------------------------------------------------------------------


def test_find_by_id_label_or_time(tmp_path: Path) -> None:
    """An id, words of the label or text, or the time it goes off name an entry."""
    alarm_clock, _wall, _announcer = _clock(tmp_path)
    gym = alarm_clock.add_alarm(_local("2026-12-30 07:00"), "Gym", (7, 0), WORKDAYS)
    mum = alarm_clock.add_reminder(_local("2026-12-29 18:30"), "call mum")
    assert alarm_clock.find("a1") == [gym]
    assert alarm_clock.find("gym") == [gym]
    assert alarm_clock.find("MUM") == [mum]
    assert alarm_clock.find("07:00") == [gym]
    assert alarm_clock.find("6:30pm") == [mum]
    assert alarm_clock.find("7am alarm") == [gym]
    assert alarm_clock.find("dentist") == [] and alarm_clock.find("") == []


@pytest.mark.asyncio
async def test_cancelling_stops_a_ringing_alarm_and_its_future_rings(tmp_path: Path) -> None:
    """A repeating alarm cancelled while it rings stops now and is gone for good, from the file too."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm = alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0), EVERY_DAY)
    assert isinstance(alarm, Entry)
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _until(lambda: len(announcer.said) >= 1)
    alarm_clock.cancel([alarm])
    await _settle(alarm_clock)
    assert alarm_clock.entries() == [] and _stored(tmp_path)["entries"] == []
    assert alarm_clock.snooze(9) == "no alarm is ringing"  # cancelled is cancelled


@pytest.mark.asyncio
async def test_a_reminder_cancelled_while_it_waits_its_turn_is_not_said(tmp_path: Path) -> None:
    """Due during a busy turn, then cancelled: it is never said."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    busy = threading.Event()
    busy.set()
    alarm_clock._busy = busy.is_set
    reminder = alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    assert isinstance(reminder, Entry)
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await asyncio.sleep(0.02)
    alarm_clock.cancel([reminder])
    busy.clear()
    await _settle(alarm_clock)
    assert announcer.said == []


# --- missed -------------------------------------------------------------------------------------------------------


def _file_with(tmp_path: Path, *entries: dict[str, Any]) -> Path:
    path = tmp_path / "alarms.json"
    path.write_text(json.dumps({"version": 1, "next_id": 9, "entries": list(entries)}), encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_missed_while_down_recently_is_said_late_and_older_is_dropped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """At start: a reminder 30 minutes late is said, as missed; one 2 hours late is dropped with a log line."""
    path = _file_with(
        tmp_path,
        {"id": "r1", "kind": "reminder", "text": "call mum", "due": _local("2026-12-29 07:30").isoformat()},
        {"id": "r2", "kind": "reminder", "text": "old news", "due": _local("2026-12-29 06:00").isoformat()},
        {"id": "r3", "kind": "reminder", "text": "later", "due": _local("2026-12-29 09:00").isoformat()},
    )
    wall = _Clock("2026-12-29 08:00")
    alarm_clock = AlarmClock(path, now=wall)
    announcer = _Announcer()
    alarm_clock.set_announcer(announcer)
    with caplog.at_level(logging.INFO):
        alarm_clock._catch_up()
        await _settle(alarm_clock)
    assert len(announcer.said) == 1
    assert "call mum" in announcer.said[0] and "missed" in announcer.said[0] and "today at 07:30" in announcer.said[0]
    assert "Dropping reminder r2 (old news)" in caplog.text
    assert [entry.id for entry in alarm_clock.entries()] == ["r3"]
    assert [entry["id"] for entry in _stored(tmp_path)["entries"]] == ["r3"]


@pytest.mark.asyncio
async def test_a_one_off_alarm_missed_while_down_is_said_once_not_rung(tmp_path: Path) -> None:
    """An alarm 10 minutes late at start is announced once as missed: it does not ring for a minute."""
    path = _file_with(
        tmp_path, {"id": "a1", "kind": "alarm", "text": "", "due": _local("2026-12-29 07:00").isoformat()}
    )
    alarm_clock = AlarmClock(path, now=_Clock("2026-12-29 07:10"))
    announcer = _Announcer()
    alarm_clock.set_announcer(announcer)
    alarm_clock._catch_up()
    await _settle(alarm_clock)
    assert len(announcer.said) == 1 and "missed" in announcer.said[0] and announcer.chimed == [True]
    assert alarm_clock.entries() == []


@pytest.mark.asyncio
async def test_a_repeating_alarm_missed_while_down_just_takes_its_next_ring(tmp_path: Path) -> None:
    """At start, a daily alarm that came due while the app was down is not rung late: its next ring is tomorrow."""
    path = _file_with(
        tmp_path,
        {
            "id": "a1",
            "kind": "alarm",
            "text": "",
            "due": _local("2026-12-29 07:00").isoformat(),
            "clock": "07:00",
            "days": list(EVERY_DAY),
            "snoozed_until": _local("2026-12-29 07:09").isoformat(),
        },
    )
    alarm_clock = AlarmClock(path, now=_Clock("2026-12-29 07:20"))
    announcer = _Announcer()
    alarm_clock.set_announcer(announcer)
    alarm_clock._catch_up()
    await asyncio.sleep(0.02)
    assert announcer.said == [] and alarm_clock._firing == set()
    entry = alarm_clock.entries()[0]
    assert entry.due == _local("2026-12-30 07:00") and entry.snoozed_until is None


@pytest.mark.asyncio
async def test_a_repeating_alarm_follows_a_new_time_zone_after_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Moved to another zone between runs: the 07:00 alarm rings at 07:00 there."""
    first, wall, _announcer = _clock(tmp_path)
    first.add_alarm(_local("2026-12-29 07:00"), "", (7, 0), EVERY_DAY)
    await first.saved()
    monkeypatch.setenv("TZ", "Europe/Paris")
    second = AlarmClock(tmp_path / "alarms.json", now=wall)
    second._catch_up()
    paris = ZoneInfo("Europe/Paris")
    due = second.entries()[0].due
    assert due is not None and due.astimezone(paris).strftime("%H:%M") == "07:00"


@pytest.mark.asyncio
async def test_a_clock_jump_far_past_an_item_does_not_fire_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The wall clock leaps hours ahead while running: what fell more than the grace period behind is dropped."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    daily = alarm_clock.add_alarm(_local("2026-12-29 07:30"), "", (7, 30), EVERY_DAY)
    assert isinstance(daily, Entry)
    wall.set("2026-12-29 12:00")
    with caplog.at_level(logging.WARNING):
        alarm_clock._fire_due(wall.now)
    await asyncio.sleep(0.02)
    assert announcer.said == [] and alarm_clock._firing == set()
    assert "too long ago" in caplog.text
    assert alarm_clock.entries() == [daily] and daily.due == _local("2026-12-30 07:30")


@pytest.mark.asyncio
async def test_an_item_held_up_a_few_minutes_is_said_as_late(tmp_path: Path) -> None:
    """Fired over two minutes after its time (the app stalled), a reminder says it is late; on time, it does not."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:05")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert "missed" in announcer.said[0]


def test_a_clock_set_back_reschedules_repeating_alarms_only(tmp_path: Path) -> None:
    """The clock goes back a day: the daily alarm's next ring is recomputed from the new time; a one-off keeps its."""
    alarm_clock, wall, _announcer = _clock(tmp_path, "2026-12-30 08:00")
    daily = alarm_clock.add_alarm(_local("2026-12-31 07:00"), "", (7, 0), EVERY_DAY)
    once = alarm_clock.add_reminder(_local("2026-12-31 09:00"), "x")
    assert isinstance(daily, Entry) and isinstance(once, Entry)
    wall.set("2026-12-29 06:00")
    alarm_clock._clock_set_back(wall.now, 26 * 3600)
    assert daily.due == _local("2026-12-29 07:00")
    assert once.due == _local("2026-12-31 09:00")


@pytest.mark.asyncio
async def test_the_scheduler_catches_up_then_fires_on_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run(): what was missed is said at once, then what comes due is fired as the clock reaches it."""
    monkeypatch.setattr(alarms_module, "TICK_S", 0.01)
    path = _file_with(
        tmp_path,
        {"id": "r1", "kind": "reminder", "text": "missed one", "due": _local("2026-12-29 07:50").isoformat()},
        {"id": "r2", "kind": "reminder", "text": "next one", "due": _local("2026-12-29 08:01").isoformat()},
    )
    wall = _Clock("2026-12-29 08:00")
    alarm_clock = AlarmClock(path, now=wall)
    announcer = _Announcer()
    alarm_clock.set_announcer(announcer)
    task = asyncio.create_task(alarm_clock.run(lambda: False))
    await _until(lambda: len(announcer.said) == 1)
    assert "missed one" in announcer.said[0]
    wall.set("2026-12-29 08:01")
    await _until(lambda: len(announcer.said) == 2)
    assert announcer.said[1] == "Reminder: next one."
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_the_clock_rings_its_own_chime_every_round_even_with_no_backend(tmp_path: Path) -> None:
    """With the backend down the announcement waits for a session: the chime still rings every round."""
    alarm_clock, wall, _announcer = _clock(tmp_path)
    chimes: list[float] = []
    waiting: list[bool] = []

    async def chime() -> float:
        chimes.append(asyncio.get_running_loop().time())
        return 1.2

    async def no_session(text: str, still_wanted: Any, *, chime: bool = False) -> bool:
        waiting.append(chime)
        while still_wanted():
            await asyncio.sleep(0.005)
        return False

    alarm_clock._chime = chime
    alarm_clock.set_announcer(no_session)
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _until(lambda: len(chimes) >= 3)
    assert waiting == [False]  # one announcement asked for, still waiting; the clock chimes, not the announcer
    alarm_clock.stop()
    await _settle(alarm_clock)
    await asyncio.sleep(0.02)
    assert alarm_clock._announcing == set()  # the waiting announcement gave up with the ring


@pytest.mark.asyncio
async def test_a_reminder_chimes_through_the_clock_when_it_has_one(tmp_path: Path) -> None:
    """With the stream's chime, a reminder chimes first and the announcer does not chime again."""
    events: list[Any] = []
    alarm_clock, wall, _announcer = _clock(tmp_path)
    announcer = _Announcer(events)
    alarm_clock.set_announcer(announcer)

    async def chime() -> float:
        events.append(("chime",))
        return 1.2

    alarm_clock._chime = chime
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert events == [("chime",), ("said", "Reminder: stretch.")] and announcer.chimed == [False]


@pytest.mark.asyncio
async def test_a_grace_of_zero_still_fires_on_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REMINDER_MISSED_GRACE_MIN=0 only stops late announcements at start: a reminder a second late is said."""
    monkeypatch.setattr(config, "REMINDER_MISSED_GRACE_MIN", 0.0)
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00:01")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert announcer.said == ["Reminder: stretch."]


# --- the app stopping ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_alarm_due_during_shutdown_neither_wakes_nor_moves_the_robot(tmp_path: Path) -> None:
    """Closed as the app stops: an alarm due afterwards does not fire, so the napping robot stays down."""
    nap = MagicMock()
    nap.napping = True
    alarm_clock, wall, announcer = _clock(tmp_path, nap=nap)
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    alarm_clock.close()
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await asyncio.sleep(0.02)
    assert announcer.said == [] and alarm_clock.ringing() is None
    nap.wake.assert_not_called()
    nap.nap.assert_not_called()


@pytest.mark.asyncio
async def test_closing_while_an_alarm_waits_for_quiet_keeps_the_robot_down(tmp_path: Path) -> None:
    """Due during a turn, then the app stops: it gives up without waking the robot."""
    nap = MagicMock()
    nap.napping = True
    alarm_clock, wall, announcer = _clock(tmp_path, nap=nap)
    alarm_clock._busy = lambda: True
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await asyncio.sleep(0.02)
    alarm_clock.close()
    await _settle(alarm_clock)
    assert announcer.said == [] and alarm_clock.ringing() is None
    nap.wake.assert_not_called()


@pytest.mark.asyncio
async def test_closing_from_another_thread_stops_a_ring_at_once(tmp_path: Path) -> None:
    """The app's stop paths run on other threads: the ring under way ends, with no more rounds."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    task = asyncio.create_task(alarm_clock.run(lambda: False))
    try:
        wall.set("2026-12-29 07:00")
        alarm_clock._fire_due(wall.now)
        await _until(lambda: len(announcer.said) >= 1)
        await asyncio.to_thread(alarm_clock.close)
        await asyncio.wait_for(_settle(alarm_clock), 1.0)
        rounds = len(announcer.said)
        await asyncio.sleep(0.15)
        assert len(announcer.said) == rounds and alarm_clock.ringing() is None
    finally:
        task.cancel()


# --- nothing lost -------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_one_off_stays_in_the_file_until_it_has_been_said(tmp_path: Path) -> None:
    """Gone off but held up by a turn: still in the file, marked firing; removed once said."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    busy = threading.Event()
    busy.set()
    alarm_clock._busy = busy.is_set
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await alarm_clock.saved()
    stored = _stored(tmp_path)["entries"]
    assert [(entry["id"], entry["firing"]) for entry in stored] == [("r1", _local("2026-12-29 07:00").isoformat())]
    assert alarm_clock.describe(alarm_clock.entries()[0])["status"] == "going off now"
    busy.clear()
    await _settle(alarm_clock)
    assert announcer.said == ["Reminder: stretch."]
    assert alarm_clock.entries() == [] and _stored(tmp_path)["entries"] == []


@pytest.mark.asyncio
async def test_a_reminder_not_said_is_said_once_later_as_missed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backend was down: the reminder is kept, then said once, as missed, on a later check."""
    monkeypatch.setattr(alarms_module, "RETRY_S", 0.05)
    alarm_clock, wall, announcer = _clock(tmp_path)
    announcer.result = False
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert [entry.id for entry in alarm_clock.entries()] == ["r1"] and _stored(tmp_path)["entries"][0]["firing"]
    alarm_clock._fire_due(wall.now)
    assert alarm_clock._firing == set()  # not before its retry is due
    announcer.result = True
    await asyncio.sleep(0.06)
    wall.set("2026-12-29 07:05")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert announcer.said[0] == "Reminder: stretch."
    assert len(announcer.said) == 2 and "missed" in announcer.said[1] and "stretch" in announcer.said[1]
    assert alarm_clock.entries() == [] and _stored(tmp_path)["entries"] == []
    await asyncio.sleep(0.06)
    alarm_clock._fire_due(wall.now)
    assert alarm_clock._firing == set()


@pytest.mark.asyncio
async def test_an_alarm_never_announced_is_said_as_missed_and_not_rung_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rang to the end with the backend down: said once later, as missed; it does not ring a second time."""
    monkeypatch.setattr(alarms_module, "RETRY_S", 0.05)
    monkeypatch.setattr(config, "ALARM_RING_MAX_S", 0.1)
    chimes: list[float] = []

    async def chime() -> float:
        chimes.append(1.2)
        return 1.2

    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock._chime = chime
    announcer.result = False
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    rung = len(chimes)
    assert rung >= 1 and [entry.id for entry in alarm_clock.entries()] == ["a1"]
    announcer.said.clear()
    announcer.result = True
    await asyncio.sleep(0.06)
    wall.set("2026-12-29 07:03")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert len(announcer.said) == 1 and "missed" in announcer.said[0] and alarm_clock.ringing() is None
    assert len(chimes) == rung + 1  # the one chime before it is said: no ring
    assert alarm_clock.entries() == []


@pytest.mark.asyncio
async def test_a_one_off_firing_when_the_app_stopped_is_said_once_at_the_next_start(tmp_path: Path) -> None:
    """The app stopped as it went off: at the next start it is said once, as missed; one too old is dropped."""
    went_off = _local("2026-12-29 07:00").isoformat()
    path = _file_with(
        tmp_path,
        {"id": "a1", "kind": "alarm", "text": "", "due": None, "firing": went_off},
        {"id": "r2", "kind": "reminder", "text": "old", "due": None, "firing": _local("2026-12-29 05:00").isoformat()},
    )
    alarm_clock = AlarmClock(path, now=_Clock("2026-12-29 07:20"))
    announcer = _Announcer()
    alarm_clock.set_announcer(announcer)
    alarm_clock._catch_up()
    await _settle(alarm_clock)
    assert len(announcer.said) == 1 and "missed" in announcer.said[0] and "07:00" in announcer.said[0]
    assert alarm_clock.ringing() is None and alarm_clock.entries() == [] and _stored(tmp_path)["entries"] == []


@pytest.mark.asyncio
async def test_closing_mid_ring_keeps_a_one_off_for_the_next_start(tmp_path: Path) -> None:
    """The app stops while a one-off rings: it stays in the file, firing, to be said as missed next time."""
    alarm_clock, wall, announcer = _clock(tmp_path)
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _until(lambda: alarm_clock.ringing() is not None)
    alarm_clock.close()
    await _settle(alarm_clock)
    assert _stored(tmp_path)["entries"][0]["firing"] == _local("2026-12-29 07:00").isoformat()


@pytest.mark.asyncio
async def test_snoozing_a_one_off_that_was_not_announced_is_not_said_as_missed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Snoozed after its chime alone: the user heard it, so it rings again at the snooze and is not said as missed."""
    monkeypatch.setattr(alarms_module, "RETRY_S", 0.0)
    monkeypatch.setattr(config, "ALARM_RING_MAX_S", 0.1)
    alarm_clock, wall, announcer = _clock(tmp_path)
    announcer.result = False
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    snoozed = alarm_clock.snooze(9)
    assert isinstance(snoozed, Entry) and snoozed.firing is None
    alarm_clock._fire_due(wall.now)
    assert alarm_clock._firing == set()


# --- naps ---------------------------------------------------------------------------------------------------------


class _Nap:
    """A NapController: tells its listeners when a nap is asked for, and counts the wakes."""

    def __init__(self) -> None:
        """Start awake."""
        self.napping = False
        self.wakes = 0
        self.listeners: list[Any] = []

    def on_nap(self, callback: Any) -> None:
        """Call ``callback`` when a nap is asked for."""
        self.listeners.append(callback)

    def nap(self) -> dict[str, Any]:
        """Lie down."""
        for callback in self.listeners:
            callback()
        self.napping = True
        return {"status": "napping"}

    def wake(self) -> dict[str, Any]:
        """Get up."""
        self.wakes += 1
        self.napping = False
        return {"status": "awake"}


@pytest.mark.asyncio
async def test_a_nap_stops_a_ringing_alarm(tmp_path: Path) -> None:
    """Told to nap while the alarm rings (on the nap's own thread): the ring stops and the robot stays down."""
    nap = _Nap()
    alarm_clock, wall, announcer = _clock(tmp_path, nap=nap)
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _until(lambda: len(announcer.said) >= 1)
    await asyncio.to_thread(nap.nap)
    await asyncio.wait_for(_settle(alarm_clock), 1.0)
    rounds = len(announcer.said)
    await asyncio.sleep(0.15)
    assert len(announcer.said) == rounds and alarm_clock.ringing() is None
    assert nap.napping and nap.wakes == 0
    assert alarm_clock.entries() == []  # heard: a one-off is done


@pytest.mark.asyncio
async def test_a_nap_while_an_alarm_waits_for_quiet_keeps_the_robot_down(tmp_path: Path) -> None:
    """Due during the turn that asks for a nap: it does not ring, nor get the robot back up."""
    nap = _Nap()
    alarm_clock, wall, announcer = _clock(tmp_path, nap=nap)
    busy = threading.Event()
    busy.set()
    alarm_clock._busy = busy.is_set
    alarm_clock.add_alarm(_local("2026-12-29 07:00"), "", (7, 0))
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await asyncio.sleep(0.02)
    await asyncio.to_thread(nap.nap)
    busy.clear()
    await _settle(alarm_clock)
    assert announcer.said == [] and nap.napping and nap.wakes == 0


# --- a clock not set yet ------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nothing_is_caught_up_until_the_clock_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Started on a stale clock: nothing fires and nothing is dropped as missed until network time sets it."""
    monkeypatch.setattr(alarms_module, "SYNC_CHECK_S", 0.01)
    synced = threading.Event()
    monkeypatch.setattr(alarms_module, "clock_looks_synced", lambda now, kept: synced.is_set())
    path = _file_with(
        tmp_path, {"id": "r1", "kind": "reminder", "text": "call mum", "due": _local("2026-12-29 07:30").isoformat()}
    )
    wall = _Clock("2024-01-01 00:00")  # stale: before the reminder, so it would not even look missed
    alarm_clock = AlarmClock(path, now=wall)
    announcer = _Announcer()
    alarm_clock.set_announcer(announcer)
    with caplog.at_level(logging.INFO):
        task = asyncio.create_task(alarm_clock.run(lambda: False))
        try:
            await _until(lambda: alarm_clock.clock_not_set() is not None)
            assert "not set yet" in caplog.text
            await asyncio.sleep(0.05)
            assert announcer.said == [] and [entry.id for entry in alarm_clock.entries()] == ["r1"]
            wall.set("2026-12-29 08:00")
            synced.set()
            await _until(lambda: len(announcer.said) == 1)
            assert "missed" in announcer.said[0] and alarm_clock.clock_not_set() is None
            assert "The clock is set now" in caplog.text
        finally:
            task.cancel()


@pytest.mark.asyncio
async def test_a_clock_never_set_is_gone_by_after_a_while(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No network time at all: past SYNC_WAIT_MAX_S, the alarms go by the clock as it is, with a warning."""
    monkeypatch.setattr(alarms_module, "SYNC_CHECK_S", 0.01)
    monkeypatch.setattr(alarms_module, "SYNC_WAIT_MAX_S", 0.05)
    monkeypatch.setattr(alarms_module, "clock_looks_synced", lambda now, kept: False)
    alarm_clock, _wall, _announcer = _clock(tmp_path)
    task = asyncio.create_task(alarm_clock.run(lambda: False))
    try:
        await _until(lambda: "still not set" in caplog.text)
        assert alarm_clock.clock_not_set() is None
    finally:
        task.cancel()


def test_the_clock_is_set_by_network_time_or_else_plausible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The timesync flag file, then timedatectl, then (neither to ask) a year and the alarms file's age."""
    check = clock_looks_synced  # imported before the fixture replaced the module's
    now = _local("2026-12-29 08:00")
    flag = tmp_path / "synchronized"
    monkeypatch.setattr(alarms_module, "SYNCED_FLAG", flag)
    answers: list[bool | None] = []
    monkeypatch.setattr(alarms_module, "_ntp_synchronized", lambda: answers[0])
    flag.touch()
    answers.append(False)
    assert check(now, None)
    flag.unlink()
    assert not check(now, None)
    answers[0] = True
    assert check(now, None)
    answers[0] = None
    assert check(now, None)
    assert not check(_local("2000-01-01 00:00"), None)
    kept = tmp_path / "alarms.json"
    kept.write_text("{}", encoding="utf-8")
    written = kept.stat().st_mtime
    assert check(datetime.fromtimestamp(written + 60, UTC), kept)
    assert not check(datetime.fromtimestamp(written - 3600, UTC), kept)  # older than its own file: stale


@pytest.mark.parametrize(
    ("which", "code", "out", "expected"),
    [
        (None, 0, "", None),
        ("/usr/bin/timedatectl", 0, "yes\n", True),
        ("/usr/bin/timedatectl", 0, "no\n", False),
        ("/usr/bin/timedatectl", 1, "", None),
        ("/usr/bin/timedatectl", 0, "maybe\n", None),
    ],
)
def test_timedatectl_is_read(
    monkeypatch: pytest.MonkeyPatch, which: str | None, code: int, out: str, expected: bool | None
) -> None:
    """Its NTPSynchronized answer: yes, no, or nothing to go by."""
    monkeypatch.setattr(alarms_module.shutil, "which", lambda name: which)
    monkeypatch.setattr(
        alarms_module.subprocess, "run", MagicMock(return_value=MagicMock(returncode=code, stdout=out))
    )
    assert alarms_module._ntp_synchronized() is expected


@pytest.mark.asyncio
async def test_a_retry_neither_wakes_nor_chimes_until_it_can_speak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backend down: the robot gets up and chimes once; napped again, retries stay silent until a session is up."""
    monkeypatch.setattr(alarms_module, "RETRY_S", 0.0)
    nap = _Nap()
    nap.napping = True
    chimes: list[float] = []

    async def chime() -> float:
        chimes.append(1.2)
        return 1.2

    alarm_clock, wall, announcer = _clock(tmp_path, nap=nap)
    session_up = False
    alarm_clock.set_announcer(announcer, ready=lambda: session_up)
    alarm_clock._chime = chime
    announcer.result = False
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert (nap.wakes, len(chimes), len(announcer.said)) == (1, 1, 1)  # the first attempt: up, chime, tried

    nap.nap()  # the user puts the robot down for a nap
    for minute in range(1, 4):  # retries while the backend is still down
        wall.set(f"2026-12-29 07:0{minute}")
        alarm_clock._fire_due(wall.now)
        await _settle(alarm_clock)
    assert (nap.wakes, len(chimes), len(announcer.said)) == (1, 1, 1)  # silent: no wake, no chime, nothing said
    assert [entry.id for entry in alarm_clock.entries()] == ["r1"]

    session_up, announcer.result = True, True
    wall.set("2026-12-29 07:05")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    assert nap.napping and nap.wakes == 1  # said lying down: a retry never gets the robot up
    assert len(chimes) == 2 and len(announcer.said) == 2 and "missed" in announcer.said[1]
    assert alarm_clock.entries() == []


@pytest.mark.asyncio
async def test_closing_while_the_robot_gets_up_rings_and_says_nothing(tmp_path: Path) -> None:
    """The app begins stopping during the wake-up move: no chime and no announcement follow it."""
    chimes: list[float] = []

    async def chime() -> float:
        chimes.append(1.2)
        return 1.2

    nap = MagicMock()
    nap.napping = True
    alarm_clock, wall, announcer = _clock(tmp_path, nap=nap)
    alarm_clock._chime = chime
    nap.wake.side_effect = lambda: alarm_clock.close() or {"status": "awake"}
    alarm_clock.add_reminder(_local("2026-12-29 07:00"), "stretch")
    wall.set("2026-12-29 07:00")
    alarm_clock._fire_due(wall.now)
    await _settle(alarm_clock)
    nap.wake.assert_called_once()
    assert chimes == [] and announcer.said == []
    assert _stored(tmp_path)["entries"][0]["firing"]  # kept: said as missed at the next start
