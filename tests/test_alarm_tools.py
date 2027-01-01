"""The alarm and reminder tools, their settings, and how the app wires the alarm clock in."""

import time
import asyncio
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from datetime import UTC, datetime
from zoneinfo import ZoneInfo
from unittest.mock import MagicMock

import pytest

import reachy_mini_conversation_app.alarms as alarms_module
import reachy_mini_conversation_app.config as config_mod
from reachy_mini_conversation_app.alarms import WORKDAYS, Entry, AlarmClock
from reachy_mini_conversation_app.config import ALARM_TOOL_NAMES, config
from reachy_mini_conversation_app.console import LocalStream
from reachy_mini_conversation_app.tools.set_alarm import SetAlarm
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies, _read_profile_tool_names
from reachy_mini_conversation_app.tools.stop_alarm import StopAlarm
from reachy_mini_conversation_app.tools.set_reminder import SetReminder
from reachy_mini_conversation_app.tools.snooze_alarm import SnoozeAlarm
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler
from reachy_mini_conversation_app.tools.cancel_alarm_or_reminder import CancelAlarmOrReminder
from reachy_mini_conversation_app.tools.list_alarms_and_reminders import ListAlarmsAndReminders


NEW_YORK = ZoneInfo("America/New_York")


def _local(text: str) -> datetime:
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


class _Wall:
    """A wall clock the test sets."""

    def __init__(self, now: str) -> None:
        """Start at the New York wall time ``now``."""
        self.now = _local(now)

    def __call__(self) -> datetime:
        """Return the time now."""
        return self.now


def _deps(tmp_path: Path, now: str = "2026-12-29 06:00") -> tuple[ToolDependencies, AlarmClock]:
    alarms = AlarmClock(tmp_path / "alarms.json", now=_Wall(now))
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), alarms=alarms), alarms


def _no_alarms() -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())


async def _ring(alarms: AlarmClock, entry: Any) -> None:
    """Make ``entry`` ring now."""
    alarms.set_announcer(_quiet_announcer)
    alarms._start_firing(entry, entry.due, late=False)
    deadline = time.monotonic() + 2.0
    while alarms.ringing() is None:
        assert time.monotonic() < deadline
        await asyncio.sleep(0.005)


async def _quiet_announcer(text: str, still_wanted: Any, *, chime: bool = False) -> bool:
    return bool(still_wanted())


# --- set_alarm ----------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_an_alarm_for_tomorrow(tmp_path: Path) -> None:
    """07:00 tomorrow, with a label: set, described back as the user would say it."""
    deps, alarms = _deps(tmp_path)
    result = await SetAlarm()(deps, time="07:00", day="tomorrow", label="gym")
    assert result == {
        "status": "alarm set",
        "id": "a1",
        "kind": "alarm",
        "label": "gym",
        "when": "tomorrow at 07:00",
        "in": "25 hours",
        "now": "06:00",
    }
    assert alarms.entries()[0].due == _local("2026-12-30 07:00")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("now", "kwargs", "when"),
    [
        ("2026-12-29 08:00", {"repeat": "weekdays"}, "tomorrow at 06:30"),  # Tuesday: Wednesday
        ("2027-01-01 22:00", {"repeat": "weekdays"}, "Monday at 06:30"),  # Friday night: not Saturday
        ("2026-12-28 08:00", {"repeat": "weekends"}, "Saturday at 06:30"),  # Monday: not Tuesday
        ("2026-12-29 08:00", {"repeat": "weekdays", "day": "sunday"}, "Monday at 06:30"),  # from Sunday on
        ("2026-12-29 08:00", {"repeat": "daily", "time": "2027-01-15T06:30"}, "Friday 15 January 2027 at 06:30"),
    ],
)
async def test_set_a_repeating_alarm(tmp_path: Path, now: str, kwargs: dict[str, Any], when: str) -> None:
    """A repeating alarm first rings on the first of its days from the time given on, and says it repeats."""
    deps, alarms = _deps(tmp_path, now)
    result = await SetAlarm()(deps, **{"time": "6:30", **kwargs})
    assert result["when"] == when
    entry = alarms.entries()[0]
    assert entry.days and entry.clock == (6, 30)
    assert entry.due is not None and entry.due.astimezone(NEW_YORK).weekday() in entry.days
    if kwargs["repeat"] == "weekdays":
        assert result["repeats"] == "weekdays" and entry.days == WORKDAYS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"time": "25:00"}, "not a time of day"),
        ({"time": "07:00", "day": "yesterday"}, "not a day"),
        ({"time": "05:00", "day": "today"}, "already passed"),
        ({"time": "07:00", "repeat": "fortnightly"}, "not a weekday"),
        ({"time": "9999-12-31T23:59"}, "more than a year"),
        ({"time": "23:59", "day": "9999-12-31", "repeat": "daily"}, "more than a year"),
        ({}, "give a time"),
        ({"label": "tea"}, "or a delay (in_minutes, in_hours)"),
        ({"time": "07:00", "in_minutes": 5}, "not both"),
        ({"time": "07:00", "in_hours": 0}, "not both"),
        ({"in_minutes": 5, "repeat": "daily"}, "rings once"),
        ({"in_hours": 1, "repeat": "mon,wed"}, "rings once"),
        ({"in_minutes": -5}, "0 or more"),
        ({"in_minutes": True}, "must be a number"),
        ({"in_hours": "two"}, "must be a number"),
        ({"in_minutes": float("inf")}, "must be a number"),
        ({"in_minutes": 0}, "more than 0"),
        ({"in_hours": 24 * 400}, "more than a year"),
    ],
)
async def test_a_bad_alarm_is_refused_with_the_reason(tmp_path: Path, kwargs: dict[str, Any], message: str) -> None:
    """The model hears what was wrong, and nothing is set."""
    deps, alarms = _deps(tmp_path)
    result = await SetAlarm()(deps, **kwargs)
    assert message in result["error"]
    assert alarms.entries() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "due", "when", "in_"),
    [
        ({"in_minutes": 1}, "2026-12-29 13:31", "today at 13:31", "1 minute"),
        ({"in_hours": 1, "in_minutes": 30}, "2026-12-29 15:00", "today at 15:00", "1 hour 30 minutes"),
        ({"in_hours": 11}, "2026-12-30 00:30", "tomorrow at 00:30", "11 hours"),
        ({"in_minutes": 20, "repeat": "none", "label": "tea"}, "2026-12-29 13:50", "today at 13:50", "20 minutes"),
    ],
)
async def test_set_an_alarm_after_a_delay(
    tmp_path: Path, kwargs: dict[str, Any], due: str, when: str, in_: str
) -> None:
    """'In a minute' is a delay from the clock's now, not a clock time the model works out: a one-off alarm."""
    deps, alarms = _deps(tmp_path, "2026-12-29 13:30")
    result = await SetAlarm()(deps, **kwargs)
    assert result["status"] == "alarm set"
    assert (result["when"], result["in"], result["now"]) == (when, in_, "13:30")
    assert "repeats" not in result
    entry = alarms.entries()[0]
    assert entry.due == _local(due) and not entry.repeats and entry.clock is None
    if "label" in kwargs:
        assert result["label"] == "tea"


def test_the_set_tools_take_a_delay_and_say_when_to() -> None:
    """Both tools take in_minutes/in_hours and tell the model to use them for 'from now'; set_alarm's time is optional."""
    assert SetAlarm.parameters_schema["required"] == []
    for tool in (SetAlarm, SetReminder):
        assert {"in_minutes", "in_hours", "time", "day"} <= set(tool.parameters_schema["properties"])
        assert "minutes from now" in tool.description and "never work out a clock time" in tool.description
        assert "needs confirmation" in tool.description


# --- a time of day that has just passed ----------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "extra"), [(SetAlarm, {}), (SetReminder, {"text": "x"})])
@pytest.mark.parametrize(
    ("now", "time_text", "passed"),
    [
        ("2026-12-29 13:30", "13:16", "13:16"),  # the time worked out from a stale idea of now, for "in a minute"
        ("2026-12-29 13:30", "1:16 pm", "13:16"),
        ("2026-12-29 13:30", "13:30", "13:30"),  # this very minute
        ("2026-12-29 13:30", "11:31", "11:31"),  # just under two hours ago
        ("2026-12-29 00:30", "00:10", "00:10"),  # just after midnight
    ],
)
async def test_a_time_that_just_passed_is_checked_not_set(
    tmp_path: Path, tool: Any, extra: dict[str, Any], now: str, time_text: str, passed: str
) -> None:
    """Passed today a little while ago, with no day: not quietly set for tomorrow; the model is told to ask."""
    deps, alarms = _deps(tmp_path, now)
    result = await tool()(deps, time=time_text, **extra)
    clock_now = now[-5:]
    assert result["status"] == "needs confirmation" and result["now"] == clock_now
    assert result["reason"].startswith(f"{passed} already passed today (it is now {clock_now})")
    assert "day 'tomorrow'" in result["reason"] and "in_minutes" in result["reason"]
    assert "error" not in result and alarms.entries() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "extra"), [(SetAlarm, {}), (SetReminder, {"text": "x"})])
async def test_a_time_that_just_passed_is_set_for_tomorrow_once_confirmed(
    tmp_path: Path, tool: Any, extra: dict[str, Any]
) -> None:
    """The user meant tomorrow: the model says so with day 'tomorrow', and it is set."""
    deps, alarms = _deps(tmp_path, "2026-12-29 13:30")
    assert (await tool()(deps, time="13:16", **extra))["status"] == "needs confirmation"
    result = await tool()(deps, time="13:16", day="tomorrow", **extra)
    assert result["status"].endswith(" set") and result["when"] == "tomorrow at 13:16" and result["now"] == "13:30"
    assert [entry.due for entry in alarms.entries()] == [_local("2026-12-30 13:16")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "extra"), [(SetAlarm, {}), (SetReminder, {"text": "x"})])
@pytest.mark.parametrize(
    ("now", "time_text", "passed", "hours"),
    [
        ("2026-12-29 00:05", "23:59", "23:59", 24),  # a minute before midnight, six minutes ago
        ("2026-12-29 00:30", "23:50", "23:50", 23),
        ("2026-12-29 01:30", "11:45 pm", "23:45", 22),  # just under two hours ago
    ],
)
async def test_a_time_that_just_passed_last_night_is_checked_not_set(
    tmp_path: Path, tool: Any, extra: dict[str, Any], now: str, time_text: str, passed: str, hours: int
) -> None:
    """Passed just before midnight, with no day: not quietly set for tonight, a day away; confirmed with 'today'."""
    deps, alarms = _deps(tmp_path, now)
    result = await tool()(deps, time=time_text, **extra)
    clock_now = now[-5:]
    assert result["status"] == "needs confirmation" and result["now"] == clock_now
    assert result["reason"].startswith(f"{passed} already passed last night (it is now {clock_now}")
    assert f"tonight at {passed}, about {hours} hours from now" in result["reason"]
    assert "day 'today'" in result["reason"] and "day 'tomorrow' would be the night after" in result["reason"]
    assert "error" not in result and alarms.entries() == []

    result = await tool()(deps, time=time_text, day="today", **extra)
    assert result["status"].endswith(" set") and result["when"] == f"today at {passed}"
    assert [entry.due for entry in alarms.entries()] == [_local(f"2026-12-29 {passed}")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "extra"), [(SetAlarm, {}), (SetReminder, {"text": "x"})])
@pytest.mark.parametrize(
    ("now", "kwargs", "when"),
    [
        ("2026-12-29 13:30", {"time": "11:30"}, "tomorrow at 11:30"),  # two hours ago or more: tomorrow, as asked
        ("2026-12-29 13:30", {"time": "07:00"}, "tomorrow at 07:00"),
        ("2026-12-29 13:30", {"time": "13:45"}, "today at 13:45"),  # still to come today
        ("2026-12-29 13:30", {"time": "13:16", "day": "tomorrow"}, "tomorrow at 13:16"),  # the day said
        ("2026-12-29 13:30", {"time": "13:16", "day": "wednesday"}, "tomorrow at 13:16"),
        ("2026-12-29 13:30", {"time": "2026-12-30T13:16"}, "tomorrow at 13:16"),  # a date and time
        ("2026-12-29 02:30", {"time": "23:50"}, "today at 23:50"),  # last night, over two hours ago: tonight
        ("2026-12-29 00:05", {"time": "23:59", "day": "today"}, "today at 23:59"),  # tonight, confirmed
        ("2026-12-29 00:05", {"time": "23:59", "day": "tomorrow"}, "tomorrow at 23:59"),  # the night after
    ],
)
async def test_a_time_not_just_passed_is_set_as_before(
    tmp_path: Path, tool: Any, extra: dict[str, Any], now: str, kwargs: dict[str, Any], when: str
) -> None:
    """Long passed, still to come, or with its day or date: set straight away, saying the time now."""
    deps, alarms = _deps(tmp_path, now)
    result = await tool()(deps, **kwargs, **extra)
    assert result["status"].endswith(" set") and result["when"] == when and result["now"] == now[-5:]
    assert len(alarms.entries()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "extra"), [(SetAlarm, {}), (SetReminder, {"text": "x"})])
@pytest.mark.parametrize(
    ("now", "time_text", "readings", "answers"),
    [
        # The pm reading passed a few minutes ago: the 12-hour words for "in a minute", from a stale now.
        (
            "2026-12-29 13:30",
            "1:16",
            "01:16 is tomorrow at 01:16, in 11 hours 46 minutes; "
            "13:16 passed 14 minutes ago (next tomorrow at 13:16). Nothing is set.",
            "call again with '01:16' or '13:16' with day 'tomorrow'.",
        ),
        (
            "2026-12-29 13:30",
            "3:00",
            "03:00 is tomorrow at 03:00, in 13 hours 30 minutes; 15:00 is today at 15:00, in 1 hour 30 minutes.",
            "call again with '03:00' or '15:00'.",
        ),
        (
            "2026-12-29 14:00",
            "7",
            "07:00 is tomorrow at 07:00, in 17 hours; 19:00 is today at 19:00, in 5 hours.",
            "call again with '07:00' or '19:00'.",
        ),
        # The morning reading just passed: "half nine" may well be tonight, so both are named.
        (
            "2026-12-29 10:00",
            "9:30",
            "09:30 passed 30 minutes ago (next tomorrow at 09:30); 21:30 is today at 21:30, in 11 hours 30 minutes.",
            "call again with '09:30' with day 'tomorrow' or '21:30'.",
        ),
    ],
)
async def test_a_single_digit_hour_in_doubt_is_checked_for_am_or_pm(
    tmp_path: Path, tool: Any, extra: dict[str, Any], now: str, time_text: str, readings: str, answers: str
) -> None:
    """'1:16' or '9:30' with no am or pm, where the other half of the day is as likely: both readings are named."""
    deps, alarms = _deps(tmp_path, now)
    result = await tool()(deps, time=time_text, **extra)
    assert result["status"] == "needs confirmation" and result["now"] == now[-5:]
    reason = result["reason"]
    assert reason.startswith(f"{time_text!r} has no am or pm (it is now {now[-5:]}). {readings}")
    assert f"Ask the user whether they meant am or pm, then {answers}" in reason and "in_minutes" in reason
    assert "error" not in result and alarms.entries() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "extra"), [(SetAlarm, {}), (SetReminder, {"text": "x"})])
@pytest.mark.parametrize(
    ("now", "kwargs", "when"),
    [
        # Each answer the reasons above name is set straight away: no check asks again.
        ("2026-12-29 13:30", {"time": "01:16"}, "tomorrow at 01:16"),
        ("2026-12-29 13:30", {"time": "13:16", "day": "tomorrow"}, "tomorrow at 13:16"),
        ("2026-12-29 13:30", {"time": "15:00"}, "today at 15:00"),
        ("2026-12-29 10:00", {"time": "09:30", "day": "tomorrow"}, "tomorrow at 09:30"),
        ("2026-12-29 10:00", {"time": "21:30"}, "today at 21:30"),
        ("2026-12-29 10:00", {"time": "9:30", "day": "tomorrow"}, "tomorrow at 09:30"),  # any day: not checked
    ],
)
async def test_the_answer_to_am_or_pm_is_set_without_asking_again(
    tmp_path: Path, tool: Any, extra: dict[str, Any], now: str, kwargs: dict[str, Any], when: str
) -> None:
    """The 24-hour time, with the day a reading that just passed needs: set, not checked a second time."""
    deps, alarms = _deps(tmp_path, now)
    result = await tool()(deps, **kwargs, **extra)
    assert result["status"].endswith(" set") and result["when"] == when
    assert len(alarms.entries()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "extra"), [(SetAlarm, {}), (SetReminder, {"text": "x"})])
@pytest.mark.parametrize(
    ("now", "kwargs", "when"),
    [
        ("2026-12-29 13:30", {"time": "01:16"}, "tomorrow at 01:16"),  # zero-padded: 24-hour, as the tools ask
        ("2026-12-29 13:30", {"time": "1:16 am"}, "tomorrow at 01:16"),  # am said
        ("2026-12-29 13:30", {"time": "3 pm"}, "today at 15:00"),
        ("2026-12-29 13:30", {"time": "1:16", "day": "tomorrow"}, "tomorrow at 01:16"),  # the day said
        ("2026-12-29 13:30", {"time": "10:30"}, "tomorrow at 10:30"),  # two digits: a 24-hour time
        ("2026-12-29 22:00", {"time": "7:00"}, "tomorrow at 07:00"),  # the morning is the nearer: no doubt
        ("2026-12-29 03:00", {"time": "5:00"}, "today at 05:00"),
    ],
)
async def test_a_time_with_no_doubt_about_am_or_pm_is_set(
    tmp_path: Path, tool: Any, extra: dict[str, Any], now: str, kwargs: dict[str, Any], when: str
) -> None:
    """Zero-padded or two-digit, with am or pm or a day, or the morning nearer: set straight away."""
    deps, alarms = _deps(tmp_path, now)
    result = await tool()(deps, **kwargs, **extra)
    assert result["status"].endswith(" set") and result["when"] == when
    assert len(alarms.entries()) == 1


@pytest.mark.asyncio
async def test_a_repeating_alarm_at_a_time_just_passed_starts_tomorrow(tmp_path: Path) -> None:
    """'Every day at 13:16' said at 13:30 plainly starts tomorrow: nothing to check."""
    deps, alarms = _deps(tmp_path, "2026-12-29 13:30")
    result = await SetAlarm()(deps, time="13:16", repeat="daily")
    assert result["status"] == "alarm set" and result["when"] == "tomorrow at 13:16" and result["now"] == "13:30"
    assert alarms.entries()[0].repeats


@pytest.mark.asyncio
async def test_alarm_tools_without_alarms(tmp_path: Path) -> None:
    """With alarms off, every tool says so."""
    deps = _no_alarms()
    assert "turned off" in (await SetAlarm()(deps, time="07:00"))["error"]
    assert "turned off" in (await SetAlarm()(deps, in_minutes=5))["error"]
    assert "turned off" in (await SetReminder()(deps, text="x", in_minutes=5))["error"]
    assert "turned off" in (await ListAlarmsAndReminders()(deps))["error"]
    assert "turned off" in (await CancelAlarmOrReminder()(deps, which="a1"))["error"]
    assert "turned off" in (await SnoozeAlarm()(deps))["error"]
    assert "turned off" in (await StopAlarm()(deps))["error"]


# --- set_reminder -------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_a_reminder_after_a_delay(tmp_path: Path) -> None:
    """In an hour and a half: hours and minutes add up."""
    deps, alarms = _deps(tmp_path)
    result = await SetReminder()(deps, text="check the oven", in_hours=1, in_minutes=30)
    assert result["status"] == "reminder set" and result["text"] == "check the oven"
    assert result["when"] == "today at 07:30" and result["in"] == "1 hour 30 minutes" and result["now"] == "06:00"
    assert alarms.entries()[0].due == _local("2026-12-29 07:30")


@pytest.mark.asyncio
async def test_set_a_reminder_at_a_time(tmp_path: Path) -> None:
    """At 18:00 on Friday."""
    deps, alarms = _deps(tmp_path)
    result = await SetReminder()(deps, text="call mum", time="18:00", day="friday")
    assert result["when"] == "Friday at 18:00" and result["now"] == "06:00"
    assert alarms.entries()[0].due == _local("2027-01-01 18:00")


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", [SetAlarm, SetReminder])
async def test_an_overflow_is_refused_not_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: Any) -> None:
    """A date the calendar cannot hold, past the checks: an error for the model, nothing set."""

    def overflow(*_args: Any) -> Any:
        raise OverflowError("date value out of range")

    monkeypatch.setattr(f"reachy_mini_conversation_app.tools.{tool.name}.resolve_time", overflow)
    deps, alarms = _deps(tmp_path)
    result = await tool()(deps, text="x", time="07:00")
    assert "out of range" in result["error"] and alarms.entries() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"text": "x"}, "give a time"),
        ({"text": "", "in_minutes": 5}, "say what to remind"),
        ({"text": "x", "time": "18:00", "in_minutes": 5}, "not both"),
        ({"text": "x", "in_minutes": -5}, "0 or more"),
        ({"text": "x", "in_minutes": True}, "must be a number"),
        ({"text": "x", "in_minutes": float("nan")}, "must be a number"),
        ({"text": "x", "in_minutes": 0}, "more than 0"),
        ({"text": "x", "in_hours": 24 * 400}, "more than a year"),
        ({"text": "x", "in_hours": 1e308, "in_minutes": 1e308}, "more than a year"),
        ({"text": "x", "time": "9999-12-31T23:59"}, "more than a year"),
        ({"text": "x", "time": "05:00", "day": "today"}, "already passed"),
    ],
)
async def test_a_bad_reminder_is_refused_with_the_reason(tmp_path: Path, kwargs: dict[str, Any], message: str) -> None:
    """Missing, contradictory or impossible: an error saying why, and nothing set."""
    deps, alarms = _deps(tmp_path)
    result = await SetReminder()(deps, **kwargs)
    assert message in result["error"]
    assert alarms.entries() == []


# --- listing and cancelling ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_list_is_soonest_first_and_shows_what_rings(tmp_path: Path) -> None:
    """Nothing set says so; then alarms and reminders soonest first, with the one ringing apart."""
    deps, alarms = _deps(tmp_path)
    assert (await ListAlarmsAndReminders()(deps))["status"] == "no alarms or reminders set"
    await SetAlarm()(deps, time="07:00", day="tomorrow", repeat="daily")
    await SetReminder()(deps, text="call mum", time="18:00")
    listed = await ListAlarmsAndReminders()(deps)
    assert listed["count"] == 2
    assert [item["id"] for item in listed["alarms_and_reminders"]] == ["r2", "a1"]
    assert listed["alarms_and_reminders"][1]["repeats"] == "every day"
    await _ring(alarms, alarms.entries()[1])
    listed = await ListAlarmsAndReminders()(deps)
    assert listed["ringing"]["status"] == "ringing now"
    alarms.stop()
    await asyncio.gather(*alarms._firing)


@pytest.mark.asyncio
async def test_cancel_by_label_by_time_or_by_id(tmp_path: Path) -> None:
    """One match is cancelled (and off the file); several ask which; none lists what there is."""
    deps, alarms = _deps(tmp_path)
    cancel = CancelAlarmOrReminder()
    assert (await cancel(deps, which="gym"))["status"] == "no alarms or reminders set"
    await SetAlarm()(deps, time="07:00", label="gym")
    await SetAlarm()(deps, time="07:00", day="tomorrow", label="work")
    await SetReminder()(deps, text="call mum", time="18:00")

    nothing = await cancel(deps, which="dentist")
    assert "nothing matches" in nothing["error"] and len(nothing["alarms_and_reminders"]) == 3
    several = await cancel(deps, which="07:00")
    assert "several" in several["error"] and len(several["alarms_and_reminders"]) == 2

    done = await cancel(deps, which="mum")
    assert done["status"] == "cancelled" and done["cancelled"]["id"] == "r3"
    assert (await cancel(deps, which="a2"))["cancelled"]["label"] == "work"
    await deps.alarms.saved()
    assert [entry.id for entry in AlarmClock(tmp_path / "alarms.json").entries()] == ["a1"]


# --- stop and snooze ----------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stop_and_snooze_when_nothing_rings(tmp_path: Path) -> None:
    """With no alarm ringing, both say so, and nothing changes."""
    deps, _alarms = _deps(tmp_path)
    assert await StopAlarm()(deps) == {"status": "no alarm is ringing"}
    assert await SnoozeAlarm()(deps) == {"status": "no alarm is ringing"}


@pytest.mark.asyncio
async def test_stop_a_ringing_repeating_alarm(tmp_path: Path) -> None:
    """Stopped: it goes quiet, and the model hears when it rings next."""
    deps, alarms = _deps(tmp_path)
    await SetAlarm()(deps, time="07:00", repeat="weekdays")
    entry = alarms.entries()[0]
    await _ring(alarms, entry)
    entry.due = _local("2026-12-30 07:00")  # rescheduled as it began to ring
    result = await StopAlarm()(deps)
    assert result == {"status": "stopped", "id": "a1", "next": "tomorrow at 07:00"}
    await asyncio.gather(*alarms._firing)
    assert alarms.ringing() is None


@pytest.mark.asyncio
async def test_snooze_for_the_usual_time_or_as_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without minutes, ALARM_SNOOZE_MIN; with minutes, those, from 1 to 60."""
    monkeypatch.setattr(config, "ALARM_SNOOZE_MIN", 7.0)
    deps, alarms = _deps(tmp_path)
    alarm = alarms.add_alarm(_local("2026-12-29 06:00"), "", (6, 0))
    assert isinstance(alarm, Entry)
    await _ring(alarms, alarm)
    result = await SnoozeAlarm()(deps)
    assert result["status"] == "snoozed" and result["snoozed_until"] == "06:07"
    await asyncio.gather(*alarms._firing)

    assert "from 1 to 60" in (await SnoozeAlarm()(deps, minutes=0.5))["error"]
    assert "from 1 to 60" in (await SnoozeAlarm()(deps, minutes=90))["error"]
    assert "must be a number" in (await SnoozeAlarm()(deps, minutes="five"))["error"]
    assert (await SnoozeAlarm()(deps, minutes=5))["status"] == "no alarm is ringing"  # snoozed already
    again = alarms.add_alarm(_local("2026-12-29 06:01"), "", (6, 1))
    await _ring(alarms, again)
    result = await SnoozeAlarm()(deps, minutes=5)
    assert result["snoozed_until"] == "06:05"


@pytest.mark.asyncio
async def test_a_plain_snooze_leaves_minutes_out_for_the_configured_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model gives minutes only for a number the user said; left out, the setting applies, named in the spec."""
    monkeypatch.setattr(config, "ALARM_SNOOZE_MIN", 9.0)
    spec = SnoozeAlarm().spec()
    assert "only when the user says a number" in spec["description"]
    assert "leave minutes out" in spec["description"] and "Never pick a number" in spec["description"]
    assert spec["description"].endswith("The default is 9 minutes.")
    assert "Only if they said a number" in spec["parameters"]["properties"]["minutes"]["description"]
    assert spec["parameters"]["required"] == []
    monkeypatch.setattr(config, "ALARM_SNOOZE_MIN", 7.5)
    assert SnoozeAlarm().spec()["description"].endswith("The default is 7.5 minutes.")  # read at spec time

    monkeypatch.setattr(config, "ALARM_SNOOZE_MIN", 9.0)
    deps, alarms = _deps(tmp_path)
    alarm = alarms.add_alarm(_local("2026-12-29 06:00"), "", (6, 0))
    assert isinstance(alarm, Entry)
    await _ring(alarms, alarm)
    result = await SnoozeAlarm()(deps)
    assert result["status"] == "snoozed" and result["snoozed_until"] == "06:09"
    await asyncio.gather(*alarms._firing)


# --- settings and wiring ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "raw", "value"),
    [
        ("ALARM_RING_MAX_S", None, 60.0),
        ("ALARM_RING_MAX_S", "120", 120.0),
        ("ALARM_RING_MAX_S", "2", 10.0),  # at least one round
        ("ALARM_SNOOZE_MIN", None, 9.0),
        ("ALARM_SNOOZE_MIN", "0.1", 1.0),
        ("ALARM_SNOOZE_MIN", "90", 60.0),  # snooze_alarm's longest
        ("REMINDER_MISSED_GRACE_MIN", None, 60.0),
        ("REMINDER_MISSED_GRACE_MIN", "0", 0.0),
        ("ALARMS_ENABLED", None, True),
        ("ALARMS_ENABLED", "false", False),
    ],
)
def test_alarm_settings(monkeypatch: pytest.MonkeyPatch, name: str, raw: str | None, value: object) -> None:
    """Defaults, floors and switches of the alarm settings."""
    if raw is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw)
    config_mod.refresh_runtime_config_from_env()
    try:
        assert getattr(config, name) == value
    finally:
        monkeypatch.delenv(name, raising=False)
        config_mod.refresh_runtime_config_from_env()


@pytest.fixture
def instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use the bundled profiles and an empty instance directory."""
    monkeypatch.setattr(config, "PROFILES_DIRECTORY", config_mod.DEFAULT_PROFILES_DIRECTORY)
    monkeypatch.setattr(config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config, "AUTOLOAD_EXTERNAL_TOOLS", False)
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", None)
    return tmp_path


@pytest.mark.parametrize("enabled", [True, False])
def test_the_default_profile_offers_the_alarm_tools_while_alarms_are_on(
    instance: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    """All six are in the default profile; ALARMS_ENABLED=false takes them away, whatever a profile lists."""
    monkeypatch.setattr(config, "ALARMS_ENABLED", enabled)
    names = _read_profile_tool_names(instance)
    for tool in ALARM_TOOL_NAMES:
        assert (tool in names) is enabled, tool
    assert ("set_alarm" in config_mod.disabled_tool_names()) is not enabled
    assert "set_timer" in names and "play_sound" in names


def test_the_tool_names_match_the_tools() -> None:
    """The names switched off together are the tools' own names."""
    tools = (SetAlarm, SetReminder, ListAlarmsAndReminders, CancelAlarmOrReminder, SnoozeAlarm, StopAlarm)
    assert tuple(tool.name for tool in tools) == ALARM_TOOL_NAMES


def test_the_handler_announces_the_alarms(tmp_path: Path) -> None:
    """The handler in charge says the alarms, as the timers; a newer one takes over, and the old one knows."""
    alarms = AlarmClock(tmp_path / "alarms.json")
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), alarms=alarms)
    first = HuggingFaceRealtimeHandler(deps)
    assert alarms.announces_with(first.announce) and not first._announcer_replaced()
    second = HuggingFaceRealtimeHandler(deps)
    assert alarms.announces_with(second.announce)
    assert first._announcer_replaced() and not second._announcer_replaced()


def test_the_alarm_clock_knows_when_the_handler_can_speak(tmp_path: Path) -> None:
    """Ready only with a session up, outside an NFC switch and the goodbye, while it still announces."""
    alarms = AlarmClock(tmp_path / "alarms.json")
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), alarms=alarms)
    first = HuggingFaceRealtimeHandler(deps)
    assert not alarms._can_speak()  # no session yet
    first.connection = MagicMock()
    assert alarms._can_speak()
    first._nfc_transition = True
    assert not alarms._can_speak()
    first._nfc_transition = False
    first._finishing_speech = True
    assert not alarms._can_speak()
    first._finishing_speech = False
    HuggingFaceRealtimeHandler(deps)  # a newer handler, no session yet, takes over
    assert not first.can_announce() and not alarms._can_speak()


def test_an_alarm_going_off_counts_as_interaction_for_the_idle_routine(tmp_path: Path) -> None:
    """The stream's last interaction is the alarm's activity when that is later than the conversation's."""
    alarms = MagicMock()
    alarms.last_active_at.return_value = float("-inf")
    handler = MagicMock(last_activity_time=100.0, last_local_speech_at=None)
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), alarms=alarms)
    stream = LocalStream(handler, SimpleNamespace(media=SimpleNamespace(audio=None, backend=None)), tool_deps=deps)
    assert stream.last_interaction_at() == 100.0
    alarms.last_active_at.return_value = 250.0
    assert stream.last_interaction_at() == 250.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "kwargs"),
    [
        (SetAlarm, {"time": "07:00"}),
        (SetAlarm, {"in_minutes": 5}),
        (SetReminder, {"text": "x", "in_minutes": 5}),
        (SetReminder, {"text": "x", "time": "18:00", "day": "today"}),
    ],
)
async def test_nothing_is_set_before_the_clock_is(tmp_path: Path, tool: Any, kwargs: dict[str, Any]) -> None:
    """Just after a start, before network time sets the clock: refused with the reason, nothing set."""
    deps, alarms = _deps(tmp_path)
    alarms._clock_ok = False
    result = await tool()(deps, **kwargs)
    assert "clock is not set yet" in result["error"] and alarms.entries() == []
