import logging
from typing import Any, Dict
from datetime import timedelta

from reachy_mini_conversation_app.alarms import (
    MAX_TEXT_CHARS,
    am_or_pm,
    local_zone,
    after_delay,
    local_clock,
    parse_delay,
    parse_repeat,
    resolve_time,
    next_occurrence,
    passed_just_now,
)
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class SetAlarm(Tool):
    """Set an alarm that rings out loud at a time of day, once or on repeat, or once after a delay."""

    name = "set_alarm"
    description = (
        "Set an alarm, e.g. 'wake me at 7 tomorrow', 'an alarm at 6:30 on weekdays' or 'an alarm in 20 minutes'. "
        "When it goes off you chime and tell the user, again every few seconds for up to a minute, until they say "
        "stop (stop_alarm) or snooze (snooze_alarm); you get up from a nap for it. Alarms are kept when the app "
        "restarts. Give either a time or a delay, not both. For 'in N minutes/hours' or 'N minutes from now', give "
        "in_minutes and/or in_hours; never work out a clock time for it yourself. A time is 24-hour HH:MM local "
        "time, with the day it falls on (today, tomorrow, a weekday or a YYYY-MM-DD date); without a day it is the "
        "next time that hour comes round. Or give a local date and time, YYYY-MM-DDTHH:MM. If the result says it "
        "needs confirmation, nothing is set: ask the user first. For a reminder of something to do, use "
        "set_reminder instead."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "time": {
                "type": "string",
                "description": (
                    "Local time, 24-hour HH:MM like '07:00' or '18:30'; or a date and time, '2027-01-31T07:00'. "
                    "Leave out when giving in_minutes or in_hours."
                ),
            },
            "day": {
                "type": "string",
                "description": (
                    "The day of an HH:MM time: 'today', 'tomorrow', a weekday like 'friday', or 'YYYY-MM-DD'. "
                    "With repeat, optional: a repeating alarm starts on the first of its days from then on."
                ),
            },
            "in_minutes": {
                "type": "number",
                "minimum": 0,
                "description": "Ring once after this many minutes, for 'in 10 minutes' or '10 minutes from now'.",
            },
            "in_hours": {"type": "number", "minimum": 0, "description": "Ring once after this many hours (adds up)."},
            "label": {"type": "string", "description": "What the alarm is for, e.g. 'gym'. Optional."},
            "repeat": {
                "type": "string",
                "description": (
                    "'none' (default), 'daily', 'weekdays', 'weekends', or days like 'mon,wed,fri'. "
                    "With a time only, not with in_minutes or in_hours."
                ),
            },
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Set the alarm."""
        time_text = str(kwargs.get("time") or "").strip()
        day = str(kwargs.get("day") or "") or None
        label = str(kwargs.get("label") or "").strip()[:MAX_TEXT_CHARS]
        logger.info(
            "Tool call: set_alarm time=%s day=%s in_minutes=%s in_hours=%s repeat=%s label=%s",
            time_text,
            day,
            kwargs.get("in_minutes"),
            kwargs.get("in_hours"),
            kwargs.get("repeat"),
            label,
        )
        if deps.alarms is None:
            return {"error": "alarms are turned off in this runtime"}
        try:
            delay_s = parse_delay(kwargs.get("in_minutes"), kwargs.get("in_hours"))
            days = parse_repeat(kwargs.get("repeat"))
        except ValueError as e:
            return {"error": str(e)}
        if delay_s is not None and time_text:
            return {"error": "give either a time or a delay, not both"}
        if delay_s is not None and days:
            return {"error": "an alarm after a delay rings once; for a repeating alarm give a time instead"}
        if delay_s is None and not time_text:
            return {"error": "give a time (HH:MM, with a day) or a delay (in_minutes, in_hours)"}
        not_set = deps.alarms.clock_not_set()
        if not_set is not None:
            return {"error": not_set}
        now = deps.alarms.now()
        zone = local_zone()
        try:
            if delay_s is not None:
                at = after_delay(delay_s, now)
                local = at.astimezone(zone)
                clock = (local.hour, local.minute)
            else:
                at, clock = resolve_time(time_text, day, now, zone)
                if days:
                    # A repeating alarm first rings on the first of its days from the time given on.
                    at = next_occurrence(clock, days, zone, at - timedelta(seconds=1))
                else:
                    reason = passed_just_now(time_text, day, at, now, zone) or am_or_pm(time_text, day, at, now, zone)
                    if reason is not None:
                        return {"status": "needs confirmation", "reason": reason, "now": local_clock(now, zone)}
        except ValueError as e:
            return {"error": str(e)}
        except OverflowError:  # a date at the calendar's end, past resolve_time's own checks
            return {"error": "that date is out of range; give one within the next year"}
        alarm = deps.alarms.add_alarm(at, label, clock, days)
        if isinstance(alarm, str):
            return {"error": alarm}
        return {"status": "alarm set", **deps.alarms.describe(alarm), "now": local_clock(now, zone)}
