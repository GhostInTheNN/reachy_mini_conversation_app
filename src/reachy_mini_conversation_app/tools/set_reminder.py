import logging
from typing import Any, Dict

from reachy_mini_conversation_app.alarms import (
    MAX_TEXT_CHARS,
    am_or_pm,
    local_zone,
    after_delay,
    local_clock,
    parse_delay,
    resolve_time,
    passed_just_now,
)
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class SetReminder(Tool):
    """Set a reminder the robot says out loud once, at a time or after a delay."""

    name = "set_reminder"
    description = (
        "Set a reminder, e.g. 'remind me to call mum at 6' or 'remind me in 20 minutes to check the oven'. When it "
        "is due you chime and say it once, even if nobody has spoken; you get up from a nap for it. Reminders are "
        "kept when the app restarts. Give either a delay (in_minutes and/or in_hours) or a time, not both. For 'in N "
        "minutes/hours' or 'N minutes from now', give in_minutes and/or in_hours; never work out a clock time for it "
        "yourself. A time is 24-hour HH:MM local time with the day it falls on (today, tomorrow, a weekday or a "
        "YYYY-MM-DD date; without a day, the next time that hour comes round), or a local date and time, "
        "YYYY-MM-DDTHH:MM. If the result says it needs confirmation, nothing is set: ask the user first. For a "
        "wake-up alarm that rings until stopped, use set_alarm."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "What to remind the user of, e.g. 'call mum'."},
            "time": {
                "type": "string",
                "description": (
                    "Local time, 24-hour HH:MM like '18:00'; or a date and time, '2027-01-31T18:00'. "
                    "Leave out when giving in_minutes or in_hours."
                ),
            },
            "day": {
                "type": "string",
                "description": "The day of an HH:MM time: 'today', 'tomorrow', a weekday like 'friday', or 'YYYY-MM-DD'.",
            },
            "in_minutes": {
                "type": "number",
                "minimum": 0,
                "description": "Remind after this many minutes, for 'in 10 minutes' or '10 minutes from now'.",
            },
            "in_hours": {"type": "number", "minimum": 0, "description": "Remind after this many hours (adds up)."},
        },
        "required": ["text"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Set the reminder."""
        text = str(kwargs.get("text") or "").strip()[:MAX_TEXT_CHARS]
        time_text = str(kwargs.get("time") or "").strip()
        day = str(kwargs.get("day") or "") or None
        logger.info(
            "Tool call: set_reminder time=%s day=%s in_minutes=%s in_hours=%s text=%s",
            time_text,
            day,
            kwargs.get("in_minutes"),
            kwargs.get("in_hours"),
            text,
        )
        if deps.alarms is None:
            return {"error": "reminders are turned off in this runtime"}
        if not text:
            return {"error": "say what to remind the user of"}
        try:
            delay_s = parse_delay(kwargs.get("in_minutes"), kwargs.get("in_hours"))
        except ValueError as e:
            return {"error": str(e)}
        if delay_s is not None and time_text:
            return {"error": "give either a time or a delay, not both"}
        not_set = deps.alarms.clock_not_set()
        if not_set is not None:
            return {"error": not_set}
        now = deps.alarms.now()
        zone = local_zone()
        try:
            if delay_s is not None:
                at = after_delay(delay_s, now)
            elif time_text:
                at, _clock = resolve_time(time_text, day, now, zone)
                reason = am_or_pm(time_text, day, at, now, zone) or passed_just_now(time_text, day, at, now, zone)
                if reason is not None:
                    return {"status": "needs confirmation", "reason": reason, "now": local_clock(now, zone)}
            else:
                return {"error": "give a time (HH:MM, with a day) or a delay (in_minutes, in_hours)"}
        except ValueError as e:
            return {"error": str(e)}
        except OverflowError:  # a date at the calendar's end, past resolve_time's own checks
            return {"error": "that date is out of range; give one within the next year"}
        reminder = deps.alarms.add_reminder(at, text)
        if isinstance(reminder, str):
            return {"error": reminder}
        return {"status": "reminder set", **deps.alarms.describe(reminder), "now": local_clock(now, zone)}
