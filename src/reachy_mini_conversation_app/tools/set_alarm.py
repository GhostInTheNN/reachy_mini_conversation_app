import logging
from typing import Any, Dict
from datetime import timedelta

from reachy_mini_conversation_app.alarms import (
    MAX_TEXT_CHARS,
    local_zone,
    parse_repeat,
    resolve_time,
    next_occurrence,
)
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class SetAlarm(Tool):
    """Set an alarm that rings out loud at a time of day, once or on repeat."""

    name = "set_alarm"
    description = (
        "Set an alarm, e.g. 'wake me at 7 tomorrow' or 'an alarm at 6:30 on weekdays'. When it goes off you chime "
        "and tell the user, again every few seconds for up to a minute, until they say stop (stop_alarm) or snooze "
        "(snooze_alarm); you get up from a nap for it. Alarms are kept when the app restarts. Give the time in "
        "24-hour HH:MM local time, with the day it falls on (today, tomorrow, a weekday or a YYYY-MM-DD date); "
        "without a day it is the next time that hour comes round. Or give a local date and time, "
        "YYYY-MM-DDTHH:MM. For a reminder of something to do, use set_reminder instead."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "time": {
                "type": "string",
                "description": "Local time, 24-hour HH:MM like '07:00' or '18:30'; or a date and time, '2027-01-31T07:00'.",
            },
            "day": {
                "type": "string",
                "description": (
                    "The day of an HH:MM time: 'today', 'tomorrow', a weekday like 'friday', or 'YYYY-MM-DD'. "
                    "With repeat, optional: a repeating alarm starts on the first of its days from then on."
                ),
            },
            "label": {"type": "string", "description": "What the alarm is for, e.g. 'gym'. Optional."},
            "repeat": {
                "type": "string",
                "description": "'none' (default), 'daily', 'weekdays', 'weekends', or days like 'mon,wed,fri'.",
            },
        },
        "required": ["time"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Set the alarm."""
        time_text = str(kwargs.get("time") or "")
        day = kwargs.get("day")
        label = str(kwargs.get("label") or "").strip()[:MAX_TEXT_CHARS]
        logger.info(
            "Tool call: set_alarm time=%s day=%s repeat=%s label=%s", time_text, day, kwargs.get("repeat"), label
        )
        if deps.alarms is None:
            return {"error": "alarms are turned off in this runtime"}
        not_set = deps.alarms.clock_not_set()
        if not_set is not None:
            return {"error": not_set}
        now = deps.alarms.now()
        try:
            days = parse_repeat(kwargs.get("repeat"))
            zone = local_zone()
            at, clock = resolve_time(time_text, str(day) if day else None, now, zone)
            if days:
                # A repeating alarm first rings on the first of its days from the time given on.
                at = next_occurrence(clock, days, zone, at - timedelta(seconds=1))
        except ValueError as e:
            return {"error": str(e)}
        except OverflowError:  # a date at the calendar's end, past resolve_time's own checks
            return {"error": "that date is out of range; give one within the next year"}
        alarm = deps.alarms.add_alarm(at, label, clock, days)
        if isinstance(alarm, str):
            return {"error": alarm}
        return {"status": "alarm set", **deps.alarms.describe(alarm)}
