import logging
from typing import Any, Dict

import numpy as np

from reachy_mini_conversation_app.config import ALARM_MAX_SNOOZE_MIN, config
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolSpec, ToolDependencies


logger = logging.getLogger(__name__)

MAX_SNOOZE_MINUTES = ALARM_MAX_SNOOZE_MIN


class SnoozeAlarm(Tool):
    """Silence the ringing alarm and have it ring again a few minutes later."""

    name = "snooze_alarm"
    description = (
        "Snooze the alarm that is ringing (or just rang out unanswered): it goes quiet and rings again after some "
        "minutes. Use it when the user says 'snooze' or 'five more minutes' while an alarm rings. Give minutes only "
        "when the user says a number ('snooze for 5 minutes', 'ten more minutes'); for a plain 'snooze', leave "
        "minutes out and the configured default applies. Never pick a number yourself."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "minutes": {
                "type": "number",
                "minimum": 1,
                "maximum": MAX_SNOOZE_MINUTES,
                "description": (
                    f"The minutes the user said, 1 to {MAX_SNOOZE_MINUTES:.0f}. Only if they said a number; "
                    "otherwise leave it out for the configured default."
                ),
            },
        },
        "required": [],
    }

    def spec(self) -> ToolSpec:
        """Return the function spec, naming the default snooze the settings give now."""
        spec = super().spec()
        spec["description"] = f"{self.description} The default is {config.ALARM_SNOOZE_MIN:g} minutes."
        return spec

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Snooze the ringing alarm."""
        minutes = kwargs.get("minutes")
        logger.info("Tool call: snooze_alarm minutes=%s", minutes)
        if deps.alarms is None:
            return {"error": "alarms are turned off in this runtime"}
        if minutes is None:
            minutes = config.ALARM_SNOOZE_MIN
        if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or not np.isfinite(minutes):
            return {"error": "minutes must be a number"}
        if not 1 <= minutes <= MAX_SNOOZE_MINUTES:
            return {"error": f"a snooze lasts from 1 to {MAX_SNOOZE_MINUTES:.0f} minutes"}
        alarm = deps.alarms.snooze(float(minutes))
        if isinstance(alarm, str):
            return {"status": alarm}
        return {**deps.alarms.describe(alarm), "status": "snoozed"}
