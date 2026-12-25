import logging
from typing import Any, Dict
from datetime import timedelta

import numpy as np

from reachy_mini_conversation_app.timers import MAX_TIMERS, MAX_SECONDS, describe_duration
from reachy_mini_conversation_app.local_time import local_now
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class SetTimer(Tool):
    """Start a timer that announces itself out loud when it ends."""

    name = "set_timer"
    description = (
        "Start a timer, e.g. 'set a timer for 10 minutes for the pasta'. Give the duration in hours, minutes and/or "
        "seconds (they add up) and a short label saying what it is for. When it ends you are told, and you tell the "
        "user out loud, even if nobody has said anything. Up to "
        f"{MAX_TIMERS} timers at once, each up to {describe_duration(MAX_SECONDS)}. Timers are kept in memory only: "
        "they are lost if the app restarts. Use list_timers to say what is left and cancel_timer to stop one."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "hours": {"type": "number", "minimum": 0, "description": "Hours, added to minutes and seconds."},
            "minutes": {"type": "number", "minimum": 0, "description": "Minutes, added to hours and seconds."},
            "seconds": {"type": "number", "minimum": 0, "description": "Seconds, added to hours and minutes."},
            "label": {"type": "string", "description": "What the timer is for, e.g. 'the pasta'. Optional."},
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Start the timer."""
        total = 0.0
        for unit, factor in (("hours", 3600.0), ("minutes", 60.0), ("seconds", 1.0)):
            value = kwargs.get(unit)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                return {"error": f"{unit} must be a number, 0 or more"}
            total += float(value) * factor
        if not np.isfinite(total) or total > MAX_SECONDS:
            # Checked before rounding: a huge value would overflow it.
            return {"error": f"a timer runs up to {describe_duration(MAX_SECONDS)}"}
        label = str(kwargs.get("label") or "").strip()[:80]
        logger.info("Tool call: set_timer seconds=%.0f label=%s", total, label)
        if deps.timers is None:
            return {"error": "timers are unavailable in this runtime"}

        timer = deps.timers.start(round(total), label)
        if isinstance(timer, str):
            return {"error": timer}
        now, _zone_name = local_now()  # the robot's local time, TZ from the instance .env included
        ends = now + timedelta(seconds=timer.seconds)
        return {
            "status": "timer set",
            "id": timer.id,
            "label": timer.label,
            "duration": describe_duration(timer.seconds),
            "ends_at": ends.strftime("%H:%M:%S"),
        }
