import logging
from typing import Any, Dict

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class StopAlarm(Tool):
    """Silence the alarm that is ringing."""

    name = "stop_alarm"
    description = (
        "Stop the alarm that is ringing now. Use it when the user says 'stop', 'off', 'I'm up' or similar while an "
        "alarm rings. A repeating alarm still rings on its next day; to remove an alarm for good, use "
        "cancel_alarm_or_reminder."
    )
    parameters_schema: Dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Stop the ringing alarm."""
        logger.info("Tool call: stop_alarm")
        if deps.alarms is None:
            return {"error": "alarms are turned off in this runtime"}
        alarm = deps.alarms.stop()
        if alarm is None:
            return {"status": "no alarm is ringing"}
        result: Dict[str, Any] = {"status": "stopped", "id": alarm.id}
        if alarm.repeats:
            result["next"] = deps.alarms.describe(alarm).get("when")
        return result
