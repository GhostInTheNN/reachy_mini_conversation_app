import logging
from typing import Any, Dict

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class ListAlarmsAndReminders(Tool):
    """Say which alarms and reminders are set, and when each goes off."""

    name = "list_alarms_and_reminders"
    description = (
        "List the alarms and reminders that are set, soonest first: when each goes off, how long until then, what "
        "it is for, and whether an alarm repeats. Use it for 'what alarms do I have?' or 'when is my reminder?'."
    )
    parameters_schema: Dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """List them."""
        logger.info("Tool call: list_alarms_and_reminders")
        alarms = deps.alarms
        if alarms is None:
            return {"error": "alarms and reminders are turned off in this runtime"}
        listed = [alarms.describe(entry) for entry in alarms.entries()]
        ringing = alarms.ringing()
        result: Dict[str, Any] = {}
        if ringing is not None:
            result["ringing"] = alarms.describe(ringing)
        if not listed:
            result["status"] = "no alarms or reminders set"
            return result
        result.update({"count": len(listed), "alarms_and_reminders": listed})
        return result
