import logging
from typing import Any, Dict

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class CancelAlarmOrReminder(Tool):
    """Remove an alarm or reminder for good."""

    name = "cancel_alarm_or_reminder"
    description = (
        "Cancel an alarm or reminder for good, a repeating alarm's future days too: name it by its id from "
        "list_alarms_and_reminders (like 'a3' or 'r2'), by words of its label or text (e.g. 'gym', 'call mum'), or "
        "by its time (e.g. '07:00'). To silence an alarm ringing now, use stop_alarm instead."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "which": {
                "type": "string",
                "description": "The id ('a3', 'r2'), words of the label or text, or the time ('07:00').",
            },
        },
        "required": ["which"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Cancel the matching alarm or reminder."""
        query = str(kwargs.get("which") or "").strip()
        logger.info("Tool call: cancel_alarm_or_reminder which=%s", query)
        alarms = deps.alarms
        if alarms is None:
            return {"error": "alarms and reminders are turned off in this runtime"}
        listed = alarms.entries()
        if not listed:
            return {"status": "no alarms or reminders set"}
        matches = alarms.find(query)
        if not matches:
            return {
                "error": f"nothing matches '{query}'",
                "alarms_and_reminders": [alarms.describe(entry) for entry in listed],
            }
        if len(matches) > 1:
            return {
                "error": f"'{query}' matches several: say which, by id",
                "alarms_and_reminders": [alarms.describe(entry) for entry in matches],
            }
        described = alarms.describe(matches[0])
        alarms.cancel(matches)
        return {"status": "cancelled", "cancelled": described}
