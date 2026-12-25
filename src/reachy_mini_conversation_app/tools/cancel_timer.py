import logging
from typing import Any, Dict

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class CancelTimer(Tool):
    """Stop a running timer before it ends."""

    name = "cancel_timer"
    description = (
        "Cancel a running timer so it does not go off: name it by what it is for (e.g. 'pasta') or by its id "
        "from set_timer or list_timers. With only one timer running, no name is needed. Set all to cancel every "
        "timer."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "timer": {"type": "string", "description": "The timer's label (or part of it) or its id, like 't2'."},
            "all": {"type": "boolean", "description": "Cancel every running timer."},
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Cancel the matching timer, or all of them."""
        query = str(kwargs.get("timer") or "").strip()
        cancel_all = kwargs.get("all") is True
        logger.info("Tool call: cancel_timer timer=%s all=%s", query, cancel_all)
        if deps.timers is None:
            return {"error": "timers are unavailable in this runtime"}

        running = deps.timers.timers()
        if not running:
            return {"status": "no timers running"}
        if cancel_all:
            matches = running
        elif query:
            matches = deps.timers.find(query)
            if not matches:
                return {"error": f"no running timer matches '{query}'", "timers": [t.describe() for t in running]}
        elif len(running) == 1:
            matches = running
        else:
            return {"error": "several timers are running: say which", "timers": [t.describe() for t in running]}
        if len(matches) > 1 and not cancel_all:
            return {"error": f"'{query}' matches several timers: say which", "timers": [t.describe() for t in matches]}

        deps.timers.cancel(matches)
        return {"status": "cancelled", "cancelled": [timer.describe() for timer in matches]}
