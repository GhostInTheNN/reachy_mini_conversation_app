import logging
from typing import Any, Dict

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class ListTimers(Tool):
    """Say which timers are running and how long each has left."""

    name = "list_timers"
    description = (
        "List the timers that are running, with what each is for and how long it has left, soonest first. Use it "
        "for 'how long is left on the pasta?' or 'what timers do I have?'."
    )
    parameters_schema: Dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """List the running timers."""
        logger.info("Tool call: list_timers")
        if deps.timers is None:
            return {"error": "timers are unavailable in this runtime"}
        timers = [timer.describe() for timer in deps.timers.timers()]
        if not timers:
            return {"status": "no timers running"}
        return {"count": len(timers), "timers": timers}
