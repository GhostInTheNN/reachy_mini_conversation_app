import logging
from typing import Any, Dict

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class IdleDoNothing(Tool):
    """Explicitly take no action."""

    name = "idle_do_nothing"
    description = (
        "Explicitly take no action and stay still and silent. Rarely needed: in a normal conversation turn, "
        "just answer."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Optional reason for taking no action.",
            },
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Take no action."""
        reason = kwargs.get("reason", "idle turn")
        logger.info("Tool call: idle_do_nothing reason=%s", reason)
        return {"status": "idle", "reason": reason}
