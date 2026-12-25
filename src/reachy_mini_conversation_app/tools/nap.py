import asyncio
import logging
from typing import Any

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class Nap(Tool):
    """Lie down in the sleep pose and keep listening; the next thing said wakes the robot."""

    name = "nap"
    description = (
        "Take a nap: lie down in your sleep pose and stay still, but keep listening. Use it for 'take a nap', "
        "'go to sleep for a bit', 'rest a while', 'have a snooze', and for a plain 'go to sleep'. You wake up by "
        "yourself as soon as the user speaks to you again, or with wake_up. While napping you make no moves of "
        "your own; a tool that moves you wakes you first. To shut down or power off for good, use go_to_sleep "
        "instead."
    )
    needs_response = False
    parameters_schema: dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Take a nap: park the body, stop moving and run the sleep move."""
        if deps.nap is None:
            return {"error": "napping is unavailable in this runtime"}
        logger.info("Tool call: nap")
        return await asyncio.to_thread(deps.nap.nap)
