import asyncio
import logging
from typing import Any

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class WakeUp(Tool):
    """Get up from a nap."""

    name = "wake_up"
    description = (
        "Wake up from a nap and get back up. Use it when napping and asked to wake up, get up or come back. "
        "Speaking to you already wakes you, and tools that move you wake you first, so this is rarely needed. "
        "Does nothing when you are awake."
    )
    needs_response = False
    parameters_schema: dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Run the wake-up move and start moving again."""
        if deps.nap is None:
            return {"error": "napping is unavailable in this runtime"}
        logger.info("Tool call: wake_up")
        return await asyncio.to_thread(deps.nap.wake)
