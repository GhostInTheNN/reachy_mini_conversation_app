import logging
from typing import Any, Dict

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class HeadTracking(Tool):
    """Enable or disable following the user's face with the head."""

    name = "head_tracking"
    moves_robot = True
    description = (
        "Enable or disable following the user's face with the head. "
        "Use when asked to follow, keep looking at, or stop following the user. "
        "If your body is turned, it turns back to front first, then starts following."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "enabled": {
                "type": "boolean",
                "description": "True to start following the user's face, false to stop.",
            },
        },
        "required": ["enabled"],
    }

    def wakes_robot(self, args: Dict[str, Any]) -> bool:
        """Return True only to start following, where it is switched on: anything else leaves a nap alone."""
        return bool(args.get("enabled", True)) and config.FACE_FOLLOWING_ENABLED

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Toggle head tracking."""
        enabled = bool(kwargs.get("enabled", True))
        logger.info("Tool call: head_tracking enabled=%s", enabled)
        if not enabled and deps.nap is not None and deps.nap.napping:
            # Following is already off for the nap: just don't restart it on waking.
            deps.nap.keep_face_following_off()
            return {"status": "stopped following"}
        if enabled and not config.FACE_FOLLOWING_ENABLED:
            # Not offered while switched off; refuse here too in case it is called anyway.
            return {"status": "face following is switched off on this robot"}
        deps.movement_manager.set_head_tracking(enabled)
        return {"status": "following" if enabled else "stopped following"}
