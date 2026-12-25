import logging
from typing import Any, Dict

import numpy as np

from reachy_mini_conversation_app.moves import HeadGestureMove
from reachy_mini_conversation_app.tools.nod_yes import MAX_COUNT, gesture_count
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

# A gentle shake: the swing's peak speed stays under about 95°/s (see HeadGestureMove).
SHAKE_DEG = 10.0
SHAKE_CYCLE_SECONDS = 1.0


class ShakeNo(Tool):
    """Shake the head no."""

    name = "shake_no"
    moves_robot = True
    description = (
        "Shake your head no, gently, 1 to 3 times (default 2): to disagree, say no or show disbelief, also while "
        "you speak. The shake is about where your head points now; your body stays where it is. Stops following "
        "the user's face."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer", "minimum": 1, "maximum": MAX_COUNT, "description": "How many shakes."},
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Queue a head shake."""
        count = gesture_count(kwargs.get("count"))
        if isinstance(count, str):
            return {"error": count}
        logger.info("Tool call: shake_no count=%d", count)
        try:
            move = HeadGestureMove("yaw", float(np.deg2rad(SHAKE_DEG)), count, SHAKE_CYCLE_SECONDS)
            deps.movement_manager.queue_move(move)
            deps.movement_manager.set_moving_state(move.duration)
            return {"status": f"shaking no {count} time{'s' if count > 1 else ''}"}
        except Exception as e:
            logger.error("shake_no failed")
            return {"error": f"shake_no failed: {type(e).__name__}: {e}"}
