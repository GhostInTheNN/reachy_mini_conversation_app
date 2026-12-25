import logging
from typing import Any, Dict

import numpy as np

from reachy_mini_conversation_app.moves import HeadGestureMove
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

# A gentle nod: the swing's peak speed stays under about 95°/s (see HeadGestureMove).
NOD_DEG = 8.0
NOD_CYCLE_SECONDS = 0.8
MAX_COUNT = 3


def gesture_count(value: Any) -> int | str:
    """Return a gesture's count, 1 to MAX_COUNT (2 when not given), or an error message."""
    if value is None:
        return 2
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        return "count must be a whole number from 1 to 3"
    return int(np.clip(round(value), 1, MAX_COUNT))


class NodYes(Tool):
    """Nod the head yes."""

    name = "nod_yes"
    moves_robot = True
    description = (
        "Nod your head yes, gently, 1 to 3 times (default 2): to agree, say yes or acknowledge, also while you "
        "speak. The nod is about where your head points now; your body stays where it is. Stops following the "
        "user's face."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer", "minimum": 1, "maximum": MAX_COUNT, "description": "How many nods."},
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Queue a nod."""
        count = gesture_count(kwargs.get("count"))
        if isinstance(count, str):
            return {"error": count}
        logger.info("Tool call: nod_yes count=%d", count)
        try:
            move = HeadGestureMove("pitch", float(np.deg2rad(NOD_DEG)), count, NOD_CYCLE_SECONDS)
            deps.movement_manager.queue_move(move)
            deps.movement_manager.set_moving_state(move.duration)
            return {"status": f"nodding yes {count} time{'s' if count > 1 else ''}"}
        except Exception as e:
            logger.error("nod_yes failed")
            return {"error": f"nod_yes failed: {type(e).__name__}: {e}"}
