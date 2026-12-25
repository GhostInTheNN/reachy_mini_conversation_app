import logging
from typing import Any, Dict, Tuple, Literal

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.moves import BodyGotoMove
from reachy_mini_conversation_app.tools.look import LOOK_DEG_PER_S
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

Direction = Literal["left", "right", "up", "down", "front"]


class MoveHead(Tool):
    """Move head in a given direction."""

    name = "move_head"
    moves_robot = True
    description = (
        "Glance in a direction: left, right, up, down or front, then relax back. "
        "Directions are relative to where your body faces; the body stays turned. "
        "For an exact angle, a head tilt or a pose held a few seconds, use look instead. "
        "Stops following the user's face."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "direction": {
                "type": "string",
                "enum": ["left", "right", "up", "down", "front"],
            },
        },
        "required": ["direction"],
    }

    # mapping: direction -> args for create_head_pose
    DELTAS: Dict[str, Tuple[int, int, int, int, int, int]] = {
        "left": (0, 0, 0, 0, 0, 40),
        "right": (0, 0, 0, 0, 0, -40),
        "up": (0, 0, 0, 0, -30, 0),
        "down": (0, 0, 0, 0, 30, 0),
        "front": (0, 0, 0, 0, 0, 0),
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Move head in a given direction."""
        direction_raw = kwargs.get("direction")
        if not isinstance(direction_raw, str):
            return {"error": "direction must be a string"}
        direction: Direction = direction_raw  # type: ignore[assignment]
        logger.info("Tool call: move_head direction=%s", direction)

        deltas = self.DELTAS.get(direction, self.DELTAS["front"])

        # Use new movement manager
        try:
            movement_manager = deps.movement_manager
            # Look relative to where the body faces and keep it facing there (see the turn_body tool). The move
            # starts from the pose the robot holds when it starts, not when it is queued.
            goto_move = BodyGotoMove(
                lambda home: home,
                head_in_body=create_head_pose(*deltas, degrees=True),
                antennas=(0, 0),  # Reset antennas to default
                min_duration=deps.motion_duration_s,
                # Paced by how far the head turns from where it is (a glance from one side to the other is longer).
                head_deg_per_s=LOOK_DEG_PER_S,
            )

            movement_manager.queue_move(goto_move)
            movement_manager.set_moving_state(deps.motion_duration_s)

            return {"status": f"looking {direction}"}

        except Exception as e:
            logger.error("move_head failed")
            return {"error": f"move_head failed: {type(e).__name__}: {e}"}
