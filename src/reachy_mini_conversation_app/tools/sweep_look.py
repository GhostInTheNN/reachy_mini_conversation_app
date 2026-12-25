import logging
from typing import Any, Callable

import numpy as np

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.moves import SAFE_BODY_YAW, BODY_TURN_DEG_PER_S, BodyGotoMove
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

MAX_SWEEP_ANGLE = 0.9 * np.pi
TRANSITION_SECONDS = 3.0
HOLD_SECONDS = 1.0


def sweep_angle(home: float) -> float:
    """How far the sweep goes either side of the body's home direction: the same both ways, within the limit."""
    return float(min(MAX_SWEEP_ANGLE, SAFE_BODY_YAW - abs(home)))


class SweepLook(Tool):
    """Sweep the head left and right, then return it to center."""

    name = "sweep_look"
    moves_robot = True
    description = (
        "Sweep head from left to right while rotating the body, pausing at each extreme, then return to center. "
        "Stops following the user's face."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Queue one complete left-to-right sweep."""
        logger.info("Tool call: sweep_look")
        deps.movement_manager.clear_move_queue()

        # Each step is planned around the body's home direction when it starts, so the sweep is centred on where
        # the body faces once the clear has run, and an interrupted sweep leaves that direction unchanged.
        def left(home: float) -> float:
            return home + sweep_angle(home)

        def center(home: float) -> float:
            return home

        def right(home: float) -> float:
            return home - sweep_angle(home)

        steps: list[tuple[Callable[[float], float], float]] = [
            (left, TRANSITION_SECONDS),
            (left, HOLD_SECONDS),
            (center, TRANSITION_SECONDS),
            (right, TRANSITION_SECONDS),
            (right, HOLD_SECONDS),
            (center, TRANSITION_SECONDS),
        ]
        neutral = create_head_pose(0, 0, 0, 0, 0, 0, degrees=False)
        for body_target, min_duration in steps:
            deps.movement_manager.queue_move(
                BodyGotoMove(body_target, head_in_body=neutral, min_duration=min_duration)
            )

        angle_deg = float(np.degrees(sweep_angle(float(deps.movement_manager.planned_body_home_yaw))))
        transition = max(TRANSITION_SECONDS, angle_deg / BODY_TURN_DEG_PER_S)
        total_duration = transition * 4 + HOLD_SECONDS * 2
        deps.movement_manager.set_moving_state(total_duration)
        return {"status": f"sweeping look left-right-center, total {total_duration:.1f}s"}
