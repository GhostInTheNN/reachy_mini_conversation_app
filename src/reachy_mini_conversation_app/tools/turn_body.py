import logging
from typing import Any, Dict

import numpy as np

from reachy_mini_conversation_app.moves import turn_about_vertical
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies
from reachy_mini_conversation_app.dance_emotion_moves import GotoQueueMove


logger = logging.getLogger(__name__)

# Turns stop this far from front either way: a little inside the body's 160° mechanical limit.
TURN_LIMIT_DEG = 150.0
DEFAULT_TURN_DEG = 45.0
MAX_TURN_DEG = 180.0
TURN_DEG_PER_S = 60.0
MIN_TURN_SECONDS = 1.0
# Closer than this to the target counts as already there.
ALREADY_THERE_DEG = 1.0


def _describe(yaw_deg: float) -> str:
    """Say which way the body faces, for the model."""
    if abs(yaw_deg) < ALREADY_THERE_DEG:
        return "facing front"
    side = "left" if yaw_deg > 0 else "right"
    return f"facing {abs(yaw_deg):.0f}° to the {side} of front"


class TurnBody(Tool):
    """Rotate the whole body on its base, relative to where it faces now."""

    name = "turn_body"
    description = (
        "Rotate your whole body on your base. Turns are relative to where your body faces now: "
        "'left'/'right' turn by `degrees` (default 45; use 90 to face something at your side), so two "
        "'left' turns add up. 'around' turns you to face behind you (as far as the base allows, 150° from "
        "front). 'front' turns you back to your normal forward-facing position: use it for 'turn back', "
        "'face forward' or 'face me again'. The body can face at most 150° left or right of front; a turn "
        "past that stops at the limit. Your head turns with your body and keeps its pose, and the body "
        "stays turned (looking around with move_head keeps it) until you turn again. Turning left, right "
        "or around stops following the user's face."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "direction": {
                "type": "string",
                "enum": ["left", "right", "around", "front"],
                "description": "Which way to turn, relative to where the body faces now; 'front' goes back to front.",
            },
            "degrees": {
                "type": "number",
                "minimum": 1,
                "maximum": MAX_TURN_DEG,
                "description": "How far to turn for 'left' or 'right', in degrees. Default 45. Ignored otherwise.",
            },
        },
        "required": ["direction"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Queue a body turn."""
        direction = kwargs.get("direction")
        if not isinstance(direction, str):
            return {"error": "direction must be a string"}
        direction = direction.strip().lower()
        if direction == "center":
            direction = "front"
        if direction not in ("left", "right", "around", "front"):
            return {"error": "direction must be one of: left, right, around, front"}

        degrees_raw = kwargs.get("degrees")
        if degrees_raw is None:
            degrees = DEFAULT_TURN_DEG
        elif (
            isinstance(degrees_raw, bool) or not isinstance(degrees_raw, (int, float)) or not np.isfinite(degrees_raw)
        ):
            return {"error": "degrees must be a number"}
        else:
            degrees = float(np.clip(abs(degrees_raw), 0.0, MAX_TURN_DEG))
        logger.info("Tool call: turn_body direction=%s degrees=%s", direction, degrees_raw)

        try:
            movement_manager = deps.movement_manager
            home_deg = float(np.degrees(float(movement_manager.body_home_yaw)))
            if direction == "left":
                wanted_deg = home_deg + degrees
            elif direction == "right":
                wanted_deg = home_deg - degrees
            elif direction == "around":
                # Half a turn, the way that has room: from the left half, back round through front to the right.
                wanted_deg = home_deg - 180.0 if home_deg > 0 else home_deg + 180.0
            else:
                wanted_deg = 0.0
            target_deg = float(np.clip(wanted_deg, -TURN_LIMIT_DEG, TURN_LIMIT_DEG))
            clipped = abs(wanted_deg - target_deg) >= ALREADY_THERE_DEG

            if direction != "front":
                movement_manager.set_head_tracking(False)

            if abs(target_deg - home_deg) < ALREADY_THERE_DEG:
                note = " (at the limit; cannot turn further that way)" if clipped else ""
                return {"status": f"already {_describe(target_deg)}{note}", "body_yaw_deg": round(target_deg)}

            current_head_pose = deps.reachy_mini.get_current_head_pose()
            head_joints, antenna_joints = deps.reachy_mini.get_current_joint_positions()
            current_body_yaw = float(head_joints[0])  # body_yaw is first in the head joints
            current_antennas = (float(antenna_joints[0]), float(antenna_joints[1]))
            target_body_yaw = float(np.deg2rad(target_deg))

            turn_deg = abs(target_deg - float(np.degrees(current_body_yaw)))
            duration = max(MIN_TURN_SECONDS, deps.motion_duration_s, turn_deg / TURN_DEG_PER_S)
            movement_manager.queue_move(
                GotoQueueMove(
                    # The head turns with the body and keeps its pose relative to it.
                    target_head_pose=turn_about_vertical(current_head_pose, target_body_yaw - current_body_yaw),
                    start_head_pose=current_head_pose,
                    target_antennas=current_antennas,
                    start_antennas=current_antennas,
                    target_body_yaw=target_body_yaw,
                    start_body_yaw=current_body_yaw,
                    duration=duration,
                )
            )
            movement_manager.set_moving_state(duration)

            note = " (stopped at the limit)" if clipped else ""
            return {
                "status": f"turning {direction}, now {_describe(target_deg)}{note}",
                "body_yaw_deg": round(target_deg),
            }

        except Exception as e:
            logger.error("turn_body failed")
            return {"error": f"turn_body failed: {type(e).__name__}: {e}"}
