import logging
from typing import Any, Dict

import numpy as np

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.moves import MAX_RELATIVE_HEAD_YAW, BodyGotoMove, bound_head_in_body
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

# Limits relative to the body. Yaw stops at the movement guard's limit for the head relative to the body, past
# which it would draw the body along; pitch and roll stay well inside what the head can reach.
MAX_YAW_DEG = float(np.floor(np.degrees(MAX_RELATIVE_HEAD_YAW)))
MAX_PITCH_DEG = 30.0
MAX_ROLL_DEG = 25.0
# Average speed of the look, in degrees per second; minimum jerk peaks at 1.875 times it.
LOOK_DEG_PER_S = 40.0
# How long the head stays posed before idle breathing brings it back to neutral; another move cuts it short.
HOLD_SECONDS = 5.0


def _angle(value: Any, name: str, limit: float) -> tuple[float, bool] | str:
    """Return the angle clamped to ±limit and whether it was clamped, or an error message."""
    if value is None:
        return 0.0, False
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        return f"{name} must be a number of degrees"
    clamped = float(np.clip(value, -limit, limit))
    return clamped, clamped != float(value)


class Look(Tool):
    """Pose the head precisely: yaw, pitch and roll in degrees, relative to where the body faces."""

    name = "look"
    moves_robot = True
    description = (
        "Point your head precisely, in degrees, relative to where your body faces: yaw turns it (positive left, "
        f"negative right, up to {MAX_YAW_DEG:.0f}°), pitch tilts it up or down (positive up, negative down, up to "
        f"{MAX_PITCH_DEG:.0f}°), roll tilts it sideways (positive toward your right shoulder, negative toward your "
        f"left, up to {MAX_ROLL_DEG:.0f}°). Use it for 'look up a bit' (pitch 10-15), 'tilt your head' (roll 15-20), "
        "'look 30 degrees left' (yaw 30). The angles are absolute, not added to the current pose; all zero looks "
        "straight ahead. The head holds the pose a few seconds, then relaxes. For a plain look in a direction "
        "use move_head; to face something further round, use turn_body. Your body stays where it is. Stops "
        "following the user's face."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "yaw": {
                "type": "number",
                "minimum": -MAX_YAW_DEG,
                "maximum": MAX_YAW_DEG,
                "description": "Degrees to turn the head: positive left, negative right. Default 0.",
            },
            "pitch": {
                "type": "number",
                "minimum": -MAX_PITCH_DEG,
                "maximum": MAX_PITCH_DEG,
                "description": "Degrees to tilt the head: positive up, negative down. Default 0.",
            },
            "roll": {
                "type": "number",
                "minimum": -MAX_ROLL_DEG,
                "maximum": MAX_ROLL_DEG,
                "description": "Degrees to tilt the head sideways: positive toward the right shoulder. Default 0.",
            },
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Queue a look relative to the body."""
        angles: dict[str, float] = {}
        clamped: list[str] = []
        for name, limit in (("yaw", MAX_YAW_DEG), ("pitch", MAX_PITCH_DEG), ("roll", MAX_ROLL_DEG)):
            parsed = _angle(kwargs.get(name), name, limit)
            if isinstance(parsed, str):
                return {"error": parsed}
            angles[name], was_clamped = parsed
            if was_clamped:
                clamped.append(name)
        yaw, pitch, roll = angles["yaw"], angles["pitch"], angles["roll"]
        logger.info("Tool call: look yaw=%.1f pitch=%.1f roll=%.1f", yaw, pitch, roll)

        try:
            movement_manager = deps.movement_manager
            movement_manager.set_head_tracking(False)
            # create_head_pose pitches down for positive pitch and rolls toward the right shoulder for positive roll.
            # Tilted, the head reads more yaw than posed: it is turned in to stay clear of drawing the body along.
            head_in_body = bound_head_in_body(create_head_pose(0, 0, 0, roll, -pitch, yaw, degrees=True))
            seconds = max(deps.motion_duration_s, max(abs(yaw), abs(pitch), abs(roll)) / LOOK_DEG_PER_S)
            # The body keeps facing where it does: the look is planned from it when the move starts, and paced by
            # how far the head turns from where it is then (a look from one side to the other takes longer).
            movement_manager.queue_move(
                BodyGotoMove(
                    lambda home: home,
                    head_in_body=head_in_body,
                    min_duration=seconds,
                    hold_seconds=HOLD_SECONDS,
                    head_deg_per_s=LOOK_DEG_PER_S,
                )
            )
            movement_manager.set_moving_state(seconds)
            result: Dict[str, Any] = {
                "status": "looking",
                "yaw_deg": round(yaw),
                "pitch_deg": round(pitch),
                "roll_deg": round(roll),
            }
            if clamped:
                result["note"] = f"{', '.join(clamped)} stopped at the limit"
            return result
        except Exception as e:
            logger.error("look failed")
            return {"error": f"look failed: {type(e).__name__}: {e}"}
