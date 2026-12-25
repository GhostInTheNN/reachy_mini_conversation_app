import logging
from typing import Any, Dict

import numpy as np

from reachy_mini_conversation_app.moves import BODY_HOME_LIMIT, BODY_TURN_DEG_PER_S
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

# The body turns at most this far from front either way (BODY_HOME_LIMIT in moves.py): with the head turned as far
# as it goes from the body, the head then stays clear of facing straight back.
TURN_LIMIT_DEG = round(float(np.degrees(BODY_HOME_LIMIT)))
DEFAULT_TURN_DEG = 45.0
MAX_TURN_DEG = 180.0
MIN_TURN_SECONDS = 1.0


def _describe(yaw_deg: float) -> str:
    """Say which way the body faces, for the model."""
    if abs(yaw_deg) < 1.0:
        return "facing front"
    side = "left" if yaw_deg > 0 else "right"
    return f"facing {abs(yaw_deg):.0f}° to the {side} of front"


def _wanted_deg(direction: str, degrees: float, home_deg: float) -> float:
    """Where a turn aims, in degrees from front, before the limit."""
    if direction == "left":
        return home_deg + degrees
    if direction == "right":
        return home_deg - degrees
    if direction == "around":
        # The body cannot face behind: turn as far as it goes on the side with the most room.
        return -float(TURN_LIMIT_DEG) if home_deg > 0 else float(TURN_LIMIT_DEG)
    return 0.0


class TurnBody(Tool):
    """Rotate the whole body on its base, relative to where it faces now.

    The body stays turned until turned again. On sleep and on a normal shutdown it is turned back to front at the
    usual speed first. Known risk: if the app crashes or is killed while the body is turned, nothing turns it
    back first, and the daemon returns it to front on its own in 0.3 to 1.5 s, timed from the head alone. With
    the body at the 90° limit and the head along it, that peaks at about 110°/s; with the head already looking
    back toward front, it can be faster still. This is why the limit is kept to 90°.
    """

    name = "turn_body"
    moves_robot = True
    description = (
        "Rotate your whole body on your base. Turns are relative to where your body faces now: "
        "'left'/'right' turn by `degrees` (default 45; use 90 to face something at your side), so two "
        f"'left' turns add up. Your body can face at most {TURN_LIMIT_DEG}° left or right of front; a turn "
        "past that stops at the limit. You cannot face fully behind you: 'around' turns you as far as you can "
        f"go, to {TURN_LIMIT_DEG}° on the side with the most room. 'front' turns you back to your normal "
        "forward-facing position: use it for 'turn back', 'face forward' or 'face me again'. Your head turns "
        "with your body and keeps its pose, and the body stays turned (looking around with move_head keeps "
        "it) until you turn again. Turning stops following the user's face."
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
            if direction != "front":
                movement_manager.set_head_tracking(False)

            def target_for(home: float) -> float:
                return float(np.deg2rad(_wanted_deg(direction, degrees, float(np.degrees(home)))))

            # Planned from where the turns already queued leave the body; the turn resolves it again as it starts.
            start, end = movement_manager.queue_body_turn(target_for)
            start_deg, end_deg = float(np.degrees(start)), float(np.degrees(end))
            stopped_at_limit = abs(_wanted_deg(direction, degrees, start_deg) - end_deg) >= 1.0

            if abs(end_deg - start_deg) < 1.0:
                note = " (at the limit; cannot turn further that way)" if stopped_at_limit else ""
                return {"status": f"already {_describe(end_deg)}{note}", "body_yaw_deg": round(end_deg)}

            if direction == "around":
                note = " (as far round as the base goes; it cannot face fully behind)"
            elif stopped_at_limit:
                note = " (stopped at the limit)"
            else:
                note = ""
            movement_manager.set_moving_state(max(MIN_TURN_SECONDS, abs(end_deg - start_deg) / BODY_TURN_DEG_PER_S))
            return {"status": f"turning {direction}, then {_describe(end_deg)}{note}", "body_yaw_deg": round(end_deg)}

        except Exception as e:
            logger.error("turn_body failed")
            return {"error": f"turn_body failed: {type(e).__name__}: {e}"}
