import logging
from typing import Any, Dict, Tuple

import numpy as np

from reachy_mini_conversation_app.moves import REST_ANTENNAS, AntennaMove
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

Antennas = Tuple[float, float]  # (right, left) in radians, as the SDK orders them

# Positions are (right, left) radians: 0 is straight up; the right antenna tips forward for positive angles, the
# left one for negative angles (the sleep pose folds them back to -3.05 and 3.05).
PERKED: Antennas = (0.5, -0.5)
DROOPY: Antennas = (-1.2, 1.2)
CURIOUS: Antennas = (0.6, 0.3)  # one tipped forward, the other back
WIGGLE_RAD = 0.35
WIGGLE_STEP_SECONDS = 0.35
WIGGLES = 3
PRESETS = ("up", "down", "wiggle", "curious", "neutral")
ALIASES = {"perked": "up", "perk": "up", "droopy": "down", "droop": "down", "rest": "neutral"}
# Raw angles stay well inside the joints' range (the sleep pose uses about 175°).
MAX_RAW_DEG = 80.0
# Shortest change of pose; a longer one takes longer (see AntennaMove).
STEP_SECONDS = 0.4
# How long a pose is held before the idle return to rest brings the antennas back; another move cuts it short.
HOLD_SECONDS = 4.0


def _keyframes(preset: str) -> list[tuple[float, Antennas]]:
    """Return the antenna keyframes of a preset; the move eases into each from the one before."""
    if preset == "wiggle":
        right, left = REST_ANTENNAS
        swing: list[tuple[float, Antennas]] = [(STEP_SECONDS, REST_ANTENNAS)]
        for _ in range(WIGGLES):
            swing.append((WIGGLE_STEP_SECONDS, (right + WIGGLE_RAD, left + WIGGLE_RAD)))
            swing.append((WIGGLE_STEP_SECONDS, (right - WIGGLE_RAD, left - WIGGLE_RAD)))
        return [*swing, (WIGGLE_STEP_SECONDS, REST_ANTENNAS)]
    target = {"up": PERKED, "down": DROOPY, "curious": CURIOUS, "neutral": REST_ANTENNAS}[preset]
    return [(STEP_SECONDS, target)]


def _degrees(value: Any, name: str) -> float | str:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        return f"{name} must be a number of degrees"
    return float(np.clip(value, -MAX_RAW_DEG, MAX_RAW_DEG))


class MoveAntennas(Tool):
    """Pose the antennas, from a preset or by angle, leaving the head and body where they are."""

    name = "antennas"
    moves_robot = True
    description = (
        "Move your two antennas to show a feeling; your head and body stay where they are. Presets: 'up' (perked, "
        "alert, interested), 'down' (droopy, sad, tired), 'curious' (one forward, one back), 'wiggle' (a playful "
        "quick wiggle), 'neutral' (back to rest). Or set each antenna in degrees with left and right: 0 is "
        f"straight up, positive tips it forward, negative back, up to {MAX_RAW_DEG:.0f}°. A pose holds a few "
        "seconds, then relaxes."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "preset": {
                "type": "string",
                "enum": [*PRESETS, *ALIASES],
                "description": "A ready-made antenna pose. Leave out to give left and right in degrees.",
            },
            "left": {
                "type": "number",
                "minimum": -MAX_RAW_DEG,
                "maximum": MAX_RAW_DEG,
                "description": "Left antenna in degrees: 0 straight up, positive forward, negative back.",
            },
            "right": {
                "type": "number",
                "minimum": -MAX_RAW_DEG,
                "maximum": MAX_RAW_DEG,
                "description": "Right antenna in degrees: 0 straight up, positive forward, negative back.",
            },
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Queue an antenna move."""
        preset_raw = kwargs.get("preset")
        left_raw, right_raw = kwargs.get("left"), kwargs.get("right")
        logger.info("Tool call: antennas preset=%s left=%s right=%s", preset_raw, left_raw, right_raw)

        if isinstance(preset_raw, str) and preset_raw.strip():
            preset = ALIASES.get(preset_raw.strip().lower(), preset_raw.strip().lower())
            if preset not in PRESETS:
                return {"error": f"preset must be one of: {', '.join(PRESETS)}"}
            keyframes = _keyframes(preset)
            hold = 0.0 if preset in ("wiggle", "neutral") else HOLD_SECONDS
            status: Dict[str, Any] = {"status": f"antennas {preset}"}
        elif left_raw is not None or right_raw is not None:
            left = _degrees(0.0 if left_raw is None else left_raw, "left")
            right = _degrees(0.0 if right_raw is None else right_raw, "right")
            if isinstance(left, str):
                return {"error": left}
            if isinstance(right, str):
                return {"error": right}
            # The SDK takes (right, left); the left antenna tips forward for negative angles.
            target: Antennas = (float(np.deg2rad(right)), float(np.deg2rad(-left)))
            keyframes = [(STEP_SECONDS, target)]
            hold = HOLD_SECONDS
            status = {"status": "antennas set", "left_deg": round(left), "right_deg": round(right)}
        else:
            return {"error": "give a preset, or left and right in degrees"}

        try:
            move = AntennaMove(keyframes, hold_seconds=hold)
            deps.movement_manager.queue_move(move)
            deps.movement_manager.set_moving_state(move.duration)
            return status
        except Exception as e:
            logger.error("antennas failed")
            return {"error": f"antennas failed: {type(e).__name__}: {e}"}
