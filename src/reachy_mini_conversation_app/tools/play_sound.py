import logging
from typing import Any, Dict

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.sounds import SOUND_EFFECTS, sound_effect_path
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class PlaySound(Tool):
    """Play one of the robot's sound effects, after what it is saying."""

    name = "play_sound"
    description = (
        "Play a short sound effect through your speaker. It plays right after what you say in this reply, never "
        "over it. Use it sparingly, as a finishing touch: when a sound fits the moment better than words (ta_da to "
        "reveal something or finish a trick, confused when truly puzzled, impatient when teasingly kept waiting), "
        "or when the user asks for one. At most one per reply, never instead of answering, and not in every reply. "
        "The sounds: " + "; ".join(f"{name}: {what}" for name, (_file, what) in SOUND_EFFECTS.items()) + "."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "enum": list(SOUND_EFFECTS),
                "description": "Which sound to play.",
            },
        },
        "required": ["name"],
    }
    # The sound is the answer's last beat: no spoken follow-up after it.
    needs_response = False

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Queue the sound after the reply's audio."""
        name = str(kwargs.get("name") or "").strip().lower()
        logger.info("Tool call: play_sound name=%s", name)
        path = sound_effect_path(name)
        if path is None:
            return {"error": f"unknown sound {name!r}; choose one of: {', '.join(SOUND_EFFECTS)}"}
        if deps.sounds is None:
            return {"error": "sound effects are unavailable in this runtime"}
        if config.SOUND_EFFECT_VOLUME <= 0.0:
            return {"status": "sound effects are turned off (SOUND_EFFECT_VOLUME=0)"}
        seconds = await deps.sounds.queue_sound(path, config.SOUND_EFFECT_VOLUME)
        if seconds <= 0.0:
            return {"error": f"the {name} sound could not be played"}
        return {"status": "playing after your words", "sound": name, "seconds": round(seconds, 1)}
