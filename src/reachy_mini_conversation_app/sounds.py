"""Sound effects the model can play (the SDK's bundled sounds), and the chime alarms, reminders and timers ring with.

The model asks for a sound by a friendly name (``play_sound``); only the sounds listed here can play, so a tool
argument never names a file. The chime is generated here, not read from a file: it is local, always there, and
unlike any of the robot's expressive sounds, so it reads as "something is due".
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from reachy_mini.utils.constants import ASSETS_ROOT_PATH


# Friendly name -> the SDK asset it plays, with what it sounds like (for the tool's description).
SOUND_EFFECTS: dict[str, tuple[str, str]] = {
    "confused": ("confused1.wav", "a puzzled, questioning warble (about 6 s)"),
    "impatient": ("impatient1.wav", "an impatient huff (1 s)"),
    "ta_da": ("dance1.wav", "a short cheerful flourish (1 s)"),
    "count": ("count.wav", "a quick counting blip (under 1 s)"),
    "wake_up": ("wake_up.wav", "a bright waking-up chirp (under 1 s)"),
    "go_to_sleep": ("go_sleep.wav", "a sleepy winding-down sound (4 s)"),
}

# The chime: three bell-like notes going up (C6, E6, G6), each struck CHIME_NOTE_GAP_S after the last and ringing out
# over CHIME_DECAY_S, with a partial at twice its pitch for the bell's brightness. High notes carry best on the
# robot's small speaker.
CHIME_NOTES_HZ = (1046.5, 1318.5, 1568.0)
CHIME_NOTE_GAP_S = 0.18
CHIME_DECAY_S = 0.25
CHIME_SECONDS = 1.2
CHIME_ATTACK_S = 0.005  # a click-free start for each note
CHIME_FADE_S = 0.05  # and a click-free end for the chime


def sound_effect_path(name: str) -> str | None:
    """Return the file the sound effect ``name`` plays, or None unless it is one of ``SOUND_EFFECTS``."""
    effect = SOUND_EFFECTS.get(name)
    if effect is None:
        return None
    return str(Path(ASSETS_ROOT_PATH) / effect[0])


def chime(sample_rate: int) -> NDArray[np.float32]:
    """Return the chime as mono float32 samples at ``sample_rate``, peaking at 1."""
    times = np.arange(int(CHIME_SECONDS * sample_rate), dtype=np.float64) / sample_rate
    sound = np.zeros_like(times)
    for index, pitch in enumerate(CHIME_NOTES_HZ):
        since = times - index * CHIME_NOTE_GAP_S
        struck = since >= 0.0
        envelope = np.where(struck, np.exp(-np.maximum(since, 0.0) / CHIME_DECAY_S), 0.0)
        envelope *= np.clip(since / CHIME_ATTACK_S, 0.0, 1.0)
        tone = np.sin(2.0 * np.pi * pitch * since) + 0.3 * np.sin(4.0 * np.pi * pitch * since)
        sound += envelope * tone
    sound *= np.clip((CHIME_SECONDS - times) / CHIME_FADE_S, 0.0, 1.0)
    peak = float(np.max(np.abs(sound)))
    return (sound / peak if peak > 0.0 else sound).astype(np.float32)
