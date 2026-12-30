"""Sound effects: the play_sound tool's allowlist and volume, and sounds played in turn with the reply's audio."""

import time
import asyncio
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from functools import partial
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

import reachy_mini_conversation_app.console as console_mod
from reachy_mini_conversation_app.config import config, refresh_runtime_config_from_env
from reachy_mini_conversation_app.sounds import CHIME_SECONDS, SOUND_EFFECTS, chime, sound_effect_path
from reachy_mini_conversation_app.console import EFFECT_VOICE_PEAK, LocalStream
from reachy_mini_conversation_app.profile_toolsets import read_profile_default_tool_names
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.play_sound import PlaySound
from reachy_mini_conversation_app.conversation_handler import ConversationHandler


RATE = 16000


# --- the tool ----------------------------------------------------------------------------------------------------


def _deps(sounds: Any) -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), sounds=sounds)


def _sounds(seconds: float = 1.0) -> MagicMock:
    sounds = MagicMock()
    sounds.queue_sound = AsyncMock(return_value=seconds)
    return sounds


def test_every_sound_is_one_of_the_sdk_assets() -> None:
    """Each friendly name plays a file the SDK ships; the tool offers exactly these names."""
    assert set(SOUND_EFFECTS) == {"confused", "impatient", "ta_da", "count", "wake_up", "go_to_sleep"}
    for name in SOUND_EFFECTS:
        path = sound_effect_path(name)
        assert path is not None and Path(path).is_file(), name
    assert PlaySound.parameters_schema["properties"]["name"]["enum"] == list(SOUND_EFFECTS)
    for name in SOUND_EFFECTS:
        assert name in PlaySound.description


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["dance1", "dance1.wav", "../../etc/passwd", "/tmp/x.wav", "", "applause"])
async def test_only_the_listed_sounds_play(name: str) -> None:
    """A file name, a path or an unknown sound is refused: a tool argument never picks a file."""
    sounds = _sounds()
    result = await PlaySound()(_deps(sounds), name=name)
    assert "error" in result and "ta_da" in result["error"]
    sounds.queue_sound.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_sound_plays_at_the_sound_effect_volume(monkeypatch: pytest.MonkeyPatch) -> None:
    """ta_da plays the SDK's dance1.wav, at SOUND_EFFECT_VOLUME, queued after the reply; a friendly name in any case."""
    monkeypatch.setattr(config, "SOUND_EFFECT_VOLUME", 0.45)
    sounds = _sounds(0.99)
    result = await PlaySound()(_deps(sounds), name=" TA_DA ")
    assert result == {"status": "playing after your words", "sound": "ta_da", "seconds": 1.0}
    path, volume = sounds.queue_sound.await_args.args
    assert Path(path).name == "dance1.wav" and volume == 0.45


@pytest.mark.asyncio
async def test_no_sound_at_volume_zero_without_a_speaker_or_when_it_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """SOUND_EFFECT_VOLUME=0 turns sounds off; no stream, or a sound that could not play, is an error."""
    monkeypatch.setattr(config, "SOUND_EFFECT_VOLUME", 0.0)
    sounds = _sounds()
    assert "turned off" in (await PlaySound()(_deps(sounds), name="count"))["status"]
    sounds.queue_sound.assert_not_awaited()
    monkeypatch.setattr(config, "SOUND_EFFECT_VOLUME", 0.6)
    assert "unavailable" in (await PlaySound()(_deps(None), name="count"))["error"]
    assert "could not be played" in (await PlaySound()(_deps(_sounds(0.0)), name="count"))["error"]


def test_the_sound_is_the_last_beat_and_a_default_tool() -> None:
    """No spoken follow-up after the sound; the default personality offers the tool."""
    assert PlaySound.needs_response is False
    assert "play_sound" in read_profile_default_tool_names("default")


@pytest.mark.parametrize(
    ("raw", "volume"), [(None, 0.6), ("0.3", 0.3), ("0", 0.0), ("4", 1.0), ("-1", 0.6), ("x", 0.6)]
)
def test_the_sound_effect_volume_setting(monkeypatch: pytest.MonkeyPatch, raw: str | None, volume: float) -> None:
    """SOUND_EFFECT_VOLUME defaults to 0.6, is capped at 1 (as loud as the voice), and ignores a bad value."""
    if raw is None:
        monkeypatch.delenv("SOUND_EFFECT_VOLUME", raising=False)
    else:
        monkeypatch.setenv("SOUND_EFFECT_VOLUME", raw)
    refresh_runtime_config_from_env()
    try:
        assert config.SOUND_EFFECT_VOLUME == volume
    finally:
        monkeypatch.delenv("SOUND_EFFECT_VOLUME", raising=False)
        refresh_runtime_config_from_env()


def test_the_chime_rings_out_cleanly() -> None:
    """The chime peaks at 1, starts and ends silent (no click), and lasts CHIME_SECONDS."""
    sound = chime(RATE)
    assert sound.dtype == np.float32 and sound.size == int(CHIME_SECONDS * RATE)
    assert float(np.max(np.abs(sound))) == pytest.approx(1.0)
    assert abs(float(sound[0])) < 1e-3 and abs(float(sound[-1])) < 1e-3


# --- the stream: queued after the reply's audio ------------------------------------------------------------------


def _speak(handler: MagicMock, seconds: float) -> np.ndarray:
    """Queue a frame of the reply, as the realtime handler does."""
    frame = np.full((1, int(seconds * RATE)), 1000, dtype=np.int16)
    handler.playback_frame_epochs[id(frame)] = handler.playback_epoch
    handler.playback_pending_frames += 1
    handler.output_queue.put_nowait((RATE, frame))
    return frame


def _handler() -> MagicMock:
    """Return the parts of a conversation handler the stream plays from, with the shared queue_effect."""
    handler = MagicMock()
    handler.output_queue = asyncio.Queue()
    handler.playback_epoch = 0
    handler.playback_frame_epochs = {}
    handler.playback_pending_frames = 0
    handler.playback_until = 0.0
    handler.playback_ready = asyncio.Event()
    handler.playback_ready.set()
    handler.playback_gain = 1.0
    handler.paced_playback = False
    handler.queue_effect = partial(ConversationHandler.queue_effect, handler)
    handler.emit = partial(ConversationHandler.emit, handler)
    return handler


def _stream(decoded: np.ndarray | None = None) -> tuple[LocalStream, MagicMock, list[np.ndarray], MagicMock]:
    pushed: list[np.ndarray] = []
    nap = MagicMock()
    holds: list[tuple[int, float]] = []
    nap.hold_mic_for.side_effect = lambda seconds: holds.append((len(pushed), seconds))
    nap.holds = holds
    media = SimpleNamespace(
        audio=SimpleNamespace(clear_player=MagicMock()),
        backend=None,
        get_output_audio_samplerate=lambda: RATE,
        push_audio_sample=lambda samples: pushed.append(np.array(samples, copy=True)),
    )
    handler = _handler()
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), nap=nap)
    stream = LocalStream(handler, SimpleNamespace(media=media), tool_deps=deps)  # type: ignore[arg-type]
    return stream, handler, pushed, nap


async def _play_out(stream: LocalStream, handler: MagicMock) -> None:
    """Run the play loop until everything queued has been pushed."""
    task = asyncio.create_task(stream.play_loop())
    deadline = time.monotonic() + 3.0
    while (handler.playback_pending_frames > 0 or not handler.output_queue.empty()) and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    stream._stop_event.set()
    await asyncio.wait_for(task, 2.0)


def test_the_stream_is_the_tools_sound_player() -> None:
    """The stream hands itself to the tools, so play_sound and the chime play through its playback path."""
    stream, _handler, _pushed, _nap = _stream()
    assert stream._tool_deps is not None and stream._tool_deps.sounds is stream


@pytest.mark.asyncio
async def test_a_sound_is_queued_behind_the_reply_at_its_volume(monkeypatch: pytest.MonkeyPatch) -> None:
    """The sound's peak is the volume times the voice's; it goes after the reply's queued audio, counted like it."""
    recording = (0.2 * np.sin(np.linspace(0.0, 40.0 * np.pi, 8000))).astype(np.float32)
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: recording)
    stream, handler, _pushed, nap = _stream()
    _speak(handler, 0.3)
    assert await stream.queue_sound("/sounds/dance1.wav", 0.5) == pytest.approx(0.5)
    frames = [item[1] for item in handler.output_queue._queue]  # type: ignore[attr-defined]
    assert [frame.size for frame in frames] == [4800, 8000]
    sound = frames[1]
    assert sound.dtype == np.int16 and sound.shape == (1, 8000)
    assert int(np.max(np.abs(sound))) == pytest.approx(0.5 * EFFECT_VOICE_PEAK * 32767, abs=2)
    assert handler.playback_frame_epochs[id(sound)] == handler.playback_epoch
    assert handler.playback_pending_frames == 2
    nap.hold_mic_for.assert_not_called()  # not yet: the reply plays first, and the user may still barge in


@pytest.mark.asyncio
async def test_a_sound_that_is_silent_or_undecodable_is_not_queued(monkeypatch: pytest.MonkeyPatch) -> None:
    """Silence is not blown up to the voice's loudness, a broken file is not played: 0.0 and nothing queued."""
    stream, handler, _pushed, _nap = _stream()
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: np.zeros(800, dtype=np.float32))
    assert await stream.queue_sound("/sounds/silence.wav", 0.6) == 0.0

    def fail(path: str, rate: int) -> np.ndarray:
        raise RuntimeError("no decoder")

    monkeypatch.setattr(console_mod, "decode_sound_file", fail)
    assert await stream.queue_sound("/sounds/broken.wav", 0.6) == 0.0
    assert handler.output_queue.empty() and handler.playback_pending_frames == 0


@pytest.mark.asyncio
async def test_the_chime_is_queued_as_loud_as_the_voice() -> None:
    """The chime of an alarm or timer plays at the voice's peak, queued like any sound."""
    stream, handler, _pushed, _nap = _stream()
    assert await stream.queue_chime() == pytest.approx(CHIME_SECONDS)
    frame = handler.output_queue.get_nowait()[1]
    assert int(np.max(np.abs(frame))) == pytest.approx(EFFECT_VOICE_PEAK * 32767, abs=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("paced", [False, True])
async def test_a_queued_sound_plays_after_the_speech_and_holds_the_mic_only_then(
    monkeypatch: pytest.MonkeyPatch, paced: bool
) -> None:
    """Speech, then the sound: pushed in that order through the playback clock; the mic is held once the sound starts.

    Paced or not (when not, everything is pushed at once), the user can interrupt the speech before it.
    """
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: np.full(1600, 0.5, dtype=np.float32))
    stream, handler, pushed, nap = _stream()
    held_at: list[float] = []
    nap.hold_mic_for.side_effect = lambda seconds: held_at.append(time.monotonic()) or nap.holds.append((0, seconds))
    handler.paced_playback = paced
    _speak(handler, 0.3)
    await stream.queue_sound("/sounds/count.wav", 1.0)
    started = time.monotonic()
    await _play_out(stream, handler)
    await _until_held(held_at)

    assert sum(chunk.size for chunk in pushed) == 4800 + 1600
    assert float(np.max(np.abs(np.concatenate(pushed)[4800:]))) == pytest.approx(EFFECT_VOICE_PEAK, rel=1e-3)
    assert len(nap.holds) == 1
    assert held_at[0] - started == pytest.approx(0.3, abs=0.08)  # when the speech has played, not before
    assert nap.holds[0][1] == pytest.approx(0.1)  # for the sound's length
    assert stream._playback_clock >= started + 0.4  # the clock ran past the speech and the sound
    assert handler.playback_until == pytest.approx(stream._playback_clock + 0.1)
    assert stream._queued_effects == {}


async def _until_held(held_at: list[float], timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not held_at and time.monotonic() < deadline:
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_a_barge_in_drops_a_queued_sound(monkeypatch: pytest.MonkeyPatch) -> None:
    """The user interrupts before the sound has played: the flush drops it with the speech, and no mic hold follows."""
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: np.full(1600, 0.5, dtype=np.float32))
    stream, handler, pushed, nap = _stream()
    _speak(handler, 0.2)
    await stream.queue_sound("/sounds/count.wav", 1.0)
    await stream.clear_audio_queue()
    assert handler.output_queue.empty() and handler.playback_pending_frames == 0
    assert stream._queued_effects == {}
    await _play_out(stream, handler)
    assert pushed == []
    nap.hold_mic_for.assert_not_called()


@pytest.mark.asyncio
async def test_a_barge_in_after_the_sound_was_pushed_cancels_its_mic_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unpaced, the sound is pushed with the speech and its hold waits for it; an interruption first cancels both."""
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: np.full(1600, 0.5, dtype=np.float32))
    stream, handler, pushed, nap = _stream()
    _speak(handler, 0.3)
    await stream.queue_sound("/sounds/count.wav", 1.0)
    await _play_out(stream, handler)
    assert sum(chunk.size for chunk in pushed) == 4800 + 1600  # all with the SDK, the sound not yet audible
    assert len(stream._effect_holds) == 1
    await stream.clear_audio_queue()  # the user speaks: the SDK's queue is flushed, the sound with it
    stream._robot.media.audio.clear_player.assert_called_once()
    await asyncio.sleep(0.45)
    nap.hold_mic_for.assert_not_called()
    assert stream._effect_holds == []


@pytest.mark.asyncio
async def test_a_sound_from_before_a_flush_is_skipped_and_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sound still queued from an older playback epoch is not played, and the stream stops tracking it."""
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: np.full(1600, 0.5, dtype=np.float32))
    stream, handler, pushed, nap = _stream()
    await stream.queue_sound("/sounds/count.wav", 1.0)
    handler.playback_epoch += 1  # flushed, the queue not drained yet
    handler.playback_pending_frames = 0
    await _play_out(stream, handler)
    assert pushed == [] and stream._queued_effects == {}
    nap.hold_mic_for.assert_not_called()


@pytest.mark.asyncio
async def test_a_sound_decoded_across_an_interruption_is_not_queued(monkeypatch: pytest.MonkeyPatch) -> None:
    """The user interrupts while the sound is decoded: it would play into their turn, so it is not queued."""
    stream, handler, _pushed, _nap = _stream()

    def decode_then_flush(path: str, rate: int) -> np.ndarray:
        handler.playback_epoch += 1  # a flush on the stream loop, meanwhile
        return np.full(1600, 0.5, dtype=np.float32)

    monkeypatch.setattr(console_mod, "decode_sound_file", decode_then_flush)
    assert await stream.queue_sound("/sounds/count.wav", 1.0) == 0.0
    assert handler.output_queue.empty() and stream._queued_effects == {}


@pytest.mark.asyncio
async def test_a_new_handler_forgets_the_old_ones_sounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sounds queued on a handler that is replaced never play: the stream stops tracking them."""
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: np.full(1600, 0.5, dtype=np.float32))
    stream, _handler, _pushed, _nap = _stream()
    await stream.queue_sound("/sounds/count.wav", 1.0)
    assert len(stream._queued_effects) == 1
    stream._install_handler(_handler())
    assert stream._queued_effects == {} and stream._effect_holds == []
