from __future__ import annotations
import time
import asyncio
import logging
from abc import ABC, abstractmethod
from typing import TypeAlias, TypedDict
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.streaming import AdditionalOutputs, AsyncStreamHandler, wait_for_item
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.background_tool_manager import BackgroundToolManager


logger = logging.getLogger(__name__)


AudioFrame: TypeAlias = tuple[int, NDArray[np.int16]]
HandlerOutput: TypeAlias = AudioFrame | AdditionalOutputs | None
QueueItem: TypeAlias = AudioFrame | AdditionalOutputs

FINISH_SPEAKING_TIMEOUT_S = 30.0  # longest a pending sleep waits for the goodbye to play out


class VADStatus(TypedDict):
    """Snapshot of local speech detection and playback interruption state."""

    timestamp: float
    available: bool
    probability: float | None
    local_speech: bool
    server_speech: bool
    listening: bool
    barge_in_candidate: bool
    playback_gain: float


class ConversationHandler(AsyncStreamHandler, ABC):
    """Shared app handler contract and activity tracking for realtime conversation backends."""

    deps: ToolDependencies
    tool_manager: BackgroundToolManager
    output_queue: asyncio.Queue[QueueItem]
    last_activity_time: float
    # When local speech detection last heard the user (time.monotonic()), or None.
    last_local_speech_at: float | None = None
    _activity_observer: Callable[[str], None] | None = None
    _transcript_observer: Callable[[str, str, bool], None] | None = None
    _latency_observer: Callable[[dict[str, int | str | None]], None] | None = None
    _vad_observer: Callable[[VADStatus], None] | None = None

    def __init__(self) -> None:
        """Initialize the stream handler and shared activity tracking."""
        super().__init__()
        self.paced_playback = False
        self.playback_gain = 1.0
        self.playback_epoch = 0
        self.playback_frame_epochs: dict[int, int] = {}
        self.playback_until = 0.0
        self.playback_pending_frames = 0
        self.playback_ready = asyncio.Event()
        self.playback_ready.set()
        self.last_activity_time = time.monotonic()
        # Set by the stream once start-up has settled (see LocalStream); the startup greeting waits for it.
        # None: no stream holds it back.
        self.greeting_gate: asyncio.Event | None = None

    def set_activity_observer(self, observer: Callable[[str], None] | None) -> None:
        """Attach or detach an activity observer. Pass None to clear."""
        self._activity_observer = observer

    def set_transcript_observer(self, observer: Callable[[str, str, bool], None] | None) -> None:
        """Attach/detach a transcript observer, called (role, text, final)."""
        self._transcript_observer = observer

    def set_latency_observer(self, observer: Callable[[dict[str, int | str | None]], None] | None) -> None:
        """Attach/detach a per-response latency observer. Pass None to clear."""
        self._latency_observer = observer

    def set_vad_observer(self, observer: Callable[[VADStatus], None] | None) -> None:
        """Attach or detach an observer for local VAD diagnostics."""
        self._vad_observer = observer

    def _emit_transcript(self, role: str, text: str, final: bool = True) -> None:
        """Forward one transcript chunk to the observer, if attached."""
        observer = self._transcript_observer
        if observer is not None and text:
            try:
                observer(role, text, final)
            except Exception:
                logger.debug("transcript observer raised (ignored)", exc_info=True)

    def _emit_latency(self, latency: dict[str, int | str | None]) -> None:
        """Forward one response's latency breakdown to the observer, if attached."""
        if self._latency_observer is not None:
            try:
                self._latency_observer(latency)
            except Exception:
                logger.debug("latency observer raised (ignored)", exc_info=True)

    def _mark_activity(self, reason: str) -> None:
        """Record conversation activity, for the idle routine and the inactivity timeout."""
        self.last_activity_time = time.monotonic()
        logger.debug("last activity time updated to %s (%s)", self.last_activity_time, reason)
        if self._activity_observer is not None:
            try:
                self._activity_observer(reason)
            except Exception:
                logger.debug("activity observer raised (ignored)", exc_info=True)

    def response_active(self) -> bool:
        """Return True while the model is producing a response. Backends override it."""
        return False

    def listening(self) -> bool:
        """Return True while the user is heard speaking. Backends override it."""
        return False

    def audio_frame_played(self, frame: object) -> None:
        """Note that the stream has started pushing ``frame`` (an output_queue frame) to the speaker.

        Called on the stream loop. Backends that measure latency override it.
        """

    def queue_effect(self, sample_rate: int, frame: NDArray[np.int16]) -> None:
        """Queue a sound effect to play after the audio already queued, like a frame of the reply.

        Called on the stream loop. A flush drops it with the rest. Backends that hold reply audio back override it,
        to queue it after that audio too.
        """
        self.playback_frame_epochs[id(frame)] = self.playback_epoch
        self.playback_pending_frames += 1  # counted until submitted, as the reply's frames are
        self.output_queue.put_nowait((sample_rate, frame))

    def mic_closed(self) -> None:
        """Forget hearing the user: the microphone stopped reaching the handler (muted, gated or held).

        Called on the stream loop. Backends that track listening override it.
        """

    async def emit(self) -> HandlerOutput:
        """Emit the next queued output."""
        return await wait_for_item(self.output_queue)

    async def finish_speaking(self, timeout: float = FINISH_SPEAKING_TIMEOUT_S) -> None:
        """Return once the assistant audio already produced has played out, or after ``timeout``."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.playback_pending_frames == 0 and time.monotonic() >= self.playback_until:
                return
            await asyncio.sleep(0.05)
        logger.warning("Speech still playing after %.0f s; not waiting any longer", timeout)

    @abstractmethod
    def _is_connected(self) -> bool:
        """Return whether the backend session/connection is currently open."""
        ...

    @abstractmethod
    async def start_up(self) -> None:
        """Start the realtime handler."""
        ...

    @abstractmethod
    async def shutdown(self) -> None:
        """Shut down the realtime handler."""
        ...

    @abstractmethod
    async def receive(self, frame: AudioFrame) -> None:
        """Receive an input audio frame."""
        ...

    @abstractmethod
    async def apply_personality(self, profile: str | None) -> str:
        """Apply a personality profile."""
        ...

    async def refresh_instructions(self) -> bool:
        """Rebuild the session instructions and push them to a live session.

        Long-term memory is part of the prompt, so erasing it only reaches the
        model once its instructions are replaced. Returns whether a live
        session was updated; False means the next session picks it up anyway.
        """
        return False

    async def refresh_tools(self) -> bool:
        """Push the current tool list to a live session; return whether one was updated."""
        return False

    @abstractmethod
    async def get_available_voices(self) -> list[str]:
        """Return voices available for the active backend."""
        ...

    @abstractmethod
    def get_current_voice(self) -> str:
        """Return the current voice."""
        ...

    @abstractmethod
    async def change_voice(self, voice: str) -> str:
        """Change the current voice."""
        ...

    @abstractmethod
    async def say(self, text: str) -> None:
        """Make the robot speak ``text`` now (injected turn; not verbatim TTS).

        The backend is speech-to-speech, so ``text`` is an instruction the
        model voices, not a guaranteed-literal string. Raises if no session is
        open.
        """
        ...

    @abstractmethod
    async def interrupt(self) -> None:
        """Stop playback and cancel the response still being generated."""
        ...
