import json
import math
import time
import uuid
import base64
import random
import asyncio
import logging
from typing import TYPE_CHECKING, Any, Final, Tuple, Optional
from collections import deque
from urllib.parse import urlsplit, urlunsplit
from collections.abc import Callable

import httpx
import numpy as np
from openai import AsyncOpenAI
from pydantic import Field, BaseModel
from numpy.typing import NDArray
from huggingface_hub import get_token
from typing_extensions import Literal, TypedDict
from openai.types.realtime import (
    AudioTranscriptionParam,
    RealtimeAudioConfigParam,
    RealtimeToolsConfigParam,
    RealtimeFunctionToolParam,
    RealtimeAudioConfigInputParam,
    RealtimeAudioConfigOutputParam,
    RealtimeSessionCreateRequestParam,
)
from websockets.exceptions import ConnectionClosed, ConnectionClosedError
from openai.types.realtime.realtime_audio_input_turn_detection_param import ServerVad

from reachy_mini_conversation_app.tools import core_tools
from reachy_mini_conversation_app.config import (
    HF_LOCAL_CONNECTION_MODE,
    config,
    get_default_voice,
    set_custom_profile,
    get_available_voices,
    get_hf_direct_ws_url,
    parse_hf_realtime_url,
    get_hf_connection_selection,
)
from reachy_mini_conversation_app.prompts import (
    get_session_voice,
    get_session_language,
    get_session_instructions,
    get_session_greeting_prompt,
)
from reachy_mini_conversation_app.gestures import (
    GestureKind,
    GestureLibrary,
    prepare_gesture_session,
    fetch_optimized_model_in_background,
)
from reachy_mini_conversation_app.streaming import AdditionalOutputs, audio_to_int16
from reachy_mini_conversation_app.audio.local_vad import SileroVAD
from reachy_mini_conversation_app.tools.core_tools import (
    ACCESSORY_PERSONALITY_TOOL_NAME,
    ToolSpec,
    ToolDependencies,
    get_tool_specs,
)
from reachy_mini_conversation_app.conversation_handler import (
    FINISH_SPEAKING_TIMEOUT_S,
    VADStatus,
    ConversationHandler,
)
from reachy_mini_conversation_app.tools.background_tool_manager import (
    ToolCallRoutine,
    ToolNotification,
    BackgroundToolManager,
)


if TYPE_CHECKING:
    from openai.resources.realtime.realtime import AsyncRealtimeConnection


logger = logging.getLogger(__name__)

_RESPONSE_DONE_TIMEOUT: Final[float] = 30.0
_RESPONSE_REJECTION_RETRY_DELAY: Final[float] = 0.5
# A microphone frame that cannot be sent for this long means a dead link.
AUDIO_SEND_TIMEOUT_S: Final[float] = 5.0
# The gesture model loads this long after the first reply has finished playing, checked at this interval.
_GESTURE_LOAD_MARGIN_S: Final[float] = 0.5
_GESTURE_LOAD_POLL_S: Final[float] = 0.25
# A gesture that follows another starts this long after it, so the movement loop has let the first one go.
_GESTURE_GAP_S: Final[float] = 0.15
# A user turn waits this long at most for the robot to get up from a nap (the wake-up move takes about 2.5 s).
_NAP_WAKE_TIMEOUT_S: Final[float] = 8.0
# A typed turn waits less: /rpc gives conversation.say 10 s in all.
_SAY_WAKE_TIMEOUT_S: Final[float] = 4.0
# Jitter buffer for reply audio. The server can stream a reply's audio slower than real time (a session's first
# reply), or pause between sentences (a short first sentence, then the next one's generation): played as it came,
# it cut in and out. So a reply's audio is held until config.PLAYBACK_PREBUFFER_S of it has arrived (the session's
# first reply; config.PLAYBACK_PREBUFFER_LATER_S for later ones, still more than a short first sentence), its audio
# is done, or it has waited _PREBUFFER_MAX_WAIT_S since its first delta. The added latency is the time that much
# audio takes to arrive: next to nothing for a stream well ahead of real time, up to the cap for a slow one. If
# playback runs dry mid-reply, the next audio is held again until _REBUFFER_S has arrived (or _REBUFFER_MAX_WAIT_S),
# so it resumes smoothly rather than chunk by chunk. Only reply audio: local sound effects play at once.
_PREBUFFER_MAX_WAIT_S: Final[float] = 2.5
_PLAYBACK_TAIL_S: Final[float] = 0.1  # the stream sets playback_until this long past the end of its audio
_REBUFFER_S: Final[float] = 0.3
_REBUFFER_MAX_WAIT_S: Final[float] = 1.0
# The startup greeting waits at most this long for start-up to settle (LocalStream's greeting gate), then greets.
_GREETING_MAX_WAIT_S: Final[float] = 30.0
# Then, while the user is heard or a response plays, it waits up to this long more, checking at this interval.
_GREETING_BUSY_WAIT_S: Final[float] = 10.0
_GREETING_BUSY_POLL_S: Final[float] = 0.1
# Speech starts remembered per user item, to tell the turn that asked for a nap from the next one.
_SPEECH_STARTS_KEPT: Final[int] = 16
# A background announcement (a timer ending) waits this long at most for a session, and for the user to stop
# speaking; it waits for the reply in progress as tool outputs do.
_ANNOUNCE_SESSION_WAIT_S: Final[float] = 120.0
_ANNOUNCE_SPEECH_WAIT_S: Final[float] = 15.0
_ANNOUNCE_POLL_S: Final[float] = 0.25
# Marks text the app adds to the conversation, so the model does not take it for the user's words.
_BACKGROUND_EVENT_MARKER: Final[str] = "[background event, not said by the user]"
# Server-measured stage timings the speech-to-speech backend attaches to response.done.
_TURN_LATENCY_METADATA_KEY: Final[str] = "speech_to_speech.turn_latency"
# speech-to-speech's tool follow-up protocol: a response.create naming the call ids whose
# outputs it answers (a JSON list, at most 512 characters). The server declines it with one
# of the codes below: a completed response already used those outputs (dropped), the user's
# turn is still open (kept until the turn commits or comes to nothing), or another call of
# the batch still has no output (dropped; the batch's last output asks again). None is shown.
_TOOL_FOLLOWUP_METADATA_KEY: Final[str] = "s2s_tool_followup_call_ids"
_TOOL_FOLLOWUP_METADATA_MAX_LEN: Final[int] = 512
_TOOL_FOLLOWUP_ANSWERED: Final[str] = "tool_followup_already_answered"
_TOOL_FOLLOWUP_USER_TURN_OPEN: Final[str] = "tool_followup_user_turn_open"
_FUNCTION_CALL_OUTPUT_PENDING: Final[str] = "function_call_output_pending"
_TOOL_FOLLOWUP_DROP_CODES: Final[frozenset[str]] = frozenset(
    {_TOOL_FOLLOWUP_ANSWERED, _TOOL_FOLLOWUP_USER_TURN_OPEN, _FUNCTION_CALL_OUTPUT_PENDING}
)
# Errors that answer a response.create.
_RESPONSE_CREATE_ERROR_CODES: Final[frozenset[str]] = _TOOL_FOLLOWUP_DROP_CODES | {
    "conversation_already_has_active_response"
}
# Requests held until a tool batch is complete; past this many the oldest is dropped.
_MAX_DEFERRED_CREATES: Final[int] = 8
# A parked follow-up whose turn neither ends nor hears speech for this long (speech-to-speech
# can leave a discarded segment's turn open) gets one plain response.create: unmarked, it is
# not held for the turn and takes over the reply the server prepared after the tool outputs.
_PARKED_FOLLOWUP_SAFETY_NET_S: Final[float] = 5.0
# It is only sent once the microphone has been heard, with no voice, for that long; until then
# it checks again this often. Without the local VAD, a frame this loud (int16 RMS, the level
# speech-to-speech treats as quiet) counts as voice: a low bar, so noise delays it, never speech.
_SAFETY_NET_RECHECK_S: Final[float] = 0.5
_VOICE_RMS_THRESHOLD: Final[float] = 150.0
# Client-only tag of that plain request: like a follow-up, a user turn with words answers it.
_SAFETY_NET_METADATA_KEY: Final[str] = "tool_followup_safety_net"
# Marks the NFC welcome line, the one request that may still speak during the NFC transition.
_NFC_WELCOME_METADATA_KEY: Final[str] = "nfc_welcome"
# Client event ids, echoed in error.event_id, tell which request an error answers.
_RESPONSE_CREATE_EVENT_PREFIX: Final[str] = "rc_"
_GREETING_DELETE_EVENT_PREFIX: Final[str] = "del_greet_"
# Marks the startup greeting's response (the server echoes response metadata) with its prompt's item id.
_GREETING_METADATA_KEY: Final[str] = "greeting_item_id"


def _tool_followup_metadata(call_ids: set[str]) -> str | None:
    """Return the follow-up marker for as many of ``call_ids`` as fit its size limit, or None."""
    marked: list[str] = []
    for call_id in sorted(call_ids):
        if len(json.dumps([*marked, call_id], separators=(",", ":"))) > _TOOL_FOLLOWUP_METADATA_MAX_LEN:
            break
        marked.append(call_id)
    return json.dumps(marked, separators=(",", ":")) if marked else None


def _create_metadata(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return the metadata of queued response.create kwargs, or an empty dict."""
    response = kwargs.get("response")
    metadata = response.get("metadata") if isinstance(response, dict) else None
    return metadata if isinstance(metadata, dict) else {}


def _is_tool_followup(kwargs: dict[str, Any]) -> bool:
    """Whether queued response.create kwargs are a tool follow-up."""
    return _TOOL_FOLLOWUP_METADATA_KEY in _create_metadata(kwargs)


def _followup_call_ids(kwargs: dict[str, Any]) -> set[str]:
    """Return the call ids a queued tool follow-up names."""
    try:
        call_ids = json.loads(_create_metadata(kwargs).get(_TOOL_FOLLOWUP_METADATA_KEY) or "[]")
    except (TypeError, ValueError):
        return set()
    return {c for c in call_ids if isinstance(c, str)} if isinstance(call_ids, list) else set()


def _user_turn_answers(kwargs: dict[str, Any]) -> bool:
    """Whether a user turn with words makes queued response.create kwargs unneeded."""
    metadata = _create_metadata(kwargs)
    return _TOOL_FOLLOWUP_METADATA_KEY in metadata or _SAFETY_NET_METADATA_KEY in metadata


def _is_nfc_welcome(kwargs: dict[str, Any]) -> bool:
    """Whether queued response.create kwargs are the NFC welcome line."""
    return _NFC_WELCOME_METADATA_KEY in _create_metadata(kwargs)


def _greeting_item_of(kwargs: dict[str, Any]) -> str | None:
    """Return the greeting prompt item that queued response.create kwargs answer, if any."""
    item_id = _create_metadata(kwargs).get(_GREETING_METADATA_KEY)
    return item_id if isinstance(item_id, str) else None


class InputTranscriptChunksByItem(BaseModel):
    """Current item_id and its accumulated deltas. Only one item at a time."""

    item_id: str | None = None
    deltas: list[str] = Field(default_factory=list)


def to_realtime_tools_config(tool_specs: list[ToolSpec]) -> RealtimeToolsConfigParam:
    """Convert app tool specs to the OpenAI-compatible realtime session shape."""
    realtime_tools: RealtimeToolsConfigParam = []
    for spec in tool_specs:
        realtime_tools.append(
            RealtimeFunctionToolParam(
                type="function",
                name=spec["name"],
                description=spec["description"],
                parameters=spec["parameters"],
            )
        )
    return realtime_tools


class HFNativeRateAudioPCM(TypedDict):
    """Hugging Face extension for native-rate PCM audio."""

    type: Literal["audio/pcm"]
    rate: None


def _native_rate_audio_pcm() -> HFNativeRateAudioPCM:
    """Return the Hugging Face native-rate PCM config."""
    return {"type": "audio/pcm", "rate": None}


def _abort_realtime_connection(connection: Any) -> None:
    """Drop the realtime websocket's socket at once.

    A graceful close() would queue behind the stuck write. The session loop then
    sees the connection closed and takes its usual reconnect path.
    """
    try:
        # The OpenAI SDK keeps the websockets connection private.
        connection._connection.transport.abort()
    except Exception as e:
        logger.warning("Could not abort the realtime connection: %s", e)


def _parse_turn_latency(metadata: dict[str, str] | None) -> dict[str, int | str | None] | None:
    """Convert response.done turn-latency metadata to ms; None when absent or malformed."""
    raw = (metadata or {}).get(_TURN_LATENCY_METADATA_KEY)
    if raw is None:
        return None
    try:
        turn_latency = json.loads(raw)
    except (TypeError, ValueError) as e:
        logger.warning("Ignoring malformed turn latency metadata: %s", e)
        return None
    if not isinstance(turn_latency, dict):
        return None
    latency: dict[str, int | str | None] = {}
    for stage in ("vad_decision", "stt", "llm", "tts_ttfa", "e2e", "hold"):
        seconds = turn_latency.get(f"{stage}_s")
        if isinstance(seconds, (int, float)) and math.isfinite(seconds):
            latency[f"{stage}_ms"] = round(seconds * 1000)
        else:
            latency[f"{stage}_ms"] = None
    for field in ("smart_status", "status"):
        value = turn_latency.get(field)
        latency[field] = value if isinstance(value, str) else None
    return latency


def _redact_url_for_log(url: str) -> str:
    """Return ``url`` without userinfo, query string or fragment, which can carry credentials."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<unparseable URL>"
    return urlunsplit((parts.scheme, parts.netloc.rpartition("@")[2], parts.path, "", ""))


def _build_openai_compatible_client_from_realtime_url(
    realtime_url: str,
    bearer_token: str | None,
) -> tuple[AsyncOpenAI, dict[str, str]]:
    """Build an OpenAI-compatible realtime client from a direct websocket/base URL."""
    parsed = parse_hf_realtime_url(realtime_url)
    client = AsyncOpenAI(
        api_key=bearer_token or "DUMMY",
        base_url=parsed.base_url,
        websocket_base_url=parsed.websocket_base_url,
    )
    return client, parsed.connect_query


def _log_typed_turn_failure(sending: "asyncio.Future[None]") -> None:
    """Log a typed turn that failed to send, its caller gone (cancelled) or not: the error is never lost."""
    if sending.cancelled():
        return
    error = sending.exception()
    if error is not None:
        logger.error("Sending a typed turn failed: %s: %s", type(error).__name__, error)


class HuggingFaceRealtimeHandler(ConversationHandler):
    """Realtime stream handler for the Hugging Face OpenAI-compatible endpoint."""

    SAMPLE_RATE = 16000

    def __init__(
        self,
        deps: ToolDependencies,
        instance_path: Optional[str] = None,
    ):
        """Initialize the handler."""
        super().__init__()

        self.deps = deps

        self.client: AsyncOpenAI
        self.connection: "AsyncRealtimeConnection | None" = None
        self.output_queue: "asyncio.Queue[Tuple[int, NDArray[np.int16]] | AdditionalOutputs]" = asyncio.Queue()

        self.instance_path = instance_path
        self._voice_override: str | None = None
        self._realtime_connect_query: dict[str, str] = {}

        # Debouncing for partial transcripts
        self.partial_transcript_task: asyncio.Task[None] | None = None
        self.partial_debounce_delay = 0.5  # seconds
        self.input_transcript_chunks_by_item = InputTranscriptChunksByItem()

        # Internal lifecycle flags
        self._connected_event: asyncio.Event = asyncio.Event()

        # Background tool manager
        self.tool_manager = BackgroundToolManager()

        # Response-in-progress guard: the Realtime API only allows one active
        # response per conversation at a time.  A dedicated worker task
        # (_response_sender_loop) dequeues and sends one request at a time
        self._pending_responses: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._response_done_event: asyncio.Event = asyncio.Event()
        self._response_done_event.set()
        self._response_started_or_rejected_event: asyncio.Event = asyncio.Event()
        self._last_response_rejected: bool = False
        # The server declined the request in flight: (error code, message).
        self._last_response_declined: tuple[str, str] | None = None
        # event_id of the latest response.create sent; errors naming another are late.
        self._pending_create_event_id: str | None = None
        # event_id of the greeting's latest response.create, and whether it was refused.
        self._greeting_create_event_id: str | None = None
        self._greeting_create_refused = False
        # A tool follow-up declined while the user's turn was open, with the user turn count then.
        # speech-to-speech answers that decline only while a turn is open, and every such turn
        # ends with input_audio_buffer.committed, so the turn's end sends it again.
        self._parked_followup: dict[str, Any] | None = None
        self._parked_followup_turns = 0
        self._parked_followup_safety_net: asyncio.Task[None] | None = None
        # When the microphone last delivered a frame, and last a frame with voice in it.
        self._mic_frame_at: float | None = None
        self._voice_at: float | None = None
        # User turns that ended (committed, or transcribed to nothing).
        self._turn_settles = 0
        # Bumped whenever held requests are forgotten; a request taken before then is not sent.
        self._held_requests_epoch = 0
        # Requests declined because a tool batch had no output yet; sent once it is complete.
        self._deferred_creates: list[dict[str, Any]] = []
        # Completed user turns; a tool follow-up queued before the latest one is stale.
        self._user_turns = 0
        self._turn_user_done_at: float | None = None
        self._turn_response_created_at: float | None = None
        self._turn_first_audio_at: float | None = None
        self._startup_greeting_sent = False
        self._greeting_item_id: str | None = None
        # The greeting's reply called tools: its prompt stays, as the user message the batch's
        # follow-up answers, until the turn's tools are answered.
        self._greeting_awaits_tool_followup = False
        # The greeting waiting for start-up to settle, and whether the user took a turn (spoke, transcribed to
        # something, or typed) before it went. Kept across a dropped session until the greeting is sent or skipped.
        self._greeting_task: asyncio.Task[None] | None = None
        self._greeting_preempted = False
        self._in_flight_tool_calls: set[str] = set()
        self._tool_batch_needs_response = False
        # A result of the batch speaks through its own flow (an NFC tag write): no follow-up.
        self._tool_batch_silent = False
        # Call ids whose outputs the batch's follow-up answers.
        self._tool_batch_call_ids: set[str] = set()
        self._local_vad: SileroVAD | None = None
        self._local_speech = False
        self._server_speech = False
        self._movement_listening = False
        self._local_audio_at: float | None = None
        self._last_vad_report_at = 0.0
        self._last_vad_flags: tuple[bool | float, ...] | None = None
        self._local_speech_timeout: asyncio.TimerHandle | None = None
        self.paced_playback = config.LOCAL_VAD_ENABLED and config.LOCAL_BARGE_IN_ENABLED
        self._active_response_id: str | None = None
        self._audio_response_id: str | None = None
        self._discarded_response_ids: deque[str] = deque(maxlen=32)
        self._playback_interrupted = False
        # Set once the robot is going to sleep: nothing may cut its last words short.
        self._finishing_speech = False
        self._gestures: GestureLibrary | None = None
        self._gestures_loading: asyncio.Task[None] | None = None
        self._gesture_task: asyncio.Task[None] | None = None
        self._gesture_epoch = 0  # bumped on every cancel; a match from an older epoch plays nothing
        self._pending_gesture: asyncio.TimerHandle | None = None
        self._gesture_ends_at = 0.0
        self._gesture_kind: GestureKind | None = None  # what the last scheduled gesture answered
        self._turn_had_reaction = False  # the user's latest turn got a gesture of its own
        self._reply_audio_ends_at = 0.0
        # The jitter buffer (see _PREBUFFER_MAX_WAIT_S): reply audio held back, the response it was last
        # buffering for, the playback epoch it was held in, and the timer that releases it anyway.
        self._held_audio: list[NDArray[np.int16]] = []
        self._held_seconds = 0.0
        self._held_target_s = 0.0
        self._held_epoch = 0
        self._holding = False
        self._hold_timer: asyncio.TimerHandle | None = None
        self._buffered_response_id: str | None = None
        # Replies buffered this session (the first gets the longer prebuffer), whether the latest response's audio
        # has yet to begin, and gestures waiting for their sentence's held audio: (text, seconds into the held audio).
        self._replies_buffered = 0
        self._audio_awaited = False
        self._gestures_awaiting_audio: list[tuple[str, float]] = []
        # Sound effects (play_sound) asked for while a response still streams its audio: (rate, frame, epoch).
        self._effects_after_reply: list[tuple[int, NDArray[np.int16], int]] = []
        # The latest reply's first frame, until it reaches the speaker, and when that reply was created.
        self._first_frame_id: int | None = None
        self._timed_response_id: str | None = None
        self._response_created_mono: float | None = None
        self._tool_call_response_id: str | None = None
        # Responses still under way that called a tool, for servers whose response.done lists no output.
        self._responses_calling_tools: set[str] = set()
        # When each recent user item's speech started (time.monotonic()), by item id.
        self._speech_started_at: dict[str, float] = {}

        self._nfc_retry_task: asyncio.Task[None] | None = None
        self._nfc_watchdog_task: asyncio.Task[None] | None = None
        # Timers that end, alarms and reminders are announced by the handler in charge, this one from now on.
        if deps.timers is not None:
            deps.timers.set_announcer(self.announce)
        if deps.alarms is not None:
            deps.alarms.set_announcer(self.announce, ready=self.can_announce)
        self._session_restart_requested = False
        # True from a successful tag write until the switch: blocks new responses.
        self._nfc_transition: bool = False
        self._explicit_response_pending: bool = False
        self._nfc_speech_done_event: asyncio.Event = asyncio.Event()
        self._nfc_speech_done_event.set()
        self._nfc_speech_start_time: float | None = None
        self._nfc_speech_samples: int = 0
        self._last_speech_start_time: float | None = None
        self._last_speech_samples: int = 0

    def _start_loading_gestures(self) -> None:
        """Load the gesture model once a reply, usually the greeting, has finished playing.

        Called after every reply, so turning gestures on in the settings takes effect without reconnecting.
        """
        if config.GESTURES_ENABLED and self._gestures_loading is None:
            self._gestures_loading = asyncio.create_task(self._load_gestures())

    async def _load_gestures(self) -> None:
        # The model's session was created before the conversation started. Reading the recorded moves still holds
        # Python's interpreter lock in short bursts, which can cut audio playing then. The conversation does not wait.
        while self.playback_pending_frames > 0 or self.playback_until > time.monotonic():
            await asyncio.sleep(_GESTURE_LOAD_POLL_S)
        await asyncio.sleep(_GESTURE_LOAD_MARGIN_S)
        try:
            self._gestures = await asyncio.to_thread(GestureLibrary)
        except Exception as exc:
            logger.warning("Gestures unavailable: %s", exc)
            return
        # Started with the original model, after an update: the optimized one is fetched for the next start.
        fetch_optimized_model_in_background()

    def _may_follow_reaction(self, kind: GestureKind) -> bool:
        """At "every_sentence", the robot's own confident gesture waits for the one answering the user to end."""
        return config.GESTURES_LEVEL == "every_sentence" and kind == "say" and self._gesture_kind == "react"

    def _play_gesture(self, text: str, kind: GestureKind, delay: float = 0.0) -> None:
        """Play the move matching ``text`` in ``delay`` seconds unless a gesture is already under way."""
        starts_at = time.monotonic() + delay
        if not config.GESTURES_ENABLED or self._gestures is None:
            return
        if starts_at < self._gesture_ends_at and not self._may_follow_reaction(kind):
            return
        # The reply's first sentence arrives while the user's is still being matched; it waits its turn.
        self._gesture_task = asyncio.create_task(
            self._match_gesture(self._gestures, text, kind, starts_at, self._gesture_epoch, after=self._gesture_task)
        )

    async def _match_gesture(
        self,
        gestures: GestureLibrary,
        text: str,
        kind: GestureKind,
        starts_at: float,
        epoch: int,
        after: asyncio.Task[None] | None = None,
    ) -> None:
        if after is not None:
            await asyncio.wait([after])  # waits even when that match was cancelled
            if epoch != self._gesture_epoch:
                return
            if starts_at < self._gesture_ends_at and not self._may_follow_reaction(kind):
                return
        # Matching takes tens of milliseconds on the robot, so it must not hold up the loop that forwards audio.
        try:
            move = await asyncio.to_thread(gestures.match, text, kind)
        except Exception as exc:
            logger.warning("Gesture matching failed: %s", exc)
            return
        if epoch != self._gesture_epoch:
            return
        if starts_at < self._gesture_ends_at:
            if move is None or not self._may_follow_reaction(kind):
                return
            # Both what the user said and this sentence called for a gesture: this one plays right after.
            starts_at = self._gesture_ends_at + _GESTURE_GAP_S
        elif move is None and kind == "say" and config.GESTURES_LEVEL == "every_sentence":
            # A calm move fills a sentence without a gesture, unless the robot already answered the user's turn.
            if self._turn_had_reaction:
                return
            move = gestures.calm_move()
        if move is None:
            return
        lead = starts_at - time.monotonic()  # negative when matching finished after the sentence started
        delay = max(0.0, lead)
        logger.info("Gesture %s for %s sentence starts in %+.2f s: %s", move.emotion_name, kind, lead, text)
        self._gesture_ends_at = time.monotonic() + delay + move.duration
        self._gesture_kind = kind
        if kind == "react":
            self._turn_had_reaction = True
        self._pending_gesture = asyncio.get_running_loop().call_later(
            delay, self.deps.movement_manager.play_gesture, move
        )

    def _cancel_gesture(self) -> None:
        self._gestures_awaiting_audio.clear()
        self._gesture_epoch += 1
        if self._gesture_task is not None:
            self._gesture_task.cancel()
        if self._pending_gesture is not None:
            self._pending_gesture.cancel()
        self.deps.movement_manager.cancel_gesture()
        self._gesture_ends_at = 0.0

    def _set_listening(self, *, local: bool | None = None, server: bool | None = None) -> None:
        if local is not None:
            self._local_speech = local
            if not local:
                self.playback_gain = 1.0
        if server is not None:
            self._server_speech = server
        listening = self._local_speech or self._server_speech
        if listening != self._movement_listening:
            self._movement_listening = listening
            self.deps.movement_manager.set_listening(listening)

        self._report_vad()

    def _report_vad(self) -> None:
        observer = self._vad_observer
        if observer is None or not logger.isEnabledFor(logging.DEBUG):
            return
        detector = self._local_vad
        candidate = detector is not None and detector.barge_in_candidate
        flags = (
            detector is not None,
            self._local_speech,
            self._server_speech,
            self._movement_listening,
            candidate,
            self.playback_gain,
        )
        now = time.monotonic()
        if flags == self._last_vad_flags and now - self._last_vad_report_at < 0.1:
            return
        self._last_vad_flags = flags
        self._last_vad_report_at = now
        status: VADStatus = {
            "timestamp": time.time(),
            "available": detector is not None,
            "probability": detector.speech_probability if detector is not None else None,
            "local_speech": self._local_speech,
            "server_speech": self._server_speech,
            "listening": self._movement_listening,
            "barge_in_candidate": candidate,
            "playback_gain": self.playback_gain,
        }
        try:
            observer(status)
        except Exception as exc:
            logger.warning("VAD observer failed: %s", exc)

    def _reset_listening(self) -> None:
        if self._local_speech_timeout is not None:
            self._local_speech_timeout.cancel()
            self._local_speech_timeout = None
        if self._local_vad is not None:
            self._local_vad.reset()
        self._local_audio_at = None
        self._set_listening(local=False, server=False)

    async def _interrupt_playback(
        self, *, audio_response_id: str | None = None, cancel_response_id: str | None = None
    ) -> None:
        if self._finishing_speech:
            return
        if audio_response_id is not None and audio_response_id != self._audio_response_id:
            return
        self._cancel_gesture()
        self._reply_audio_ends_at = 0.0
        self._drop_held_audio()
        if self._playback_interrupted:
            return
        self._playback_interrupted = True
        self.playback_gain = 0.0
        self._report_vad()
        self.deps.movement_manager.set_speaking(False)
        response_ids = (
            (audio_response_id, cancel_response_id)
            if audio_response_id is not None
            else (self._audio_response_id, self._active_response_id)
        )
        for response_id in response_ids:
            if response_id is not None and response_id not in self._discarded_response_ids:
                self._discarded_response_ids.append(response_id)
        try:
            if (
                cancel_response_id is not None
                and cancel_response_id == self._active_response_id
                and self.connection is not None
            ):
                await self.connection.response.cancel(response_id=cancel_response_id)
        except (ConnectionClosed, httpx.HTTPError, OSError) as exc:
            logger.warning("Failed to cancel locally interrupted response: %s", exc)
        finally:
            if self._clear_queue is not None:
                await self._clear_queue()
            self.playback_gain = 1.0

    def _hold_audio(self, target_s: float, max_wait_s: float) -> None:
        """Start holding reply audio back until ``target_s`` of it has arrived, ``max_wait_s`` at most."""
        self._holding = True
        self._held_target_s = target_s
        self._held_epoch = self.playback_epoch
        if self._hold_timer is not None:
            self._hold_timer.cancel()
        self._hold_timer = asyncio.get_running_loop().call_later(max_wait_s, self._release_held_audio)

    def _release_held_audio(self) -> None:
        """Send the held audio on to playback, unless a flush came since it was held; stop holding."""
        if self._hold_timer is not None:
            self._hold_timer.cancel()
            self._hold_timer = None
        held, self._held_audio = self._held_audio, []
        held_seconds, self._held_seconds = self._held_seconds, 0.0
        self._holding = False
        if self._held_epoch != self.playback_epoch:
            for frame in held:
                self.playback_frame_epochs.pop(id(frame), None)
            return  # flushed: the frames' count was cleared with it
        # What already plays ahead of the held audio (the reply's earlier part, or a previous reply).
        ahead = max(0.0, self.playback_until - _PLAYBACK_TAIL_S - time.monotonic())
        if held:
            # The held audio starts playing now, not when it arrived: the estimates made on arrival move with it.
            self._reply_audio_ends_at = max(self._reply_audio_ends_at, time.monotonic() + held_seconds)
            if self._last_speech_start_time is not None:
                loop_now = asyncio.get_running_loop().time()
                self._last_speech_start_time = max(
                    self._last_speech_start_time,
                    loop_now + held_seconds - self._last_speech_samples / self.SAMPLE_RATE,
                )
        for frame in held:
            self.output_queue.put_nowait((self.SAMPLE_RATE, frame))
        self._play_gestures_awaiting_audio(ahead)

    def _play_gestures_awaiting_audio(self, ahead: float = 0.0) -> None:
        """Schedule the gestures whose sentences' audio was held: each with its sentence, now that it plays."""
        waiting, self._gestures_awaiting_audio = self._gestures_awaiting_audio, []
        for text, offset in waiting:
            self._play_gesture(text, "say", delay=ahead + offset)

    def _drop_held_audio(self) -> None:
        """Forget held audio (an interruption), uncounting it: no flush may follow to clear the count."""
        if self._held_epoch == self.playback_epoch:
            self.playback_pending_frames = max(0, self.playback_pending_frames - len(self._held_audio))
        self._held_epoch = -1
        self._gestures_awaiting_audio.clear()
        self._effects_after_reply.clear()
        self._release_held_audio()

    def queue_effect(self, sample_rate: int, frame: NDArray[np.int16]) -> None:
        """Queue a sound effect after the reply's audio: all of it, once a response under way has sent its last.

        The model asks for a sound (play_sound) in a tool call, which a server may send before the audio of what it
        says in that response is all out (an early tool call). So while a response is under way the sound waits for
        its audio to be done; then the held audio is sent on, and the sound after it. Audio arriving later plays
        after the sound (a new reply's is held again as usual, while the sound plays). The sound itself is never
        held: it is whole, and has no stream to smooth. An interruption meanwhile drops it.
        """
        if self.connection is not None and self.response_active():
            self._effects_after_reply.append((sample_rate, frame, self.playback_epoch))
            return
        self._queue_effect_now(sample_rate, frame)

    def _queue_effect_now(self, sample_rate: int, frame: NDArray[np.int16]) -> None:
        if self._holding:
            self._release_held_audio()
        super().queue_effect(sample_rate, frame)
        # The next sentence's gesture waits for the sound too.
        self._reply_audio_ends_at = max(time.monotonic(), self._reply_audio_ends_at) + frame.size / sample_rate

    def _queue_effects_after_reply(self) -> None:
        """Queue the sounds that waited for the reply's audio; drop those from before a flush."""
        waiting, self._effects_after_reply = self._effects_after_reply, []
        for sample_rate, frame, epoch in waiting:
            if epoch == self.playback_epoch:
                self._queue_effect_now(sample_rate, frame)

    def _next_prebuffer_s(self) -> float:
        """Return how much of the next reply's audio to hold: more for the session's first reply."""
        return config.PLAYBACK_PREBUFFER_S if self._replies_buffered == 0 else config.PLAYBACK_PREBUFFER_LATER_S

    def audio_frame_played(self, frame: object) -> None:
        """Log when the reply's first audio reaches the speaker: the latency the user hears."""
        if self._first_frame_id is None or id(frame) != self._first_frame_id:
            return
        self._first_frame_id = None
        created = self._response_created_mono
        if created is not None:
            logger.info(
                "Turn latency: first audio played %.0f ms after response.created", (time.monotonic() - created) * 1000
            )

    def _playback_ran_dry(self) -> bool:
        """Return True if everything sent to playback has played: the reply's audio fell behind."""
        return self.playback_pending_frames == 0 and time.monotonic() > self.playback_until

    @staticmethod
    def _sanitize_tool_result_for_model(tool_name: str, tool_result: dict[str, Any]) -> dict[str, Any]:
        """Remove bulky transport-only fields before echoing tool output back to the model."""
        if tool_name == "camera" and "b64_im" in tool_result:
            sanitized = dict(tool_result)
            sanitized.pop("b64_im", None)
            sanitized["image_attached"] = True
            return sanitized
        return tool_result

    async def _wait_for_response_done_before_tool_result(self) -> bool:
        """Return whether the function-call response finished before sending tool output."""
        if self._response_done_event.is_set():
            return True

        try:
            await asyncio.wait_for(
                self._response_done_event.wait(),
                timeout=_RESPONSE_DONE_TIMEOUT,
            )
            return True
        except asyncio.TimeoutError:
            return False

    async def finish_speaking(self, timeout: float = FINISH_SPEAKING_TIMEOUT_S) -> None:
        """Let the response in progress be generated and played to its end, deaf to interruptions.

        The flag is never cleared: the only caller is the sleep sequence, which
        stops the app next, and hearing the room again would let a new turn
        start while the robot lies down.
        """
        self._finishing_speech = True
        self._reset_listening()
        deadline = time.monotonic() + timeout
        try:
            await asyncio.wait_for(self._response_done_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Response still being generated after %.0f s; not waiting any longer", timeout)
            return
        await super().finish_speaking(max(0.0, deadline - time.monotonic()))

    def _resolve_backend_voice(
        self,
        voice: str | None,
        *,
        source: str,
        fallback: str | None = None,
    ) -> str | None:
        """Return a backend-supported voice, optionally falling back when unsupported."""
        available_voices = get_available_voices()
        voice_value = (voice or "").strip()
        if not voice_value:
            return fallback

        voice_by_lowercase = {candidate.lower(): candidate for candidate in available_voices}
        normalized_voice = voice_by_lowercase.get(voice_value.lower())
        if normalized_voice is not None:
            return normalized_voice

        if voice:
            logger.warning(
                "Ignoring unsupported %s %r; expected one of %s",
                source,
                voice,
                available_voices,
            )
        return fallback

    def _get_session_config(self, tool_specs: list[ToolSpec]) -> RealtimeSessionCreateRequestParam:
        """Return the Hugging Face OpenAI-compatible session config."""
        return RealtimeSessionCreateRequestParam(
            type="realtime",
            instructions=get_session_instructions(self.instance_path),
            audio=RealtimeAudioConfigParam(
                input=RealtimeAudioConfigInputParam(
                    # The OpenAI SDK type only includes 24 kHz PCM, but the HF
                    # compatible server uses rate=None for native 16 kHz mode.
                    format=_native_rate_audio_pcm(),  # type: ignore[typeddict-item]
                    transcription=AudioTranscriptionParam(
                        model="gpt-4o-transcribe",
                        language=get_session_language(),
                    ),
                    turn_detection=ServerVad(type="server_vad", interrupt_response=True),
                ),
                output=RealtimeAudioConfigOutputParam(
                    format=_native_rate_audio_pcm(),  # type: ignore[typeddict-item]
                    voice=self.get_current_voice(),
                ),
            ),
            tools=to_realtime_tools_config(tool_specs),
            tool_choice="auto",
        )

    def _is_connected(self) -> bool:
        """Return whether the realtime connection is open."""
        return self.connection is not None

    def response_active(self) -> bool:
        """Return True while a model response is still active."""
        return not self._response_done_event.is_set()

    def listening(self) -> bool:
        """Return True while local or server speech detection hears the user."""
        return self._movement_listening

    def mic_closed(self) -> None:
        """Drop both listening votes: with no more audio, nothing would clear them.

        The server's VAD ends a speech segment only on the silence it hears. A mute (a wakeword service closing
        its turn) during one, often the robot's own reply heard as speech, left the server vote on with nothing
        to send the speech_stopped, so the robot kept "listening": no idle moves, and its antennas frozen.
        """
        if self._movement_listening or self._server_speech or self._local_speech:
            logger.debug("Microphone closed: no longer listening")
        self._reset_listening()

    async def _cancel_partial_transcript_task(self) -> None:
        if self.partial_transcript_task and not self.partial_transcript_task.done():
            self.partial_transcript_task.cancel()
            try:
                await self.partial_transcript_task
            except asyncio.CancelledError:
                pass

    async def change_voice(self, voice: str) -> str:
        """Change only the voice, updating the active session when possible."""
        default_voice = get_default_voice()
        resolved_voice = (
            self._resolve_backend_voice(voice, source="requested voice", fallback=default_voice) or default_voice
        )
        self._voice_override = resolved_voice
        if self.connection is not None:
            try:
                await self.connection.session.update(
                    session=RealtimeSessionCreateRequestParam(
                        type="realtime",
                        audio=RealtimeAudioConfigParam(
                            output=RealtimeAudioConfigOutputParam(
                                voice=resolved_voice,
                            ),
                        ),
                    ),
                )
                return f"Voice changed to {resolved_voice}."
            except Exception as e:
                logger.warning("Failed to update live session for voice change: %s", e)
                return "Voice change failed. Will take effect on next connection."
        return "Voice changed. Will take effect on next connection."

    def get_current_voice(self) -> str:
        """Return the voice currently selected for this handler."""
        default_voice = get_default_voice()
        voice = self._voice_override or get_session_voice(default=default_voice)
        return self._resolve_backend_voice(voice, source="session voice", fallback=default_voice) or default_voice

    async def refresh_instructions(self) -> bool:
        """Push freshly built instructions to the live session, if there is one."""
        if self.connection is None:
            return False
        await self.connection.session.update(
            session=RealtimeSessionCreateRequestParam(
                type="realtime",
                instructions=get_session_instructions(self.instance_path),
            ),
        )
        logger.info("Refreshed session instructions")
        return True

    async def refresh_tools(self) -> bool:
        """Push the current tool list to the live session, if there is one."""
        if self.connection is None:
            return False
        tool_specs = get_tool_specs()
        await self.connection.session.update(
            session=RealtimeSessionCreateRequestParam(
                type="realtime",
                tools=to_realtime_tools_config(tool_specs),
                tool_choice="auto",
            ),
        )
        logger.info("Refreshed session tools: %s", [tool["name"] for tool in tool_specs])
        return True

    async def apply_personality(self, profile: str | None, on_applied: Callable[[], None] | None = None) -> str:
        """Apply a personality to the active or next realtime connection.

        ``on_applied`` runs once the personality is in effect, before the
        session restart that follows it, which can take several seconds: a
        caller showing the personality need not wait for that.
        """
        previous_profile = config.REACHY_MINI_CUSTOM_PROFILE
        previous_voice_override = self._voice_override
        set_custom_profile(profile)
        # A voice picked from Settings is stored against the personality it was
        # picked for, so dropping the in-session override here is what lets the
        # incoming personality speak with its own.
        self._voice_override = None
        try:
            instructions = get_session_instructions(self.instance_path)
            voice = self.get_current_voice()
            core_tools.initialize_tools(force=True)
        except Exception as exc:
            set_custom_profile(previous_profile)
            self._voice_override = previous_voice_override
            logger.error("Failed to resolve personality %r: %s", profile, exc)
            return f"Failed to apply personality: {exc}"

        if on_applied is not None:
            try:
                on_applied()
            except Exception as exc:
                logger.warning("Personality applied callback failed: %s", exc)

        # A personality introduces itself when its session opens. Picking one in
        # the panel rebuilds the whole backend, so it gets that for free; a live
        # swap — an accessory placed on the reader — reuses this handler, whose
        # gate is still closed from the session before. Turns taken before do not count against it.
        self._startup_greeting_sent = False
        self._greeting_preempted = False
        self._greeting_item_id = None
        self._greeting_awaits_tool_followup = False

        if self.connection is not None:
            try:
                await self.connection.session.update(
                    session=RealtimeSessionCreateRequestParam(
                        type="realtime",
                        instructions=instructions,
                        audio=RealtimeAudioConfigParam(
                            output=RealtimeAudioConfigOutputParam(
                                voice=voice,
                            ),
                        ),
                    ),
                )
                logger.info("Applied personality via live update: %s", profile or "default")
            except Exception as exc:
                logger.warning("Live update failed; will restart session: %s", exc)

            try:
                await self._restart_session()
                return "Applied personality and restarted realtime session."
            except Exception as exc:
                logger.warning("Failed to restart session after apply: %s", exc)
                return "Applied personality. Will take effect on next connection."

        logger.info(
            "Applied personality recorded: %s (no live connection; will apply on next session)",
            profile or "default",
        )
        return "Applied personality. Will take effect on next connection."

    # ── NFC / RFID event injection methods ───────────────────────────────────

    async def _inject_system_event(self, text: str, response: dict[str, Any] | None = None) -> None:
        """Tell the model about an NFC event and ask it to respond."""
        if not self.connection:
            logger.debug("NFC event skipped, no active connection: %s", text)
            return
        await self.connection.conversation.item.create(
            item={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        )
        await self._safe_response_create(response=response or {})

    async def inject_blank_nfc_tag(self) -> None:
        """Notify the LLM that a blank NFC tag has been detected."""
        logger.info("inject_blank_nfc_tag: injecting blank NFC tag event")
        event_text = (
            "[System event — follow this exact sequence, do not skip steps:\n"
            "STEP 1 (this turn): An unknown object is on your head. React with curiosity. "
            "Ask the user ONE question: would they like to give it a personality? Wait for their answer.\n"
            "STEP 2 (only if user says yes, next turn): Ask them to describe the personality they want. "
            "Do NOT call create_accessory_personality yet. Wait for their description.\n"
            "STEP 3 (only after user has described the personality): "
            "Express — spontaneously and joyfully — that you feel this new personality growing in this accessory.\n"
            "THEN and only then call create_accessory_personality with name, instructions "
            "(must include a rule that responses stay short), and voice. "
            "NEVER call create_accessory_personality before the user has answered yes "
            "AND described the personality in their own words.\n"
            "If user says no at any point: react naturally and drop the topic.]"
        )
        await self._inject_system_event(
            event_text,
            response={
                "instructions": (
                    "An unfamiliar object is on your head. React with curiosity. "
                    "Ask the user if they'd like to give it a personality. "
                    "One or two sentences, warm and playful. Do NOT call any tool yet."
                ),
            },
        )

    async def abort_nfc_collection(self) -> None:
        """Reset the NFC transition when the tag is removed mid-flow (before switch)."""
        self._nfc_transition = False
        self._nfc_speech_done_event.set()

    async def _cancel_responses(self) -> None:
        """Cancel the in-flight response and drop the queued ones."""
        if self.connection is not None:
            try:
                await self.connection.response.cancel()
            except Exception:
                pass
        await self._forget_held_requests()

    async def stop_current_speech(self) -> None:
        """Cancel any in-flight LLM response and wait for buffered audio to finish playing."""
        await self._cancel_responses()
        try:
            await asyncio.wait_for(self._response_done_event.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("stop_current_speech: timed out waiting for response.done")
        start = self._last_speech_start_time
        samples = self._last_speech_samples
        sr = self.SAMPLE_RATE
        if start is not None and samples > 0 and sr > 0:
            remaining = start + samples / sr + 0.3 - asyncio.get_running_loop().time()
            logger.info(
                "stop_current_speech: %.2fs of speech, waiting %.2fs for buffer to drain",
                samples / sr,
                max(0.0, remaining),
            )
            if remaining > 0:
                await asyncio.sleep(remaining)
        else:
            await asyncio.sleep(0.3)
        logger.info("stop_current_speech: audio buffer cleared, movement can start")

    async def cancel_nfc_retry(self) -> None:
        """Stop nudging the user once the blank tag for a pending write shows up."""
        if self._nfc_retry_task is not None and not self._nfc_retry_task.done():
            self._nfc_retry_task.cancel()
            self._nfc_retry_task = None

    async def inject_nfc_write_result(self, success: bool, detail: str = "") -> None:
        """Have the model react to the tag write result; on success, pause dialogue until the switch."""
        if not self.connection:
            logger.debug("inject_nfc_write_result: no active connection, skipping")
            return
        logger.info("inject_nfc_write_result: success=%s detail=%r", success, detail)

        if not success:
            await self._inject_system_event(
                f"[System event: Something went wrong and the object could not be linked ({detail}). "
                "Tell the user lightly that something didn't work and they could try again.]"
            )
            return

        await self._cancel_responses()
        self._nfc_speech_done_event.clear()
        self._nfc_speech_start_time = None
        self._nfc_speech_samples = 0
        await self._inject_system_event(
            "[System event: The new personality is now linked to this object. "
            "Say this new personality it's eager to express itself in one sentence.]",
            response={"metadata": {_NFC_WELCOME_METADATA_KEY: "1"}},
        )
        self._nfc_transition = True
        logger.info("inject_nfc_write_result: NFC transition started — dialogue paused until personality switch")

        async def _nfc_transition_watchdog() -> None:
            await asyncio.sleep(20.0)
            if self._nfc_transition:
                logger.warning("inject_nfc_write_result: watchdog resetting stuck _nfc_transition after 20 s")
                self._nfc_transition = False
                self._nfc_speech_done_event.set()

        if self._nfc_watchdog_task is not None and not self._nfc_watchdog_task.done():
            self._nfc_watchdog_task.cancel()
        # Kept referenced so the task is not garbage-collected while it sleeps.
        self._nfc_watchdog_task = asyncio.create_task(_nfc_transition_watchdog(), name="nfc-transition-watchdog")

    async def _nfc_retry_loop(self) -> None:
        """Wait up to 10 s for a blank tag after the accessory tool returned 'waiting_for_tag'.

        - After 5 s with no tag: ask the user again.
        - After another 5 s: cancel the pending write.
        """
        try:
            await asyncio.sleep(5)
            if self.deps.pending_nfc_write is None:
                return
            await self._inject_system_event(
                "[System event: The object still hasn't appeared. "
                "Ask the user gently and without pressure to bring it close so the personality can take shape.]"
            )
            await asyncio.sleep(5)
            if self.deps.pending_nfc_write is None:
                return
            self.deps.pending_nfc_write = None
            await self._inject_system_event(
                "[System event: No object appeared after waiting a while. "
                "Tell the user lightly and naturally that you'll drop it for now — "
                "the personality idea is still there, it just isn't tied to any object yet.]"
            )
        except asyncio.CancelledError:
            pass

    async def _emit_debounced_partial(self, transcript: str, item_id: str, sequence_counter: int) -> None:
        """Emit partial transcript after debounce delay."""
        try:
            await asyncio.sleep(self.partial_debounce_delay)

            input_transcript = self.input_transcript_chunks_by_item
            if input_transcript.item_id == item_id and len(input_transcript.deltas) - 1 == sequence_counter:
                await self.output_queue.put(AdditionalOutputs({"role": "user_partial", "content": transcript}))
                self._emit_transcript("user", transcript, False)
                logger.debug(f"Debounced partial emitted: {transcript}")
        except asyncio.CancelledError:
            logger.debug("Debounced partial cancelled")
            raise

    def _record_partial_transcript_delta(
        self,
        input_transcript: InputTranscriptChunksByItem,
        item_id: str,
        delta: str,
    ) -> None:
        """Append an incremental partial transcript fragment for one item."""
        if input_transcript.item_id != item_id:
            input_transcript.item_id = item_id
            input_transcript.deltas = [delta]
            return
        input_transcript.deltas.append(delta)

    async def start_up(self) -> None:
        """Start the handler with minimal retries on unexpected websocket closure."""
        if config.LOCAL_VAD_ENABLED:
            try:
                self._local_vad = await asyncio.to_thread(SileroVAD)
            except Exception as exc:
                logger.warning("Local VAD unavailable; using server VAD for movement: %s", exc)
                self.paced_playback = False
        if config.GESTURES_ENABLED:
            await asyncio.to_thread(prepare_gesture_session)
        self.client = await self._build_realtime_client()

        self._session_restart_requested = False
        max_attempts = 3
        attempt = 1
        while True:
            try:
                await self._run_realtime_session()
            except ConnectionClosedError as e:
                if not self._session_restart_requested:
                    logger.warning(
                        "Realtime websocket closed unexpectedly (attempt %d/%d): %s", attempt, max_attempts, e
                    )
                    if attempt >= max_attempts:
                        raise
                    self.client = await self._build_realtime_client()
                    # exponential backoff with jitter
                    delay = 2 ** (attempt - 1) + random.uniform(0, 0.5)
                    attempt += 1
                    logger.info("Retrying in %.1f seconds...", delay)
                    await asyncio.sleep(delay)
                    continue
            finally:
                # never keep a stale reference
                self.connection = None
                try:
                    self._connected_event.clear()
                except Exception:
                    pass
            if not self._session_restart_requested:
                return
            self._session_restart_requested = False
            attempt = 1
            self.client = await self._build_realtime_client()

    async def _restart_session(self) -> None:
        """Close the session; start_up reopens it with the current personality."""
        if self.connection is None:
            return
        await self._interrupt_playback(cancel_response_id=self._active_response_id)
        await self._cancel_responses()
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._session_restart_requested = True
        self._connected_event.clear()
        try:
            await self.connection.close()
        except Exception as e:
            logger.debug("connection.close() ignored during restart: %s", e)
        try:
            await asyncio.wait_for(self._connected_event.wait(), timeout=5.0)
            logger.info("Realtime session restarted and connected.")
        except asyncio.TimeoutError:
            logger.warning("Realtime session restart timed out; continuing in background.")

    async def _safe_response_create(self, **kwargs: Any) -> None:
        """Enqueue a response.create() kwargs for the sender worker _response_sender_loop().

        This method never blocks the caller.
        """
        if self._nfc_transition:
            logger.debug("_safe_response_create: NFC transition in progress, dropping")
            # A greeting prompt that will get no reply must not stay in the conversation.
            await self._delete_greeting_prompt(_greeting_item_of(kwargs))
            return
        await self._pending_responses.put(kwargs)

    async def interrupt(self) -> None:
        """Stop playback and cancel the response still being generated."""
        await self._interrupt_playback(cancel_response_id=self._active_response_id)

    async def say(self, text: str) -> None:
        """Inject ``text`` as a turn and have the model voice it now.

        Mirrors the startup-greeting path: create a user message item, then
        queue a ``response.create`` through the serial sender. Not verbatim TTS
        (speech-to-speech may rephrase). Raises if the session is closed.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("say: empty text")
        if not self.connection:
            raise RuntimeError("say: no active session")
        self._greeting_preempted = True
        # A typed turn speaks to a napping robot like a spoken one: it gets up, then answers.
        await self._wake_from_nap("typed turn", timeout=_SAY_WAKE_TIMEOUT_S)
        # Shielded: the caller (/rpc, on a timeout) cancelling now must not leave the turn sent without its reply.
        sending = asyncio.ensure_future(self._send_typed_turn(text))
        sending.add_done_callback(_log_typed_turn_failure)
        await asyncio.shield(sending)

    async def _send_typed_turn(self, text: str) -> None:
        """Add the typed turn to the conversation and ask for the reply."""
        if not self.connection:
            raise RuntimeError("say: no active session")
        await self.connection.conversation.item.create(
            item={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        )
        self._mark_activity("say")
        await self._safe_response_create()

    async def announce(
        self, text: str, still_wanted: Callable[[], bool] = lambda: True, *, chime: bool = False
    ) -> bool:
        """Have the robot tell the user about a background event (a timer ending, an alarm) on its own, out loud.

        Waits for a session (and the end of an NFC personality switch), for the user to stop speaking and for the
        reply in progress, then adds the event to the conversation and asks for a reply; with ``chime``, the chime
        rings first, and the reply plays after it. Speaker output is not gated by the microphone, so this plays
        with the microphone muted. Returns False if no session came up in time, or a newer handler took over
        announcing, which the board then hands the event to, or the event is no longer ``still_wanted()`` (a timer
        cancelled while it rang), checked last just before it is added.
        """
        if self._finishing_speech:
            return False  # the goodbye is playing and the app stops next: nothing more is said
        deadline = time.monotonic() + _ANNOUNCE_SESSION_WAIT_S
        while self.connection is None or self._nfc_transition:
            if time.monotonic() >= deadline or self._announcer_replaced() or not still_wanted():
                return False
            await asyncio.sleep(_ANNOUNCE_POLL_S)
        deadline = time.monotonic() + _ANNOUNCE_SPEECH_WAIT_S
        while (self._local_speech or self._server_speech) and time.monotonic() < deadline:
            await asyncio.sleep(_ANNOUNCE_POLL_S)
        await self._wait_for_response_done_before_tool_result()
        if (
            self.connection is None
            or self._nfc_transition
            or self._finishing_speech
            or self._announcer_replaced()
            or not still_wanted()
        ):
            return False
        if chime:
            await self._ring_chime()
        await self.connection.conversation.item.create(
            item={
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"{_BACKGROUND_EVENT_MARKER} {text} Tell the user now, briefly."}
                ],
            },
        )
        self._mark_activity("background_event")
        await self._safe_response_create()
        return True

    async def _ring_chime(self) -> None:
        """Ring the chime of a timer or alarm through the stream's playback path, ahead of the announcement."""
        sounds = self.deps.sounds
        if sounds is None:
            return
        try:
            await sounds.queue_chime()
        except Exception as e:
            logger.warning("Could not ring the chime: %s", e)

    def can_announce(self) -> bool:
        """Return True if ``announce`` could speak right now: a session is up, and this handler still announces."""
        return (
            self.connection is not None
            and not self._nfc_transition
            and not self._finishing_speech
            and not self._announcer_replaced()
        )

    def _announcer_replaced(self) -> bool:
        """Return True once a newer handler announces the timers and alarms (this one was replaced)."""
        boards = (self.deps.timers, self.deps.alarms)
        return any(board is not None and not board.announces_with(self.announce) for board in boards)

    async def _wake_from_nap(self, reason: str, timeout: float = _NAP_WAKE_TIMEOUT_S) -> None:
        """Get a napping robot up before it answers; waits at most ``timeout``, then answers anyway."""
        nap = self.deps.nap
        if nap is None or not nap.napping:
            return
        logger.info("Waking from a nap before answering: %s", reason)
        try:
            result = await asyncio.wait_for(asyncio.to_thread(nap.wake), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Still getting up after %.0f s; answering anyway", timeout)
            return
        if "error" in result:
            logger.warning("Could not wake from the nap: %s", result["error"])

    async def _greet_once_settled(self, gate: asyncio.Event) -> None:
        """Greet once start-up has settled, or after ``_GREETING_MAX_WAIT_S`` at most, unless the moment passed.

        At start-up the robot's CPU is busy (pipelines, models, the daemon), and the greeting's audio, fed with a
        small lead, cut in and out. A user who spoke or typed first gets an answer instead, and a napping robot
        stays quiet.
        """
        try:
            await asyncio.wait_for(gate.wait(), _GREETING_MAX_WAIT_S)
        except TimeoutError:
            logger.warning("Start-up did not settle within %.0f s; greeting anyway", _GREETING_MAX_WAIT_S)
        # Speech detected (perhaps noise or echo) or a response playing: wait for it to clear, not to talk over it.
        deadline = time.monotonic() + _GREETING_BUSY_WAIT_S
        while (self.listening() or self.response_active()) and not self._greeting_preempted:
            if time.monotonic() >= deadline:
                self._skip_startup_greeting("the conversation is still busy")
                return
            await asyncio.sleep(_GREETING_BUSY_POLL_S)
        await self._greet_unless_the_moment_passed()

    async def _greet_unless_the_moment_passed(self) -> None:
        """Queue the startup greeting, unless the user took a turn first or the robot naps."""
        if self._startup_greeting_sent:
            return
        nap = self.deps.nap
        if self._greeting_preempted:
            self._skip_startup_greeting("the user spoke or typed first")
        elif nap is not None and nap.napping:
            self._skip_startup_greeting("the robot is napping")
        else:
            await self._send_startup_greeting_prompt()

    def _skip_startup_greeting(self, why: str) -> None:
        logger.info("Skipping the startup greeting: %s", why)
        self._startup_greeting_sent = True
        self._greeting_preempted = False

    async def _send_startup_greeting_prompt(self) -> None:
        """Prompt the model to open the conversation once the session is ready."""
        if self._startup_greeting_sent or not self.connection:
            return

        greeting_prompt = get_session_greeting_prompt().strip()
        if not greeting_prompt:
            self._startup_greeting_sent = True
            return

        try:
            # Sent as a user message (the only way to prompt a reply without overriding
            # the session's instructions), then deleted once answered: left in, it reads
            # as the user's first request ("What did I ask you first?").
            greeting_item_id = f"greet_{uuid.uuid4().hex[:24]}"
            await self.connection.conversation.item.create(
                item={
                    "id": greeting_item_id,
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": greeting_prompt,
                        },
                    ],
                },
            )
            self._greeting_item_id = greeting_item_id
            self._startup_greeting_sent = True
            self._greeting_preempted = False
            self._mark_activity("startup_greeting_prompt")
            # Tagged so the prompt is deleted on its own reply's response.done, not on
            # that of a reply to the user who spoke first.
            await self._safe_response_create(response={"metadata": {_GREETING_METADATA_KEY: greeting_item_id}})
            logger.info("Queued startup greeting prompt")
        except Exception as e:
            logger.warning("Failed to queue startup greeting prompt: %s", e)

    async def _response_sender_loop(self) -> None:
        """Dedicated worker that sends ``response.create()`` calls serially.

        This logic was designed to comply with the response.create() docstring specification for event ordering:
        https://github.com/openai/openai-python/blob/3e0c05b84a2056870abf3bd6a5e7849020209cc3/src/openai/resources/realtime/realtime.py#L649C1-L651C30

        For each queued request the worker:
        1. Waits until no response is active (_response_done_event).
        2. Sends response.create().
        3. Waits until the receiver observes response.created or a rejection.
        4. Waits for the response cycle to complete (response.done).
        5. If the server rejected with active_response, retries from step 1;
           if it declined a tool follow-up it no longer needs, drops it.

        A tool follow-up still waiting when the user finishes a turn is dropped:
        the reply to that turn answers the tool outputs.
        """
        while self.connection:
            try:
                kwargs = await self._pending_responses.get()
            except asyncio.CancelledError:
                return
            user_turns = self._user_turns
            held_requests_epoch = self._held_requests_epoch
            is_tool_followup = _is_tool_followup(kwargs)
            answered_by_user_turn = _user_turn_answers(kwargs)
            greeting_item_id = _greeting_item_of(kwargs)

            # Duplicate empty requests queued behind an empty one are coalesced into it.
            if not kwargs:
                self._drop_queued_responses(lambda queued: not queued)

            sent = False
            # Whether the server took the request, or its decline was dealt with.
            settled = False
            max_retries = 5
            attempts = 0
            while not sent and self.connection and attempts < max_retries:
                try:
                    await asyncio.wait_for(
                        self._response_done_event.wait(),
                        timeout=_RESPONSE_DONE_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.debug("Timed out waiting for previous response to finish; forcing ahead")
                    self._response_done_event.set()

                if not self.connection:
                    break
                if answered_by_user_turn and self._user_turns != user_turns:
                    logger.debug("Dropping a tool follow-up the user's newer turn answers")
                    settled = True
                    break
                # Cancelled while it waited here (the queue it came from was emptied), or the
                # NFC transition began: only the welcome line may speak now.
                if self._held_requests_epoch != held_requests_epoch or (
                    self._nfc_transition and not _is_nfc_welcome(kwargs)
                ):
                    logger.debug("Dropping a response.create cancelled while it waited")
                    break

                self._last_response_rejected = False
                self._last_response_declined = None
                self._explicit_response_pending = True
                self._response_started_or_rejected_event.clear()
                event_id = f"{_RESPONSE_CREATE_EVENT_PREFIX}{uuid.uuid4().hex[:16]}"
                self._pending_create_event_id = event_id
                turn_settles = self._turn_settles
                if greeting_item_id is not None:
                    self._greeting_create_event_id = event_id
                    self._greeting_create_refused = False
                try:
                    await self.connection.response.create(event_id=event_id, **kwargs)
                except Exception as e:
                    logger.debug("_response_sender_loop: send failed: %s", e)
                    self._response_done_event.set()
                    break

                try:
                    await asyncio.wait_for(
                        self._response_started_or_rejected_event.wait(),
                        timeout=_RESPONSE_DONE_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.debug("Timed out waiting for response.created or response rejection")

                declined = self._last_response_declined
                if declined is not None:
                    self._explicit_response_pending = False
                    settled = await self._handle_declined_create(
                        kwargs, declined, is_tool_followup, user_turns, turn_settles
                    )
                    break

                # Check if the receiver loop observed an asynchronous rejection.
                if self._last_response_rejected:
                    attempts += 1
                    if attempts >= max_retries:
                        logger.debug("response.create rejected %d times; giving up", attempts)
                        break
                    logger.debug("response.create was rejected; retrying (%d/%d)", attempts, max_retries)
                    await asyncio.sleep(_RESPONSE_REJECTION_RETRY_DELAY)
                    continue

                settled = True
                try:
                    await asyncio.wait_for(
                        self._response_done_event.wait(),
                        timeout=_RESPONSE_DONE_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.debug("Timed out waiting for response.done; assuming response completed")
                    self._response_done_event.set()
                    break

                # The refusal can come after another response's response.created woke the
                # worker; the response that just finished was not this request's.
                declined = self._last_response_declined
                if declined is not None:
                    self._explicit_response_pending = False
                    settled = await self._handle_declined_create(
                        kwargs, declined, is_tool_followup, user_turns, turn_settles
                    )
                    break
                if self._last_response_rejected:
                    settled = False
                    attempts += 1
                    logger.debug("response.create was rejected late; retrying (%d/%d)", attempts, max_retries)
                    continue

                sent = True

            if not settled and greeting_item_id is not None:
                # Given up on (rejected too often, or not sent): the prompt would otherwise
                # stay in the conversation as the user's first request.
                await self._delete_greeting_prompt(greeting_item_id)

    async def _handle_declined_create(
        self,
        kwargs: dict[str, Any],
        declined: tuple[str, str],
        is_tool_followup: bool,
        user_turns: int,
        turn_settles: int,
    ) -> bool:
        """Deal with a response.create the server declined; return False if it is given up."""
        code, message = declined
        if self._nfc_transition and not _is_nfc_welcome(kwargs):
            logger.debug("Declined response.create dropped during the NFC transition")
            return False
        if is_tool_followup:
            if code != _TOOL_FOLLOWUP_USER_TURN_OPEN:
                logger.debug("Tool follow-up not needed (%s); dropped", code)
            elif self._user_turns != user_turns:
                logger.debug("Dropping a tool follow-up the user's newer turn answers")
            elif self._turn_settles != turn_settles:
                # The turn ended while the decline was on its way.
                await self._requeue_response(kwargs)
            else:
                logger.debug("Tool follow-up waits for the user's turn to end")
                self._park_tool_followup(kwargs, user_turns)
            return True
        if code == _FUNCTION_CALL_OUTPUT_PENDING and self._tools_pending():
            # Any in-band request is declined while a tool batch has no output; ask again once it has.
            logger.debug("Request waits for the running tools to finish")
            await self._defer_create(kwargs)
            return True
        # Left as is: if the batch's last output went out while this decline was on its way,
        # no tool is pending and the request is shown as an error, as before; the batch's
        # follow-up still answers its user item.
        logger.error("Realtime error [%s]: %s", code, message)
        await self.output_queue.put(AdditionalOutputs({"role": "assistant", "content": f"[error] {message}"}))
        return False

    def _tools_pending(self) -> bool:
        """Whether a tool call may still deliver an output."""
        return bool(self._in_flight_tool_calls or self.tool_manager.get_running_tools())

    async def _defer_create(self, kwargs: dict[str, Any]) -> None:
        """Hold a request until the tool batch is complete."""
        self._deferred_creates.append(kwargs)
        if len(self._deferred_creates) > _MAX_DEFERRED_CREATES:
            oldest = self._deferred_creates.pop(0)
            logger.warning("Too many requests waiting for running tools; dropping the oldest")
            await self._delete_greeting_prompt(_greeting_item_of(oldest))

    async def _requeue_response(self, kwargs: dict[str, Any]) -> None:
        """Queue a held request again, unless it may no longer speak."""
        if (self._nfc_transition and not _is_nfc_welcome(kwargs)) or self._finishing_speech or self.connection is None:
            logger.debug("Dropping a held response.create")
            await self._delete_greeting_prompt(_greeting_item_of(kwargs))
            return
        self._pending_responses.put_nowait(kwargs)

    def _park_tool_followup(self, kwargs: dict[str, Any], user_turns: int) -> None:
        """Keep a follow-up declined during the user's turn, to send again once the turn ends."""
        parked = self._parked_followup
        if parked is not None and self._parked_followup_turns == user_turns:
            # Two batches waiting on the same turn: one follow-up answers both.
            marker = _tool_followup_metadata(_followup_call_ids(parked) | _followup_call_ids(kwargs))
            if marker is not None:
                kwargs = {"response": {"metadata": {_TOOL_FOLLOWUP_METADATA_KEY: marker}}}
        self._parked_followup = kwargs
        self._parked_followup_turns = user_turns
        if self._parked_followup_safety_net is None:
            self._parked_followup_safety_net = asyncio.create_task(self._parked_followup_safety_net_after())

    async def _parked_followup_safety_net_after(self) -> None:
        """Send one plain request if the parked follow-up's turn never ends and the user is silent.

        A user still talking keeps the turn open as well, and the server takes an unmarked
        request even then: it is only sent once the microphone has carried no voice for the
        whole wait. With no microphone frames there is no telling, so it keeps waiting.
        """
        await asyncio.sleep(_PARKED_FOLLOWUP_SAFETY_NET_S)
        while self._parked_followup is not None and self._user_may_be_speaking():
            await asyncio.sleep(_SAFETY_NET_RECHECK_S)
        self._parked_followup_safety_net = None
        if self._parked_followup is not None:
            logger.debug("User turn never ended; asking for the tool follow-up without a marker")
            await self._requeue_response({"response": {"metadata": {_SAFETY_NET_METADATA_KEY: "1"}}})

    def _user_may_be_speaking(self) -> bool:
        """Whether the microphone carried voice within the safety net's wait, or is not heard at all."""
        now = time.monotonic()
        if self._mic_frame_at is None or now - self._mic_frame_at > _SAFETY_NET_RECHECK_S * 2:
            return True
        if self._local_speech:
            return True
        return self._voice_at is not None and now - self._voice_at < _PARKED_FOLLOWUP_SAFETY_NET_S

    def _cancel_parked_followup_safety_net(self) -> None:
        """Stop the parked follow-up's safety net."""
        if self._parked_followup_safety_net is not None:
            self._parked_followup_safety_net.cancel()
            self._parked_followup_safety_net = None

    async def _resume_parked_followup(self) -> None:
        """Queue the parked follow-up again, unless a user turn with words has answered it since."""
        kwargs = self._parked_followup
        self._drop_parked_followup()
        if kwargs is not None and self._parked_followup_turns == self._user_turns:
            await self._requeue_response(kwargs)

    def _drop_parked_followup(self) -> None:
        """Forget the parked follow-up and its safety net."""
        self._parked_followup = None
        self._cancel_parked_followup_safety_net()

    async def _forget_held_requests(self) -> None:
        """Drop every queued, parked, deferred and waiting response.create (cancelled, or of a session that is over)."""
        self._held_requests_epoch += 1
        dropped, self._deferred_creates = self._deferred_creates, []
        while not self._pending_responses.empty():
            try:
                dropped.append(self._pending_responses.get_nowait())
            except asyncio.QueueEmpty:
                break
        self._drop_parked_followup()
        for kwargs in dropped:
            # A greeting prompt that will get no reply must not stay in the conversation.
            await self._delete_greeting_prompt(_greeting_item_of(kwargs))

    def _drop_queued_responses(self, should_drop: Callable[[dict[str, Any]], bool]) -> None:
        """Remove the queued response.create requests matching ``should_drop``, keeping the others in order."""
        kept: list[dict[str, Any]] = []
        while not self._pending_responses.empty():
            try:
                queued = self._pending_responses.get_nowait()
            except asyncio.QueueEmpty:
                break
            if not should_drop(queued):
                kept.append(queued)
        for queued in kept:
            self._pending_responses.put_nowait(queued)

    async def _handle_tool_result(self, completed_tool: ToolNotification) -> None:
        """Process the result of a tool call."""
        if completed_tool.error is not None:
            logger.error(
                "Tool '%s' (id=%s) failed with error: %s",
                completed_tool.tool_name,
                completed_tool.id,
                completed_tool.error,
            )
            tool_result = {"error": completed_tool.error}
            tool_result_for_model = tool_result
        elif completed_tool.result is not None:
            tool_result = completed_tool.result
            tool_result_for_model = (
                self._sanitize_tool_result_for_model(completed_tool.tool_name, tool_result)
                if isinstance(tool_result, dict)
                else tool_result
            )
            logger.info(
                "Tool '%s' (id=%s) executed successfully.",
                completed_tool.tool_name,
                completed_tool.id,
            )
            logger.debug("Tool '%s' model-visible result: %s", completed_tool.tool_name, tool_result_for_model)
        else:
            logger.warning(
                "Tool '%s' (id=%s) returned no result and no error", completed_tool.tool_name, completed_tool.id
            )
            tool_result = {"error": "No result returned from tool execution"}
            tool_result_for_model = tool_result

        # Connection may have closed while tool was running
        if not self.connection:
            logger.warning(
                "Connection closed during tool '%s' (id=%s) execution; cannot send result back",
                completed_tool.tool_name,
                completed_tool.id,
            )
            return

        try:
            send_result_to_model = not completed_tool.is_idle_tool_call
            if send_result_to_model:
                self._mark_activity("tool_result_ready")
            model_result_submitted = False
            if send_result_to_model and isinstance(completed_tool.id, str):
                if not await self._wait_for_response_done_before_tool_result():
                    send_result_to_model = False
                if not send_result_to_model:
                    logger.warning(
                        "Dropping realtime model result for tool '%s' (id=%s) because response.done was not observed",
                        completed_tool.tool_name,
                        completed_tool.id,
                    )
                elif not self.connection:
                    logger.warning(
                        "Connection closed before sending tool '%s' (id=%s) result back",
                        completed_tool.tool_name,
                        completed_tool.id,
                    )
                    return
                else:
                    # The camera's picture goes in before the tool output, linked to it by
                    # previous_item_id: speech-to-speech starts the follow-up as soon as the
                    # output arrives, and a picture sent after it would cancel that follow-up
                    # and start a second one (a wasted agent run).
                    image_item_id: str | None = None
                    if completed_tool.tool_name == "camera" and isinstance(tool_result, dict):
                        try:
                            image_item_id = await self._send_camera_image(tool_result)
                        except ConnectionClosed:
                            raise
                        except Exception as e:
                            # The output still goes: a call left unanswered stalls the conversation.
                            logger.warning(
                                "Failed to send the camera image; sending the tool output without it: %s", e
                            )
                    output_kwargs: dict[str, Any] = {}
                    if image_item_id is not None:
                        output_kwargs["previous_item_id"] = image_item_id
                    await self.connection.conversation.item.create(
                        item={
                            "type": "function_call_output",
                            "call_id": completed_tool.id,
                            "output": json.dumps(tool_result_for_model),
                        },
                        **output_kwargs,
                    )
                    model_result_submitted = True
                    self._tool_batch_call_ids.add(completed_tool.id)

            await self.output_queue.put(
                AdditionalOutputs(
                    {
                        "role": "assistant",
                        "content": json.dumps(tool_result_for_model),
                    },
                ),
            )

            if isinstance(completed_tool.id, str):
                self._in_flight_tool_calls.discard(completed_tool.id)

            if (
                completed_tool.tool_name == ACCESSORY_PERSONALITY_TOOL_NAME
                and isinstance(tool_result, dict)
                and tool_result.get("status") == "waiting_for_tag"
            ):
                if self._nfc_retry_task is not None and not self._nfc_retry_task.done():
                    self._nfc_retry_task.cancel()
                self._nfc_retry_task = asyncio.create_task(self._nfc_retry_loop())
                logger.info("_handle_tool_result: started NFC retry loop")

            # While the tag is being written the flow speaks from inject_nfc_write_result,
            # so suppress the generic spoken follow-up for that result.
            # The whole batch stays silent: no follow-up for a motion tool called alongside.
            if (
                completed_tool.tool_name == ACCESSORY_PERSONALITY_TOOL_NAME
                and isinstance(tool_result, dict)
                and tool_result.get("status") == "writing"
            ):
                self._tool_batch_silent = True
            # Always ask for the follow-up, even for tools that need no spoken reply
            # (needs_response=False: dance, move_head, emotions...). speech-to-speech
            # prepares the follow-up after every tool output and releases it only on
            # response.create; without one it holds the reply (and any next tool call,
            # e.g. the camera after a head turn) until the user speaks, then drops it.
            if model_result_submitted:
                self._tool_batch_needs_response = True

            # Parallel tool calls in one turn: respond once every result is in, not per tool.
            # Nothing may speak after go_to_sleep's goodbye.
            if not self._in_flight_tool_calls:
                needs_response = (
                    self._tool_batch_needs_response and not self._tool_batch_silent and not self._finishing_speech
                )
                call_ids = self._tool_batch_call_ids
                self._reset_tool_batch()
                if not needs_response and self._greeting_awaits_tool_followup:
                    # No follow-up will answer the greeting's tools: its prompt is done with.
                    await self._delete_greeting_prompt(self._greeting_item_id)
                # Requests declined while the batch had no output go first: a reply to them uses
                # the outputs, and speech-to-speech then declines the follow-up as already answered.
                deferred, self._deferred_creates = self._deferred_creates, []
                for queued in deferred:
                    await self._requeue_response(queued)
                if needs_response:
                    # The call ids let the server tell a follow-up it no longer needs
                    # (already answered by a reply to the user) from one it does.
                    marker = _tool_followup_metadata(call_ids)
                    if marker is None:
                        await self._safe_response_create()
                    else:
                        await self._safe_response_create(response={"metadata": {_TOOL_FOLLOWUP_METADATA_KEY: marker}})

        except ConnectionClosedError:
            logger.warning("Connection closed while sending tool result")
            self.connection = None
            self._response_done_event.set()

    def _reset_tool_batch(self) -> None:
        """Forget the tool batch: its results are answered, or the user's turn answers them."""
        self._tool_batch_needs_response = False
        self._tool_batch_silent = False
        self._tool_batch_call_ids = set()

    def _tool_turn_unanswered(self) -> bool:
        """Whether the turn's tool calls still await their outputs or the batch's follow-up."""
        return bool(self._in_flight_tool_calls or self._tool_batch_call_ids or self._tool_batch_needs_response)

    def _note_tool_call_response(self, response_id: Any) -> None:
        """Remember that the response ``response_id`` (else the active one) called a tool."""
        response_id = response_id if isinstance(response_id, str) else self._active_response_id
        if response_id is not None:
            self._responses_calling_tools.add(response_id)

    def _response_called_tools(self, response: Any) -> bool:
        """Whether a finished response called a tool: from its output, else from the calls seen while it ran."""
        noted = self._responses_calling_tools
        self._responses_calling_tools = set()  # no response before this finished one is still under way
        if getattr(response, "id", None) in noted:
            return True
        for item in getattr(response, "output", None) or ():
            item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
            if item_type == "function_call":
                return True
        return False

    async def _delete_answered_greeting_prompt(self, response: Any) -> None:
        """Remove the startup greeting prompt from the conversation once its turn is answered.

        A greeting reply that calls tools is not the end of its turn: the tool batch's follow-up
        needs the prompt as its user message. Whether the reply called one is read from the reply
        itself, as the tool may already have returned and queued that follow-up; the prompt then
        goes with a later reply that finds no tools left, or when the batch ends with no follow-up.
        """
        called_tools = self._response_called_tools(response)
        if self._greeting_awaits_tool_followup:
            if not self._tool_turn_unanswered():
                await self._delete_greeting_prompt(self._greeting_item_id)
            return
        metadata = getattr(response, "metadata", None)
        if isinstance(metadata, dict) and _GREETING_METADATA_KEY in metadata:
            item_id = metadata[_GREETING_METADATA_KEY]
        elif (
            self._greeting_create_event_id is not None
            and self._greeting_create_event_id == self._pending_create_event_id
            and not self._greeting_create_refused
        ):
            # A server that does not echo response metadata: the greeting's request is the
            # latest sent and was not refused, so this reply is the greeting's.
            item_id = self._greeting_item_id
        else:
            return
        if (
            item_id is not None
            and item_id == self._greeting_item_id
            and (called_tools or self._tool_turn_unanswered())
        ):
            logger.debug("The greeting's reply called tools; keeping its prompt for their follow-up")
            self._greeting_awaits_tool_followup = True
            return
        await self._delete_greeting_prompt(item_id)

    async def _delete_greeting_prompt(self, item_id: Any) -> None:
        """Remove the startup greeting prompt ``item_id`` from the conversation, if it is still there."""
        if item_id is None or item_id != self._greeting_item_id:
            return
        self._greeting_item_id = None
        self._greeting_create_event_id = None
        self._greeting_awaits_tool_followup = False
        if not self.connection:
            return
        try:
            await self.connection.conversation.item.delete(
                item_id=item_id, event_id=f"{_GREETING_DELETE_EVENT_PREFIX}{item_id.removeprefix('greet_')}"
            )
            logger.debug("Deleted the answered startup greeting prompt")
        except Exception as e:
            logger.warning("Failed to delete the startup greeting prompt: %s", e)

    async def _send_camera_image(self, tool_result: dict[str, Any]) -> str | None:
        """Add the camera tool's picture to the conversation; return its item id, or None."""
        if "b64_im" not in tool_result or not self.connection:
            return None
        # use raw base64, don't json.dumps (which adds quotes)
        b64_im = tool_result["b64_im"]
        if not isinstance(b64_im, str):
            logger.warning("Unexpected type for b64_im: %s", type(b64_im))
            b64_im = str(b64_im)
        image_width = tool_result.get("image_width")
        image_height = tool_result.get("image_height")
        jpeg_bytes_value = tool_result.get("jpeg_bytes")
        jpeg_bytes = jpeg_bytes_value if isinstance(jpeg_bytes_value, int) else (len(b64_im) * 3) // 4
        item_id = f"img_{uuid.uuid4().hex[:24]}"
        await self.connection.conversation.item.create(
            item={
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{b64_im}",
                    },
                ],
            },
        )
        if isinstance(image_width, int) and isinstance(image_height, int):
            logger.info(
                "Added camera image to conversation frame=%sx%s jpeg_bytes=%s",
                image_width,
                image_height,
                jpeg_bytes,
            )
        else:
            logger.info("Added camera image to conversation jpeg_bytes=%s", jpeg_bytes)
        return item_id

    async def _run_realtime_session(self) -> None:
        """Establish and manage a single realtime session."""
        tool_specs = get_tool_specs()
        logger.info(
            "Tools to be used in conversation: %s",
            [tool["name"] for tool in tool_specs],
        )
        connect_kwargs: dict[str, Any] = {}
        if self._realtime_connect_query:
            connect_kwargs["extra_query"] = self._realtime_connect_query
        async with self.client.realtime.connect(**connect_kwargs) as conn:
            try:
                session_config = self._get_session_config(tool_specs)
                await conn.session.update(session=session_config)
                logger.info(
                    "Realtime session initialized with profile=%r voice=%r",
                    getattr(config, "REACHY_MINI_CUSTOM_PROFILE", None),
                    self.get_current_voice(),
                )
            except Exception:
                logger.exception("Realtime session.update failed; aborting startup")
                raise

            logger.info("Realtime session updated successfully")

            # Reset NFC state for each new session
            self._nfc_transition = False
            self._explicit_response_pending = False
            self._nfc_speech_done_event.set()  # ensure not blocking if restarted mid-transition

            # Reset the partial-transcript accumulator for each new session
            self.input_transcript_chunks_by_item = InputTranscriptChunksByItem()

            # Manage events received from the realtime server.
            self.connection = conn
            self._greeting_item_id = None  # an old session's item doesn't exist here
            self._greeting_create_event_id = None
            self._greeting_awaits_tool_followup = False
            self._responses_calling_tools.clear()
            self._pending_create_event_id = None
            await self._forget_held_requests()  # before this session's greeting is queued
            self._in_flight_tool_calls.clear()
            self._reset_tool_batch()
            self._active_response_id = None
            self._audio_response_id = None
            self._discarded_response_ids.clear()
            self._playback_interrupted = False
            try:
                self._connected_event.set()
            except Exception:
                pass

            response_sender_task: asyncio.Task[None] | None = None
            try:
                # Start the background tool manager
                self.tool_manager.start_up(tool_callbacks=[self._handle_tool_result])

                # Start the response sender worker
                response_sender_task = asyncio.create_task(self._response_sender_loop(), name="response-sender")
                gate = self.greeting_gate
                if gate is None or gate.is_set():
                    await self._greet_unless_the_moment_passed()
                elif not self._startup_greeting_sent:
                    self._greeting_task = asyncio.create_task(self._greet_once_settled(gate), name="startup-greeting")

                async for event in self.connection:
                    logger.debug("Realtime event: %s", event.type)
                    if event.type == "input_audio_buffer.speech_started":
                        self._mark_activity("user_speech_started")
                        speech_item_id = getattr(event, "item_id", None)
                        if isinstance(speech_item_id, str):
                            if len(self._speech_started_at) >= _SPEECH_STARTS_KEPT:
                                self._speech_started_at.pop(next(iter(self._speech_started_at)))
                            self._speech_started_at[speech_item_id] = time.monotonic()
                        self._cancel_parked_followup_safety_net()
                        self._turn_user_done_at = None
                        self._turn_response_created_at = None
                        self._turn_first_audio_at = None
                        await self._interrupt_playback()
                        self._set_listening(server=True)
                        logger.debug("User speech started")

                    if event.type == "input_audio_buffer.committed":
                        # The user's turn ended: a follow-up declined while it was open can go.
                        self._turn_settles += 1
                        await self._resume_parked_followup()

                    if event.type == "input_audio_buffer.speech_stopped":
                        self._mark_activity("user_speech_stopped")
                        self._set_listening(server=False)
                        logger.debug("User speech stopped - server will auto-commit with VAD")

                    if event.type == "response.output_audio.done":
                        if event.response_id in self._discarded_response_ids:
                            continue
                        if event.response_id == self._buffered_response_id:
                            self._release_held_audio()  # all of it is here: shorter than the prebuffer
                        self._queue_effects_after_reply()
                        self.deps.movement_manager.set_speaking(False)
                        logger.debug("response completed")

                    if event.type == "response.output_text.delta":
                        logger.debug("response text delta")

                    if event.type == "response.output_text.done":
                        logger.debug("response text done: %s", event.text)

                    if event.type == "response.created":
                        self._active_response_id = event.response.id
                        self._response_created_mono = time.monotonic()
                        self._audio_awaited = True
                        self._playback_interrupted = False
                        self._mark_activity("response_created")
                        self.deps.movement_manager.set_speaking(True)
                        self._response_done_event.clear()
                        self._response_started_or_rejected_event.set()
                        self._last_speech_start_time = None  # reset for new response
                        if self._nfc_transition and not self._explicit_response_pending:
                            logger.info("NFC transition: cancelling VAD auto-response")
                            try:
                                await self.connection.response.cancel()
                            except Exception as _ce:
                                logger.debug("NFC transition: response.cancel failed: %s", _ce)
                        self._explicit_response_pending = False
                        if self._turn_user_done_at is not None and self._turn_response_created_at is None:
                            self._turn_response_created_at = time.perf_counter()
                            delta_ms = (self._turn_response_created_at - self._turn_user_done_at) * 1000
                            logger.info("Turn latency: response.created %.0f ms after user transcript", delta_ms)
                        logger.debug("Response created (active)")

                    if event.type == "response.done":
                        if self._active_response_id is not None and event.response.id != self._active_response_id:
                            continue
                        if event.response.id == self._active_response_id:
                            self._active_response_id = None
                        if event.response.id == self._buffered_response_id:
                            self._release_held_audio()  # in case its audio.done never came
                        self._queue_effects_after_reply()  # a response with no audio sends no audio.done
                        self._play_gestures_awaiting_audio()  # none should be left; never lose one
                        # Doesn't mean the audio is done playing
                        # Resume tracking for responses that emit no audio (text-only / tool-only).
                        self.deps.movement_manager.set_speaking(False)
                        self._start_loading_gestures()
                        self._response_done_event.set()
                        self._response_started_or_rejected_event.set()
                        await self._delete_answered_greeting_prompt(event.response)
                        if self._nfc_transition and not self._nfc_speech_done_event.is_set():
                            self._nfc_speech_done_event.set()
                            logger.info("NFC transition: welcome speech done, switch can proceed")
                        logger.debug("Response done")
                        latency = _parse_turn_latency(event.response.metadata)
                        if latency is not None:
                            self._emit_latency(latency)

                    if event.type == "conversation.item.input_audio_transcription.delta":
                        self._mark_activity("user_transcription_delta")
                        logger.debug(f"User partial transcript: {event.delta}")

                        item_id = event.item_id
                        delta = event.delta or ""

                        input_transcript = self.input_transcript_chunks_by_item
                        self._record_partial_transcript_delta(input_transcript, item_id, delta)

                        current_partial = "".join(input_transcript.deltas)
                        sequence_counter = len(input_transcript.deltas) - 1

                        await self._cancel_partial_transcript_task()

                        # Start new debounce timer with the last delta
                        self.partial_transcript_task = asyncio.create_task(
                            self._emit_debounced_partial(current_partial, item_id, sequence_counter)
                        )

                    # Handle completed transcription (user finished speaking)
                    if event.type == "conversation.item.input_audio_transcription.completed":
                        self._mark_activity("user_transcription_completed")
                        raw_transcript = event.transcript or ""
                        transcript = raw_transcript.strip()
                        logger.debug("User transcript: %s", raw_transcript)
                        self._set_listening(server=False)

                        await self._cancel_partial_transcript_task()

                        if not transcript:
                            logger.debug("Ignoring empty user transcript")
                            # The turn came to nothing and answers no tool output.
                            self._turn_settles += 1
                            await self._resume_parked_followup()
                            continue

                        self._turn_user_done_at = time.perf_counter()
                        self._turn_response_created_at = None
                        self._turn_first_audio_at = None
                        # The reply to this turn answers any tool outputs: no follow-up for them.
                        # Known limit: with speech-to-speech's min_interruption_words, a short
                        # interruption it dismisses still arrives here as a transcript (the client
                        # gets no event that marks it dismissed) and the follow-up is dropped
                        # although the server only resumes its reply. That option is not used here.
                        self._user_turns += 1
                        self._greeting_preempted = True
                        self._drop_parked_followup()
                        self._in_flight_tool_calls.clear()
                        self._reset_tool_batch()
                        self._drop_queued_responses(_user_turn_answers)

                        await self.output_queue.put(AdditionalOutputs({"role": "user", "content": transcript}))
                        self._emit_transcript("user", transcript, True)
                        self._turn_had_reaction = False
                        self._play_gesture(transcript, "react")

                        # Spoken to while napping: get up, then answer. Events wait meanwhile, so the reply plays
                        # once the robot is up. The turn that asked for the nap can arrive here after the nap
                        # began: it does not count.
                        speech_started_at = self._speech_started_at.pop(getattr(event, "item_id", ""), None)
                        nap = self.deps.nap
                        if nap is not None and nap.napping and not nap.spoken_before_nap(speech_started_at):
                            await self._wake_from_nap("the user spoke")

                    if event.type == "response.output_audio_transcript.delta":
                        # A reply that moves the robot through a tool gets no gesture on top.
                        if event.response_id in (*self._discarded_response_ids, self._tool_call_response_id):
                            continue
                        # The backend sends each sentence's text right before its audio, so the
                        # gesture is held until the audio queued ahead of it has played. Audio held in the
                        # jitter buffer (or about to be: the reply's audio has not begun) plays from its
                        # release: the gesture is scheduled then, as far into the held audio as its sentence.
                        if self._holding or (self._audio_awaited and self._next_prebuffer_s() > 0):
                            self._gestures_awaiting_audio.append((event.delta, self._held_seconds))
                        else:
                            self._play_gesture(
                                event.delta, "say", delay=max(0.0, self._reply_audio_ends_at - time.monotonic())
                            )

                    # Handle assistant transcription
                    if event.type == "response.output_audio_transcript.done":
                        if event.response_id in self._discarded_response_ids:
                            continue
                        self._mark_activity("assistant_transcript_done")
                        logger.debug(f"Assistant transcript: {event.transcript}")
                        await self.output_queue.put(
                            AdditionalOutputs({"role": "assistant", "content": event.transcript})
                        )
                        self._emit_transcript("assistant", event.transcript or "", True)

                    # Handle audio delta
                    if event.type == "response.output_audio.delta":
                        if event.response_id in self._discarded_response_ids:
                            continue
                        self._audio_response_id = event.response_id
                        decoded_pcm_bytes = base64.b64decode(event.delta)
                        decoded_pcm = np.frombuffer(decoded_pcm_bytes, dtype=np.int16).reshape(1, -1)
                        self._mark_activity("assistant_audio_delta")
                        now = asyncio.get_running_loop().time()
                        if self._nfc_transition:
                            if self._nfc_speech_start_time is None:
                                self._nfc_speech_start_time = now
                            self._nfc_speech_samples += decoded_pcm.shape[1]
                        if self._last_speech_start_time is None:
                            self._last_speech_start_time = now
                            self._last_speech_samples = 0
                        self._last_speech_samples += decoded_pcm.shape[1]
                        if self._turn_user_done_at is not None and self._turn_first_audio_at is None:
                            self._turn_first_audio_at = time.perf_counter()
                            delta_ms = (self._turn_first_audio_at - self._turn_user_done_at) * 1000
                            logger.info("Turn latency: first audio delta %.0f ms after user transcript", delta_ms)
                        self._reply_audio_ends_at = (
                            max(time.monotonic(), self._reply_audio_ends_at) + decoded_pcm.size / self.SAMPLE_RATE
                        )
                        if self._holding and self._held_epoch != self.playback_epoch:
                            self._release_held_audio()  # flushed since: drops what was held before the flush
                        if event.response_id != self._timed_response_id:
                            # A new reply's first frame: timed to the speaker.
                            self._timed_response_id = event.response_id
                            self._first_frame_id = id(decoded_pcm)
                            self._audio_awaited = False
                        if event.response_id != self._buffered_response_id:
                            # A new reply may be held; one that starts while another is held joins it, in order.
                            if not self._holding:
                                self._buffered_response_id = event.response_id
                                prebuffer_s = self._next_prebuffer_s()
                                self._replies_buffered += 1
                                if prebuffer_s > 0:
                                    self._hold_audio(prebuffer_s, _PREBUFFER_MAX_WAIT_S)
                        elif not self._holding and self._next_prebuffer_s() > 0 and self._playback_ran_dry():
                            logger.debug("Reply audio ran dry; buffering %.1f s before resuming", _REBUFFER_S)
                            self._hold_audio(_REBUFFER_S, _REBUFFER_MAX_WAIT_S)
                        self.playback_frame_epochs[id(decoded_pcm)] = self.playback_epoch
                        # Counted while held too: the reply is under way, and a flush clears the count.
                        self.playback_pending_frames += 1
                        if self._holding:
                            self._held_audio.append(decoded_pcm)
                            self._held_seconds += decoded_pcm.size / self.SAMPLE_RATE
                            if self._held_seconds >= self._held_target_s:
                                self._release_held_audio()
                        else:
                            await self.output_queue.put(
                                (
                                    self.SAMPLE_RATE,
                                    decoded_pcm,
                                ),
                            )
                    # ---- tool-calling plumbing ----
                    if event.type == "response.function_call_arguments.done":
                        self._mark_activity("tool_call_received")
                        self._cancel_gesture()
                        self._tool_call_response_id = getattr(event, "response_id", None)
                        tool_name = getattr(event, "name", None)
                        args_json_str = getattr(event, "arguments", None)
                        call_id: str = str(getattr(event, "call_id", uuid.uuid4()))

                        logger.info(
                            "Tool call received — tool_name=%r, call_id=%s, args=%s",
                            tool_name,
                            call_id,
                            args_json_str,
                        )

                        if not isinstance(tool_name, str) or not isinstance(args_json_str, str):
                            logger.error(
                                "Invalid tool call: tool_name=%s (type=%s), args=%s (type=%s), call_id=%s",
                                tool_name,
                                type(tool_name).__name__,
                                args_json_str,
                                type(args_json_str).__name__,
                                call_id,
                            )
                            continue

                        self._in_flight_tool_calls.add(call_id)
                        self._note_tool_call_response(getattr(event, "response_id", None))
                        background_tool = await self.tool_manager.start_tool(
                            call_id=call_id,
                            tool_call_routine=ToolCallRoutine(
                                tool_name=tool_name,
                                args_json_str=args_json_str,
                                deps=self.deps,
                            ),
                            is_idle_tool_call=False,
                        )

                        await self.output_queue.put(
                            AdditionalOutputs(
                                {
                                    "role": "assistant",
                                    "content": f"🛠️ Used tool {tool_name} with args {args_json_str}. The tool is now running. Tool ID: {background_tool.tool_id}",
                                },
                            ),
                        )
                        logger.info(
                            "Started background tool: %s (id=%s, call_id=%s)",
                            tool_name,
                            background_tool.tool_id,
                            call_id,
                        )

                    # server error
                    if event.type == "error":
                        err = getattr(event, "error", None)
                        msg = getattr(err, "message", str(err) if err else "unknown error")
                        code = getattr(err, "code", "") or getattr(err, "type", "")

                        # The id of the client event the error answers, when the server echoes it.
                        client_event_id = getattr(err, "event_id", None)
                        if not isinstance(client_event_id, str):
                            client_event_id = None
                        # An error naming no event may answer the request in flight (the old
                        # behaviour); one naming another response.create answers one given up on.
                        for_pending_create = (
                            client_event_id is None or client_event_id == self._pending_create_event_id
                        )
                        internal = True
                        if code in _RESPONSE_CREATE_ERROR_CODES and not for_pending_create:
                            logger.debug("Ignoring a late %s for an earlier response.create", code)
                        elif code == "conversation_already_has_active_response":
                            # response.create was rejected.  The sender worker
                            # is waiting on _response_done_event; when the active
                            # response finishes it will wake up and see this flag.
                            self._last_response_rejected = True
                            logger.debug("response.create rejected; worker will retry after active response finishes")
                        elif code in _TOOL_FOLLOWUP_DROP_CODES:
                            # The sender worker decides: drop, keep for later, or show.
                            self._last_response_declined = (code, str(msg))
                        elif code == "conversation_item_not_found" and (
                            (client_event_id is not None and client_event_id.startswith(_GREETING_DELETE_EVENT_PREFIX))
                            or "'greet_" in str(msg)
                        ):
                            logger.debug("Startup greeting prompt was already gone")
                        elif code == "input_audio_buffer_commit_empty":
                            self._set_listening(server=False)
                            logger.error("Realtime error [%s]: %s (raw=%s)", code, msg, err)
                        else:
                            internal = False
                            logger.error("Realtime error [%s]: %s (raw=%s)", code, msg, err)

                        if for_pending_create:
                            if (
                                self._greeting_create_event_id is not None
                                and self._greeting_create_event_id == self._pending_create_event_id
                                and (client_event_id is not None or code in _RESPONSE_CREATE_ERROR_CODES)
                            ):
                                self._greeting_create_refused = True
                            # Wake the sender worker only for errors that may answer its response.create.
                            self._response_started_or_rejected_event.set()

                        # Only show user-facing errors, not internal state errors.
                        if not internal:
                            await self.output_queue.put(
                                AdditionalOutputs({"role": "assistant", "content": f"[error] {msg}"})
                            )
            finally:
                self.connection = None
                await self._forget_held_requests()
                self._reset_listening()
                self._active_response_id = None
                self._audio_response_id = None
                self._release_held_audio()  # what came plays, as it would have unbuffered
                self._queue_effects_after_reply()
                self._gestures_awaiting_audio.clear()  # one whose audio never came must not fire next session
                self._buffered_response_id = None
                self._replies_buffered = 0  # the next session's first reply gets the longer prebuffer
                self._audio_awaited = False
                greeting_task, self._greeting_task = self._greeting_task, None
                if greeting_task is not None:
                    greeting_task.cancel()  # the next session greets, if this one did not
                # Stop the response sender worker.
                if response_sender_task is not None:
                    response_sender_task.cancel()
                    try:
                        await response_sender_task
                    except asyncio.CancelledError:
                        pass

                # Stop background tool manager tasks (listener + cleanup) in all paths.
                await self.tool_manager.shutdown()

    # Microphone receive
    async def receive(self, frame: Tuple[int, NDArray[np.int16]]) -> None:
        """Receive audio frame from the microphone and send it to the realtime server.

        Handles both mono and stereo audio formats, converting to the expected
        mono format for the realtime API.

        Args:
            frame: A tuple containing (sample_rate, audio_data).

        """
        sample_rate, audio_frame = frame
        if audio_frame.size == 0:
            return
        if self._finishing_speech:
            # Neither server VAD nor local barge-in gets to hear anything.
            return

        # Reshape if needed
        if audio_frame.ndim == 2:
            # channels-last convention
            if audio_frame.shape[1] > audio_frame.shape[0]:
                audio_frame = audio_frame.T
            # Multiple channels -> Mono channel
            if audio_frame.shape[1] > 1:
                audio_frame = audio_frame[:, 0]

        # Cast if needed
        audio_frame = audio_to_int16(audio_frame)

        connection = self.connection
        if connection:
            # Send to the realtime input buffer (guard against races during reconnect).
            try:
                audio_message = base64.b64encode(audio_frame.tobytes()).decode("utf-8")
                await asyncio.wait_for(connection.input_audio_buffer.append(audio=audio_message), AUDIO_SEND_TIMEOUT_S)
            except TimeoutError:
                # On a dead link the socket buffer fills, and every send, the websocket
                # keepalive ping included, then waits for it to drain: without this the
                # drop only surfaces once TCP gives up.
                logger.warning("Realtime audio send stuck for %.0f s; dropping the connection", AUDIO_SEND_TIMEOUT_S)
                _abort_realtime_connection(connection)
            except Exception as e:
                logger.debug("Dropping audio frame: connection not ready (%s)", e)

        self._mic_frame_at = time.monotonic()
        if self._local_vad is None and audio_frame.size:
            rms = float(np.sqrt(np.mean(np.square(audio_frame.astype(np.float32)))))
            if rms >= _VOICE_RMS_THRESHOLD:
                self._voice_at = self._mic_frame_at

        if self._local_vad is not None:
            if self._local_speech_timeout is not None:
                self._local_speech_timeout.cancel()
                self._local_speech_timeout = None
            received_at = time.monotonic()
            if self._local_audio_at is not None and received_at - self._local_audio_at > 0.5:
                self._local_vad.reset()
            self._local_audio_at = received_at
            detect_barge_in = (
                self.paced_playback
                and not self._playback_interrupted
                and self._audio_response_id is not None
                and (self.playback_until > received_at or self.playback_pending_frames > 0)
            )
            try:
                # Inline: ~2 ms per 32 ms chunk, cheaper than a thread hop on every frame.
                local_speech = self._local_vad.process(audio_frame, sample_rate, detect_barge_in=detect_barge_in)
            except Exception as exc:
                logger.warning("Local VAD failed; using server VAD for movement: %s", exc)
                self._local_vad = None
                self.paced_playback = False
                local_speech = False
            self._set_listening(local=local_speech)
            if local_speech:
                self._voice_at = received_at
                self.last_local_speech_at = received_at
            if self.paced_playback and self._local_vad is not None and not self._playback_interrupted:
                # Only duck: stopping waits for server VAD, so loud background speech cannot drop the turn.
                self.playback_gain = 0.25 if detect_barge_in and self._local_vad.barge_in_candidate else 1.0
            self._report_vad()
            if local_speech:
                # Muting or losing the microphone must not leave a stale local vote.
                self._local_speech_timeout = asyncio.get_running_loop().call_later(
                    0.5, lambda: self._set_listening(local=False)
                )

    async def shutdown(self) -> None:
        """Shutdown the handler."""
        self._session_restart_requested = False
        self._reset_listening()
        self._local_vad = None
        # Unblock the response sender worker so it can exit
        self._response_done_event.set()
        await self._forget_held_requests()

        # Stop background tool manager tasks (listener + cleanup)
        await self.tool_manager.shutdown()

        await self._cancel_partial_transcript_task()

        if self.connection:
            try:
                await self.connection.close()
            except ConnectionClosedError as e:
                logger.debug(f"Connection already closed during shutdown: {e}")
            except Exception as e:
                logger.debug(f"connection.close() ignored: {e}")
            finally:
                self.connection = None

        # Clear any remaining items in the output queue
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def get_available_voices(self) -> list[str]:
        """Return the available Hugging Face voices."""
        return get_available_voices()

    async def _build_realtime_client(self) -> AsyncOpenAI:
        """Build the Hugging Face OpenAI-compatible realtime client."""
        configured_bearer_token = (config.HF_TOKEN or "").strip()
        connection_selection = get_hf_connection_selection()
        direct_realtime_url = get_hf_direct_ws_url()
        if connection_selection.mode == HF_LOCAL_CONNECTION_MODE:
            if not direct_realtime_url:
                raise RuntimeError("HF_REALTIME_WS_URL must be set when HF_REALTIME_CONNECTION_MODE=local")
            # A dedicated key keeps the Hugging Face token off a self-hosted server; HF_TOKEN stays the fallback.
            realtime_api_key = (config.REALTIME_API_KEY or "").strip()
            local_bearer_token = realtime_api_key or configured_bearer_token
            # Name the source, never the value, so a silent fallback to HF_TOKEN shows up in the logs.
            if realtime_api_key:
                logger.info("Local realtime endpoint bearer: REALTIME_API_KEY")
            elif configured_bearer_token:
                logger.warning(
                    "Local realtime endpoint bearer: HF_TOKEN (REALTIME_API_KEY is unset); "
                    "set REALTIME_API_KEY to keep the Hugging Face token off this server"
                )
            else:
                logger.info("Local realtime endpoint bearer: none")
            client, connect_query = _build_openai_compatible_client_from_realtime_url(
                direct_realtime_url,
                local_bearer_token,
            )
            self._realtime_connect_query = connect_query
            logger.info("Using direct Hugging Face realtime endpoint %s", _redact_url_for_log(direct_realtime_url))
            return client

        session_url = connection_selection.session_url
        if not session_url:
            raise RuntimeError("Built-in Hugging Face session proxy URL is unavailable")
        if direct_realtime_url:
            logger.info("HF_REALTIME_CONNECTION_MODE=deployed; ignoring HF_REALTIME_WS_URL.")

        bearer_token = configured_bearer_token or (get_token() or "").strip()
        allocator_headers = {"User-Agent": "reachy-mini-conversation-app"}
        if bearer_token:
            allocator_headers["X-Reachy-Mini-Authorization"] = f"Bearer {bearer_token}"
        allocator_payload: dict[str, str] = {}
        try:
            hardware_id = self.deps.reachy_mini.client.get_status(wait=False).hardware_id
        except (AssertionError, ConnectionError, TimeoutError) as e:
            logger.warning("Daemon status unavailable for realtime session allocation: %s", e)
        else:
            if hardware_id:
                allocator_payload["hardware_id"] = hardware_id

        async with httpx.AsyncClient(timeout=10.0) as http_client:
            response = await http_client.post(session_url, headers=allocator_headers, json=allocator_payload)
            response.raise_for_status()
            payload = response.json()

        connect_url = payload.get("connect_url")
        if not isinstance(connect_url, str) or not connect_url:
            raise RuntimeError(f"Session allocator response did not contain a valid connect_url: {payload!r}")

        parsed_connect_url = parse_hf_realtime_url(connect_url)
        if not parsed_connect_url.has_realtime_path:
            raise ValueError(f"Expected realtime connect URL ending with /realtime, got: {connect_url}")

        logger.info("Allocated realtime session %s", payload.get("session_id") or "<unknown>")
        client, connect_query = _build_openai_compatible_client_from_realtime_url(
            connect_url,
            bearer_token,
        )
        self._realtime_connect_query = connect_query
        return client
