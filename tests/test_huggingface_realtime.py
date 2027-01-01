import json
import time
import base64
import asyncio
import logging
import threading
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call
from collections.abc import Callable

import numpy as np
import pytest

import reachy_mini_conversation_app.gestures as gestures_mod
import reachy_mini_conversation_app.huggingface_realtime as hf_mod
from reachy_mini_conversation_app.config import config, get_default_voice, refresh_runtime_config_from_env
from reachy_mini_conversation_app.streaming import AdditionalOutputs
from reachy_mini_conversation_app.profile_voices import write_profile_voice_override
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.conversation_handler import VADStatus
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler
from reachy_mini_conversation_app.tools.background_tool_manager import ToolState, ToolNotification


@pytest.fixture(autouse=True)
def _restore_selected_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the profile selected by apply_personality from leaking into other tests."""
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", config.REACHY_MINI_CUSTOM_PROFILE)
    monkeypatch.delenv("REACHY_MINI_CUSTOM_PROFILE", raising=False)


HF_DEFAULT_VOICE = get_default_voice()


@pytest.mark.asyncio
@pytest.mark.parametrize("local_stops_first", [False, True])
@pytest.mark.parametrize(
    "stop_type",
    ["input_audio_buffer.speech_stopped", "conversation.item.input_audio_transcription.completed", "error"],
)
async def test_local_and_server_vad_keep_listening_until_both_stop(
    monkeypatch: pytest.MonkeyPatch, local_stops_first: bool, stop_type: str
) -> None:
    """Neither detector's stop event can release the other's active listening state."""
    movement_manager = MagicMock()
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager))
    detector = MagicMock()
    detector.process.side_effect = [True, False]
    handler._local_vad = detector
    handler._clear_queue = AsyncMock()
    connection = MagicMock()
    connection.session.update = AsyncMock()
    connection.input_audio_buffer.append = AsyncMock()
    microphone = np.full((512, 2), [16384, 0], dtype=np.int16)

    async def event_stream():
        await handler.receive((16000, microphone))
        movement_manager.set_listening.assert_called_once_with(True)
        handler._clear_queue.assert_not_called()
        yield _FakeEvent("input_audio_buffer.speech_started")
        if local_stops_first:
            await handler.receive((16000, microphone))
            movement_manager.set_listening.assert_called_once_with(True)
        yield _FakeEvent(stop_type, transcript="", error=_FakeEvent("error", code="input_audio_buffer_commit_empty"))
        if not local_stops_first:
            movement_manager.set_listening.assert_called_once_with(True)
            await handler.receive((16000, microphone))
        assert movement_manager.set_listening.call_args_list == [call(True), call(False)]

    connection.__aiter__.side_effect = event_stream
    handler.client = MagicMock()
    handler.client.realtime.connect.return_value.__aenter__.return_value = connection
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    monkeypatch.setattr(handler, "_send_startup_greeting_prompt", AsyncMock())
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())

    await handler._run_realtime_session()

    assert movement_manager.set_listening.call_args_list == [call(True), call(False)]
    handler._clear_queue.assert_called_once()
    connection.input_audio_buffer.append.assert_has_awaits(
        [call(audio=base64.b64encode(microphone[:, 0].tobytes()).decode("utf-8"))] * 2
    )
    detector.reset.assert_called_once()
    assert handler.connection is None


@pytest.mark.asyncio
@pytest.mark.parametrize("server_speech", [False, True])
async def test_local_vad_timeout_preserves_server_vote(monkeypatch: pytest.MonkeyPatch, server_speech: bool) -> None:
    """Missing microphone frames expire only the local listening vote."""
    movement_manager = MagicMock()
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager))
    detector = MagicMock()
    detector.process.return_value = True
    handler._local_vad = detector
    handler._set_listening(server=server_speech)
    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    assert handler._local_speech_timeout is not None
    await asyncio.sleep(0.55)
    assert movement_manager.set_listening.call_args == call(server_speech)
    detector.process.return_value = False
    handler._local_audio_at = time.monotonic() - 1.0
    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    detector.reset.assert_called_once()
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())
    await handler.shutdown()
    assert movement_manager.set_listening.call_args == call(False)


@pytest.mark.asyncio
async def test_local_vad_failure_keeps_sending_audio_and_server_listening(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Inference failure removes the local vote without breaking server audio or listening."""
    movement_manager = MagicMock()
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager))
    handler.connection = AsyncMock()
    detector = MagicMock()
    detector.process.side_effect = [True, RuntimeError("model failure")]
    handler._local_vad = detector
    microphone = np.zeros(512, dtype=np.int16)
    await handler.receive((16000, microphone))
    handler._set_listening(server=True)
    await handler.receive((16000, microphone))
    await handler.receive((16000, microphone))
    movement_manager.set_listening.assert_called_once_with(True)
    assert handler.connection.input_audio_buffer.append.await_count == 3
    assert "Local VAD failed" in caplog.text
    assert handler._local_vad is None
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())
    await handler.shutdown()
    assert movement_manager.set_listening.call_args == call(False)


@pytest.mark.asyncio
async def test_receive_sends_audio_before_local_vad() -> None:
    """Server audio never waits for local inference."""
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.connection = AsyncMock()
    handler._local_vad = MagicMock()
    handler._local_vad.process.side_effect = lambda *_args, **_kwargs: (
        handler.connection.input_audio_buffer.append.await_count == 1
    )
    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    assert handler._local_speech
    handler._local_speech_timeout.cancel()


@pytest.mark.asyncio
async def test_stuck_audio_send_drops_the_dead_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A send that cannot drain aborts the socket instead of hanging the mic loop."""
    monkeypatch.setattr(hf_mod, "AUDIO_SEND_TIMEOUT_S", 0.01)
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    async def never_drains(**_kwargs: Any) -> None:
        await asyncio.Event().wait()

    connection = MagicMock()
    connection.input_audio_buffer.append = never_drains
    handler.connection = connection

    # Bounded here too, so a regression fails instead of hanging the suite.
    await asyncio.wait_for(handler.receive((16000, np.zeros(512, dtype=np.int16))), timeout=2.0)

    connection._connection.transport.abort.assert_called_once()


@pytest.mark.asyncio
async def test_unavailable_local_vad_does_not_prevent_startup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A model load failure leaves the server conversation available."""
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    monkeypatch.setattr(config, "LOCAL_VAD_ENABLED", True)
    monkeypatch.setattr(hf_mod, "SileroVAD", MagicMock(side_effect=OSError("missing model")))
    monkeypatch.setattr(handler, "_build_realtime_client", AsyncMock())
    session = AsyncMock()
    monkeypatch.setattr(handler, "_run_realtime_session", session)
    await handler.start_up()
    session.assert_awaited_once()
    assert "Local VAD unavailable" in caplog.text


@pytest.mark.asyncio
async def test_server_session_exit_clears_active_listening(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disconnect releases both votes and cancels any microphone timeout."""
    movement_manager = MagicMock()
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager))
    detector = MagicMock()
    detector.process.return_value = True
    handler._local_vad = detector
    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    timeout = handler._local_speech_timeout
    handler.client = _make_fake_realtime_client(events=(_FakeEvent("input_audio_buffer.speech_started"),))
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    monkeypatch.setattr(handler, "_send_startup_greeting_prompt", AsyncMock())
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())
    await handler._run_realtime_session()
    assert movement_manager.set_listening.call_args_list == [call(True), call(False)]
    detector.reset.assert_called_once()
    assert timeout is not None and timeout.cancelled()


@pytest.mark.asyncio
async def test_gesture_session_is_created_before_the_conversation_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Creating it freezes Python for a moment, so it must be done before the conversation can listen or speak."""
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    monkeypatch.setattr(config, "GESTURES_ENABLED", True)
    events: list[str] = []
    monkeypatch.setattr(hf_mod, "prepare_gesture_session", lambda: events.append("gesture session created"))
    monkeypatch.setattr(handler, "_build_realtime_client", AsyncMock())

    async def run_session() -> None:
        events.append("conversation opened")

    monkeypatch.setattr(handler, "_run_realtime_session", run_session)

    await handler.start_up()

    assert events == ["gesture session created", "conversation opened"]


@pytest.mark.asyncio
async def test_local_vad_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Server-only configuration does not load a local model."""
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    monkeypatch.setattr(config, "LOCAL_VAD_ENABLED", False)
    load_model = MagicMock()
    monkeypatch.setattr(hf_mod, "SileroVAD", load_model)
    monkeypatch.setattr(handler, "_build_realtime_client", AsyncMock())
    monkeypatch.setattr(handler, "_run_realtime_session", AsyncMock())
    await handler.start_up()
    load_model.assert_not_called()


class _FakeEvent:
    """A minimal realtime event: a `type` plus arbitrary attributes."""

    def __init__(self, event_type: str, **fields: Any) -> None:
        """Store the event type and any extra attributes."""
        self.type = event_type
        if event_type in ("response.created", "response.done"):
            fields.setdefault("response", SimpleNamespace(id="response-1", metadata=None))
        if event_type.startswith("response.output_audio"):
            fields.setdefault("response_id", "response-1")
        self.__dict__.update(fields)


def _make_fake_realtime_client(
    *,
    events: tuple[_FakeEvent, ...] = (),
    captured_update: dict[str, Any] | None = None,
    captured_connect: dict[str, Any] | None = None,
) -> Any:
    """Build a fake AsyncOpenAI-shaped client whose realtime session yields `events`.

    When given, `captured_update`/`captured_connect` record the kwargs passed to
    `session.update(...)` / `realtime.connect(...)`.
    """

    class FakeSession:
        async def update(self, **kwargs: Any) -> None:
            if captured_update is not None:
                captured_update.update(kwargs)

    class FakeNoop:
        async def append(self, **_kw: Any) -> None:
            pass

        async def create(self, **_kw: Any) -> None:
            pass

        async def cancel(self, **_kw: Any) -> None:
            pass

    class FakeConversation:
        item = FakeNoop()

    class FakeConn:
        session = FakeSession()
        input_audio_buffer = FakeNoop()
        conversation = FakeConversation()
        response = FakeNoop()

        def __init__(self) -> None:
            self._events = iter(events)

        async def __aenter__(self) -> "FakeConn":
            return self

        async def __aexit__(self, *_args: Any) -> bool:
            return False

        async def close(self) -> None:
            pass

        def __aiter__(self) -> "FakeConn":
            return self

        async def __anext__(self) -> _FakeEvent:
            try:
                return next(self._events)
            except StopIteration:
                raise StopAsyncIteration

    class FakeRealtime:
        def connect(self, **kwargs: Any) -> FakeConn:
            if captured_connect is not None:
                captured_connect.update(kwargs)
            return FakeConn()

    class FakeClient:
        realtime = FakeRealtime()

    return FakeClient()


def _fake_openai_client(captured_kwargs: dict[str, Any]) -> type:
    """Return a fake AsyncOpenAI class that records its constructor kwargs."""

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)

    return FakeClient


def _fake_allocator(
    connect_url: str,
    posts: list[tuple[str, dict[str, str] | None, dict[str, str] | None]],
) -> type:
    """Return a fake httpx.AsyncClient that records allocator requests."""

    class FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, str]:
            return {"session_id": "session-123", "connect_url": connect_url}

    class FakeAsyncClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *_a: Any) -> bool:
            return False

        async def post(
            self,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, str] | None = None,
        ) -> FakeResponse:
            posts.append((url, headers, json))
            return FakeResponse()

    return FakeAsyncClient


def _plain_handler() -> HuggingFaceRealtimeHandler:
    return HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))


def _session_handler(monkeypatch: Any, events: tuple[_FakeEvent, ...]) -> HuggingFaceRealtimeHandler:
    """Build a handler wired to a fake realtime client yielding `events`, ready to run a session."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    monkeypatch.setattr(hf_mod, "get_session_greeting_prompt", lambda: "")
    handler = _plain_handler()
    handler.client = _make_fake_realtime_client(events=events)
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())
    return handler


def _drain(handler: HuggingFaceRealtimeHandler) -> list[Any]:
    items: list[Any] = []
    while not handler.output_queue.empty():
        items.append(handler.output_queue.get_nowait())
    return items


def _messages(items: list[Any]) -> list[dict[str, Any]]:
    return [item.args[0] for item in items if isinstance(item, AdditionalOutputs)]


@pytest.mark.asyncio
async def test_partial_transcription_appends_incremental_deltas(monkeypatch: Any) -> None:
    """Partial transcription deltas for one item should accumulate in arrival order."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Aiden")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.client = _make_fake_realtime_client(
        events=(
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-1", delta="Hey how are"),
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-1", delta=" you"),
        )
    )
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())

    await handler._run_realtime_session()

    assert handler.input_transcript_chunks_by_item.item_id == "item-1"
    assert handler.input_transcript_chunks_by_item.deltas == ["Hey how are", " you"]
    assert "".join(handler.input_transcript_chunks_by_item.deltas) == "Hey how are you"


@pytest.mark.asyncio
async def test_partial_transcription_resets_on_new_item_id(monkeypatch: Any) -> None:
    """A new item_id should drop fragments from the previous item."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Aiden")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.client = _make_fake_realtime_client(
        events=(
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-1", delta="old"),
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-2", delta="new"),
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-2", delta=" fragment"),
        )
    )
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())

    await handler._run_realtime_session()

    assert handler.input_transcript_chunks_by_item.item_id == "item-2"
    assert handler.input_transcript_chunks_by_item.deltas == ["new", " fragment"]


def test_response_active_follows_the_response() -> None:
    """A response counts as active from its creation until it is done, for the idle routine."""
    handler = _plain_handler()
    handler._response_done_event.set()
    assert handler.response_active() is False
    handler._response_done_event.clear()
    assert handler.response_active() is True


@pytest.mark.asyncio
async def test_local_speech_is_recorded_for_the_idle_routine() -> None:
    """Speech heard by local detection counts as listening and records when it was heard; silence does not."""
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    detector = MagicMock()
    detector.process.return_value = False
    handler._local_vad = detector
    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    assert handler.last_local_speech_at is None
    assert handler.listening() is False

    detector.process.return_value = True
    before = time.monotonic()
    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    assert handler.last_local_speech_at is not None and handler.last_local_speech_at >= before
    assert handler.listening() is True
    handler._reset_listening()
    assert handler.listening() is False


@pytest.mark.asyncio
async def test_parallel_tool_calls_trigger_single_response(monkeypatch: Any) -> None:
    """Parallel tool calls in one turn should yield one response, not one per completed tool."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Aiden")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.connection = AsyncMock()
    handler.output_queue = asyncio.Queue()
    monkeypatch.setattr(handler, "_wait_for_response_done_before_tool_result", AsyncMock(return_value=True))
    create = AsyncMock()
    monkeypatch.setattr(handler, "_safe_response_create", create)

    handler._in_flight_tool_calls = {"call_a", "call_b"}

    def _completed(call_id: str) -> ToolNotification:
        return ToolNotification(
            id=call_id,
            tool_name="test__parallel_probe",
            is_idle_tool_call=False,
            status=ToolState.COMPLETED,
            result={"ok": True},
        )

    await handler._handle_tool_result(_completed("call_a"))
    assert create.await_count == 0

    await handler._handle_tool_result(_completed("call_b"))
    assert create.await_count == 1


def test_handler_ignores_unsupported_hf_profile_voice(monkeypatch: Any) -> None:
    """Unsupported profile voices should not be sent to the Hugging Face backend."""
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "cedar")

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    assert handler.get_current_voice() == HF_DEFAULT_VOICE
    session = handler._get_session_config([])
    assert session["audio"]["output"]["voice"] == HF_DEFAULT_VOICE


def test_handler_normalizes_hf_voice_case(monkeypatch: Any) -> None:
    """Lowercase Hugging Face speaker names should resolve to the curated UI value."""
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "serena")

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    assert handler.get_current_voice() == "Serena"


@pytest.mark.parametrize("raw_language", [None, "", " \t "])
@pytest.mark.asyncio
async def test_run_realtime_session_uses_default_voice_for_lb_allocated_sessions(
    monkeypatch: pytest.MonkeyPatch, raw_language: str | None
) -> None:
    """Use the backend default speaker when no profile voice is selected for the hf LB."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    if raw_language is None:
        monkeypatch.delenv("REALTIME_TRANSCRIPTION_LANGUAGE", raising=False)
    else:
        monkeypatch.setenv("REALTIME_TRANSCRIPTION_LANGUAGE", raw_language)
    monkeypatch.setattr(config, "REALTIME_TRANSCRIPTION_LANGUAGE", "stale")
    refresh_runtime_config_from_env()
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")

    captured_update: dict[str, Any] = {}
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.client = _make_fake_realtime_client(captured_update=captured_update)

    await handler._run_realtime_session()

    session = captured_update["session"]
    # HF at 16 kHz passes None so the backend uses its optimal default (16 kHz).
    assert session["audio"]["input"]["format"]["rate"] is None
    assert session["audio"]["output"]["format"]["rate"] is None
    assert session["audio"]["input"]["transcription"]["language"] == "auto"
    assert session["audio"]["output"]["voice"] == HF_DEFAULT_VOICE


@pytest.mark.parametrize("language", ["auto", "en", "zh"])
def test_huggingface_session_uses_configured_transcription_language(
    monkeypatch: pytest.MonkeyPatch, language: str
) -> None:
    """Hugging Face realtime sessions should forward the configured transcription language."""
    monkeypatch.setattr(config, "REALTIME_TRANSCRIPTION_LANGUAGE", language)
    monkeypatch.setattr(config, "PROFILE_LANGUAGES", {})
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    session = handler._get_session_config([])

    assert session["audio"]["input"]["transcription"]["language"] == language


@pytest.mark.parametrize(
    "profile, expected_language, expected_rule",
    [
        ("mad_scientist_assistant", "fr", "Speak only French, starting with your first greeting"),
        ("sorry_bro", "en", "Speak only English, starting with your first greeting"),
        ("chess_coach", "auto", None),
    ],
)
def test_huggingface_session_speaks_the_language_saved_for_its_profile(
    monkeypatch: pytest.MonkeyPatch, profile: str, expected_language: str, expected_rule: str | None
) -> None:
    """The backend only forces speech in and out, so the instructions carry the language to the greeting."""
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", profile)
    monkeypatch.setattr(config, "REALTIME_TRANSCRIPTION_LANGUAGE", "en")
    monkeypatch.setattr(config, "PROFILE_LANGUAGES", {"mad_scientist_assistant": "fr", "chess_coach": "auto"})
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    session = handler._get_session_config([])

    assert session["audio"]["input"]["transcription"]["language"] == expected_language
    if expected_rule is None:
        assert "Speak only" not in session["instructions"]
    else:
        assert expected_rule in session["instructions"]


@pytest.mark.asyncio
async def test_run_realtime_session_passes_allocated_session_query(monkeypatch: Any) -> None:
    """Hugging Face sessions must forward the allocated session token to the websocket connect call."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    captured_connect: dict[str, Any] = {}
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.client = _make_fake_realtime_client(captured_connect=captured_connect)
    handler._realtime_connect_query = {"session_token": "abc123"}

    await handler._run_realtime_session()

    assert "model" not in captured_connect
    assert captured_connect["extra_query"] == {"session_token": "abc123"}


@pytest.mark.parametrize(("hf_token", "expected_api_key"), [(None, "DUMMY"), ("hf-secret", "hf-secret")])
@pytest.mark.asyncio
async def test_build_realtime_client_local_uses_explicit_hf_token_only(
    monkeypatch: Any,
    hf_token: str | None,
    expected_api_key: str,
) -> None:
    """Local websocket mode must never forward cached Hugging Face credentials."""
    client_kwargs: dict[str, Any] = {}

    def _no_allocator(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("session allocator should not be called in direct websocket mode")

    monkeypatch.setattr(hf_mod, "AsyncOpenAI", _fake_openai_client(client_kwargs))
    monkeypatch.setattr(hf_mod.httpx, "AsyncClient", _no_allocator)
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")
    monkeypatch.setattr(config, "HF_TOKEN", hf_token)
    monkeypatch.setattr(hf_mod, "get_token", lambda: "hf-cached")
    monkeypatch.setattr(
        config,
        "HF_REALTIME_WS_URL",
        "ws://127.0.0.1:8765/v1/realtime?session_token=abc123&model=ignored-by-sdk",
    )

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    client = await handler._build_realtime_client()

    assert client is not None
    assert client_kwargs["api_key"] == expected_api_key
    assert client_kwargs["base_url"] == "http://127.0.0.1:8765/v1"
    assert client_kwargs["websocket_base_url"] == "ws://127.0.0.1:8765/v1"
    assert handler._realtime_connect_query == {"session_token": "abc123"}


@pytest.mark.parametrize(
    ("realtime_api_key", "hf_token", "expected_api_key"),
    [
        ("realtime-key", "hf-secret", "realtime-key"),
        (" realtime-key ", None, "realtime-key"),
        (None, "hf-secret", "hf-secret"),
        ("  ", "hf-secret", "hf-secret"),
        (None, None, "DUMMY"),
    ],
)
@pytest.mark.asyncio
async def test_build_realtime_client_local_prefers_realtime_api_key(
    monkeypatch: Any,
    realtime_api_key: str | None,
    hf_token: str | None,
    expected_api_key: str,
) -> None:
    """Local websocket mode sends REALTIME_API_KEY as the bearer, falling back to HF_TOKEN when it is unset."""
    client_kwargs: dict[str, Any] = {}
    monkeypatch.setattr(hf_mod, "AsyncOpenAI", _fake_openai_client(client_kwargs))
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")
    monkeypatch.setattr(config, "REALTIME_API_KEY", realtime_api_key)
    monkeypatch.setattr(config, "HF_TOKEN", hf_token)
    monkeypatch.setattr(hf_mod, "get_token", lambda: "hf-cached")

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    await handler._build_realtime_client()

    assert client_kwargs["api_key"] == expected_api_key


@pytest.mark.parametrize(
    ("realtime_api_key", "hf_token", "expected_source", "expected_level"),
    [
        ("realtime-secret-value", "hf-secret-value", "REALTIME_API_KEY", logging.INFO),
        ("  ", "hf-secret-value", "HF_TOKEN", logging.WARNING),
        (None, None, "none", logging.INFO),
    ],
)
@pytest.mark.asyncio
async def test_build_realtime_client_local_logs_bearer_source_not_value(
    monkeypatch: Any,
    caplog: pytest.LogCaptureFixture,
    realtime_api_key: str | None,
    hf_token: str | None,
    expected_source: str,
    expected_level: int,
) -> None:
    """Local mode logs which setting supplied the bearer, once, and never the key or token itself.

    Falling back to HF_TOKEN is a warning: it sends the Hugging Face token to the self-hosted server.
    """
    client_kwargs: dict[str, Any] = {}
    monkeypatch.setattr(hf_mod, "AsyncOpenAI", _fake_openai_client(client_kwargs))
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")
    monkeypatch.setattr(config, "REALTIME_API_KEY", realtime_api_key)
    monkeypatch.setattr(config, "HF_TOKEN", hf_token)
    monkeypatch.setattr(hf_mod, "get_token", lambda: "hf-cached-value")

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    with caplog.at_level(logging.DEBUG, logger=hf_mod.logger.name):
        await handler._build_realtime_client()

    bearer_records = [r for r in caplog.records if "bearer" in r.getMessage().lower()]
    assert len(bearer_records) == 1
    assert bearer_records[0].getMessage().startswith(f"Local realtime endpoint bearer: {expected_source}")
    assert bearer_records[0].levelno == expected_level
    for secret in ("realtime-secret-value", "hf-secret-value", "hf-cached-value"):
        assert secret not in caplog.text


@pytest.mark.parametrize(
    ("ws_url", "logged_url"),
    [
        ("ws://127.0.0.1:8765/v1/realtime", "ws://127.0.0.1:8765/v1/realtime"),
        (
            "wss://user:url-secret@realtime.example.test/v1/realtime?session_token=url-secret&model=m#url-secret",
            "wss://realtime.example.test/v1/realtime",
        ),
        ("ws://[::1]:8765/v1/realtime?api_key=url-secret", "ws://[::1]:8765/v1/realtime"),
    ],
)
@pytest.mark.asyncio
async def test_build_realtime_client_local_logs_endpoint_without_credentials(
    monkeypatch: Any, caplog: pytest.LogCaptureFixture, ws_url: str, logged_url: str
) -> None:
    """The endpoint is logged without userinfo, query string or fragment, which can carry credentials."""
    monkeypatch.setattr(hf_mod, "AsyncOpenAI", _fake_openai_client({}))
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", ws_url)
    monkeypatch.setattr(config, "REALTIME_API_KEY", "realtime-key")
    monkeypatch.setattr(config, "HF_TOKEN", None)

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    with caplog.at_level(logging.DEBUG, logger=hf_mod.logger.name):
        await handler._build_realtime_client()

    assert f"Using direct Hugging Face realtime endpoint {logged_url}" in caplog.messages
    assert "url-secret" not in caplog.text


@pytest.mark.asyncio
async def test_build_realtime_client_deployed_ignores_realtime_api_key(monkeypatch: Any) -> None:
    """REALTIME_API_KEY is for self-hosted endpoints only: the deployed proxy keeps using the Hugging Face token."""
    client_kwargs: dict[str, Any] = {}
    posts: list[tuple[str, dict[str, str] | None, dict[str, str] | None]] = []
    monkeypatch.setattr(hf_mod, "AsyncOpenAI", _fake_openai_client(client_kwargs))
    monkeypatch.setattr(
        hf_mod.httpx, "AsyncClient", _fake_allocator("wss://hf.example.test/v1/realtime?session_token=s", posts)
    )
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "deployed")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")
    monkeypatch.setattr(config, "REALTIME_API_KEY", "realtime-key")
    monkeypatch.setattr(config, "HF_TOKEN", "hf-secret")

    reachy_mini = MagicMock()
    reachy_mini.client.get_status.return_value.hardware_id = None
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=reachy_mini, movement_manager=MagicMock()))

    await handler._build_realtime_client()

    assert posts[0][1] == {
        "User-Agent": "reachy-mini-conversation-app",
        "X-Reachy-Mini-Authorization": "Bearer hf-secret",
    }
    assert client_kwargs["api_key"] == "hf-secret"


@pytest.mark.parametrize(
    (
        "hf_token",
        "cached_token",
        "hardware_id",
        "status_error",
        "expected_header",
        "expected_api_key",
        "expected_payload",
    ),
    [
        (
            "hf-secret",
            "hf-cached",
            "0123456789abcdef",
            None,
            {
                "User-Agent": "reachy-mini-conversation-app",
                "X-Reachy-Mini-Authorization": "Bearer hf-secret",
            },
            "hf-secret",
            {"hardware_id": "0123456789abcdef"},
        ),
        (
            None,
            "hf-cached",
            None,
            None,
            {
                "User-Agent": "reachy-mini-conversation-app",
                "X-Reachy-Mini-Authorization": "Bearer hf-cached",
            },
            "hf-cached",
            {},
        ),
        (None, None, None, None, {"User-Agent": "reachy-mini-conversation-app"}, "DUMMY", {}),
        (
            None,
            None,
            None,
            TimeoutError("status unavailable"),
            {"User-Agent": "reachy-mini-conversation-app"},
            "DUMMY",
            {},
        ),
    ],
)
@pytest.mark.asyncio
async def test_build_realtime_client_deployed_resolves_hf_token(
    monkeypatch: Any,
    caplog: pytest.LogCaptureFixture,
    hf_token: str | None,
    cached_token: str | None,
    hardware_id: str | None,
    status_error: Exception | None,
    expected_header: dict[str, str],
    expected_api_key: str,
    expected_payload: dict[str, str],
) -> None:
    """Deployed allocation reports available credentials and robot identity."""
    client_kwargs: dict[str, Any] = {}
    posts: list[tuple[str, dict[str, str] | None, dict[str, str] | None]] = []
    connect_url = "wss://hf.example.test/v1/realtime?session_token=allocated"
    monkeypatch.setattr(hf_mod, "AsyncOpenAI", _fake_openai_client(client_kwargs))
    monkeypatch.setattr(hf_mod.httpx, "AsyncClient", _fake_allocator(connect_url, posts))
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "deployed")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")
    # A stale local URL must be ignored in deployed mode.
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")
    monkeypatch.setattr(config, "HF_TOKEN", hf_token)
    monkeypatch.setattr(hf_mod, "get_token", lambda: cached_token)

    reachy_mini = MagicMock()
    reachy_mini.client.get_status.return_value.hardware_id = hardware_id
    if status_error:
        reachy_mini.client.get_status.side_effect = status_error
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=reachy_mini, movement_manager=MagicMock()))

    client = await handler._build_realtime_client()

    assert client is not None
    assert posts == [("https://lb.example.test/session", expected_header, expected_payload)]
    reachy_mini.client.get_status.assert_called_once_with(wait=False)
    if status_error:
        assert "Daemon status unavailable for realtime session allocation" in caplog.text
    assert client_kwargs["api_key"] == expected_api_key
    assert client_kwargs["base_url"] == "https://hf.example.test/v1"
    assert client_kwargs["websocket_base_url"] == "wss://hf.example.test/v1"
    assert handler._realtime_connect_query == {"session_token": "allocated"}


@pytest.mark.asyncio
async def test_apply_personality_uses_selected_voice_for_lb_allocated_sessions(monkeypatch: Any) -> None:
    """Live personality updates should honor the selected Qwen CustomVoice speaker."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "new instructions")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Serena")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")

    captured_update: dict[str, Any] = {}

    class FakeSession:
        async def update(self, **kwargs: Any) -> None:
            captured_update.update(kwargs)

    class FakeConnection:
        session = FakeSession()

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.connection = FakeConnection()
    monkeypatch.setattr(handler, "_restart_session", AsyncMock(return_value=None))

    result = await handler.apply_personality("mars_rover")

    assert "restarted realtime session" in result.lower()
    session = captured_update["session"]
    assert session["instructions"] == "new instructions"
    assert session["audio"]["output"]["voice"] == "Serena"


@pytest.mark.asyncio
async def test_apply_personality_rearms_the_greeting_for_the_new_personality(monkeypatch: Any) -> None:
    """An accessory swaps personality on a live handler, and the new one introduces itself."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "new instructions")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Serena")

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    monkeypatch.setattr(handler, "_restart_session", AsyncMock(return_value=None))
    handler._startup_greeting_sent = True
    handler._greeting_preempted = True  # the user talked to the old personality

    await handler.apply_personality("mars_rover")

    assert handler._startup_greeting_sent is False
    assert handler._greeting_preempted is False


@pytest.mark.asyncio
async def test_apply_personality_leaves_the_greeting_alone_when_it_fails(monkeypatch: Any) -> None:
    """A personality that could not be resolved must not make the current one greet again."""
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "new instructions")

    def fail_tool_reload(*, force: bool = False) -> None:
        raise RuntimeError("tool reload failed")

    monkeypatch.setattr(hf_mod.core_tools, "initialize_tools", fail_tool_reload)
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler._startup_greeting_sent = True

    await handler.apply_personality("broken")

    assert handler._startup_greeting_sent is True


@pytest.mark.asyncio
async def test_apply_personality_restores_profile_when_tools_fail(monkeypatch: Any) -> None:
    """A failed tool reload should leave the previous profile selected."""
    selected_profiles: list[str | None] = []

    def select_profile(profile: str | None) -> None:
        selected_profiles.append(profile)
        config.REACHY_MINI_CUSTOM_PROFILE = profile

    def fail_tool_reload(*, force: bool = False) -> None:
        raise RuntimeError("tool reload failed")

    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "default")
    monkeypatch.setattr(hf_mod, "set_custom_profile", select_profile)
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "new instructions")
    monkeypatch.setattr(hf_mod.core_tools, "initialize_tools", fail_tool_reload)
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    result = await handler.apply_personality("broken")

    assert result == "Failed to apply personality: tool reload failed"
    assert config.REACHY_MINI_CUSTOM_PROFILE == "default"
    assert selected_profiles == ["broken", "default"]


@pytest.mark.asyncio
async def test_change_voice_updates_live_hf_session_without_restart(monkeypatch: Any) -> None:
    """Changing Hugging Face voice should update the active session in place."""
    captured_update: dict[str, Any] = {}

    class FakeSession:
        async def update(self, **kwargs: Any) -> None:
            captured_update.update(kwargs)

    class FakeConnection:
        session = FakeSession()

    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.connection = FakeConnection()
    restart = AsyncMock(return_value=None)
    monkeypatch.setattr(handler, "_restart_session", restart)

    result = await handler.change_voice("Serena")

    assert result == "Voice changed to Serena."
    assert handler.get_current_voice() == "Serena"
    restart.assert_not_awaited()
    session = captured_update["session"]
    assert session["audio"]["output"]["voice"] == "Serena"


@pytest.mark.asyncio
async def test_run_session_decodes_audio_delta(monkeypatch: Any) -> None:
    """An audio delta is base64-decoded and enqueued as an (rate, int16) frame."""
    pcm = np.array([1, 2, 3, 4], dtype=np.int16)
    delta = base64.b64encode(pcm.tobytes()).decode("utf-8")
    handler = _session_handler(monkeypatch, (_FakeEvent("response.output_audio.delta", delta=delta),))

    await handler._run_realtime_session()

    frames = [item for item in _drain(handler) if isinstance(item, tuple)]
    assert len(frames) == 1
    rate, array = frames[0]
    assert rate == handler.SAMPLE_RATE
    np.testing.assert_array_equal(array.reshape(-1), pcm)


@pytest.mark.asyncio
async def test_run_session_emits_completed_transcript(monkeypatch: Any) -> None:
    """A non-empty completed transcript is enqueued as a user message and stops listening."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("input_audio_buffer.speech_started"),
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="Hello there"),
        ),
    )

    await handler._run_realtime_session()

    assert {"role": "user", "content": "Hello there"} in _messages(_drain(handler))
    handler.deps.movement_manager.set_listening.assert_any_call(False)


@pytest.mark.asyncio
async def test_run_session_observes_user_partial_transcript(monkeypatch: Any) -> None:
    """The debounced user partial reaches the transcript observer as a non-final transcript."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-1", delta="Hey how"),
            _FakeEvent("conversation.item.input_audio_transcription.delta", item_id="item-1", delta=" are you"),
        ),
    )
    handler.partial_debounce_delay = 0
    transcripts: list[tuple[str, str, bool]] = []
    handler.set_transcript_observer(lambda role, text, final: transcripts.append((role, text, final)))

    await handler._run_realtime_session()
    assert handler.partial_transcript_task is not None
    await handler.partial_transcript_task

    assert transcripts == [("user", "Hey how are you", False)]


@pytest.mark.asyncio
async def test_run_session_observes_server_turn_latency(monkeypatch: Any) -> None:
    """response.done turn-latency metadata reaches the latency observer in ms; absent or malformed metadata is skipped."""
    turn_latency = json.dumps(
        {
            "version": 2,
            "vad_decision_s": 0.0302,
            "smart_status": "complete",
            "stt_s": 0.2104,
            "llm_s": 0.48,
            "tts_ttfa_s": 0.1,
            "e2e_s": None,
            "hold_s": None,
            "status": "cancelled",
        }
    )

    def response_done(metadata: dict[str, str] | None) -> _FakeEvent:
        return _FakeEvent("response.done", response=SimpleNamespace(id="response-1", metadata=metadata))

    handler = _session_handler(
        monkeypatch,
        (
            response_done({"speech_to_speech.turn_latency": turn_latency}),
            response_done(None),
            response_done({"speech_to_speech.turn_latency": "not json"}),
            response_done({"speech_to_speech.turn_latency": '{"stt_s": NaN, "status": "completed"}'}),
        ),
    )
    latencies: list[dict[str, int | str | None]] = []
    handler.set_latency_observer(latencies.append)

    await handler._run_realtime_session()

    missing_stages = dict.fromkeys(["vad_decision_ms", "stt_ms", "llm_ms", "tts_ttfa_ms", "e2e_ms", "hold_ms"])
    assert latencies == [
        {
            "vad_decision_ms": 30,
            "stt_ms": 210,
            "llm_ms": 480,
            "tts_ttfa_ms": 100,
            "e2e_ms": None,
            "hold_ms": None,
            "smart_status": "complete",
            "status": "cancelled",
        },
        {**missing_stages, "smart_status": None, "status": "completed"},
    ]


@pytest.mark.asyncio
async def test_run_session_skips_empty_completed_transcript(monkeypatch: Any) -> None:
    """An empty completed transcript is ignored but still stops listening."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("input_audio_buffer.speech_started"),
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="   "),
        ),
    )

    await handler._run_realtime_session()

    assert [msg for msg in _messages(_drain(handler)) if msg.get("role") == "user"] == []
    handler.deps.movement_manager.set_listening.assert_any_call(False)


@pytest.mark.asyncio
async def test_run_session_generic_error_is_surfaced(monkeypatch: Any) -> None:
    """A generic realtime error is forwarded to the UI as an assistant message."""
    handler = _session_handler(
        monkeypatch,
        (_FakeEvent("error", error=SimpleNamespace(message="bad", code="server_error")),),
    )

    await handler._run_realtime_session()

    assert {"role": "assistant", "content": "[error] bad"} in _messages(_drain(handler))


@pytest.mark.asyncio
async def test_run_session_commit_empty_error_is_internal(monkeypatch: Any) -> None:
    """A commit-empty error stops listening and is not surfaced to the UI."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("input_audio_buffer.speech_started"),
            _FakeEvent("error", error=SimpleNamespace(message="empty", code="input_audio_buffer_commit_empty")),
        ),
    )

    await handler._run_realtime_session()

    assert _messages(_drain(handler)) == []
    handler.deps.movement_manager.set_listening.assert_any_call(False)


@pytest.mark.asyncio
async def test_run_session_active_response_error_flags_rejection(monkeypatch: Any) -> None:
    """A duplicate-response error is recorded for the sender worker, not surfaced."""
    handler = _session_handler(
        monkeypatch,
        (_FakeEvent("error", error=SimpleNamespace(message="x", code="conversation_already_has_active_response")),),
    )

    await handler._run_realtime_session()

    assert handler._last_response_rejected is True
    assert _messages(_drain(handler)) == []


@pytest.mark.asyncio
async def test_run_session_dispatches_valid_tool_call(monkeypatch: Any) -> None:
    """A valid function call starts a background tool and announces it."""
    handler = _session_handler(
        monkeypatch,
        (_FakeEvent("response.function_call_arguments.done", name="dance", arguments="{}", call_id="c1"),),
    )
    start_tool = AsyncMock(return_value=SimpleNamespace(tool_id="dance-1"))
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    await handler._run_realtime_session()

    start_tool.assert_awaited_once()
    assert any("Used tool dance" in msg["content"] for msg in _messages(_drain(handler)))


@pytest.mark.asyncio
async def test_run_session_ignores_invalid_tool_call(monkeypatch: Any) -> None:
    """A function call with a non-string name is ignored."""
    handler = _session_handler(
        monkeypatch,
        (_FakeEvent("response.function_call_arguments.done", name=None, arguments="{}", call_id="c1"),),
    )
    start_tool = AsyncMock()
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    await handler._run_realtime_session()

    start_tool.assert_not_awaited()
    assert not any("Used tool" in msg["content"] for msg in _messages(_drain(handler)))


def test_sanitize_tool_result_strips_camera_image() -> None:
    """Camera results drop the raw image bytes and flag that an image was attached."""
    sanitized = HuggingFaceRealtimeHandler._sanitize_tool_result_for_model("camera", {"b64_im": "x", "seen": "cat"})
    assert sanitized == {"seen": "cat", "image_attached": True}


def test_sanitize_tool_result_passthrough_for_non_camera() -> None:
    """Non-camera results are returned unchanged."""
    result = {"status": "ok"}
    assert HuggingFaceRealtimeHandler._sanitize_tool_result_for_model("dance", result) == result


class _FakeConnection:
    def __init__(self) -> None:
        self.conversation = SimpleNamespace(item=SimpleNamespace(create=AsyncMock()))


@pytest.mark.asyncio
async def test_handle_tool_result_error_is_reported_and_prompts_response() -> None:
    """A failed tool reports its error to the UI and requests a spoken follow-up."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    note = ToolNotification(id="c1", tool_name="dance", is_idle_tool_call=False, status=ToolState.FAILED, error="boom")

    await handler._handle_tool_result(note)

    assert {"role": "assistant", "content": json.dumps({"error": "boom"})} in _messages(_drain(handler))
    assert not handler._pending_responses.empty()
    handler.connection.conversation.item.create.assert_awaited()


@pytest.mark.asyncio
async def test_handle_tool_result_no_connection_is_dropped() -> None:
    """With no connection the tool result is dropped without enqueuing anything."""
    handler = _plain_handler()
    handler.connection = None
    note = ToolNotification(
        id="c1", tool_name="dance", is_idle_tool_call=False, status=ToolState.COMPLETED, result={"ok": 1}
    )

    await handler._handle_tool_result(note)

    assert handler.output_queue.empty()


@pytest.mark.asyncio
async def test_handle_tool_result_missing_result_reports_error() -> None:
    """A tool that returns neither result nor error is reported as a failure."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    note = ToolNotification(id="c1", tool_name="dance", is_idle_tool_call=False, status=ToolState.COMPLETED)

    await handler._handle_tool_result(note)

    expected = json.dumps({"error": "No result returned from tool execution"})
    assert {"role": "assistant", "content": expected} in _messages(_drain(handler))


@pytest.mark.asyncio
async def test_handle_tool_result_without_spoken_reply_still_prompts_response() -> None:
    """A tool that needs no spoken reply still asks for the follow-up.

    speech-to-speech holds the follow-up it prepares after a tool output until a
    response.create arrives; without one the reply (and any next tool call) hangs.
    """
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    note = ToolNotification(
        id="c1", tool_name="dance", is_idle_tool_call=False, status=ToolState.COMPLETED, result={"status": "queued"}
    )

    await handler._handle_tool_result(note)

    assert not handler._pending_responses.empty()


@pytest.mark.asyncio
async def test_camera_image_is_sent_before_the_tool_output_and_linked_to_it() -> None:
    """The picture precedes the function output, which names it as previous_item_id."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    note = ToolNotification(
        id="c1",
        tool_name="camera",
        is_idle_tool_call=False,
        status=ToolState.COMPLETED,
        result={"b64_im": "QUJD", "image_width": 2, "image_height": 1},
    )

    await handler._handle_tool_result(note)

    calls = handler.connection.conversation.item.create.await_args_list
    assert [c.kwargs["item"]["type"] for c in calls] == ["message", "function_call_output"]
    image_item, output_call = calls[0].kwargs["item"], calls[1]
    assert image_item["content"][0]["image_url"] == "data:image/jpeg;base64,QUJD"
    assert output_call.kwargs["previous_item_id"] == image_item["id"]
    assert "b64_im" not in output_call.kwargs["item"]["output"]


@pytest.mark.asyncio
async def test_non_camera_tool_output_has_no_previous_item_id() -> None:
    """Only a camera picture links the output to an earlier item."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    note = ToolNotification(
        id="c1", tool_name="dance", is_idle_tool_call=False, status=ToolState.COMPLETED, result={"ok": 1}
    )

    await handler._handle_tool_result(note)

    (call,) = handler.connection.conversation.item.create.await_args_list
    assert "previous_item_id" not in call.kwargs


@pytest.mark.asyncio
async def test_greeting_prompt_is_deleted_once_its_own_reply_is_done() -> None:
    """The startup greeting prompt leaves the conversation after its own reply, once, and no other's."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler.connection.conversation.item.delete = AsyncMock()

    await handler._send_startup_greeting_prompt()
    (call,) = handler.connection.conversation.item.create.await_args_list
    item_id = call.kwargs["item"]["id"]
    assert item_id.startswith("greet_") and len(item_id) <= 32
    greeting_create = handler._pending_responses.get_nowait()
    assert greeting_create == {"response": {"metadata": {"greeting_item_id": item_id}}}

    # A reply to the user who spoke before the greeting's response was created.
    await handler._delete_answered_greeting_prompt(SimpleNamespace(id="r-user", metadata=None))
    handler.connection.conversation.item.delete.assert_not_awaited()

    greeting_reply = SimpleNamespace(id="r-greet", metadata={"greeting_item_id": item_id})
    await handler._delete_answered_greeting_prompt(greeting_reply)
    await handler._delete_answered_greeting_prompt(greeting_reply)

    handler.connection.conversation.item.delete.assert_awaited_once_with(item_id=item_id, event_id="del_" + item_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("echoes_metadata", [True, False])
async def test_greeting_prompt_stays_until_its_tool_calls_follow_up_is_done(echoes_metadata: bool) -> None:
    """A greeting that only calls a tool keeps its prompt as the user message its follow-up answers."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler.connection.conversation.item.delete = AsyncMock()
    delete = handler.connection.conversation.item.delete

    await handler._send_startup_greeting_prompt()
    item_id = handler.connection.conversation.item.create.await_args.kwargs["item"]["id"]
    handler._pending_responses.get_nowait()
    handler._greeting_create_event_id = handler._pending_create_event_id = "rc_greet"

    # The greeting's reply is only a tool call.
    handler._in_flight_tool_calls = {"call_emotion"}
    greeting_metadata = {"greeting_item_id": item_id} if echoes_metadata else None
    await handler._delete_answered_greeting_prompt(SimpleNamespace(id="r-greet", metadata=greeting_metadata))
    delete.assert_not_awaited()

    await handler._handle_tool_result(_tool_done("call_emotion", tool_name="play_emotion"))
    followup = handler._pending_responses.get_nowait()
    assert hf_mod._is_tool_followup(followup)
    delete.assert_not_awaited()

    handler._pending_create_event_id = "rc_followup"
    followup_metadata = followup["response"]["metadata"] if echoes_metadata else None
    await handler._delete_answered_greeting_prompt(SimpleNamespace(id="r-followup", metadata=followup_metadata))
    await handler._delete_answered_greeting_prompt(SimpleNamespace(id="r-later", metadata=None))

    delete.assert_awaited_once_with(item_id=item_id, event_id="del_" + item_id)
    assert handler._greeting_item_id is None and not handler._greeting_awaits_tool_followup


@pytest.mark.asyncio
@pytest.mark.parametrize("echoes_metadata", [True, False])
@pytest.mark.parametrize("lists_output", [True, False])
async def test_greeting_prompt_stays_when_its_tool_returns_before_the_reply_is_done(
    echoes_metadata: bool, lists_output: bool
) -> None:
    """A fast tool that queues its follow-up before the greeting's response.done still keeps the prompt."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler.connection.conversation.item.delete = AsyncMock()
    delete = handler.connection.conversation.item.delete

    await handler._send_startup_greeting_prompt()
    item_id = handler.connection.conversation.item.create.await_args.kwargs["item"]["id"]
    handler._pending_responses.get_nowait()
    handler._greeting_create_event_id = handler._pending_create_event_id = "rc_greet"

    # The greeting's reply calls play_emotion, which returns and queues the follow-up at once.
    handler._active_response_id = "r-greet"
    handler._in_flight_tool_calls = {"call_emotion"}
    if not lists_output:
        handler._note_tool_call_response("r-greet")
    await handler._handle_tool_result(_tool_done("call_emotion", tool_name="play_emotion"))
    followup = handler._pending_responses.get_nowait()
    assert hf_mod._is_tool_followup(followup)
    assert not handler._tool_turn_unanswered()

    greeting_reply = SimpleNamespace(
        id="r-greet",
        metadata={"greeting_item_id": item_id} if echoes_metadata else None,
        output=[SimpleNamespace(type="function_call")] if lists_output else None,
    )
    await handler._delete_answered_greeting_prompt(greeting_reply)
    delete.assert_not_awaited()

    handler._pending_create_event_id = "rc_followup"
    followup_metadata = followup["response"]["metadata"] if echoes_metadata else None
    await handler._delete_answered_greeting_prompt(SimpleNamespace(id="r-followup", metadata=followup_metadata))

    delete.assert_awaited_once_with(item_id=item_id, event_id="del_" + item_id)


@pytest.mark.asyncio
async def test_a_greeting_reply_without_tool_calls_still_deletes_its_prompt_at_once() -> None:
    """Calls noted for an earlier response do not hold the prompt of a greeting that only speaks."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler.connection.conversation.item.delete = AsyncMock()

    await handler._send_startup_greeting_prompt()
    item_id = handler.connection.conversation.item.create.await_args.kwargs["item"]["id"]
    handler._pending_responses.get_nowait()
    handler._note_tool_call_response("r-earlier")
    await handler._delete_answered_greeting_prompt(SimpleNamespace(id="r-earlier", metadata=None))

    reply = SimpleNamespace(id="r-greet", metadata={"greeting_item_id": item_id}, output=[{"type": "message"}])
    await handler._delete_answered_greeting_prompt(reply)

    handler.connection.conversation.item.delete.assert_awaited_once_with(item_id=item_id, event_id="del_" + item_id)


@pytest.mark.asyncio
async def test_greeting_prompt_stays_through_a_chain_of_tool_calls() -> None:
    """A follow-up that calls another tool is not the end of the greeting's turn either."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler.connection.conversation.item.delete = AsyncMock()
    delete = handler.connection.conversation.item.delete

    await handler._send_startup_greeting_prompt()
    item_id = handler.connection.conversation.item.create.await_args.kwargs["item"]["id"]
    handler._pending_responses.get_nowait()

    handler._in_flight_tool_calls = {"call_1"}
    await handler._delete_answered_greeting_prompt(SimpleNamespace(metadata={"greeting_item_id": item_id}))
    await handler._handle_tool_result(_tool_done("call_1"))
    handler._pending_responses.get_nowait()

    handler._in_flight_tool_calls = {"call_2"}  # the follow-up calls a tool in turn
    await handler._delete_answered_greeting_prompt(SimpleNamespace(metadata=None))
    delete.assert_not_awaited()

    await handler._handle_tool_result(_tool_done("call_2"))
    handler._pending_responses.get_nowait()
    await handler._delete_answered_greeting_prompt(SimpleNamespace(metadata=None))

    delete.assert_awaited_once_with(item_id=item_id, event_id="del_" + item_id)


@pytest.mark.asyncio
async def test_greeting_prompt_is_deleted_when_its_tools_get_no_follow_up() -> None:
    """A tool batch that asks for no follow-up leaves nothing to answer the greeting's prompt for."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler.connection.conversation.item.delete = AsyncMock()

    await handler._send_startup_greeting_prompt()
    item_id = handler.connection.conversation.item.create.await_args.kwargs["item"]["id"]
    handler._pending_responses.get_nowait()

    handler._in_flight_tool_calls = {"call_1"}
    await handler._delete_answered_greeting_prompt(SimpleNamespace(metadata={"greeting_item_id": item_id}))
    handler._tool_batch_silent = True
    await handler._handle_tool_result(_tool_done("call_1"))

    assert handler._pending_responses.empty()
    handler.connection.conversation.item.delete.assert_awaited_once_with(item_id=item_id, event_id="del_" + item_id)


def _tool_done(call_id: str, tool_name: str = "dance", result: Any = None) -> ToolNotification:
    return ToolNotification(
        id=call_id,
        tool_name=tool_name,
        is_idle_tool_call=False,
        status=ToolState.COMPLETED,
        result={"ok": True} if result is None else result,
    )


@pytest.mark.asyncio
async def test_tool_followup_names_the_call_ids_it_answers() -> None:
    """The batch's follow-up carries speech-to-speech's marker: its call ids, sorted, as compact JSON."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler._in_flight_tool_calls = {"call_b", "call_a"}

    await handler._handle_tool_result(_tool_done("call_b"))
    assert handler._pending_responses.empty()
    await handler._handle_tool_result(_tool_done("call_a"))

    assert handler._pending_responses.get_nowait() == {
        "response": {"metadata": {"s2s_tool_followup_call_ids": '["call_a","call_b"]'}}
    }
    assert handler._pending_responses.empty()
    assert handler._tool_batch_call_ids == set()


def test_tool_followup_marker_keeps_to_the_metadata_size_limit() -> None:
    """Call ids that would push the marker past 512 characters are left out of it."""
    call_ids = {f"call_{i:03d}_{'x' * 40}" for i in range(20)}
    marker = hf_mod._tool_followup_metadata(call_ids)
    assert marker is not None and len(marker) <= 512
    marked = json.loads(marker)
    assert marked == sorted(call_ids)[: len(marked)] and 0 < len(marked) < len(call_ids)
    assert hf_mod._tool_followup_metadata(set()) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("nfc_first", [True, False])
async def test_nfc_tag_write_silences_the_whole_tool_batch(nfc_first: bool) -> None:
    """A tag being written speaks through its own flow: a motion tool in the same batch asks for no follow-up."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler._in_flight_tool_calls = {"nfc", "move"}
    nfc = _tool_done("nfc", hf_mod.ACCESSORY_PERSONALITY_TOOL_NAME, {"status": "writing"})
    move = _tool_done("move", "move_head")

    for note in (nfc, move) if nfc_first else (move, nfc):
        await handler._handle_tool_result(note)

    assert handler._pending_responses.empty()
    assert handler._tool_batch_silent is False  # the next batch speaks again

    handler._in_flight_tool_calls = {"next"}
    await handler._handle_tool_result(_tool_done("next"))
    assert not handler._pending_responses.empty()


@pytest.mark.asyncio
async def test_no_tool_followup_once_the_robot_is_going_to_sleep() -> None:
    """After go_to_sleep's goodbye nothing may speak again."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler._in_flight_tool_calls = {"sleep"}
    handler._finishing_speech = True

    await handler._handle_tool_result(_tool_done("sleep", "go_to_sleep", {"status": "sleeping"}))

    assert handler._pending_responses.empty()


@pytest.mark.asyncio
async def test_failed_camera_image_still_answers_the_call(monkeypatch: Any) -> None:
    """A picture that cannot be sent must not leave the call unanswered: the output goes alone."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    monkeypatch.setattr(handler, "_send_camera_image", AsyncMock(side_effect=RuntimeError("too big")))
    note = _tool_done("c1", "camera", {"b64_im": "QUJD"})

    await handler._handle_tool_result(note)

    (output_call,) = handler.connection.conversation.item.create.await_args_list
    assert output_call.kwargs["item"]["type"] == "function_call_output"
    assert "previous_item_id" not in output_call.kwargs
    assert not handler._pending_responses.empty()


@pytest.mark.asyncio
async def test_closed_connection_while_sending_camera_image_still_drops_the_session(monkeypatch: Any) -> None:
    """A closed connection is not swallowed by the image fallback."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    monkeypatch.setattr(handler, "_send_camera_image", AsyncMock(side_effect=hf_mod.ConnectionClosedError(None, None)))

    await handler._handle_tool_result(_tool_done("c1", "camera", {"b64_im": "QUJD"}))

    assert handler.connection is None
    assert handler._pending_responses.empty()


def _sender_connection(on_create: Any) -> Any:
    connection = MagicMock()
    connection.response.create = AsyncMock(side_effect=on_create)
    return connection


async def _run_sender(handler: HuggingFaceRealtimeHandler, settle: float = 0.05) -> None:
    task = asyncio.create_task(handler._response_sender_loop())
    await asyncio.sleep(settle)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


@pytest.mark.asyncio
async def test_queued_tool_followup_is_dropped_once_the_user_takes_a_turn() -> None:
    """The reply to the user's turn answers the tool outputs; the follow-up waiting behind it would speak twice."""
    handler = _plain_handler()
    handler.connection = _sender_connection(None)
    handler._response_done_event.clear()  # the reply to the user is still streaming
    await handler._pending_responses.put({"response": {"metadata": {"s2s_tool_followup_call_ids": '["c1"]'}}})

    task = asyncio.create_task(handler._response_sender_loop())
    await asyncio.sleep(0.02)
    handler._user_turns += 1
    handler._response_done_event.set()
    await asyncio.sleep(0.02)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    handler.connection.response.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_user_turn_drains_queued_tool_followups_but_keeps_the_greeting(monkeypatch: Any) -> None:
    """A completed user transcript drops waiting tool follow-ups and resets the batch, nothing else."""

    async def idle_sender() -> None:
        return None

    handler = _session_handler(monkeypatch, ())
    monkeypatch.setattr(handler, "_response_sender_loop", idle_sender)
    conn = _ScriptedConn(lambda _n, _kw: [])
    task = await _open_session(handler, conn)
    greeting = {"response": {"metadata": {"greeting_item_id": "greet_x"}}}
    await handler._pending_responses.put(dict(_FOLLOWUP))
    await handler._pending_responses.put(greeting)
    handler._tool_batch_call_ids = {"c2"}
    handler._tool_batch_silent = True

    conn.push(_FakeEvent("conversation.item.input_audio_transcription.completed", transcript="hello", item_id="u1"))
    await _until(lambda: handler._user_turns == 1)

    assert handler._pending_responses.get_nowait() == greeting
    assert handler._pending_responses.empty()
    assert handler._tool_batch_call_ids == set() and handler._tool_batch_silent is False
    await _end_session(conn, task)


@pytest.mark.asyncio
async def test_empty_requests_coalesce_without_swallowing_others() -> None:
    """Duplicate empty requests collapse into one; a different request queued behind them is still sent."""
    handler = _plain_handler()
    handler.connection = _sender_connection(lambda **_kw: handler._response_started_or_rejected_event.set())
    followup = {"response": {"metadata": {"s2s_tool_followup_call_ids": '["c1"]'}}}
    for queued in ({}, {}, followup, {}):
        await handler._pending_responses.put(queued)

    await _run_sender(handler, settle=0.1)

    sent = [c.kwargs.get("response") for c in handler.connection.response.create.await_args_list]
    assert sent == [None, followup["response"]]


_FOLLOWUP = {"response": {"metadata": {"s2s_tool_followup_call_ids": '["c1"]'}}}


class _ScriptedConn:
    """A realtime connection whose events are pushed by the test or by its own response.create."""

    def __init__(self, on_create: Callable[[int, dict[str, Any]], list[_FakeEvent]]) -> None:
        """Answer the n-th response.create (from 1) with the events ``on_create`` returns."""
        self.events: asyncio.Queue[_FakeEvent | None] = asyncio.Queue()
        self.created: list[dict[str, Any]] = []
        self._on_create = on_create
        self.session = SimpleNamespace(update=AsyncMock())
        self.input_audio_buffer = SimpleNamespace(append=AsyncMock())
        self.conversation = SimpleNamespace(item=SimpleNamespace(create=AsyncMock(), delete=AsyncMock()))
        self.response = SimpleNamespace(create=self._create, cancel=AsyncMock())

    async def _create(self, **kwargs: Any) -> None:
        self.created.append(kwargs)
        for event in self._on_create(len(self.created), kwargs):
            self.events.put_nowait(event)

    def push(self, *events: _FakeEvent) -> None:
        for event in events:
            self.events.put_nowait(event)

    async def __aenter__(self) -> "_ScriptedConn":
        return self

    async def __aexit__(self, *_args: Any) -> bool:
        return False

    async def close(self) -> None:
        pass

    def __aiter__(self) -> "_ScriptedConn":
        return self

    async def __anext__(self) -> _FakeEvent:
        event = await self.events.get()
        if event is None:
            raise StopAsyncIteration
        return event


def _error(code: str, event_id: str | None, message: str = "x") -> _FakeEvent:
    return _FakeEvent("error", error=SimpleNamespace(message=message, code=code, event_id=event_id))


def _reply(response_id: str, metadata: dict[str, str] | None = None) -> list[_FakeEvent]:
    response = SimpleNamespace(id=response_id, metadata=metadata)
    return [_FakeEvent("response.created", response=response), _FakeEvent("response.done", response=response)]


def _echo_reply(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
    """Accept every request and echo its metadata, as speech-to-speech does."""
    return _reply(f"r{n}", (kwargs.get("response") or {}).get("metadata"))


async def _until(condition: Callable[[], bool], timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        await asyncio.sleep(0.005)


async def _scripted_session(
    monkeypatch: Any, on_create: Callable[[int, dict[str, Any]], list[_FakeEvent]] | _ScriptedConn, greeting: str = ""
) -> tuple[HuggingFaceRealtimeHandler, _ScriptedConn, "asyncio.Task[None]"]:
    handler = _session_handler(monkeypatch, ())
    monkeypatch.setattr(hf_mod, "get_session_greeting_prompt", lambda: greeting)
    monkeypatch.setattr(hf_mod, "_RESPONSE_REJECTION_RETRY_DELAY", 0.0)
    conn = on_create if isinstance(on_create, _ScriptedConn) else _ScriptedConn(on_create)
    task = await _open_session(handler, conn)
    return handler, conn, task


async def _open_session(handler: HuggingFaceRealtimeHandler, conn: _ScriptedConn) -> "asyncio.Task[None]":
    handler.client = SimpleNamespace(realtime=SimpleNamespace(connect=lambda **_kw: conn))
    task = asyncio.create_task(handler._run_realtime_session())
    await _until(lambda: handler.connection is conn)
    return task


async def _end_session(conn: _ScriptedConn, task: "asyncio.Task[None]") -> None:
    conn.push(None)  # type: ignore[arg-type]
    await asyncio.wait_for(task, timeout=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["tool_followup_already_answered", "function_call_output_pending"])
async def test_declined_tool_followup_is_dropped_and_the_next_request_still_goes(monkeypatch: Any, code: str) -> None:
    """A follow-up the server no longer needs is not retried or shown; the request behind it is sent."""

    def on_create(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        return [_error(code, kwargs["event_id"])] if n == 1 else _reply(f"r{n}")

    handler, conn, task = await _scripted_session(monkeypatch, on_create)
    await handler._pending_responses.put(dict(_FOLLOWUP))
    await handler._pending_responses.put({})
    await _until(lambda: len(conn.created) == 2 and handler._response_done_event.is_set())
    await asyncio.sleep(0.05)
    await _end_session(conn, task)

    assert [c.get("response") for c in conn.created] == [_FOLLOWUP["response"], None]
    assert all(c["event_id"].startswith("rc_") for c in conn.created)
    assert _messages(_drain(handler)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settle",
    [
        _FakeEvent("input_audio_buffer.committed", item_id="u1"),
        _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="  ", item_id="u1"),
    ],
    ids=["committed", "empty-transcript"],
)
async def test_followup_declined_during_the_users_turn_is_sent_once_the_turn_settles(
    monkeypatch: Any, settle: _FakeEvent
) -> None:
    """A cough mid-tool opens a turn that comes to nothing: the follow-up must still be asked for."""

    def on_create(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        return [_error("tool_followup_user_turn_open", kwargs["event_id"])] if n == 1 else _reply(f"r{n}")

    handler, conn, task = await _scripted_session(monkeypatch, on_create)
    await handler._pending_responses.put(dict(_FOLLOWUP))
    await _until(lambda: len(conn.created) == 1)
    await asyncio.sleep(0.02)
    assert handler._parked_followup is not None
    conn.push(settle)
    await _until(lambda: len(conn.created) == 2)
    await _end_session(conn, task)

    assert conn.created[1]["response"] == _FOLLOWUP["response"]
    assert _messages(_drain(handler)) == []


@pytest.mark.asyncio
async def test_followup_declined_during_the_users_turn_is_dropped_when_the_user_says_something(
    monkeypatch: Any,
) -> None:
    """A turn with words gets its own reply, which answers the tool outputs."""

    def on_create(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        return [_error("tool_followup_user_turn_open", kwargs["event_id"])]

    handler, conn, task = await _scripted_session(monkeypatch, on_create)
    await handler._pending_responses.put(dict(_FOLLOWUP))
    await _until(lambda: len(conn.created) == 1)
    conn.push(_FakeEvent("conversation.item.input_audio_transcription.completed", transcript="hi", item_id="u1"))
    await _until(lambda: handler._user_turns == 1)
    conn.push(_FakeEvent("input_audio_buffer.committed", item_id="u1"))
    await asyncio.sleep(0.1)
    await _end_session(conn, task)

    assert len(conn.created) == 1
    assert handler._parked_followup is None


@pytest.mark.asyncio
async def test_followup_declined_with_the_turn_already_settled_is_sent_again(monkeypatch: Any) -> None:
    """The turn can commit and come to nothing right behind the decline, before the worker sees it."""
    turn_settles = [
        _FakeEvent("input_audio_buffer.committed", item_id="u1"),
        _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="", item_id="u1"),
    ]

    def on_create(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        if n == 1:
            return [_error("tool_followup_user_turn_open", kwargs["event_id"]), *turn_settles]
        return _reply(f"r{n}")

    handler, conn, task = await _scripted_session(monkeypatch, on_create)
    await handler._pending_responses.put(dict(_FOLLOWUP))
    await _until(lambda: len(conn.created) == 2, timeout=0.5)  # at once, not on some later retry
    await _end_session(conn, task)

    assert conn.created[1]["response"] == _FOLLOWUP["response"]
    assert handler._parked_followup is None


@pytest.mark.asyncio
async def test_requests_of_a_lost_session_do_not_reach_the_next_one(monkeypatch: Any) -> None:
    """After a disconnect, a parked or queued old request must not answer the new session's greeting."""

    def first_session(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        # The first follow-up waits for the user's turn; the server never answers the second.
        return [_error("tool_followup_user_turn_open", kwargs["event_id"])] if n == 1 else []

    handler, conn, task = await _scripted_session(monkeypatch, first_session)
    await handler._pending_responses.put(dict(_FOLLOWUP))
    await handler._pending_responses.put({"response": {"metadata": {"s2s_tool_followup_call_ids": '["c2"]'}}})
    await handler._pending_responses.put({})
    await _until(lambda: len(conn.created) == 2)
    await _end_session(conn, task)  # the link drops

    monkeypatch.setattr(hf_mod, "get_session_greeting_prompt", lambda: "Say hello")
    handler._startup_greeting_sent = False  # e.g. a personality swap opens the next session
    second = _ScriptedConn(_echo_reply)
    task = await _open_session(handler, second)
    await _until(lambda: handler._greeting_item_id is None and len(second.created) >= 1)
    await asyncio.sleep(0.15)
    await _end_session(second, task)

    assert [hf_mod._greeting_item_of(c) is not None for c in second.created] == [True]


@pytest.mark.asyncio
async def test_request_declined_while_a_tool_runs_is_sent_once_the_batch_completes(monkeypatch: Any) -> None:
    """A say() meeting an unanswered tool call goes first once the output is in; its reply answers the batch.

    The follow-up queued behind it is then declined as already answered: one reply, not two.
    """

    def on_create(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        if n == 1:
            return [_error("function_call_output_pending", kwargs["event_id"])]
        if _is_followup(kwargs):
            return [_error("tool_followup_already_answered", kwargs["event_id"])]
        return _echo_reply(n, kwargs)

    handler, conn, task = await _scripted_session(monkeypatch, on_create)
    handler._in_flight_tool_calls = {"c1"}
    await handler._pending_responses.put({})
    await _until(lambda: handler._deferred_creates == [{}])
    assert len(conn.created) == 1

    await handler._handle_tool_result(_tool_done("c1"))
    await _until(lambda: len(conn.created) == 3)
    await asyncio.sleep(0.05)
    await _end_session(conn, task)

    assert conn.created[1].get("response") is None and _is_followup(conn.created[2])
    assert len(conn.created) == 3
    assert not any("[error]" in m["content"] for m in _messages(_drain(handler)))


@pytest.mark.asyncio
async def test_no_held_request_speaks_during_an_nfc_transition_or_after_the_goodbye(monkeypatch: Any) -> None:
    """Parked and deferred requests are dropped, not re-queued, once an NFC switch or sleep is under way."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler.connection.conversation.item.delete = AsyncMock()

    handler._park_tool_followup(dict(_FOLLOWUP), handler._user_turns)
    handler._nfc_transition = True
    await handler._resume_parked_followup()
    assert handler._pending_responses.empty() and handler._parked_followup is None

    # A declined request is neither parked nor deferred during the transition.
    handler._in_flight_tool_calls = {"c1"}
    for code, kwargs in (("tool_followup_user_turn_open", dict(_FOLLOWUP)), ("function_call_output_pending", {})):
        settled = await handler._handle_declined_create(kwargs, (code, "x"), _is_followup(kwargs), 0, 0)
        assert settled is False
    assert handler._parked_followup is None and handler._deferred_creates == []

    # A greeting held for a tool batch is dropped with its prompt when the batch completes mid-transition.
    handler._greeting_item_id = "greet_abc"
    handler._deferred_creates = [{"response": {"metadata": {"greeting_item_id": "greet_abc"}}}]
    await handler._handle_tool_result(_tool_done("c1"))
    assert handler._pending_responses.empty()
    handler.connection.conversation.item.delete.assert_awaited_once_with(item_id="greet_abc", event_id="del_greet_abc")

    handler._nfc_transition = False
    handler._finishing_speech = True
    handler._in_flight_tool_calls = {"c2"}
    handler._deferred_creates = [{}]
    await handler._handle_tool_result(_tool_done("c2"))
    assert handler._pending_responses.empty() and handler._deferred_creates == []


@pytest.mark.asyncio
async def test_two_follow_ups_waiting_on_one_turn_are_merged() -> None:
    """A second batch declined during the same open turn keeps the first batch's call ids."""
    handler = _plain_handler()
    handler._park_tool_followup({"response": {"metadata": {"s2s_tool_followup_call_ids": '["a"]'}}}, 0)
    handler._park_tool_followup({"response": {"metadata": {"s2s_tool_followup_call_ids": '["b"]'}}}, 0)

    assert handler._parked_followup == {"response": {"metadata": {"s2s_tool_followup_call_ids": '["a","b"]'}}}
    handler._drop_parked_followup()


@pytest.mark.asyncio
async def test_nfc_welcome_waits_for_a_running_tool_and_still_speaks(monkeypatch: Any) -> None:
    """The welcome line declined while a tool runs is held through the transition and sent after the output."""

    def on_create(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        if n == 1:
            return [_error("function_call_output_pending", kwargs["event_id"])]
        return _echo_reply(n, kwargs)

    handler, conn, task = await _scripted_session(monkeypatch, on_create)
    handler._in_flight_tool_calls = {"c1"}
    await handler.inject_nfc_write_result(True)
    await _until(lambda: len(handler._deferred_creates) == 1)
    assert handler._nfc_transition

    await handler._handle_tool_result(_tool_done("c1"))
    await _until(lambda: len(conn.created) == 2)
    await _until(lambda: handler._nfc_speech_done_event.is_set())
    await _end_session(conn, task)
    if handler._nfc_watchdog_task is not None:
        handler._nfc_watchdog_task.cancel()

    assert all(c["response"] == {"metadata": {"nfc_welcome": "1"}} for c in conn.created)


_SAFETY_NET = {"response": {"metadata": {"tool_followup_safety_net": "1"}}}


async def _feed_mic(handler: HuggingFaceRealtimeHandler, amplitude: int, seconds: float) -> None:
    """Deliver microphone frames of a constant level, as the audio loop would."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        await handler.receive((16000, np.full(512, amplitude, dtype=np.int16)))
        await asyncio.sleep(0.01)


def _wait_for_the_turn(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
    """Decline the first request as the user's turn being open; accept the rest."""
    return [_error("tool_followup_user_turn_open", kwargs["event_id"])] if n == 1 else _reply(f"r{n}")


@pytest.fixture
def _quick_safety_net(monkeypatch: Any) -> None:
    monkeypatch.setattr(hf_mod, "_PARKED_FOLLOWUP_SAFETY_NET_S", 0.1)
    monkeypatch.setattr(hf_mod, "_SAFETY_NET_RECHECK_S", 0.02)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_quick_safety_net")
async def test_parked_followup_gets_one_plain_request_if_its_turn_never_ends(monkeypatch: Any) -> None:
    """A discarded segment can leave the turn open for good: one unmarked request takes the reply over."""
    handler, conn, task = await _scripted_session(monkeypatch, _wait_for_the_turn)
    await handler._pending_responses.put(dict(_FOLLOWUP))
    await _feed_mic(handler, 20, 0.5)  # a silent room
    await _end_session(conn, task)

    assert len(conn.created) == 2  # once per park
    assert conn.created[1]["response"] == _SAFETY_NET["response"]  # no follow-up marker, no other parameter


@pytest.mark.asyncio
@pytest.mark.usefixtures("_quick_safety_net")
async def test_parked_followup_safety_net_waits_while_the_user_talks_on(monkeypatch: Any) -> None:
    """A long utterance keeps the turn open too: nothing may talk over it, and the net goes once it ends."""
    handler, conn, task = await _scripted_session(monkeypatch, _wait_for_the_turn)
    await handler._pending_responses.put(dict(_FOLLOWUP))
    await _until(lambda: handler._parked_followup is not None)
    await _feed_mic(handler, 3000, 0.4)  # still talking, well past the wait
    assert len(conn.created) == 1

    await _feed_mic(handler, 20, 0.4)
    await _end_session(conn, task)
    assert len(conn.created) == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("_quick_safety_net")
async def test_parked_followup_safety_net_needs_to_hear_the_room(monkeypatch: Any) -> None:
    """With no microphone frames, or with the local VAD hearing speech, there is no telling the user is silent."""
    handler, conn, task = await _scripted_session(monkeypatch, _wait_for_the_turn)
    await handler._pending_responses.put(dict(_FOLLOWUP))
    await _until(lambda: handler._parked_followup is not None)
    await asyncio.sleep(0.3)  # no frames at all
    assert len(conn.created) == 1

    handler._local_speech = True  # the local VAD hears speech the level alone would miss
    await _feed_mic(handler, 20, 0.3)
    await _end_session(conn, task)
    assert len(conn.created) == 1


@pytest.mark.asyncio
async def test_safety_net_request_is_dropped_when_the_user_says_something(monkeypatch: Any) -> None:
    """Like a follow-up, the plain request is answered by a user turn with words, held or queued."""
    handler, conn, task = await _scripted_session(monkeypatch, _echo_reply)
    handler._response_done_event.clear()  # a reply is playing: the sender holds the first request
    await handler._pending_responses.put(dict(_SAFETY_NET))
    await _until(lambda: handler._pending_responses.empty())
    await handler._pending_responses.put(dict(_SAFETY_NET))

    conn.push(_FakeEvent("conversation.item.input_audio_transcription.completed", transcript="hi", item_id="u1"))
    await _until(lambda: handler._user_turns == 1)
    handler._response_done_event.set()
    await asyncio.sleep(0.05)
    await _end_session(conn, task)

    assert conn.created == []


@pytest.mark.asyncio
async def test_parked_followup_safety_net_stands_down_when_the_user_speaks(monkeypatch: Any) -> None:
    """Speech means the turn is live: its end, not the safety net, sends the follow-up."""
    monkeypatch.setattr(hf_mod, "_PARKED_FOLLOWUP_SAFETY_NET_S", 0.05)

    def on_create(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        return [_error("tool_followup_user_turn_open", kwargs["event_id"])]

    handler, conn, task = await _scripted_session(monkeypatch, on_create)
    await handler._pending_responses.put(dict(_FOLLOWUP))
    await _until(lambda: handler._parked_followup is not None)
    conn.push(_FakeEvent("input_audio_buffer.speech_started"))
    await _feed_mic(handler, 20, 0.3)  # quiet afterwards: only the cancellation keeps it from firing
    await _end_session(conn, task)

    assert len(conn.created) == 1


@pytest.mark.asyncio
async def test_stale_tool_call_of_a_lost_session_does_not_block_the_next_batch(monkeypatch: Any) -> None:
    """A call left in flight when the link dropped must not hold back the new session's follow-up."""
    handler = _session_handler(monkeypatch, ())
    handler._in_flight_tool_calls = {"old"}
    handler._tool_batch_silent = True
    conn = _ScriptedConn(_echo_reply)
    task = await _open_session(handler, conn)

    handler._in_flight_tool_calls.add("c1")
    await handler._handle_tool_result(_tool_done("c1"))
    await _until(lambda: len(conn.created) == 1)
    await _end_session(conn, task)

    assert _is_followup(conn.created[0])


@pytest.mark.asyncio
async def test_cancel_drops_the_request_the_sender_already_holds(monkeypatch: Any) -> None:
    """A request taken from the queue but not yet sent is cancelled with the queue; a greeting's prompt goes too."""
    handler, conn, task = await _scripted_session(monkeypatch, _echo_reply)
    handler._greeting_item_id = "greet_abc"
    handler._response_done_event.clear()  # a reply is still playing: the sender holds the request
    await handler._pending_responses.put({"response": {"metadata": {"greeting_item_id": "greet_abc"}}})
    await _until(lambda: handler._pending_responses.empty())

    await handler._cancel_responses()
    handler._response_done_event.set()
    await asyncio.sleep(0.05)
    await _end_session(conn, task)

    assert conn.created == []
    conn.conversation.item.delete.assert_awaited_once_with(item_id="greet_abc", event_id="del_greet_abc")


@pytest.mark.asyncio
async def test_only_the_nfc_welcome_is_sent_once_the_transition_begins(monkeypatch: Any) -> None:
    """A request the sender held before the transition stays silent; the welcome line goes."""
    handler, conn, task = await _scripted_session(monkeypatch, _echo_reply)
    handler._response_done_event.clear()
    await handler._pending_responses.put({})
    await handler._pending_responses.put({"response": {"metadata": {"nfc_welcome": "1"}}})
    await _until(lambda: handler._pending_responses.qsize() == 1)

    handler._nfc_transition = True
    handler._response_done_event.set()
    await _until(lambda: len(conn.created) == 1)
    await asyncio.sleep(0.05)
    await _end_session(conn, task)

    assert [c["response"] for c in conn.created] == [{"metadata": {"nfc_welcome": "1"}}]


@pytest.mark.asyncio
async def test_cancelling_mid_session_deletes_a_dropped_greetings_prompt() -> None:
    """A queued greeting request dropped by a cancel takes its prompt with it."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler.connection.conversation.item.delete = AsyncMock()
    handler.connection.response = SimpleNamespace(cancel=AsyncMock())
    handler._greeting_item_id = "greet_abc"
    await handler._pending_responses.put({})
    await handler._pending_responses.put({"response": {"metadata": {"greeting_item_id": "greet_abc"}}})

    await handler._cancel_responses()

    assert handler._pending_responses.empty()
    handler.connection.conversation.item.delete.assert_awaited_once_with(item_id="greet_abc", event_id="del_greet_abc")


@pytest.mark.asyncio
async def test_requests_held_for_a_tool_batch_are_bounded() -> None:
    """Past the limit the oldest held request is dropped."""
    handler = _plain_handler()
    for i in range(hf_mod._MAX_DEFERRED_CREATES + 2):
        await handler._defer_create({"response": {"instructions": str(i)}})

    held = [kwargs["response"]["instructions"] for kwargs in handler._deferred_creates]
    assert held == [str(i) for i in range(2, hf_mod._MAX_DEFERRED_CREATES + 2)]


def _is_followup(kwargs: dict[str, Any]) -> bool:
    return hf_mod._is_tool_followup(kwargs)


@pytest.mark.asyncio
async def test_request_declined_with_no_tool_running_is_shown(monkeypatch: Any) -> None:
    """With no tool left to answer, the refusal is an error as before, and not retried."""

    def on_create(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        return [_error("function_call_output_pending", kwargs["event_id"], "outputs pending")]

    handler, conn, task = await _scripted_session(monkeypatch, on_create)
    await handler._pending_responses.put({})
    await _until(lambda: any("[error]" in m["content"] for m in _messages(list(handler.output_queue._queue))))
    await asyncio.sleep(0.05)
    await _end_session(conn, task)

    assert len(conn.created) == 1
    assert handler._deferred_creates == []
    assert {"role": "assistant", "content": "[error] outputs pending"} in _messages(_drain(handler))


@pytest.mark.asyncio
async def test_late_error_for_an_earlier_request_is_ignored(monkeypatch: Any) -> None:
    """A rejection naming another response.create must not make the current one retry."""

    def on_create(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        return [
            _error("conversation_already_has_active_response", "rc_old"),
            _error("tool_followup_already_answered", "rc_old"),
            *_reply(f"r{n}"),
        ]

    handler, conn, task = await _scripted_session(monkeypatch, on_create)
    await handler._pending_responses.put(dict(_FOLLOWUP))
    await _until(lambda: len(conn.created) == 1 and handler._response_done_event.is_set())
    await asyncio.sleep(0.05)
    await _end_session(conn, task)

    assert len(conn.created) == 1
    assert handler._last_response_rejected is False and handler._last_response_declined is None
    assert _messages(_drain(handler)) == []


@pytest.mark.asyncio
async def test_greeting_prompt_is_deleted_on_its_own_reply_through_the_session(monkeypatch: Any) -> None:
    """A reply to the user who spoke first leaves the prompt; the greeting's own reply deletes it."""
    deletes_before_retry: list[int] = []

    def on_create(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        if n == 1:  # the user spoke first: their reply is under way
            return [_error("conversation_already_has_active_response", kwargs["event_id"]), *_reply("r-user")]
        deletes_before_retry.append(conn.conversation.item.delete.await_count)
        return _echo_reply(n, kwargs)

    conn = _ScriptedConn(on_create)
    handler, _, task = await _scripted_session(monkeypatch, conn, greeting="Say hello")
    (item_call,) = conn.conversation.item.create.await_args_list
    item_id = item_call.kwargs["item"]["id"]
    await _until(lambda: len(conn.created) == 2 and handler._greeting_item_id is None)
    await _end_session(conn, task)

    assert deletes_before_retry == [0]  # the user's reply did not delete it
    conn.conversation.item.delete.assert_awaited_once_with(item_id=item_id, event_id="del_" + item_id)


@pytest.mark.asyncio
async def test_greeting_prompt_is_deleted_by_a_server_that_does_not_echo_metadata(monkeypatch: Any) -> None:
    """Without echoed metadata, the reply to the greeting's accepted request still deletes the prompt."""
    handler, conn, task = await _scripted_session(monkeypatch, lambda n, _kw: _reply(f"r{n}"), greeting="Say hello")
    item_id = conn.conversation.item.create.await_args.kwargs["item"]["id"]
    await _until(lambda: handler._greeting_item_id is None)
    await _end_session(conn, task)

    conn.conversation.item.delete.assert_awaited_once_with(item_id=item_id, event_id="del_" + item_id)


@pytest.mark.asyncio
async def test_greeting_prompt_is_deleted_when_its_request_is_given_up(monkeypatch: Any) -> None:
    """Rejected every time, the greeting gets no reply: its prompt must not stay as the user's first words."""

    def on_create(n: int, kwargs: dict[str, Any]) -> list[_FakeEvent]:
        return [_error("conversation_already_has_active_response", kwargs["event_id"])]

    handler, conn, task = await _scripted_session(monkeypatch, on_create, greeting="Say hello")
    item_id = conn.conversation.item.create.await_args.kwargs["item"]["id"]
    await _until(lambda: handler._greeting_item_id is None)
    await _end_session(conn, task)

    assert len(conn.created) == 5
    conn.conversation.item.delete.assert_awaited_once_with(item_id=item_id, event_id="del_" + item_id)


@pytest.mark.asyncio
async def test_greeting_prompt_is_deleted_when_an_nfc_transition_drops_its_request() -> None:
    """A greeting request dropped before it is queued deletes its prompt."""
    handler = _plain_handler()
    handler.connection = _FakeConnection()
    handler.connection.conversation.item.delete = AsyncMock()
    handler._nfc_transition = True

    await handler._send_startup_greeting_prompt()

    item_id = handler.connection.conversation.item.create.await_args.kwargs["item"]["id"]
    assert handler._pending_responses.empty()
    handler.connection.conversation.item.delete.assert_awaited_once_with(item_id=item_id, event_id="del_" + item_id)


@pytest.mark.asyncio
async def test_run_session_missing_greeting_prompt_is_internal(monkeypatch: Any) -> None:
    """Deleting a greeting prompt that is already gone is not an error worth showing."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent(
                "error",
                error=SimpleNamespace(
                    message="No conversation item with id 'greet_abc' found.",
                    code="conversation_item_not_found",
                    event_id="del_greet_abc",
                ),
            ),
        ),
    )

    await handler._run_realtime_session()

    assert _messages(_drain(handler)) == []
    assert not handler._response_started_or_rejected_event.is_set()


@pytest.mark.asyncio
async def test_run_session_other_missing_item_is_still_surfaced(monkeypatch: Any) -> None:
    """Only the greeting prompt's deletion is quiet; other missing items still show, without waking the sender."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent(
                "error",
                error=SimpleNamespace(
                    message="No conversation item with id 'item_1' found.",
                    code="conversation_item_not_found",
                    event_id="evt_9",
                ),
            ),
        ),
    )

    await handler._run_realtime_session()

    assert {"role": "assistant", "content": "[error] No conversation item with id 'item_1' found."} in _messages(
        _drain(handler)
    )
    assert not handler._response_started_or_rejected_event.is_set()


@pytest.mark.asyncio
async def test_wait_for_response_done_returns_true_when_set() -> None:
    """The tool-result gate passes immediately when no response is active."""
    handler = _plain_handler()
    handler._response_done_event.set()
    assert await handler._wait_for_response_done_before_tool_result() is True


@pytest.mark.asyncio
async def test_wait_for_response_done_times_out(monkeypatch: Any) -> None:
    """The tool-result gate fails when the active response never finishes."""
    monkeypatch.setattr(hf_mod, "_RESPONSE_DONE_TIMEOUT", 0.01)
    handler = _plain_handler()
    handler._response_done_event.clear()
    assert await handler._wait_for_response_done_before_tool_result() is False


@pytest.mark.asyncio
async def test_emit_debounced_partial_emits_current_snapshot() -> None:
    """A partial transcript is emitted when it is still the latest fragment sequence."""
    handler = _plain_handler()
    handler.partial_debounce_delay = 0
    handler.input_transcript_chunks_by_item.item_id = "item-1"
    handler.input_transcript_chunks_by_item.deltas = ["hi"]

    await handler._emit_debounced_partial("hi", "item-1", 0)

    assert {"role": "user_partial", "content": "hi"} in _messages(_drain(handler))


@pytest.mark.asyncio
async def test_emit_debounced_partial_skips_stale_snapshot() -> None:
    """A partial transcript is dropped once a newer delta has arrived."""
    handler = _plain_handler()
    handler.partial_debounce_delay = 0
    handler.input_transcript_chunks_by_item.item_id = "item-1"
    handler.input_transcript_chunks_by_item.deltas = ["hi", "hi there"]

    await handler._emit_debounced_partial("hi", "item-1", 0)

    assert handler.output_queue.empty()


def test_mark_activity_swallows_observer_errors() -> None:
    """The activity observer is notified, and a raising observer is ignored."""
    handler = _plain_handler()
    seen: list[str] = []
    handler.set_activity_observer(seen.append)
    handler._mark_activity("user_speech_started")
    assert seen == ["user_speech_started"]

    def _raise(_reason: str) -> None:
        raise RuntimeError("observer boom")

    handler.set_activity_observer(_raise)
    handler._mark_activity("later")  # must not raise


@pytest.mark.asyncio
async def test_receive_without_connection_is_dropped() -> None:
    """A frame received before the connection opens is dropped."""
    handler = _plain_handler()
    handler.connection = None
    await handler.receive((16000, np.zeros(4, dtype=np.int16)))  # must not raise


@pytest.mark.asyncio
async def test_receive_ignores_empty_frame() -> None:
    """An empty audio frame is not forwarded to the realtime buffer."""
    handler = _plain_handler()
    append = AsyncMock()
    handler.connection = SimpleNamespace(input_audio_buffer=SimpleNamespace(append=append))
    await handler.receive((16000, np.array([], dtype=np.int16)))
    append.assert_not_awaited()


@pytest.mark.asyncio
async def test_receive_downmixes_stereo_and_forwards() -> None:
    """A stereo frame is reduced to mono and appended to the realtime buffer."""
    handler = _plain_handler()
    append = AsyncMock()
    handler.connection = SimpleNamespace(input_audio_buffer=SimpleNamespace(append=append))
    stereo = np.array([[1, 10], [2, 20], [3, 30], [4, 40]], dtype=np.int16)
    await handler.receive((16000, stereo))
    append.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_session_speech_started_clears_queue_and_listens(monkeypatch: Any) -> None:
    """User speech start clears the playback queue and enters listening mode."""
    handler = _session_handler(monkeypatch, (_FakeEvent("input_audio_buffer.speech_started"),))
    clear_queue = AsyncMock()
    handler._clear_queue = clear_queue

    await handler._run_realtime_session()

    clear_queue.assert_called_once()
    handler.deps.movement_manager.set_listening.assert_any_call(True)


@pytest.mark.asyncio
async def test_run_session_response_lifecycle_toggles_done_event(monkeypatch: Any) -> None:
    """response.created clears the done gate and response.done sets it again."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.done", response=SimpleNamespace(id="response-1", metadata=None)),
        ),
    )

    await handler._run_realtime_session()

    assert handler._response_done_event.is_set()
    handler.deps.movement_manager.set_speaking.assert_any_call(True)
    handler.deps.movement_manager.set_speaking.assert_any_call(False)


@pytest.mark.asyncio
async def test_applying_a_personality_drops_the_manual_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    """A voice picked from Settings must not follow you into the next personality."""
    handler = _plain_handler()
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "Serena")
    monkeypatch.setattr(hf_mod.core_tools, "initialize_tools", lambda **_kwargs: None)
    handler._voice_override = "Dylan"

    await handler.apply_personality("sorry_bro")

    assert handler._voice_override is None
    assert handler.get_current_voice() == "Serena"


@pytest.mark.asyncio
async def test_swapping_personality_and_back_restores_the_picked_voice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Taking an accessory off must bring back the voice its personality was given."""
    monkeypatch.setattr(config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "hype_bot")
    monkeypatch.setattr(hf_mod.core_tools, "initialize_tools", lambda **_kwargs: None)
    write_profile_voice_override("hype_bot", "Serena", tmp_path)
    handler = _plain_handler()

    await handler.apply_personality("captain_circuit")
    assert handler.get_current_voice() == "Eric"

    await handler.apply_personality("hype_bot")
    assert handler.get_current_voice() == "Serena"


@pytest.mark.asyncio
async def test_a_failed_personality_apply_keeps_the_manual_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing changed, so the voice the user picked is still in effect."""
    handler = _plain_handler()

    def _boom(_instance_path: Any = None) -> str:
        raise RuntimeError("profile unreadable")

    monkeypatch.setattr(hf_mod, "get_session_instructions", _boom)
    handler._voice_override = "Dylan"

    status = await handler.apply_personality("sorry_bro")

    assert "Failed to apply personality" in status
    assert handler._voice_override == "Dylan"


@pytest.mark.asyncio
async def test_local_barge_in_only_ducks_until_server_confirms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustained local speech ducks playback reversibly, never cancels on its own, and only ducks while playing."""
    monkeypatch.setattr(config, "LOCAL_BARGE_IN_ENABLED", True)
    handler = _plain_handler()
    detector = MagicMock()
    detector.process.return_value = True
    detector.barge_in_candidate = True
    handler._local_vad = detector
    handler._audio_response_id = handler._active_response_id = "response"
    handler.playback_until = time.monotonic() + 10
    handler._clear_queue = AsyncMock()
    connection = MagicMock()
    connection.response.cancel = AsyncMock()
    connection.input_audio_buffer.append = AsyncMock()
    handler.connection = connection
    microphone = np.zeros(512, dtype=np.int16)
    for _ in range(30):
        await handler.receive((16000, microphone))
    assert handler.playback_gain == 0.25
    detector.barge_in_candidate = False
    await handler.receive((16000, microphone))
    assert handler.playback_gain == 1.0
    connection.response.cancel.assert_not_awaited()
    handler._clear_queue.assert_not_awaited()
    assert connection.input_audio_buffer.append.await_count == 31

    detector.barge_in_candidate = True
    handler.paced_playback = False  # barge-in disabled
    await handler.receive((16000, microphone))
    assert handler.playback_gain == 1.0
    handler.paced_playback = True
    handler.playback_until = 0.0  # nothing left to play
    await handler.receive((16000, microphone))
    assert handler.playback_gain == 1.0
    await handler.shutdown()


@pytest.mark.asyncio
async def test_server_interrupt_discards_late_audio_but_allows_next_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audio arriving after interruption cannot restart the old response."""
    delta = base64.b64encode(np.ones(512, dtype=np.int16).tobytes()).decode()
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio.delta", delta=delta),
            _FakeEvent("input_audio_buffer.speech_started"),
            _FakeEvent("response.output_audio.delta", delta=delta),
            _FakeEvent("response.done"),
            _FakeEvent("response.created", response=SimpleNamespace(id="response-2")),
            _FakeEvent("response.output_audio.delta", response_id="response-2", delta=delta),
            _FakeEvent("response.output_audio.delta", response_id="response-1", delta=delta),
            _FakeEvent("response.output_audio.done", response_id="response-1"),
            _FakeEvent("response.output_audio_transcript.done", response_id="response-1", transcript="stale"),
            _FakeEvent("response.done", response=SimpleNamespace(id="response-1")),
        ),
    )
    handler._clear_queue = AsyncMock()
    await handler._run_realtime_session()
    outputs = _drain(handler)
    frames = [item for item in outputs if isinstance(item, tuple)]
    # response-1's audio was still in the jitter buffer when the user spoke: dropped with the flush. Only
    # response-2's plays.
    assert len(frames) == 1
    assert not _messages(outputs)
    handler._clear_queue.assert_awaited_once()
    assert not handler._response_done_event.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_fails", [False, True])
async def test_interrupt_cancels_response_and_always_flushes(
    caplog: pytest.LogCaptureFixture, cancel_fails: bool
) -> None:
    """The stop RPC cancels generation and discards its audio; a lost cancel still stops playback."""
    handler = _plain_handler()
    handler._audio_response_id = handler._active_response_id = "response-1"
    handler._clear_queue = AsyncMock()
    handler.connection = MagicMock()
    handler.connection.response.cancel = AsyncMock(side_effect=OSError("disconnected") if cancel_fails else None)
    await handler.interrupt()
    handler.connection.response.cancel.assert_awaited_once_with(response_id="response-1")
    handler._clear_queue.assert_awaited_once()
    assert "response-1" in handler._discarded_response_ids
    assert ("Failed to cancel" in caplog.text) is cancel_fails


@pytest.mark.asyncio
async def test_debug_vad_reports_probability_and_barge_in_without_extra_inference(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Debug reports are throttled without delaying state transitions or adding inference."""
    monkeypatch.setattr(config, "LOCAL_BARGE_IN_ENABLED", True)
    handler = _plain_handler()
    detector = MagicMock()
    detector.process.return_value = True
    detector.speech_probability = 0.8
    detector.barge_in_candidate = False
    handler._local_vad = detector
    handler._audio_response_id = "response"
    handler.playback_until = 1000.0
    handler._clear_queue = AsyncMock()
    statuses: list[VADStatus] = []
    handler.set_vad_observer(statuses.append)
    clock = [100.0]
    monkeypatch.setattr(hf_mod, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 123.0))
    caplog.set_level(logging.DEBUG, logger=hf_mod.__name__)
    previous_activity = handler.last_activity_time
    frame = (16000, np.zeros(512, dtype=np.int16))

    await handler.receive(frame)
    assert statuses[-1]["probability"] == 0.8
    assert statuses[-1]["local_speech"] and statuses[-1]["listening"]
    assert not statuses[-1]["server_speech"]
    assert statuses[-1]["timestamp"] == 123.0
    assert len(statuses) == 1
    await handler.receive(frame)
    assert len(statuses) == 1
    clock[0] += 0.2
    await handler.receive(frame)
    assert len(statuses) == 2
    handler._set_listening(server=True)
    assert statuses[-1]["server_speech"]
    assert handler.last_activity_time == previous_activity

    detector.barge_in_candidate = True
    await handler.receive(frame)
    assert statuses[-1]["barge_in_candidate"]
    assert statuses[-1]["playback_gain"] == 0.25
    detector.barge_in_candidate = False
    await handler.receive(frame)
    assert not statuses[-1]["barge_in_candidate"]
    assert statuses[-1]["playback_gain"] == 1.0
    assert detector.process.call_count == 5

    caplog.set_level(logging.WARNING, logger=hf_mod.__name__)
    previous_reports = len(statuses)
    handler._set_listening(server=False)
    assert len(statuses) == previous_reports
    handler._reset_listening()


@pytest.mark.asyncio
async def test_finish_speaking_waits_for_the_response_and_its_audio_and_ignores_interruptions() -> None:
    """A pending sleep lets the goodbye be generated and played, whatever the microphone hears."""
    handler = _plain_handler()
    handler._clear_queue = AsyncMock()
    connection = MagicMock()
    connection.response.cancel = AsyncMock()
    connection.input_audio_buffer.append = AsyncMock()
    handler.connection = connection
    handler._audio_response_id = handler._active_response_id = "response"
    handler._response_done_event.clear()  # the response calling go_to_sleep is still streaming
    handler.playback_pending_frames = 1

    waiting = asyncio.create_task(handler.finish_speaking(timeout=2))
    await asyncio.sleep(0.02)
    assert not waiting.done()

    await handler.receive((16000, np.zeros(512, dtype=np.int16)))
    connection.input_audio_buffer.append.assert_not_awaited()
    await handler.interrupt()
    connection.response.cancel.assert_not_awaited()
    handler._clear_queue.assert_not_awaited()

    handler._response_done_event.set()
    await asyncio.sleep(0.1)
    assert not waiting.done()  # generated, but the last frame is still queued

    handler.playback_pending_frames = 0
    handler.playback_until = time.monotonic() + 0.15
    await asyncio.sleep(0.07)
    assert not waiting.done()  # submitted, but still coming out of the speaker
    await asyncio.wait_for(waiting, timeout=1)
    assert time.monotonic() >= handler.playback_until
    await handler.shutdown()


@pytest.mark.asyncio
async def test_finish_speaking_gives_up_after_the_timeout() -> None:
    """A response that never completes must not keep the robot awake forever."""
    handler = _plain_handler()
    handler._response_done_event.clear()
    await asyncio.wait_for(handler.finish_speaking(timeout=0.05), timeout=1)
    handler._response_done_event.set()
    handler.playback_pending_frames = 1
    await asyncio.wait_for(handler.finish_speaking(timeout=0.1), timeout=1)
    await handler.shutdown()


async def _settle_gestures(handler: HuggingFaceRealtimeHandler) -> None:
    """Let gesture matches finish and their due timers fire; a fixed short sleep is flaky on Windows' coarse clock."""
    if handler._gesture_task is not None:
        await asyncio.wait([handler._gesture_task], timeout=1.0)
    await asyncio.sleep(0.05)


def _gesture_handler(monkeypatch: Any, events: Any) -> tuple[HuggingFaceRealtimeHandler, SimpleNamespace]:
    """Build a session handler whose gesture library matches every sentence to one two-second move."""
    monkeypatch.setattr(hf_mod.config, "GESTURES_ENABLED", True)
    monkeypatch.setattr(hf_mod.config, "GESTURES_LEVEL", "when_sure")
    # Gesture timing on its own: the jitter buffer's delay is tested apart.
    monkeypatch.setattr(hf_mod.config, "PLAYBACK_PREBUFFER_S", 0.0)
    monkeypatch.setattr(hf_mod.config, "PLAYBACK_PREBUFFER_LATER_S", 0.0)
    handler = _session_handler(monkeypatch, events)
    handler._clear_queue = AsyncMock()
    move = SimpleNamespace(duration=2.0, emotion_name="success1")
    handler._gestures = MagicMock()
    handler._gestures.match.return_value = move
    return handler, move


@pytest.mark.asyncio
async def test_reply_sentence_plays_one_gesture_at_a_time(monkeypatch: Any) -> None:
    """A reply sentence starts its gesture at once; the next sentence does not stack another on top."""
    handler, move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio_transcript.delta", delta="We did it!"),
            _FakeEvent("response.output_audio_transcript.delta", delta="That's amazing."),
        ),
    )

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.match.assert_called_once_with("We did it!", "say")
    handler.deps.movement_manager.play_gesture.assert_called_once_with(move)


@pytest.mark.asyncio
async def test_gestures_switched_off_in_the_settings_stop_at_once(monkeypatch: Any) -> None:
    """The settings switch is read for every sentence, so a loaded model plays nothing once it is turned off."""
    handler, _move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio_transcript.delta", delta="We did it!"),
        ),
    )
    monkeypatch.setattr(hf_mod.config, "GESTURES_ENABLED", False)

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.match.assert_not_called()
    handler.deps.movement_manager.play_gesture.assert_not_called()


@pytest.mark.asyncio
async def test_reply_gesture_waits_for_queued_audio_and_is_dropped_on_interrupt(monkeypatch: Any) -> None:
    """A sentence's gesture is held until the audio ahead of it has played, and never plays once interrupted."""
    one_second_of_audio = base64.b64encode(np.zeros(HuggingFaceRealtimeHandler.SAMPLE_RATE, dtype=np.int16).tobytes())
    handler, _move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio.delta", delta=one_second_of_audio.decode()),
            _FakeEvent("response.output_audio_transcript.delta", delta="We did it!"),
        ),
    )

    await handler._run_realtime_session()
    await _settle_gestures(handler)
    delay = handler._pending_gesture.when() - asyncio.get_running_loop().time()
    assert delay == pytest.approx(1.0, abs=0.2)

    await handler.interrupt()
    await asyncio.sleep(0.01)

    assert handler._pending_gesture.cancelled()
    handler.deps.movement_manager.cancel_gesture.assert_called_once()
    handler.deps.movement_manager.play_gesture.assert_not_called()


@pytest.mark.asyncio
async def test_reply_that_calls_a_tool_gets_no_gesture(monkeypatch: Any) -> None:
    """A tool call stops the reply's gesture and keeps its later sentences from starting another."""
    handler, _move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio_transcript.delta", delta="Sure, watch this!"),
            _FakeEvent(
                "response.function_call_arguments.done",
                name="dance",
                arguments="{}",
                call_id="call-1",
                response_id="response-1",
            ),
            _FakeEvent("response.output_audio_transcript.delta", delta="Here we go!"),
        ),
    )
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", AsyncMock())

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.match.assert_not_called()
    handler.deps.movement_manager.cancel_gesture.assert_called_once()
    handler.deps.movement_manager.play_gesture.assert_not_called()


@pytest.mark.asyncio
async def test_user_transcript_plays_a_reaction(monkeypatch: Any) -> None:
    """The finished user transcript is matched against reactions and its move is queued."""
    handler, move = _gesture_handler(
        monkeypatch,
        (_FakeEvent("conversation.item.input_audio_transcription.completed", transcript="My dog died yesterday."),),
    )

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.match.assert_called_once_with("My dog died yesterday.", "react")
    handler.deps.movement_manager.play_gesture.assert_called_once_with(move)


@pytest.mark.asyncio
async def test_reply_sentence_waits_for_the_users_sentence_to_be_matched(monkeypatch: Any) -> None:
    """The reply's text arrives while the user's sentence is still being matched; it is matched next, not dropped."""
    handler, move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="I'm playing chess."),
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio_transcript.delta", delta="Good luck, I hope you win!"),
        ),
    )
    handler._gestures.match.side_effect = lambda _text, kind: None if kind == "react" else move

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    assert handler._gestures.match.call_args_list == [
        call("I'm playing chess.", "react"),
        call("Good luck, I hope you win!", "say"),
    ]
    handler.deps.movement_manager.play_gesture.assert_called_once_with(move)


def _user_turn_then_reply() -> tuple[_FakeEvent, ...]:
    return (
        _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="I won my chess game!"),
        _FakeEvent("response.created"),
        _FakeEvent("response.output_audio_transcript.delta", delta="Congratulations, that's wonderful!"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("level, reply_follows", [("when_sure", False), ("every_sentence", True)])
async def test_confident_reply_gesture_follows_the_reaction_only_at_every_sentence(
    monkeypatch: Any, level: str, reply_follows: bool
) -> None:
    """When both the user's turn and the reply call for a gesture, "every_sentence" plays both, one after the other."""
    handler, reaction = _gesture_handler(monkeypatch, _user_turn_then_reply())
    monkeypatch.setattr(hf_mod.config, "GESTURES_LEVEL", level)
    reply_move = SimpleNamespace(duration=2.0, emotion_name="success2")
    handler._gestures.match.side_effect = lambda _text, kind: reaction if kind == "react" else reply_move

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler.deps.movement_manager.play_gesture.assert_called_once_with(reaction)
    assert handler._gestures.match.call_count == (2 if reply_follows else 1)
    pending_in = handler._pending_gesture.when() - asyncio.get_running_loop().time()
    if reply_follows:
        assert pending_in == pytest.approx(reaction.duration + hf_mod._GESTURE_GAP_S, abs=0.2)
    else:
        assert pending_in <= 0
    handler._gestures.calm_move.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("user_got_a_reaction", [False, True])
async def test_every_sentence_fills_plain_sentences_with_a_calm_move_unless_the_user_got_one(
    monkeypatch: Any, user_got_a_reaction: bool
) -> None:
    """A reply sentence the model gives no gesture gets a calm move, but not when the user's turn already got one."""
    handler, reaction = _gesture_handler(monkeypatch, _user_turn_then_reply())
    monkeypatch.setattr(hf_mod.config, "GESTURES_LEVEL", "every_sentence")
    calm = SimpleNamespace(duration=2.0, emotion_name="understanding2")
    handler._gestures.calm_move.return_value = calm
    handler._gestures.match.side_effect = lambda _text, kind: (
        reaction if kind == "react" and user_got_a_reaction else None
    )

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    played = [args.args[0] for args in handler.deps.movement_manager.play_gesture.call_args_list]
    assert played == ([reaction] if user_got_a_reaction else [calm])


@pytest.mark.asyncio
async def test_user_turns_never_get_a_calm_move(monkeypatch: Any) -> None:
    """Calm moves are for the robot's own sentences; a plain user turn still gets nothing."""
    handler, _move = _gesture_handler(
        monkeypatch,
        (_FakeEvent("conversation.item.input_audio_transcription.completed", transcript="What time is it?"),),
    )
    monkeypatch.setattr(hf_mod.config, "GESTURES_LEVEL", "every_sentence")
    handler._gestures.match.return_value = None

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.calm_move.assert_not_called()
    handler.deps.movement_manager.play_gesture.assert_not_called()


@pytest.mark.asyncio
async def test_gestures_resume_after_a_tool_call_cancels_one(monkeypatch: Any) -> None:
    """A tool call drops the gesture being matched, and the next user sentence still gets its reaction."""
    handler, move = _gesture_handler(
        monkeypatch,
        (
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="Show me a dance."),
            _FakeEvent(
                "response.function_call_arguments.done",
                name="dance",
                arguments="{}",
                call_id="call-1",
                response_id="response-1",
            ),
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="My dog died yesterday."),
        ),
    )
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", AsyncMock())

    await handler._run_realtime_session()
    await _settle_gestures(handler)

    handler._gestures.match.assert_called_with("My dog died yesterday.", "react")
    handler.deps.movement_manager.play_gesture.assert_called_once_with(move)


@pytest.mark.asyncio
async def test_gesture_model_loads_after_the_first_reply_has_played(monkeypatch: Any) -> None:
    """Loading waits until the greeting's audio has played, so its pause in Python threads cannot cut that audio."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.done", response=SimpleNamespace(id="response-1", metadata=None)),
        ),
    )
    handler._clear_queue = AsyncMock()
    monkeypatch.setattr(hf_mod.config, "GESTURES_ENABLED", True)
    monkeypatch.setattr(hf_mod, "_GESTURE_LOAD_POLL_S", 0.01)
    monkeypatch.setattr(hf_mod, "_GESTURE_LOAD_MARGIN_S", 0.0)
    loaded = MagicMock()
    monkeypatch.setattr(hf_mod, "GestureLibrary", loaded)
    fetched = MagicMock()
    monkeypatch.setattr(hf_mod, "fetch_optimized_model_in_background", fetched)
    handler.playback_pending_frames = 1  # the greeting is still queued for the speaker

    await handler._run_realtime_session()
    await asyncio.sleep(0.05)
    loaded.assert_not_called()

    handler.playback_pending_frames = 0
    await asyncio.wait_for(handler._gestures_loading, 1.0)

    loaded.assert_called_once_with()
    assert handler._gestures is loaded.return_value
    # An app updated from a version with only the original model fetches the optimized one for the next start.
    fetched.assert_called_once_with()


@pytest.mark.asyncio
async def test_unavailable_gesture_model_leaves_the_conversation_without_gestures(
    monkeypatch: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A model that cannot be downloaded or loaded is reported once; the conversation carries on with no gestures."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("response.created"),
            _FakeEvent("response.done", response=SimpleNamespace(id="response-1", metadata=None)),
            _FakeEvent("response.created"),
            _FakeEvent("response.output_audio_transcript.delta", delta="We did it!"),
        ),
    )
    handler._clear_queue = AsyncMock()
    monkeypatch.setattr(hf_mod.config, "GESTURES_ENABLED", True)
    monkeypatch.setattr(hf_mod, "_GESTURE_LOAD_MARGIN_S", 0.0)
    monkeypatch.setattr(hf_mod, "GestureLibrary", MagicMock(side_effect=OSError("offline and not cached")))
    fetched = MagicMock()
    monkeypatch.setattr(hf_mod, "fetch_optimized_model_in_background", fetched)
    caplog.set_level(logging.WARNING, logger=hf_mod.__name__)

    await handler._run_realtime_session()
    await asyncio.wait_for(handler._gestures_loading, 1.0)
    await _settle_gestures(handler)

    assert "Gestures unavailable: offline and not cached" in caplog.text
    fetched.assert_not_called()
    assert handler._gestures is None
    handler.deps.movement_manager.play_gesture.assert_not_called()


def test_stopping_the_app_does_not_wait_for_the_optimized_model_download(monkeypatch: Any) -> None:
    """The download for the next start is optional and can stall: the app stops, cleans up and exits without it."""
    handler = _session_handler(monkeypatch, ())
    monkeypatch.setattr(hf_mod, "_GESTURE_LOAD_MARGIN_S", 0.0)
    monkeypatch.setattr(hf_mod, "GestureLibrary", MagicMock())
    downloading, release = threading.Event(), threading.Event()

    def stalled_download(*_args: object, **_kwargs: object) -> str:
        downloading.set()
        release.wait(10)
        raise OSError("released by the test")

    monkeypatch.setattr(gestures_mod, "hf_hub_download", stalled_download)

    async def conversation() -> None:
        await handler._load_gestures()
        while not downloading.is_set():
            await asyncio.sleep(0.01)

    try:
        asyncio.run(asyncio.wait_for(conversation(), 5))  # the console's event loop, closed mid-download
        fetch = gestures_mod._fetch_thread
        assert fetch is not None and fetch.is_alive()
        assert fetch.daemon  # the process exits without waiting for it either
    finally:
        release.set()
        if gestures_mod._fetch_thread is not None:
            gestures_mod._fetch_thread.join(5)


@pytest.mark.asyncio
async def test_a_restarted_session_is_reopened_by_start_up_alone(monkeypatch: Any) -> None:
    """A personality switch closes the session; start_up reopens it, so only one ever runs."""
    handler = _plain_handler()
    monkeypatch.setattr(handler, "_build_realtime_client", AsyncMock(return_value=MagicMock()))
    runs: list[int] = []

    async def run_session() -> None:
        runs.append(len(runs))
        if len(runs) == 1:
            handler._session_restart_requested = True

    monkeypatch.setattr(handler, "_run_realtime_session", run_session)

    await handler.start_up()

    assert runs == [0, 1]
    assert handler._session_restart_requested is False


@pytest.mark.asyncio
async def test_restart_session_opens_no_session_of_its_own(monkeypatch: Any) -> None:
    """Opening one here as well is what ran two sessions side by side."""
    handler = _plain_handler()
    connection = MagicMock()
    connection.close = AsyncMock()
    connection.response.cancel = AsyncMock()
    handler.connection = connection
    handler._clear_queue = AsyncMock()
    run = AsyncMock()
    monkeypatch.setattr(handler, "_run_realtime_session", run)
    handler._connected_event = MagicMock(wait=AsyncMock())

    await handler._restart_session()

    connection.close.assert_awaited_once()
    run.assert_not_called()
    assert handler._session_restart_requested is True


@pytest.mark.asyncio
async def test_a_second_tag_write_restarts_the_transition_watchdog(monkeypatch: Any) -> None:
    """The first write's watchdog would otherwise cut the second pause short."""
    handler = _plain_handler()
    handler.connection = MagicMock()
    monkeypatch.setattr(handler, "_cancel_responses", AsyncMock())
    monkeypatch.setattr(handler, "_inject_system_event", AsyncMock())

    await handler.inject_nfc_write_result(True)
    first = handler._nfc_watchdog_task
    await handler.inject_nfc_write_result(True)
    await asyncio.sleep(0)

    assert first is not None and first.cancelled()
    assert handler._nfc_watchdog_task is not first
    handler._nfc_watchdog_task.cancel()


@pytest.mark.asyncio
async def test_refresh_tools_pushes_the_current_tool_list_to_the_live_session(monkeypatch: Any) -> None:
    """A reader plugged in after the session opened must reach the model as a new tool."""
    spec = {"type": "function", "name": "create_accessory_personality", "description": "d", "parameters": {}}
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [spec])
    handler = _plain_handler()
    assert await handler.refresh_tools() is False

    handler.connection = MagicMock()
    handler.connection.session.update = AsyncMock()
    assert await handler.refresh_tools() is True

    session = handler.connection.session.update.await_args.kwargs["session"]
    assert [tool["name"] for tool in session["tools"]] == ["create_accessory_personality"]
    assert "instructions" not in session


# --- naps ----------------------------------------------------------------------------------------------------------


def _napping(handler: HuggingFaceRealtimeHandler, began_at: float) -> MagicMock:
    """Give the handler a napping robot whose nap began at ``began_at``; waking ends the nap."""
    nap = MagicMock()
    nap.napping = True
    nap.spoken_before_nap.side_effect = lambda started: started is not None and started < began_at

    def wake() -> dict[str, str]:
        nap.napping = False
        return {"status": "awake"}

    nap.wake.side_effect = wake
    handler.deps.nap = nap
    return nap


@pytest.mark.asyncio
async def test_a_user_turn_wakes_a_napping_robot(monkeypatch: Any) -> None:
    """Speaking to a napping robot gets it up before the reply."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("input_audio_buffer.speech_started", item_id="u2"),
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="hey", item_id="u2"),
        ),
    )
    nap = _napping(handler, began_at=time.monotonic())

    await handler._run_realtime_session()

    nap.wake.assert_called_once()


@pytest.mark.asyncio
async def test_a_request_after_the_wakeword_wakes_the_robot_then_its_reply_plays(monkeypatch: Any) -> None:
    """The unmute leaves the robot down; the finished turn wakes it, with the mic held, and the reply plays after."""
    pcm = np.array([1, 2, 3, 4], dtype=np.int16)
    delta = base64.b64encode(pcm.tobytes()).decode("utf-8")
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("input_audio_buffer.speech_started", item_id="u2"),
            _FakeEvent("input_audio_buffer.speech_stopped", item_id="u2"),
            _FakeEvent(
                "conversation.item.input_audio_transcription.completed", transcript="what time is it", item_id="u2"
            ),
            _FakeEvent("response.output_audio.delta", delta=delta),
        ),
    )
    nap = _napping(handler, began_at=time.monotonic() - 10.0)
    frames_at_wake: list[int] = []

    def wake() -> dict[str, str]:
        frames_at_wake.append(sum(isinstance(item, tuple) for item in list(handler.output_queue._queue)))  # type: ignore[attr-defined]
        nap.napping = False
        return {"status": "awake"}

    nap.wake.side_effect = wake

    await handler._run_realtime_session()

    assert frames_at_wake == [0]  # up before any of the reply was queued to play
    assert len([item for item in _drain(handler) if isinstance(item, tuple)]) == 1


@pytest.mark.asyncio
async def test_the_turn_that_asked_for_the_nap_does_not_wake_it(monkeypatch: Any) -> None:
    """A transcript of speech that began before the nap, or an empty one, leaves the robot napping."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="take a nap", item_id="u1"),
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="  ", item_id="u3"),
        ),
    )
    handler._speech_started_at["u1"] = time.monotonic()
    nap = _napping(handler, began_at=time.monotonic() + 1.0)

    await handler._run_realtime_session()

    nap.wake.assert_not_called()


@pytest.mark.asyncio
async def test_a_typed_turn_wakes_a_napping_robot_before_it_is_sent() -> None:
    """conversation.say gets the robot up, then sends the turn."""
    handler = _plain_handler()
    order: list[str] = []
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock(side_effect=lambda **_kw: order.append("turn"))
    nap = _napping(handler, began_at=time.monotonic())
    nap.wake.side_effect = lambda: order.append("wake") or {"status": "awake"}

    await handler.say("are you there?")

    assert order == ["wake", "turn"]


@pytest.mark.asyncio
async def test_a_typed_turn_during_the_wake_still_gets_its_reply() -> None:
    """A turn typed while the robot gets up (a moving tool woke it) waits for the wake, then is sent and answered."""
    import threading

    from body_rig import FakeRobot

    from reachy_mini_conversation_app.napping import NapController

    robot = FakeRobot(0.0)
    getting_up = threading.Event()
    wake_up = robot.wake_up

    def slow_wake_up() -> None:
        getting_up.set()
        time.sleep(0.3)
        wake_up()

    robot.wake_up = slow_wake_up  # type: ignore[method-assign]
    manager = MagicMock()
    manager.head_tracking_enabled = False
    manager.park_body_at_front.return_value = True
    nap = NapController(robot, manager)
    nap.nap()
    handler = _plain_handler()
    handler.deps.nap = nap
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    handler._safe_response_create = AsyncMock()  # type: ignore[method-assign]

    threading.Thread(target=nap.wake, daemon=True).start()  # a moving tool woke it
    assert await asyncio.to_thread(getting_up.wait, 2.0)
    await handler.say("are you awake?")

    assert not nap.napping
    handler.connection.conversation.item.create.assert_awaited_once()
    handler._safe_response_create.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_a_typed_turn_does_not_wait_long_for_a_slow_wake(monkeypatch: Any) -> None:
    """A wake slower than the typed turn's wait: the turn is sent anyway, within /rpc's budget."""
    monkeypatch.setattr(hf_mod, "_SAY_WAKE_TIMEOUT_S", 0.1)
    handler = _plain_handler()
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    handler._safe_response_create = AsyncMock()  # type: ignore[method-assign]
    nap = _napping(handler, began_at=time.monotonic())
    nap.wake.side_effect = lambda: time.sleep(0.5) or {"status": "awake"}

    started = time.monotonic()
    await handler.say("hello?")

    assert time.monotonic() - started < 0.4
    handler.connection.conversation.item.create.assert_awaited_once()
    handler._safe_response_create.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_a_typed_turn_cancelled_by_its_caller_once_sent_still_gets_its_reply() -> None:
    """/rpc giving up on conversation.say mid-send does not leave the turn in the conversation unanswered."""
    handler = _plain_handler()
    handler.connection = MagicMock()
    sending = asyncio.Event()

    async def slow_create(**_kwargs: Any) -> None:
        sending.set()
        await asyncio.sleep(0.1)

    handler.connection.conversation.item.create = AsyncMock(side_effect=slow_create)
    handler._safe_response_create = AsyncMock()  # type: ignore[method-assign]

    task = asyncio.create_task(handler.say("are you there?"))
    await sending.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.2)

    handler._safe_response_create.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_a_typed_turn_that_fails_after_its_caller_left_is_logged(caplog: Any) -> None:
    """The shielded send fails with nobody awaiting it: the error is logged, not left unretrieved."""
    handler = _plain_handler()
    handler.connection = MagicMock()
    sending = asyncio.Event()

    async def slow_create(**_kwargs: Any) -> None:
        sending.set()
        await asyncio.sleep(0.05)

    handler.connection.conversation.item.create = AsyncMock(side_effect=slow_create)
    handler._safe_response_create = AsyncMock(side_effect=RuntimeError("socket closed"))  # type: ignore[method-assign]
    unretrieved: list[Any] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _loop, context: unretrieved.append(context))

    with caplog.at_level(logging.ERROR, logger=hf_mod.__name__):
        task = asyncio.create_task(handler.say("hello"))
        await sending.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.1)
        import gc

        gc.collect()
        await asyncio.sleep(0)

    loop.set_exception_handler(None)
    assert "Sending a typed turn failed: RuntimeError: socket closed" in caplog.text
    assert unretrieved == []


def test_a_closed_mic_clears_a_listening_vote_nothing_else_would() -> None:
    """Server VAD heard speech start, then the mic was muted: no speech_stopped can come, so the vote is dropped."""
    movement_manager = MagicMock()
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager))
    handler._set_listening(server=True)
    assert handler.listening()
    movement_manager.set_listening.assert_called_once_with(True)

    handler.mic_closed()

    assert not handler.listening()
    assert movement_manager.set_listening.call_args == call(False)
    handler.mic_closed()  # nothing more to clear
    assert movement_manager.set_listening.call_count == 2


async def _gated_session(
    monkeypatch: Any, gate: asyncio.Event
) -> tuple[HuggingFaceRealtimeHandler, _ScriptedConn, "asyncio.Task[None]"]:
    """Open a session whose startup greeting waits for ``gate``."""
    handler = _session_handler(monkeypatch, ())
    monkeypatch.setattr(hf_mod, "get_session_greeting_prompt", lambda: "Say hello")
    handler.greeting_gate = gate
    conn = _ScriptedConn(lambda n, _kw: _reply(f"r{n}"))
    return handler, conn, await _open_session(handler, conn)


@pytest.mark.asyncio
async def test_the_startup_greeting_waits_for_start_up_to_settle(monkeypatch: Any) -> None:
    """The session is ready before start-up has settled: the greeting is only queued once the gate opens."""
    gate = asyncio.Event()
    handler, conn, task = await _gated_session(monkeypatch, gate)
    await asyncio.sleep(0.05)
    conn.conversation.item.create.assert_not_awaited()
    assert not handler._startup_greeting_sent

    gate.set()
    await _until(lambda: len(conn.created) == 1)
    await _end_session(conn, task)
    assert conn.conversation.item.create.await_args.kwargs["item"]["content"][0]["text"] == "Say hello"


@pytest.mark.asyncio
async def test_the_startup_greeting_comes_anyway_if_start_up_never_settles(monkeypatch: Any) -> None:
    """The greeting is never lost: past the longest wait it is queued without the gate."""
    monkeypatch.setattr(hf_mod, "_GREETING_MAX_WAIT_S", 0.05)
    handler, conn, task = await _gated_session(monkeypatch, asyncio.Event())
    await _until(lambda: len(conn.created) == 1)
    await _end_session(conn, task)
    assert handler._startup_greeting_sent


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["speech", "typed turn", "nap"])
async def test_no_startup_greeting_once_the_moment_has_passed(monkeypatch: Any, first: str) -> None:
    """The user spoke (a wakeword turn) or typed first, or the robot naps: the late greeting is skipped."""
    gate = asyncio.Event()
    handler, conn, task = await _gated_session(monkeypatch, gate)
    if first == "speech":
        conn.push(
            _FakeEvent("input_audio_buffer.speech_started", item_id="u1"),
            _FakeEvent("input_audio_buffer.speech_stopped"),
            _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="hello", item_id="u1"),
        )
        await _until(lambda: handler._greeting_preempted)
    elif first == "typed turn":
        monkeypatch.setattr(handler, "_send_typed_turn", AsyncMock())
        await handler.say("What time is it?")
    else:
        handler.deps.nap = SimpleNamespace(napping=True, resting=False)
    await asyncio.sleep(0.02)
    gate.set()
    await _until(lambda: handler._startup_greeting_sent)
    await asyncio.sleep(0.02)
    await _end_session(conn, task)
    conn.conversation.item.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_session_that_ends_first_drops_its_waiting_greeting(monkeypatch: Any) -> None:
    """The session closes while the greeting waits: nothing is sent, and the next session greets."""
    gate = asyncio.Event()
    handler, conn, task = await _gated_session(monkeypatch, gate)
    waiting = handler._greeting_task
    assert waiting is not None
    await _end_session(conn, task)
    assert waiting.cancelled() and handler._greeting_task is None
    gate.set()
    await asyncio.sleep(0.02)
    conn.conversation.item.create.assert_not_awaited()
    assert not handler._startup_greeting_sent


def _greetings(*conns: _ScriptedConn) -> int:
    return sum(conn.conversation.item.create.await_count for conn in conns)


@pytest.mark.asyncio
async def test_speech_detected_without_a_turn_does_not_cost_the_greeting(monkeypatch: Any) -> None:
    """Noise or echo starts speech detection but transcribes to nothing: the greeting still comes."""
    gate = asyncio.Event()
    handler, conn, task = await _gated_session(monkeypatch, gate)
    conn.push(
        _FakeEvent("input_audio_buffer.speech_started", item_id="u1"),
        _FakeEvent("input_audio_buffer.speech_stopped"),
        _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="  ", item_id="u1"),
    )
    await asyncio.sleep(0.02)
    assert not handler._greeting_preempted
    gate.set()
    await _until(lambda: len(conn.created) == 1)
    await _end_session(conn, task)
    assert _greetings(conn) == 1


@pytest.mark.asyncio
async def test_the_greeting_waits_for_the_conversation_to_clear(monkeypatch: Any) -> None:
    """Heard speech at gate time: the greeting waits, then goes once it clears."""
    monkeypatch.setattr(hf_mod, "_GREETING_BUSY_POLL_S", 0.005)
    gate = asyncio.Event()
    handler, conn, task = await _gated_session(monkeypatch, gate)
    handler._set_listening(server=True)
    gate.set()
    await asyncio.sleep(0.05)
    assert _greetings(conn) == 0 and not handler._startup_greeting_sent
    handler._set_listening(server=False)
    await _until(lambda: len(conn.created) == 1)
    await _end_session(conn, task)
    assert _greetings(conn) == 1


@pytest.mark.asyncio
async def test_a_conversation_that_stays_busy_skips_the_greeting(monkeypatch: Any) -> None:
    """Busy past the wait (a long response): the greeting is skipped rather than talking over it."""
    monkeypatch.setattr(hf_mod, "_GREETING_BUSY_POLL_S", 0.005)
    monkeypatch.setattr(hf_mod, "_GREETING_BUSY_WAIT_S", 0.05)
    gate = asyncio.Event()
    handler, conn, task = await _gated_session(monkeypatch, gate)
    handler._response_done_event.clear()
    gate.set()
    await _until(lambda: handler._startup_greeting_sent)
    handler._response_done_event.set()
    await _end_session(conn, task)
    assert _greetings(conn) == 0


@pytest.mark.asyncio
async def test_with_the_gate_open_a_session_greets_at_once(monkeypatch: Any) -> None:
    """Start-up settled long ago (a reconnect, a new backend): the greeting is queued as the session opens."""
    gate = asyncio.Event()
    gate.set()
    handler, conn, task = await _gated_session(monkeypatch, gate)
    await _until(lambda: len(conn.created) == 1)
    assert handler._greeting_task is None
    await _end_session(conn, task)
    assert _greetings(conn) == 1


@pytest.mark.asyncio
async def test_a_reconnect_after_a_dropped_greeting_greets_exactly_once(monkeypatch: Any) -> None:
    """The first session ends while its greeting waits; the next one greets, once, when the gate opens."""
    gate = asyncio.Event()
    handler, first, task = await _gated_session(monkeypatch, gate)
    await _end_session(first, task)
    second = _ScriptedConn(lambda n, _kw: _reply(f"r{n}"))
    task = await _open_session(handler, second)
    gate.set()
    await _until(lambda: len(second.created) == 1)
    await asyncio.sleep(0.05)
    await _end_session(second, task)
    assert (_greetings(first), _greetings(second)) == (0, 1)


@pytest.mark.asyncio
async def test_a_turn_before_a_dropped_session_still_counts_after_the_reconnect(monkeypatch: Any) -> None:
    """The user spoke, then the session dropped before the gate opened: the next session does not greet mid-talk."""
    gate = asyncio.Event()
    handler, first, task = await _gated_session(monkeypatch, gate)
    first.push(_FakeEvent("conversation.item.input_audio_transcription.completed", transcript="hello", item_id="u1"))
    await _until(lambda: handler._greeting_preempted)
    await _end_session(first, task)
    second = _ScriptedConn(lambda n, _kw: _reply(f"r{n}"))
    task = await _open_session(handler, second)
    gate.set()
    await _until(lambda: handler._startup_greeting_sent)
    await asyncio.sleep(0.02)
    await _end_session(second, task)
    assert _greetings(first, second) == 0


# --- the jitter buffer for reply audio ------------------------------------------------------------------------------


def _audio(seconds: float, response_id: str = "r1") -> _FakeEvent:
    pcm = np.ones(int(round(seconds * HuggingFaceRealtimeHandler.SAMPLE_RATE)), dtype=np.int16)
    return _FakeEvent("response.output_audio.delta", response_id=response_id, delta=base64.b64encode(pcm).decode())


def _queued_seconds(handler: HuggingFaceRealtimeHandler) -> float:
    return sum(item[1].size for item in handler.output_queue._queue if isinstance(item, tuple)) / handler.SAMPLE_RATE


async def _buffer_session(monkeypatch: Any) -> tuple[HuggingFaceRealtimeHandler, _ScriptedConn, "asyncio.Task[None]"]:
    monkeypatch.setattr(hf_mod.config, "PLAYBACK_PREBUFFER_S", 1.0)
    monkeypatch.setattr(hf_mod.config, "PLAYBACK_PREBUFFER_LATER_S", 0.6)
    handler, conn, task = await _scripted_session(monkeypatch, lambda n, _kw: [])
    return handler, conn, task


@pytest.mark.asyncio
async def test_a_slow_bursty_reply_is_held_until_a_second_of_it_has_come(monkeypatch: Any) -> None:
    """Audio streamed slower than real time is held back, then released whole: it plays with no gap after that."""
    handler, conn, task = await _buffer_session(monkeypatch)
    for _ in range(4):  # 0.8 s of audio over about 0.12 s here, standing in for a slow stream
        conn.push(_audio(0.2))
        await asyncio.sleep(0.03)
    await asyncio.sleep(0.02)
    assert _queued_seconds(handler) == 0.0
    assert handler.playback_pending_frames == 4  # under way, for the echo check and gestures
    conn.push(_audio(0.2))
    await _until(lambda: _queued_seconds(handler) > 0)
    assert _queued_seconds(handler) == pytest.approx(1.0)  # all of it at once, in order
    conn.push(_audio(0.2))  # later audio follows straight on: playback is well ahead
    await _until(lambda: _queued_seconds(handler) == pytest.approx(1.2))
    await _end_session(conn, task)


@pytest.mark.asyncio
async def test_a_fast_reply_starts_as_soon_as_a_second_of_it_is_in(monkeypatch: Any) -> None:
    """A stream well ahead of real time waits only for that second of audio to arrive: next to no delay."""
    handler, conn, task = await _buffer_session(monkeypatch)
    started = time.monotonic()
    conn.push(_audio(0.6), _audio(0.6))
    await _until(lambda: _queued_seconds(handler) > 0)
    assert time.monotonic() - started < 0.2
    assert _queued_seconds(handler) == pytest.approx(1.2)
    await _end_session(conn, task)


@pytest.mark.asyncio
async def test_a_reply_shorter_than_the_prebuffer_plays_when_its_audio_is_done(monkeypatch: Any) -> None:
    """A lone "Hello.": its audio is done before a second has come, and it plays then."""
    handler, conn, task = await _buffer_session(monkeypatch)
    conn.push(_audio(0.4))
    await asyncio.sleep(0.05)
    assert _queued_seconds(handler) == 0.0
    conn.push(_FakeEvent("response.output_audio.done", response_id="r1"))
    await _until(lambda: _queued_seconds(handler) == pytest.approx(0.4))
    await _end_session(conn, task)


@pytest.mark.asyncio
async def test_a_trickle_is_released_after_the_longest_wait(monkeypatch: Any) -> None:
    """Audio that never adds up to the prebuffer is not held for ever."""
    monkeypatch.setattr(hf_mod, "_PREBUFFER_MAX_WAIT_S", 0.05)
    handler, conn, task = await _buffer_session(monkeypatch)
    conn.push(_audio(0.1))
    await _until(lambda: _queued_seconds(handler) == pytest.approx(0.1))
    await _end_session(conn, task)


@pytest.mark.asyncio
async def test_a_flush_during_the_prebuffer_drops_the_held_audio(monkeypatch: Any) -> None:
    """The user barges in while the reply is held: none of it plays, now or when the reply ends."""
    handler, conn, task = await _buffer_session(monkeypatch)
    handler._clear_queue = AsyncMock(
        side_effect=lambda: setattr(handler, "playback_epoch", handler.playback_epoch + 1)
    )
    conn.push(_audio(0.4))
    await _until(lambda: handler._holding)
    await handler._interrupt_playback()
    conn.push(_FakeEvent("response.output_audio.done", response_id="r1"), _FakeEvent("response.done"))
    await asyncio.sleep(0.05)
    await _end_session(conn, task)
    assert _queued_seconds(handler) == 0.0
    assert not handler._held_audio


@pytest.mark.asyncio
async def test_audio_after_a_flush_is_not_held_with_the_audio_before_it(monkeypatch: Any) -> None:
    """The player was flushed while audio was held: the held audio goes, and what comes next is not lost with it."""
    handler, conn, task = await _buffer_session(monkeypatch)
    conn.push(_audio(0.4))
    await _until(lambda: handler._holding)
    handler.playback_epoch += 1  # a flush of the player
    handler.playback_pending_frames = 0
    conn.push(_audio(0.2))
    await asyncio.sleep(0.05)
    conn.push(_FakeEvent("response.output_audio.done", response_id="r1"))
    await _until(lambda: _queued_seconds(handler) == pytest.approx(0.2))
    assert handler.playback_pending_frames == 1  # only the frame that will play is counted
    await _end_session(conn, task)


@pytest.mark.asyncio
async def test_playback_running_dry_mid_reply_buffers_again_briefly(monkeypatch: Any) -> None:
    """The reply fell behind and everything sent has played: the next audio waits for 0.3 s more, not 1 s."""
    handler, conn, task = await _buffer_session(monkeypatch)
    conn.push(_audio(1.0))
    await _until(lambda: _queued_seconds(handler) == pytest.approx(1.0))
    _drain(handler)
    handler.playback_pending_frames = 0  # played out, as the stream counts it
    handler.playback_until = time.monotonic() - 0.01
    conn.push(_audio(0.2))
    await asyncio.sleep(0.05)
    assert _queued_seconds(handler) == 0.0 and handler._held_target_s == pytest.approx(0.3)
    conn.push(_audio(0.2))
    await _until(lambda: _queued_seconds(handler) == pytest.approx(0.4))
    await _end_session(conn, task)


def _queued_sizes(handler: HuggingFaceRealtimeHandler) -> list[int]:
    return [item[1].size for item in handler.output_queue._queue if isinstance(item, tuple)]


@pytest.mark.asyncio
async def test_the_first_reply_is_held_for_a_second_and_later_ones_for_less(monkeypatch: Any) -> None:
    """The session's first reply waits for 1.0 s of audio; later replies for 0.6 s, still past a short sentence."""
    handler, conn, task = await _buffer_session(monkeypatch)
    conn.push(_audio(0.6, "r1"))
    await asyncio.sleep(0.03)
    assert _queued_seconds(handler) == 0.0
    conn.push(_audio(0.4, "r1"))
    await _until(lambda: _queued_seconds(handler) == pytest.approx(1.0))
    conn.push(_FakeEvent("response.output_audio.done", response_id="r1"))
    _drain(handler)

    conn.push(_audio(0.5, "r2"))  # "Hello." then a pause: still held
    await asyncio.sleep(0.03)
    assert _queued_seconds(handler) == 0.0
    conn.push(_audio(0.1, "r2"))
    await _until(lambda: _queued_seconds(handler) == pytest.approx(0.6))
    await _end_session(conn, task)


@pytest.mark.asyncio
async def test_a_barge_in_during_the_prebuffer_leaves_nothing_counted(monkeypatch: Any) -> None:
    """The user speaks while the reply is held: its frames are uncounted, even with no flush to clear them."""
    handler, conn, task = await _buffer_session(monkeypatch)
    handler._clear_queue = AsyncMock()  # flushes nothing
    conn.push(_FakeEvent("response.created", response=SimpleNamespace(id="r1", metadata=None)), _audio(0.4))
    await _until(lambda: handler.playback_pending_frames == 1)
    conn.push(_FakeEvent("input_audio_buffer.speech_started", item_id="u1"))
    await _until(lambda: not handler._holding)
    assert handler.playback_pending_frames == 0
    assert handler.playback_frame_epochs == {}
    await _end_session(conn, task)
    assert _queued_seconds(handler) == 0.0


def _sound(seconds: float) -> np.ndarray:
    return np.full((1, int(round(seconds * HuggingFaceRealtimeHandler.SAMPLE_RATE))), 7, dtype=np.int16)


@pytest.mark.asyncio
async def test_a_sound_asked_for_mid_reply_plays_after_the_held_audio(monkeypatch: Any) -> None:
    """The reply is held when its tool call asks for a sound: the reply goes first, the sound straight after it."""
    handler, conn, task = await _buffer_session(monkeypatch)
    conn.push(_audio(0.4))
    await _until(lambda: handler._holding)
    sound = _sound(0.5)
    handler.queue_effect(handler.SAMPLE_RATE, sound)
    assert not handler._holding
    assert _queued_sizes(handler) == [6400, 8000]
    assert handler.output_queue._queue[-1][1] is sound
    assert handler.playback_frame_epochs[id(sound)] == handler.playback_epoch
    assert handler.playback_pending_frames == 2
    # The follow-up reply's audio plays after the sound, held as any reply's while the sound plays.
    conn.push(_audio(0.2, "r2"), _FakeEvent("response.output_audio.done", response_id="r2"))
    await _until(lambda: len(_queued_sizes(handler)) == 3)
    assert _queued_sizes(handler) == [6400, 8000, 3200]
    await _end_session(conn, task)


@pytest.mark.asyncio
async def test_a_sound_is_never_held_back(monkeypatch: Any) -> None:
    """With nothing held, a sound shorter than any prebuffer is queued at once, behind the audio already queued."""
    handler, conn, task = await _buffer_session(monkeypatch)
    sound = _sound(0.1)
    handler.queue_effect(handler.SAMPLE_RATE, sound)
    assert _queued_sizes(handler) == [1600] and not handler._holding
    conn.push(_audio(1.2))  # a reply after it: its own prebuffer, then behind the sound
    await _until(lambda: len(_queued_sizes(handler)) == 2)
    assert _queued_sizes(handler) == [1600, 19200]
    await _end_session(conn, task)


@pytest.mark.asyncio
async def test_a_sound_queued_while_flushed_audio_is_held_plays_alone(monkeypatch: Any) -> None:
    """Audio held from before a flush is dropped, not played ahead of the sound."""
    handler, conn, task = await _buffer_session(monkeypatch)
    conn.push(_audio(0.4))
    await _until(lambda: handler._holding)
    handler.playback_epoch += 1  # a flush of the player
    handler.playback_pending_frames = 0
    handler.queue_effect(handler.SAMPLE_RATE, _sound(0.2))
    assert _queued_sizes(handler) == [3200] and handler.playback_pending_frames == 1
    await _end_session(conn, task)


@pytest.mark.asyncio
async def test_a_sound_asked_for_early_waits_for_the_rest_of_the_reply(monkeypatch: Any) -> None:
    """The tool call comes before the reply's audio is all out: the sound plays after all of it, not in the middle."""
    handler, conn, task = await _buffer_session(monkeypatch)
    conn.push(_FakeEvent("response.created", response=SimpleNamespace(id="r1", metadata=None)), _audio(0.4))
    await _until(lambda: handler._holding and handler.response_active())
    sound = _sound(0.5)
    handler.queue_effect(handler.SAMPLE_RATE, sound)  # an early tool call
    conn.push(_audio(0.4), _audio(0.4))  # the rest of what it says
    await _until(lambda: len(_queued_sizes(handler)) == 3)
    assert _queued_sizes(handler) == [6400, 6400, 6400]
    conn.push(_FakeEvent("response.output_audio.done", response_id="r1"))
    await _until(lambda: len(_queued_sizes(handler)) == 4)
    assert handler.output_queue._queue[-1][1] is sound
    await _end_session(conn, task)


@pytest.mark.asyncio
async def test_a_sound_waiting_for_the_reply_is_dropped_by_an_interruption(monkeypatch: Any) -> None:
    """The user barges in before the reply's audio is done: the sound waiting for it never plays."""
    handler, conn, task = await _buffer_session(monkeypatch)
    handler._clear_queue = AsyncMock(
        side_effect=lambda: setattr(handler, "playback_epoch", handler.playback_epoch + 1)
    )
    conn.push(_FakeEvent("response.created", response=SimpleNamespace(id="r1", metadata=None)), _audio(0.4))
    await _until(lambda: handler._holding and handler.response_active())
    handler.queue_effect(handler.SAMPLE_RATE, _sound(0.5))
    await handler._interrupt_playback()
    conn.push(_FakeEvent("response.output_audio.done", response_id="r1"), _FakeEvent("response.done"))
    await asyncio.sleep(0.05)
    await _end_session(conn, task)
    assert _queued_seconds(handler) == 0.0 and handler._effects_after_reply == []


@pytest.mark.asyncio
async def test_a_session_ending_with_held_audio_plays_it(monkeypatch: Any) -> None:
    """The connection closes while a reply is held: what came still plays, as it would have unbuffered."""
    handler, conn, task = await _buffer_session(monkeypatch)
    conn.push(_audio(0.4))
    await _until(lambda: handler._holding)
    await _end_session(conn, task)
    assert _queued_seconds(handler) == pytest.approx(0.4)
    assert handler.playback_pending_frames == 1


@pytest.mark.asyncio
async def test_a_gesture_whose_audio_never_came_does_not_outlive_the_session(monkeypatch: Any) -> None:
    """A sentence's text arrives, the session drops before its audio: its gesture is not left for the next session."""
    handler, conn, task = await _buffer_session(monkeypatch)
    played: list[str] = []
    monkeypatch.setattr(handler, "_play_gesture", lambda text, kind, delay=0.0: played.append(text))
    handler._held_epoch = -1  # as an earlier barge-in leaves it
    conn.push(
        _FakeEvent("response.created", response=SimpleNamespace(id="r1", metadata=None)),
        _FakeEvent("response.output_audio_transcript.delta", response_id="r1", delta="Hi there."),
    )
    await _until(lambda: handler._gestures_awaiting_audio != [])
    await _end_session(conn, task)
    assert handler._gestures_awaiting_audio == []
    assert played == []


@pytest.mark.asyncio
async def test_overlapping_replies_keep_their_order(monkeypatch: Any) -> None:
    """A reply whose audio starts while another's is held joins it, after it; its own audio is held from then on."""
    handler, conn, task = await _buffer_session(monkeypatch)
    conn.push(_audio(0.4, "r1"), _audio(0.2, "r2"))
    await asyncio.sleep(0.03)
    assert _queued_seconds(handler) == 0.0
    conn.push(_FakeEvent("response.output_audio.done", response_id="r1"))
    await _until(lambda: _queued_sizes(handler) == [6400, 3200])  # r1, then r2
    conn.push(_audio(0.2, "r2"))
    await asyncio.sleep(0.03)
    assert _queued_sizes(handler) == [6400, 3200]  # r2 is a later reply: held for its own 0.6 s
    await _end_session(conn, task)
    assert _queued_sizes(handler) == [6400, 3200, 3200]


@pytest.mark.asyncio
async def test_a_sentence_gesture_starts_with_its_held_audio(monkeypatch: Any) -> None:
    """On a fast stream each sentence's gesture is scheduled at the release, as far in as its sentence's audio."""
    handler, conn, task = await _buffer_session(monkeypatch)
    played: list[tuple[str, float]] = []
    monkeypatch.setattr(handler, "_play_gesture", lambda text, kind, delay=0.0: played.append((text, delay)))
    conn.push(
        _FakeEvent("response.created", response=SimpleNamespace(id="r1", metadata=None)),
        _FakeEvent("response.output_audio_transcript.delta", response_id="r1", delta="Hi there."),
        _audio(0.5),
        _FakeEvent("response.output_audio_transcript.delta", delta="How are you?"),  # no response_id needed
    )
    await asyncio.sleep(0.03)
    assert played == []  # held with their audio
    conn.push(_audio(0.5))
    await _until(lambda: len(played) == 2)
    assert played[0] == ("Hi there.", pytest.approx(0.0, abs=0.01))
    assert played[1] == ("How are you?", pytest.approx(0.5, abs=0.01))
    await _end_session(conn, task)


def test_the_first_audio_reaching_the_speaker_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    """The latency the user hears: from the reply's creation to its first audio pushed to the speaker."""
    handler = _plain_handler()
    first, later = np.zeros(4, dtype=np.int16), np.zeros(4, dtype=np.int16)
    handler._first_frame_id = id(first)
    handler._response_created_mono = time.monotonic() - 0.25
    with caplog.at_level(logging.INFO, logger=hf_mod.__name__):
        handler.audio_frame_played(later)
        handler.audio_frame_played(first)
        handler.audio_frame_played(first)
    lines = [r.getMessage() for r in caplog.records if "first audio played" in r.getMessage()]
    assert len(lines) == 1 and int(lines[0].split()[5]) >= 250
