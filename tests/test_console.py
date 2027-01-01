"""Tests for the headless console stream."""

import time
import asyncio
import logging
import threading
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from collections.abc import Callable, Iterator

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from reachy_mini.io.jsonrpc import JsonRpcError
import reachy_mini_conversation_app.console as console_mod
from reachy_mini_conversation_app.config import HF_AVAILABLE_VOICES, config
from reachy_mini_conversation_app.console import LocalStream
from reachy_mini_conversation_app.streaming import AdditionalOutputs
from reachy_mini_conversation_app.rfid_routes import RfidController
from reachy_mini_conversation_app.profile_voices import read_profile_voice_override
from reachy_mini_conversation_app.settings_store import read_settings
from reachy_mini_conversation_app.startup_settings import (
    StartupSettings,
    load_startup_settings_into_runtime,
)
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.personality_routes import (
    RouteError,
    build_personality_ops,
)
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler


@pytest.fixture(autouse=True)
def _serializable_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Status payloads carry the handler's voice: a bare MagicMock handler's would not serialize."""
    original = LocalStream.get_current_voice

    def voice(self: LocalStream) -> str:
        value = original(self)
        return value if isinstance(value, str) else "Dylan"

    monkeypatch.setattr(LocalStream, "get_current_voice", voice)


@pytest.fixture(autouse=True)
def _no_nfc_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the NFC reader thread off: its rfid.tag broadcasts would race the /rpc replies these tests read.

    The reader itself is tested in test_rfid_routes.py.
    """
    monkeypatch.setattr(RfidController, "start", lambda self: None)


def _rpc_call(app: FastAPI, method: str, params: Any = None) -> dict[str, Any]:
    """Send one JSON-RPC request over /rpc and return the response envelope."""
    with TestClient(app).websocket_connect("/rpc") as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "1", "method": method, "params": params or {}})
        return ws.receive_json()


async def _wait_until(predicate: Any, timeout: float = 1.0) -> None:
    """Wait until a test predicate becomes true."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("Timed out waiting for condition")


@pytest.mark.asyncio
async def test_clear_audio_queue_flushes_the_sdk_player() -> None:
    """clear_player() flushes SDK playback and the pending output is dropped."""
    handler = MagicMock()
    handler.output_queue = asyncio.Queue()
    handler.output_queue.put_nowait((24000, np.zeros(4, dtype=np.int16)))
    audio = SimpleNamespace(clear_player=MagicMock())
    robot = SimpleNamespace(media=SimpleNamespace(audio=audio))
    stream = LocalStream(handler, robot)

    await stream.clear_audio_queue()

    audio.clear_player.assert_called_once()
    assert handler.output_queue.empty()


@pytest.mark.asyncio
async def test_clear_audio_queue_drains_queue_in_place() -> None:
    """The output queue is drained in place, not replaced with a new object."""
    handler = MagicMock()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    queue.put_nowait((24000, np.zeros(4, dtype=np.int16)))
    queue.put_nowait((24000, np.zeros(4, dtype=np.int16)))
    handler.output_queue = queue
    audio = SimpleNamespace(clear_player=MagicMock())
    robot = SimpleNamespace(media=SimpleNamespace(audio=audio))
    stream = LocalStream(handler, robot)

    await stream.clear_audio_queue()

    assert handler.output_queue is queue  # same object, not replaced
    assert queue.empty()


def test_mic_reports_and_toggles_mute_state_over_rpc() -> None:
    """The mic starts live; conversation.mic exposes and flips the pause state."""
    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(MagicMock(), robot, settings_app=app)
    stream._init_settings_ui_if_needed()

    assert _rpc_call(app, "conversation.mic")["result"] == {"muted": False}
    assert _rpc_call(app, "conversation.mic", {"muted": True})["result"] == {"muted": True}
    assert stream._mic_muted is True
    assert _rpc_call(app, "conversation.mic", {"muted": False})["result"] == {"muted": False}
    assert stream._mic_muted is False

    # headless streams keep the mic live
    assert LocalStream(MagicMock(), robot)._mic_muted is False


def test_unmuting_the_mic_leaves_a_napping_robot_down() -> None:
    """A wakeword service unmutes while the user is still asking: getting up then would drop the request."""
    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    nap = MagicMock()
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), nap=nap)
    stream = LocalStream(MagicMock(), robot, settings_app=app, tool_deps=deps)
    stream._init_settings_ui_if_needed()

    _rpc_call(app, "conversation.mic", {"muted": True})
    _rpc_call(app, "conversation.mic", {"muted": False})

    assert stream._mic_muted is False
    nap.wake.assert_not_called()
    nap.wake_in_background.assert_not_called()


def test_rest_api_is_removed_in_favor_of_rpc() -> None:
    """The /api/v1 REST + SSE surface is gone; control is JSON-RPC over /rpc."""
    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(MagicMock(), robot, settings_app=app)
    stream._init_settings_ui_if_needed()
    client = TestClient(app)

    for path in (
        "/api/v1/status",
        "/api/v1/mic",
        "/api/v1/personalities",
        "/api/v1/voices",
        "/api/v1/tool_spaces",
        "/api/v1/profile_tools",
    ):
        assert client.get(path).status_code == 404
    assert client.get("/api/v1/conversation_events").status_code == 404

    # ...but /rpc drives it fine.
    assert _rpc_call(app, "conversation.status")["result"]["backend"]


def test_settings_ui_detaches_framework_catch_all_before_own_routes() -> None:
    """Framework fallback routes should not shadow the UI or the /rpc endpoint."""
    app = FastAPI()

    @app.get("/{path:path}")
    def _framework_fallback(path: str) -> None:
        raise HTTPException(status_code=404)

    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(MagicMock(), robot, settings_app=app)
    stream._init_settings_ui_if_needed()
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/static/js/api.js").status_code == 200
    assert _rpc_call(app, "conversation.status")["result"]["backend"]


@pytest.mark.asyncio
async def test_activity_from_rebuilt_handler_reaches_rpc_clients() -> None:
    """Activity from a rebuilt handler must still reach /rpc subscribers."""

    class FakeHandler:
        set_vad_observer = MagicMock()

        def __init__(self) -> None:
            self.observer: Any = None

        def set_activity_observer(self, observer: Any) -> None:
            self.observer = observer

    rebuilt = FakeHandler()
    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(FakeHandler(), robot, settings_app=app, handler_factory=lambda: rebuilt)
    stream._init_settings_ui_if_needed()
    stream._build_handler_for_current_backend()  # rebuild re-wires the observer

    with TestClient(app).websocket_connect("/rpc") as ws:
        rebuilt.observer("assistant_audio_delta")
        # First frame is conversation.activity (raw reason).
        msg = ws.receive_json()
    assert msg["method"] == "conversation.activity"
    assert msg["params"] == {"reason": "assistant_audio_delta"}


def test_backend_config_requests_in_process_restart_with_handler_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rebuild-capable LocalStream should reconnect in process after a connection change."""
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "deployed")
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", None)
    monkeypatch.delenv("HF_REALTIME_CONNECTION_MODE", raising=False)
    monkeypatch.delenv("HF_REALTIME_WS_URL", raising=False)

    app = FastAPI()
    handler = MagicMock()
    handler.shutdown = AsyncMock()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(
        handler,
        robot,
        settings_app=app,
        instance_path=str(tmp_path),
        handler_factory=lambda: handler,
    )
    stream._init_settings_ui_if_needed()

    data = _rpc_call(app, "backend.config", {"hf_mode": "local", "hf_host": "localhost", "hf_port": 8765})["result"]

    assert data["ok"] is True
    assert data["message"] == "Connection saved. Reconnecting backend."
    assert data["backend"] == "huggingface"
    assert data["requires_restart"] is False
    assert data["can_proceed"] is True
    assert data["backend_connection_state"] == "connecting"
    assert stream._restart_requested.is_set()


def test_backend_config_persists_local_hf_selection_and_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings API should persist a direct Hugging Face websocket target."""
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "deployed")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", None)
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", None)
    monkeypatch.delenv("HF_REALTIME_CONNECTION_MODE", raising=False)
    monkeypatch.delenv("HF_REALTIME_SESSION_URL", raising=False)
    monkeypatch.delenv("HF_REALTIME_WS_URL", raising=False)

    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(MagicMock(), robot, settings_app=app, instance_path=str(tmp_path))
    stream._init_settings_ui_if_needed()

    data = _rpc_call(app, "backend.config", {"hf_mode": "local", "hf_host": "localhost", "hf_port": 8765})["result"]

    assert data["ok"] is True
    assert data["backend"] == "huggingface"
    assert data["has_hf_ws_url"] is True
    assert data["has_hf_connection"] is True
    assert data["hf_connection_mode"] == "local"
    assert data["hf_direct_host"] == "localhost"
    assert data["hf_direct_port"] == 8765

    stored = read_settings(tmp_path)
    assert stored.hf_connection_mode == "local"
    assert stored.hf_ws_url == "ws://localhost:8765/v1/realtime"


def test_language_saved_for_one_profile_then_for_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A profile language overrides the shared one until a language is saved for all personalities."""
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "sorry_bro")
    monkeypatch.setattr(config, "REALTIME_TRANSCRIPTION_LANGUAGE", "en")
    monkeypatch.setattr(config, "PROFILE_LANGUAGES", {"chess_coach": "de"})
    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(MagicMock(), robot, settings_app=app, instance_path=str(tmp_path))
    stream._init_settings_ui_if_needed()

    result = _rpc_call(app, "language.set", {"language": "fr", "scope": "profile"})["result"]

    assert (result["language"], result["default_language"], result["profile_language"]) == ("fr", "en", "fr")
    assert read_settings(tmp_path).profile_languages == {"chess_coach": "de", "sorry_bro": "fr"}
    assert _rpc_call(app, "conversation.status")["result"]["language"] == "fr"

    result = _rpc_call(app, "language.set", {"language": "es", "scope": "all"})["result"]

    assert (result["language"], result["default_language"], result["profile_language"]) == ("es", "es", None)
    stored = read_settings(tmp_path)
    assert (stored.language, stored.profile_languages) == ("es", {})
    assert config.PROFILE_LANGUAGES == {}


def test_backend_config_persists_deployed_mode_without_clearing_local_hf_ws_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saving deployed mode should make env selection explicit and remove stale allocator URLs."""
    env_path = tmp_path / ".env"
    env_path.write_text(
        "HF_REALTIME_SESSION_URL=https://lb.example.test/session\n"
        "HF_REALTIME_WS_URL=ws://localhost:8765/v1/realtime\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "deployed")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", "ws://localhost:8765/v1/realtime")
    monkeypatch.delenv("HF_REALTIME_CONNECTION_MODE", raising=False)
    monkeypatch.setenv("HF_REALTIME_SESSION_URL", "https://lb.example.test/session")
    monkeypatch.setenv("HF_REALTIME_WS_URL", "ws://localhost:8765/v1/realtime")

    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(MagicMock(), robot, settings_app=app, instance_path=str(tmp_path))
    stream._init_settings_ui_if_needed()

    data = _rpc_call(app, "backend.config", {"hf_mode": "deployed"})["result"]

    assert data["ok"] is True
    assert data["has_hf_session_url"] is True
    assert data["has_hf_ws_url"] is True
    assert data["hf_connection_mode"] == "deployed"

    assert read_settings(tmp_path).hf_connection_mode == "deployed"
    env_text = env_path.read_text(encoding="utf-8")
    assert "HF_REALTIME_SESSION_URL=" not in env_text
    assert "HF_REALTIME_WS_URL=ws://localhost:8765/v1/realtime" in env_text


def test_backend_config_switches_to_saved_local_hf_connection_without_payload_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching back to a saved local Hugging Face backend should reuse the persisted target."""
    env_path = tmp_path / ".env"
    env_path.write_text(
        "HF_REALTIME_CONNECTION_MODE=local\nHF_REALTIME_WS_URL=ws://192.168.1.42:8766/v1/realtime\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", None)
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", "ws://192.168.1.42:8766/v1/realtime")
    monkeypatch.setenv("HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setenv("HF_REALTIME_WS_URL", "ws://192.168.1.42:8766/v1/realtime")

    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(MagicMock(), robot, settings_app=app, instance_path=str(tmp_path))
    stream._init_settings_ui_if_needed()

    data = _rpc_call(app, "backend.config", {})["result"]

    assert data["ok"] is True
    assert data["backend"] == "huggingface"
    assert data["hf_connection_mode"] == "local"
    assert data["hf_direct_host"] == "192.168.1.42"
    assert data["hf_direct_port"] == 8766

    env_text = env_path.read_text(encoding="utf-8")
    assert "HF_REALTIME_CONNECTION_MODE=local" in env_text
    assert "HF_REALTIME_WS_URL=ws://192.168.1.42:8766/v1/realtime" in env_text


def test_backend_config_rejects_invalid_hf_port_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings API should reject invalid local Hugging Face ports from direct callers."""
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "deployed")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", None)
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", None)

    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(MagicMock(), robot, settings_app=app, instance_path=str(tmp_path))
    stream._init_settings_ui_if_needed()

    resp = _rpc_call(
        app,
        "backend.config",
        {"backend": "huggingface", "hf_mode": "local", "hf_host": "localhost", "hf_port": 0},
    )

    assert resp["error"]["data"]["reason"] == "invalid_hf_port"


def test_status_reports_direct_hf_ws_url_as_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings API should treat a direct Hugging Face websocket as a valid configuration."""
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", None)
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")

    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(MagicMock(), robot, settings_app=app, instance_path=str(tmp_path))
    stream._init_settings_ui_if_needed()

    data = _rpc_call(app, "conversation.status")["result"]

    assert data["backend"] == "huggingface"
    assert data["has_hf_session_url"] is False
    assert data["has_hf_ws_url"] is True
    assert data["has_hf_connection"] is True
    assert data["hf_connection_mode"] == "local"
    assert data["can_proceed_with_hf"] is True


def test_status_reports_backend_connection_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings API should expose backend connection failures without hiding controls."""
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", None)
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")

    app = FastAPI()
    handler = MagicMock()
    handler.connection = None
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(handler, robot, settings_app=app, instance_path=str(tmp_path))
    stream._set_backend_connection_state("disconnected", RuntimeError("connect failed"))
    stream._init_settings_ui_if_needed()

    data = _rpc_call(app, "conversation.status")["result"]
    assert data["backend"] == "huggingface"
    assert data["backend_connected"] is False
    assert data["backend_connection_state"] == "disconnected"
    assert data["backend_error"] == "RuntimeError: connect failed"
    assert data["can_proceed"] is True
    assert data["can_proceed_with_hf"] is True


def test_backend_startup_failure_is_recorded_without_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backend startup failures should become status state instead of killing LocalStream."""
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", None)
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")

    app = FastAPI()
    handler = MagicMock()
    handler.connection = None
    handler.shutdown = AsyncMock()
    media = SimpleNamespace(
        audio=None,
        backend=None,
        start_recording=MagicMock(),
        start_playing=MagicMock(),
    )
    robot = SimpleNamespace(media=media)
    stream = LocalStream(handler, robot, settings_app=app, instance_path=str(tmp_path))
    stream._backend_retry_delay = 0
    stream.record_loop = AsyncMock(return_value=None)  # type: ignore[method-assign]
    stream.play_loop = AsyncMock(return_value=None)  # type: ignore[method-assign]
    monkeypatch.setattr("reachy_mini_conversation_app.console.apply_audio_startup_config", MagicMock())

    async def fail_and_stop() -> None:
        stream._stop_event.set()
        raise RuntimeError("local server unavailable")

    handler.start_up = AsyncMock(side_effect=fail_and_stop)

    try:
        stream.launch()
    finally:
        asyncio.set_event_loop(asyncio.new_event_loop())

    handler.start_up.assert_awaited_once()
    data = _rpc_call(app, "conversation.status")["result"]
    assert data["backend_connected"] is False
    assert data["backend_connection_state"] == "disconnected"
    assert data["backend_error"] == "RuntimeError: local server unavailable"


def test_media_warmup_overlaps_audio_startup_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audio configuration should run while the media pipelines warm up."""
    monkeypatch.setattr("reachy_mini_conversation_app.console.has_hf_realtime_target", lambda: True)

    handler = MagicMock()
    handler.shutdown = AsyncMock()
    media = SimpleNamespace(
        audio=None,
        backend=None,
        start_recording=MagicMock(),
        start_playing=MagicMock(),
    )
    stream = LocalStream(handler, SimpleNamespace(media=media))
    stream.record_loop = AsyncMock(return_value=None)  # type: ignore[method-assign]
    stream.play_loop = AsyncMock(return_value=None)  # type: ignore[method-assign]

    startup_barrier = threading.Barrier(2)

    async def wait_for_audio_config(_delay: float) -> None:
        await asyncio.to_thread(startup_barrier.wait, 5.0)

    def apply_audio_config(*_args: Any, **_kwargs: Any) -> bool:
        startup_barrier.wait(5.0)
        return True

    async def start_and_stop() -> None:
        stream._stop_event.set()

    handler.start_up = AsyncMock(side_effect=start_and_stop)
    monkeypatch.setattr("reachy_mini_conversation_app.console.asyncio.sleep", wait_for_audio_config)
    monkeypatch.setattr("reachy_mini_conversation_app.console.apply_audio_startup_config", apply_audio_config)

    try:
        stream.launch()
    finally:
        asyncio.set_event_loop(asyncio.new_event_loop())


def test_launch_reads_microphone_while_audio_is_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """The microphone is drained during audio configuration, so no backlog builds up before live input."""
    monkeypatch.setattr(console_mod, "has_hf_realtime_target", lambda: True)
    configuring = threading.Event()
    read_while_configuring = threading.Event()

    def read_microphone() -> None:
        if configuring.is_set():
            read_while_configuring.set()

    def configure_audio(*_args: object, **_kwargs: object) -> None:
        configuring.set()
        read_while_configuring.wait(1)
        stream.close()

    media = SimpleNamespace(
        audio=None,
        backend=None,
        start_recording=MagicMock(),
        start_playing=MagicMock(),
        stop_recording=MagicMock(),
        stop_playing=MagicMock(),
        get_input_audio_samplerate=MagicMock(return_value=16000),
        get_audio_sample=read_microphone,
    )
    stream = LocalStream(MagicMock(shutdown=AsyncMock()), SimpleNamespace(media=media))
    monkeypatch.setattr(stream, "_run_handler_startup_loop", AsyncMock())
    monkeypatch.setattr(console_mod, "apply_audio_startup_config", configure_audio)
    try:
        stream.launch()
    finally:
        asyncio.set_event_loop(asyncio.new_event_loop())

    assert read_while_configuring.is_set()


@pytest.mark.asyncio
async def test_record_loop_discards_warmup_audio() -> None:
    """Frames read while the audio board warms up never reach the handler."""
    warmup_frame = np.full(4, 1, dtype=np.int16)
    live_frame = np.full(4, 2, dtype=np.int16)
    reads: list[bool] = []
    handler = MagicMock()
    robot = _audio_robot(get_input_audio_samplerate=MagicMock(return_value=16000), get_audio_sample=MagicMock())
    stream = LocalStream(handler, robot)
    stream._audio_warming_up = True

    def read_microphone() -> np.ndarray:
        reads.append(stream._audio_warming_up)
        return warmup_frame if stream._audio_warming_up else live_frame

    robot.media.get_audio_sample.side_effect = read_microphone
    handler.receive = AsyncMock(side_effect=lambda _frame: stream._stop_event.set())
    recording = asyncio.create_task(stream.record_loop())
    while len(reads) < 2 and not recording.done():
        await asyncio.sleep(0)
    stream._audio_warming_up = False
    await asyncio.wait_for(recording, timeout=2)

    handler.receive.assert_awaited_once()
    np.testing.assert_array_equal(handler.receive.await_args.args[0][1], live_frame)


@pytest.mark.asyncio
async def test_startup_loop_rebuilds_handler_on_restart_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """LocalStream should shut down and rebuild the handler when a restart is requested."""
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", None)
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")

    class FakeHandler:
        set_vad_observer = MagicMock()

        def __init__(self) -> None:
            self.connection = None
            self.output_queue = asyncio.Queue()
            self.started = asyncio.Event()
            self.stopped = asyncio.Event()
            self.shutdown_calls = 0

        async def start_up(self) -> None:
            self.connection = object()
            self.started.set()
            await self.stopped.wait()
            self.connection = None

        async def shutdown(self) -> None:
            self.shutdown_calls += 1
            self.stopped.set()

        async def receive(self, _frame: Any) -> None:
            return None

        async def emit(self) -> None:
            return None

    handlers: list[FakeHandler] = []

    def handler_factory() -> FakeHandler:
        handler = FakeHandler()
        handlers.append(handler)
        return handler

    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    initial_handler = handler_factory()
    stream = LocalStream(initial_handler, robot, handler_factory=handler_factory)
    stream._backend_retry_delay = 0.01

    startup_task = asyncio.create_task(stream._run_handler_startup_loop())
    try:
        await _wait_until(lambda: initial_handler.started.is_set())

        await stream.request_backend_restart("backend_config_changed")

        await _wait_until(lambda: len(handlers) == 2 and handlers[1].started.is_set())

        assert initial_handler.shutdown_calls >= 1
        assert stream.handler is handlers[1]
        assert stream._backend_connected() is True
    finally:
        stream._stop_event.set()
        await stream._shutdown_active_handler()
        startup_task.cancel()
        try:
            await startup_task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_personality_ops_return_hf_voices() -> None:
    """With no running loop, voices() falls back to the Hugging Face catalog."""
    ops = build_personality_ops(MagicMock(), lambda: None)
    assert await ops.voices() == HF_AVAILABLE_VOICES


def test_personality_ops_delete_builtin_is_not_deletable() -> None:
    """Deleting a built-in personality raises not_deletable (was REST 404)."""
    ops = build_personality_ops(MagicMock(), lambda: None)
    with pytest.raises(RouteError) as ei:
        ops.delete("mad_scientist_assistant")
    assert ei.value.reason == "not_deletable"


def test_personality_ops_load_builtin_default_profile() -> None:
    """The bulk personality API should retain the complete profile payload."""
    ops = build_personality_ops(MagicMock(), lambda: None)
    data = ops.load("default")
    assert "Reachy Mini" in data["instructions"]
    assert data["tools_text"]
    assert data["enabled_tools"]
    assert data["available_tools"]


@pytest.mark.asyncio
async def test_personality_ops_apply_voice() -> None:
    """apply_voice delegates to the handler and reports the status."""
    handler = MagicMock()
    handler.change_voice = AsyncMock(return_value="Voice changed to cedar.")
    ops = build_personality_ops(handler, lambda: asyncio.get_running_loop())

    result = await ops.apply_voice("cedar")

    assert result == {"ok": True, "status": "Voice changed to cedar."}
    handler.change_voice.assert_awaited_once_with("cedar")


@pytest.mark.asyncio
async def test_personality_ops_save_voice() -> None:
    """save_voice delegates to the save callback, not the session-only change."""
    handler = MagicMock()
    handler.change_voice = AsyncMock()
    save_voice = AsyncMock(return_value="Voice changed to cedar.")
    ops = build_personality_ops(handler, lambda: asyncio.get_running_loop(), save_voice=save_voice)

    result = await ops.save_voice("cedar")

    assert result == {"ok": True, "status": "Voice changed to cedar."}
    save_voice.assert_awaited_once_with("cedar")
    handler.change_voice.assert_not_awaited()


@pytest.mark.asyncio
async def test_personality_ops_save_voice_reports_persist_failure() -> None:
    """A voice that could not be saved is surfaced as a route error."""
    save_voice = AsyncMock(side_effect=RuntimeError("disk full"))
    ops = build_personality_ops(MagicMock(), lambda: asyncio.get_running_loop(), save_voice=save_voice)

    with pytest.raises(RouteError) as excinfo:
        await ops.save_voice("cedar")

    assert excinfo.value.reason == "voice_save_failed"


@pytest.mark.asyncio
async def test_personality_ops_persist_startup_personality() -> None:
    """Applying with persist=True saves the personality to start as."""
    handler = MagicMock()
    handler.apply_personality = AsyncMock(return_value="Applied personality and restarted realtime session.")
    persist_personality = MagicMock()
    ops = build_personality_ops(handler, lambda: asyncio.get_running_loop(), persist_personality=persist_personality)

    result = await ops.apply("sorry_bro", persist=True)

    assert result["ok"] is True
    handler.apply_personality.assert_awaited_once_with("sorry_bro")
    persist_personality.assert_called_once_with("sorry_bro")


@pytest.mark.asyncio
async def test_personality_ops_apply_same_profile_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-applying the active personality is a no-op for the realtime handler."""
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "sorry_bro")
    handler = MagicMock()
    handler.apply_personality = AsyncMock(return_value="should not be called")
    handler.get_current_voice = MagicMock(return_value="shimmer")
    ops = build_personality_ops(handler, lambda: None)

    result = await ops.apply("sorry_bro")

    assert result["status"] == "Personality unchanged."
    handler.apply_personality.assert_not_awaited()
    handler.get_current_voice.assert_not_called()


def test_personality_ops_startup_choice_survives_runtime_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runtime profile switching should not redefine the saved startup personality."""
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "captain_circuit")
    ops = build_personality_ops(MagicMock(), lambda: None)

    first = ops.get_choices()
    assert first["current"] == "captain_circuit"
    assert first["startup"] == "captain_circuit"

    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "chess_coach")

    second = ops.get_choices()
    assert second["current"] == "chess_coach"
    assert second["startup"] == "captain_circuit"


@pytest.mark.asyncio
async def test_personality_ops_use_apply_callback() -> None:
    """Apply delegates to the injected apply_personality callback, not the handler."""
    handler = MagicMock()
    handler.apply_personality = AsyncMock(return_value="handler should not be called")
    apply_personality = AsyncMock(return_value="Applied personality and restarting backend.")
    get_current_voice = MagicMock(return_value="cedar")
    ops = build_personality_ops(
        handler,
        lambda: asyncio.get_running_loop(),
        apply_personality=apply_personality,
        get_current_voice=get_current_voice,
    )

    result = await ops.apply("sorry_bro")

    assert result["status"] == "Applied personality and restarting backend."
    apply_personality.assert_awaited_once_with("sorry_bro")
    handler.apply_personality.assert_not_awaited()


@pytest.mark.asyncio
async def test_apply_personality_propagates_restart_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancellation during backend restart should not be converted into a status string."""
    monkeypatch.setattr(console_mod, "set_custom_profile", lambda _profile: None)
    monkeypatch.setattr(console_mod, "get_session_instructions", lambda _instance_path=None: "instructions")
    monkeypatch.setattr(console_mod, "get_session_voice", lambda default: default)

    stream = LocalStream(MagicMock(), MagicMock())

    async def cancel_restart(_reason: str) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(stream, "request_backend_restart", cancel_restart)

    with pytest.raises(asyncio.CancelledError):
        await stream.apply_personality("sorry_bro")


@pytest.mark.asyncio
async def test_apply_personality_restores_profile_when_tool_initialization_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed tool rebuild must not leave the rejected profile selected."""
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "default")
    monkeypatch.setattr(
        console_mod,
        "set_custom_profile",
        lambda profile: setattr(config, "REACHY_MINI_CUSTOM_PROFILE", profile),
    )
    monkeypatch.setattr(console_mod, "get_session_instructions", lambda: "instructions")
    monkeypatch.setattr(console_mod, "get_session_voice", lambda default: default)
    monkeypatch.setattr(console_mod, "initialize_tools", MagicMock(side_effect=RuntimeError("invalid tools")))
    stream = LocalStream(MagicMock(), MagicMock())

    with pytest.raises(RuntimeError, match="invalid tools"):
        await stream.apply_personality("broken")

    assert config.REACHY_MINI_CUSTOM_PROFILE == "default"


@pytest.mark.asyncio
async def test_local_stream_change_voice_lasts_only_for_the_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Applying a voice changes the live session without touching the personality."""
    monkeypatch.setattr(config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "hype_bot")
    handler = MagicMock()
    handler.change_voice = AsyncMock(return_value="Voice changed to Serena.")
    handler.get_current_voice = MagicMock(return_value="Serena")
    stream = LocalStream(handler, MagicMock(), instance_path=str(tmp_path))

    status = await stream.change_voice("Serena")

    assert status == "Voice changed to Serena."
    handler.change_voice.assert_awaited_once_with("Serena")
    assert read_profile_voice_override("hype_bot", tmp_path) is None
    assert not stream._restart_requested.is_set()


@pytest.mark.asyncio
async def test_local_stream_save_voice_gives_it_to_the_active_personality(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A saved voice belongs to the personality that is speaking."""
    monkeypatch.setattr(config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", "hype_bot")
    handler = MagicMock()
    handler.change_voice = AsyncMock(return_value="Voice changed to Serena.")
    handler.get_current_voice = MagicMock(return_value="Serena")
    stream = LocalStream(handler, MagicMock(), instance_path=str(tmp_path))

    status = await stream.save_voice("Serena")

    assert status == "Voice changed to Serena."
    handler.change_voice.assert_awaited_once_with("Serena")
    assert read_profile_voice_override("hype_bot", tmp_path) == "Serena"
    assert not stream._restart_requested.is_set()


@pytest.mark.asyncio
async def test_local_stream_save_voice_gives_it_to_the_default_personality(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no personality selected, the saved voice becomes the built-in default's voice."""
    monkeypatch.setattr(config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", None)
    handler = MagicMock()
    handler.change_voice = AsyncMock(return_value="Voice changed to Serena.")
    handler.get_current_voice = MagicMock(return_value="Serena")
    stream = LocalStream(handler, MagicMock(), instance_path=str(tmp_path))

    await stream.save_voice("Serena")

    assert read_profile_voice_override(None, tmp_path) == "Serena"


def test_local_stream_persist_personality_stores_the_startup_profile(tmp_path) -> None:
    """Persisting startup settings should write the personality to start as."""
    stream = LocalStream(MagicMock(), MagicMock(), instance_path=str(tmp_path))

    stream._persist_personality("sorry_bro")

    settings_path = tmp_path / "startup_settings.json"
    assert settings_path.exists()
    assert settings_path.read_text(encoding="utf-8") == '{\n  "profile": "sorry_bro"\n}\n'
    assert stream._read_persisted_personality() == "sorry_bro"


def test_local_stream_persist_personality_clears_legacy_startup_env_overrides(tmp_path, monkeypatch) -> None:
    """Saving startup settings should remove legacy `.env` profile and voice overrides."""
    env_path = tmp_path / ".env"
    env_path.write_text(
        "HF_TOKEN=test-token\n"
        "REACHY_MINI_CUSTOM_PROFILE=mad_scientist_assistant\n"
        "REACHY_MINI_VOICE_OVERRIDE=shimmer\n",
        encoding="utf-8",
    )
    stream = LocalStream(MagicMock(), MagicMock(), instance_path=str(tmp_path))

    stream._persist_personality(None)

    env_text = env_path.read_text(encoding="utf-8")
    assert "HF_TOKEN=test-token" in env_text
    assert "REACHY_MINI_CUSTOM_PROFILE=" not in env_text
    assert "REACHY_MINI_VOICE_OVERRIDE=" not in env_text

    applied_profiles: list[str | None] = []
    monkeypatch.delenv("REACHY_MINI_CUSTOM_PROFILE", raising=False)
    monkeypatch.setattr(
        "reachy_mini_conversation_app.config.set_custom_profile",
        lambda profile: applied_profiles.append(profile),
    )

    settings = load_startup_settings_into_runtime(tmp_path)

    assert settings == StartupSettings()
    assert applied_profiles == [None]


def test_local_stream_launch_waits_for_missing_hf_target_without_starting_media(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup should wait for settings input when the Hugging Face target is missing."""
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", None)
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", None)

    media = SimpleNamespace(
        start_recording=MagicMock(),
        start_playing=MagicMock(),
    )
    robot = SimpleNamespace(media=media)
    stream = LocalStream(MagicMock(), robot, settings_app=FastAPI(), instance_path=str(tmp_path))

    init_settings_ui = MagicMock()
    monkeypatch.setattr(stream, "_init_settings_ui_if_needed", init_settings_ui)
    monkeypatch.setattr("reachy_mini_conversation_app.console.time.sleep", MagicMock(side_effect=KeyboardInterrupt))

    stream.launch()

    init_settings_ui.assert_called_once()
    media.start_recording.assert_not_called()
    media.start_playing.assert_not_called()


def _bare_stream() -> LocalStream:
    """Return a LocalStream with a no-audio robot, enough for helper-method tests."""
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    return LocalStream(MagicMock(), robot)


def test_seconds_since_activity_reads_handler() -> None:
    """seconds_since_activity is measured from the handler's last activity time."""
    stream = _bare_stream()
    stream.handler.last_activity_time = time.monotonic() - 5.0

    assert stream.seconds_since_activity() >= 5.0


def test_get_current_voice_reads_the_live_handler() -> None:
    """The voice always comes from the handler that is speaking, rebuilt or not."""
    stream = _bare_stream()
    stream.handler.get_current_voice = MagicMock(return_value="Serena")

    assert stream.get_current_voice() == "Serena"


@pytest.mark.asyncio
async def test_change_voice_reports_handler_failure() -> None:
    """A failing handler voice change is surfaced as an error string, not raised."""
    handler = MagicMock()
    handler.change_voice = AsyncMock(side_effect=RuntimeError("backend down"))
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(handler, robot)

    result = await stream.change_voice("Serena")

    assert "Failed to change voice" in result


def _audio_robot(**media_attrs: Any) -> SimpleNamespace:
    """Return a robot whose media exposes only the attributes a test drives."""
    return SimpleNamespace(media=SimpleNamespace(audio=None, backend=None, **media_attrs))


def _stop_after(stream: LocalStream, value: Any) -> Callable[[], Any]:
    """Return a side effect that stops the stream after one iteration, yielding `value`."""

    def _side_effect() -> Any:
        stream._stop_event.set()
        return value

    return _side_effect


@pytest.mark.asyncio
async def test_record_loop_forwards_unmuted_frames() -> None:
    """A recorded frame is forwarded to the handler with the input sample rate."""
    frame = np.zeros(4, dtype=np.int16)
    recorded = [frame]
    robot = _audio_robot(
        get_input_audio_samplerate=MagicMock(return_value=16000),
        get_audio_sample=lambda: recorded.pop() if recorded else None,
    )
    handler = MagicMock()
    stream = LocalStream(handler, robot)
    handler.receive = AsyncMock(side_effect=lambda _frame: stream._stop_event.set())

    await asyncio.wait_for(stream.record_loop(), timeout=2)

    handler.receive.assert_awaited_once_with((16000, frame))


def test_unmute_with_preroll_starts_in_the_past_and_says_so() -> None:
    """conversation.mic preroll_ms backdates an unmute from muted, capped, and echoes what it used."""
    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(MagicMock(), robot, settings_app=app)
    stream._init_settings_ui_if_needed()

    _rpc_call(app, "conversation.mic", {"muted": True})
    before = time.monotonic()
    assert _rpc_call(app, "conversation.mic", {"muted": False, "preroll_ms": 300})["result"] == {
        "muted": False,
        "preroll_ms": 300,
    }
    assert stream._preroll_from is not None and before - 0.3 <= stream._preroll_from <= time.monotonic() - 0.3

    # Already live: nothing to send from the past.
    stream._preroll_from = None
    assert _rpc_call(app, "conversation.mic", {"muted": False, "preroll_ms": 300})["result"]["preroll_ms"] == 0
    assert stream._preroll_from is None

    _rpc_call(app, "conversation.mic", {"muted": True})
    assert _rpc_call(app, "conversation.mic", {"muted": False, "preroll_ms": 60000})["result"]["preroll_ms"] == 2000
    _rpc_call(app, "conversation.mic", {"muted": True})
    assert stream._preroll_from is None  # a mute cancels it
    assert _rpc_call(app, "conversation.mic", {"muted": False, "preroll_ms": True})["result"]["preroll_ms"] == 0


@pytest.mark.asyncio
async def test_record_loop_sends_the_preroll_then_live_audio() -> None:
    """On an unmute with a pre-roll, buffered frames from that point on go first, in order."""
    old, early, late, live = (np.full(4, n, dtype=np.int16) for n in range(4))
    recorded = [live]
    robot = _audio_robot(
        get_input_audio_samplerate=MagicMock(return_value=16000),
        get_audio_sample=lambda: recorded.pop() if recorded else None,
    )
    handler = MagicMock()
    stream = LocalStream(handler, robot)
    received: list[Any] = []

    async def receive(frame: Any) -> None:
        received.append(frame)
        if frame[1] is live:
            stream._stop_event.set()

    handler.receive = AsyncMock(side_effect=receive)
    now = time.monotonic()
    stream._muted_audio.extend([(now - 3, (16000, old)), (now - 1, (16000, early)), (now - 0.5, (16000, late))])
    stream._preroll_from = now - 1.2

    await asyncio.wait_for(stream.record_loop(), timeout=2)

    assert [f[1] for f in received] == [early, late, live]
    assert not stream._muted_audio and stream._preroll_from is None


@pytest.mark.asyncio
async def test_record_loop_skips_frames_while_muted() -> None:
    """No frames are forwarded while the mic is muted."""
    robot = _audio_robot(get_input_audio_samplerate=MagicMock(return_value=16000), get_audio_sample=MagicMock())
    handler = MagicMock()
    handler.receive = AsyncMock()
    stream = LocalStream(handler, robot)
    stream._mic_muted = True
    robot.media.get_audio_sample.side_effect = _stop_after(stream, np.zeros(4, dtype=np.int16))

    await stream.record_loop()

    handler.receive.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("muted", [False, True])
async def test_record_loop_drops_frames_while_a_nap_move_holds_the_mic(muted: bool) -> None:
    """The sleep or wake sound is neither sent nor kept for a pre-roll; once it ends, the mic is as the user left it."""
    held, live = np.ones(4, dtype=np.int16), np.full(4, 2, dtype=np.int16)

    class Nap:
        """Holds the mic for the first two frames the record loop looks at (the reader runs ahead of it)."""

        napping = False
        rested_since = None
        checks = 0

        @property
        def mic_held(self) -> bool:
            self.checks += 1
            if self.checks == 3 and muted:
                stream._stop_event.set()
            return self.checks <= 2

    nap = Nap()
    recorded = [live, held, held]

    def sample() -> Any:
        return recorded.pop() if recorded else None

    robot = _audio_robot(get_input_audio_samplerate=MagicMock(return_value=16000), get_audio_sample=sample)
    handler = MagicMock()
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), nap=nap)
    stream = LocalStream(handler, robot, tool_deps=deps)
    stream._mic_muted = muted
    handler.receive = AsyncMock(side_effect=lambda _frame: stream._stop_event.set())

    await asyncio.wait_for(stream.record_loop(), timeout=2)

    if muted:
        handler.receive.assert_not_awaited()
        assert [frame for _, (_, frame) in stream._muted_audio] == [live]  # only audio after the hold
    else:
        handler.receive.assert_awaited_once()
        rate, frame = handler.receive.await_args.args[0]
        assert rate == 16000 and frame is live
    assert stream._mic_muted is muted


def test_an_rpc_mute_or_unmute_during_a_nap_move_wins() -> None:
    """The move's hold is its own gate: a wakeword service's mute or unmute meanwhile is what stays."""
    from reachy_mini_conversation_app.napping import NapController

    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    nap = NapController(MagicMock(), MagicMock())
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), nap=nap)
    stream = LocalStream(MagicMock(), robot, settings_app=app, tool_deps=deps)
    stream._init_settings_ui_if_needed()

    with nap._holding_mic(0.0):
        assert nap.mic_held
        _rpc_call(app, "conversation.mic", {"muted": True})
    nap._mic_held_until = 0.0  # the tail is over
    assert not nap.mic_held and stream._mic_muted is True

    with nap._holding_mic(0.0):
        _rpc_call(app, "conversation.mic", {"muted": False})
    nap._mic_held_until = 0.0
    assert not nap.mic_held and stream._mic_muted is False


class _RestingNap:
    """A nap at rest since ``rested_since``; ``mic_held`` while its sound plays."""

    def __init__(self) -> None:
        self.napping = True
        self.mic_held = False
        self.rested_since: float | None = None

    def settle(self) -> None:
        self.rested_since = time.monotonic()
        time.sleep(0.002)  # what follows is after the settle on any clock resolution

    def wake(self) -> None:
        self.napping = False
        self.rested_since = None


def _gated_stream(rpc_client: bool = True) -> tuple[LocalStream, FastAPI, _RestingNap]:
    """Return a stream with a resting nap stub, its handler's receive recorded, and its /rpc app."""
    app = FastAPI()
    nap = _RestingNap()
    handler = MagicMock()
    handler.receive = AsyncMock()
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), nap=nap)
    stream = LocalStream(handler, _audio_robot(), settings_app=app, tool_deps=deps)
    stream._init_settings_ui_if_needed()
    stream._emit_level = MagicMock()  # type: ignore[method-assign]  # no /rpc listener on this loop
    if rpc_client:
        # A wakeword turn: unmuted on the wakeword, before the nap was asked for.
        _rpc_call(app, "conversation.mic", {"muted": True})
        _rpc_call(app, "conversation.mic", {"muted": False})
    return stream, app, nap


async def _speak(stream: LocalStream, value: int = 1) -> np.ndarray:
    frame = np.full(4, value, dtype=np.int16)
    await stream._route_mic_frame(time.monotonic(), (16000, frame))
    return frame


@pytest.mark.asyncio
async def test_room_talk_during_a_nap_is_not_sent_while_a_wakeword_service_runs_the_mic() -> None:
    """The wakeword turn (or open-mic window) left open when the nap settled is gated: nothing reaches the server."""
    stream, _app, nap = _gated_stream()
    await _speak(stream)
    assert stream.handler.receive.await_count == 1  # going down: still the open turn

    nap.settle()
    assert stream.nap_gate
    for _ in range(3):
        await _speak(stream)  # "Yes, it is." to someone else

    assert stream.handler.receive.await_count == 1
    assert stream._mic_muted is False  # the user's (the service's) mute is left as it is


@pytest.mark.asyncio
async def test_a_fresh_unmute_after_the_nap_settled_sends_its_preroll_and_the_request() -> None:
    """The wakeword's unmute opens the gate: its pre-roll and the speech after it form the waking turn."""
    stream, app, nap = _gated_stream()
    nap.settle()
    _rpc_call(app, "conversation.mic", {"muted": True})  # the open-mic window timed out
    before = await _speak(stream, 1)  # the wakeword, heard while muted
    assert stream.nap_gate

    reply = _rpc_call(app, "conversation.mic", {"muted": False, "preroll_ms": 500})
    request = await _speak(stream, 2)

    assert reply["result"]["muted"] is False and not stream.nap_gate
    sent = [call.args[0][1] for call in stream.handler.receive.await_args_list]
    assert [frame.tolist() for frame in sent] == [before.tolist(), request.tolist()]


@pytest.mark.asyncio
async def test_a_wakeword_during_a_gated_open_turn_sends_its_preroll_and_opens_the_gate() -> None:
    """Unmuted but gated: the service's repeated unmute reaches back to the wakeword; older room talk stays out."""
    stream, app, nap = _gated_stream()
    nap.settle()
    await _speak(stream, 1)  # room talk, gated
    time.sleep(0.3)
    wakeword = await _speak(stream, 2)
    assert stream.nap_gate

    reply = _rpc_call(app, "conversation.mic", {"muted": False, "preroll_ms": 150})
    request = await _speak(stream, 3)

    assert reply["result"]["preroll_ms"] == 150 and not stream.nap_gate
    sent = [call.args[0][1].tolist() for call in stream.handler.receive.await_args_list]
    assert sent == [wakeword.tolist(), request.tolist()]


@pytest.mark.asyncio
async def test_a_repeated_unmute_while_open_and_ungated_sends_nothing_twice() -> None:
    """Everything was already sent: a pre-roll there would send it again."""
    stream, app, _nap = _gated_stream()  # unmuted, and no nap at rest: no gate
    first = await _speak(stream, 1)

    reply = _rpc_call(app, "conversation.mic", {"muted": False, "preroll_ms": 500})
    second = await _speak(stream, 2)

    assert reply["result"]["preroll_ms"] == 0
    sent = [call.args[0][1].tolist() for call in stream.handler.receive.await_args_list]
    assert sent == [first.tolist(), second.tolist()]


@pytest.mark.asyncio
async def test_an_unmute_while_the_nap_sound_holds_the_mic_does_not_open_the_gate() -> None:
    """The sleep sound set off the wakeword: that unmute, still open once the sound ends, does not count."""
    stream, app, nap = _gated_stream()
    _rpc_call(app, "conversation.mic", {"muted": True})
    nap.settle()
    nap.mic_held = True  # the sleep sound's tail
    _rpc_call(app, "conversation.mic", {"muted": False, "preroll_ms": 500})
    nap.mic_held = False

    await _speak(stream)

    assert stream.nap_gate and stream._mic_muted is False
    stream.handler.receive.assert_not_awaited()

    _rpc_call(app, "conversation.mic", {"muted": True})  # "no speech after wakeword"
    _rpc_call(app, "conversation.mic", {"muted": False})  # the real wakeword
    assert not stream.nap_gate


@pytest.mark.asyncio
async def test_an_unmute_during_a_chime_while_awake_still_opens_the_mic(caplog: pytest.LogCaptureFixture) -> None:
    """An alarm ringing: its chime holds the mic, but awake there is no gate; speech after the chime goes through."""
    stream, app, nap = _gated_stream()
    nap.wake()  # got up for the alarm
    _rpc_call(app, "conversation.mic", {"muted": True})
    nap.mic_held = True  # the chime plays
    with caplog.at_level(logging.INFO, logger="reachy_mini_conversation_app.console"):
        _rpc_call(app, "conversation.mic", {"muted": False})  # the wakeword, to say stop
    assert "the mic opens once the sound ends" in caplog.text and "nap gate stays shut" not in caplog.text
    await _speak(stream, 1)  # dropped: the chime would be heard as the user
    nap.mic_held = False

    stop = await _speak(stream, 2)

    assert not stream.nap_gate and stream._mic_muted is False
    sent = [call.args[0][1].tolist() for call in stream.handler.receive.await_args_list]
    assert sent == [stop.tolist()]


@pytest.mark.asyncio
async def test_without_an_rpc_mic_client_any_speech_still_reaches_a_resting_robot() -> None:
    """The laptop: nobody runs the mic over /rpc, so no gate, and the user's turn wakes the robot as before."""
    stream, _app, nap = _gated_stream(rpc_client=False)
    nap.settle()

    await _speak(stream)

    assert not stream.nap_gate
    stream.handler.receive.assert_awaited_once()


def test_the_nap_gate_opens_when_the_nap_ends_or_the_app_shuts_down() -> None:
    """A wake (typed turn, wake_up, a moving tool) or the app stopping clears it; the next nap shuts it again."""
    from body_rig import FakeRobot

    from reachy_mini_conversation_app.moves import MovementManager
    from reachy_mini_conversation_app.napping import NapController

    app = FastAPI()
    robot = FakeRobot(0.0)
    manager = MovementManager(robot)  # type: ignore[arg-type]
    manager.start()
    nap = NapController(robot, manager)  # type: ignore[arg-type]
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=manager, nap=nap)
    stream = LocalStream(MagicMock(), _audio_robot(), settings_app=app, tool_deps=deps)
    stream._init_settings_ui_if_needed()
    _rpc_call(app, "conversation.mic", {"muted": False})
    try:
        nap.nap()
        assert stream.nap_gate
        nap.wake()
        assert not stream.nap_gate
        nap.nap()
        assert stream.nap_gate
        nap.close()
        assert not stream.nap_gate
    finally:
        manager.stop(reset_to_neutral=False)


@pytest.mark.asyncio
async def test_record_loop_skips_missing_frames() -> None:
    """A None frame from the recorder is not forwarded."""
    robot = _audio_robot(get_input_audio_samplerate=MagicMock(return_value=16000), get_audio_sample=MagicMock())
    handler = MagicMock()
    handler.receive = AsyncMock()
    stream = LocalStream(handler, robot)
    robot.media.get_audio_sample.side_effect = _stop_after(stream, None)

    await stream.record_loop()

    handler.receive.assert_not_awaited()


@pytest.mark.asyncio
async def test_play_loop_logs_text_outputs() -> None:
    """Text outputs are logged, not pushed to the speaker."""
    robot = _audio_robot(push_audio_sample=MagicMock())
    handler = MagicMock()
    stream = LocalStream(handler, robot)
    output = AdditionalOutputs({"role": "assistant", "content": "hi"})
    handler.emit = AsyncMock(side_effect=_stop_after(stream, output))

    await stream.play_loop()

    robot.media.push_audio_sample.assert_not_called()


@pytest.mark.asyncio
async def test_play_loop_pushes_mono_audio_as_float32() -> None:
    """A mono int16 frame is pushed to the speaker as float32."""
    robot = _audio_robot(push_audio_sample=MagicMock())
    handler = MagicMock()
    handler.playback_ready = asyncio.Event()
    handler.playback_ready.set()
    stream = LocalStream(handler, robot)
    handler.paced_playback = False
    handler.playback_pending_frames = 1
    handler.playback_frame_epochs = {}
    handler.emit = AsyncMock(side_effect=_stop_after(stream, (24000, np.zeros(2400, dtype=np.int16))))

    started = time.monotonic()
    await stream.play_loop()

    robot.media.push_audio_sample.assert_called_once()
    pushed = robot.media.push_audio_sample.call_args.args[0]
    assert pushed.ndim == 1
    assert pushed.dtype == np.float32
    # Without pacing the SDK still needs the frame's duration to play it: a pending sleep waits on this.
    assert handler.playback_pending_frames == 0
    assert handler.playback_until >= started + 0.1


@pytest.mark.asyncio
async def test_play_loop_downmixes_stereo_before_pushing() -> None:
    """A stereo frame is reduced to a single mono channel before playback."""
    robot = _audio_robot(push_audio_sample=MagicMock())
    handler = MagicMock()
    handler.playback_ready = asyncio.Event()
    handler.playback_ready.set()
    stream = LocalStream(handler, robot)
    stereo = np.zeros((4, 2), dtype=np.int16)
    handler.playback_frame_epochs = {}
    handler.paced_playback = False
    handler.playback_pending_frames = 1
    handler.emit = AsyncMock(side_effect=_stop_after(stream, (24000, stereo)))

    await stream.play_loop()

    pushed = robot.media.push_audio_sample.call_args.args[0]
    assert pushed.ndim == 1


@pytest.mark.asyncio
async def test_play_loop_skips_empty_audio() -> None:
    """An empty audio frame is skipped, not pushed."""
    robot = _audio_robot(push_audio_sample=MagicMock())
    handler = MagicMock()
    stream = LocalStream(handler, robot)
    handler.playback_frame_epochs = {}
    handler.playback_pending_frames = 1
    handler.emit = AsyncMock(side_effect=_stop_after(stream, (24000, np.array([], dtype=np.int16))))

    await stream.play_loop()

    robot.media.push_audio_sample.assert_not_called()


def test_close_without_running_loop_stops_media() -> None:
    """Closing without a running loop stops the media pipelines and sets the stop event."""
    robot = _audio_robot(stop_recording=MagicMock(), stop_playing=MagicMock())
    stream = LocalStream(MagicMock(), robot)
    stream._asyncio_loop = None

    stream.close()

    robot.media.stop_recording.assert_called_once()
    robot.media.stop_playing.assert_called_once()
    assert stream._stop_event.is_set()


def test_drain_output_queue_empties_in_place() -> None:
    """The output queue is drained without being replaced."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    queue.put_nowait((16000, np.zeros(512, dtype=np.int16)))
    queue.put_nowait((16000, np.zeros(512, dtype=np.int16)))
    handler = MagicMock()
    handler.output_queue = queue
    stream = LocalStream(handler, _audio_robot())

    stream._drain_output_queue()

    assert stream.handler.output_queue is queue
    assert queue.empty()


def test_drain_output_queue_tolerates_missing_queue() -> None:
    """Draining is a no-op when the handler has no output queue."""
    handler = MagicMock()
    handler.output_queue = None
    stream = LocalStream(handler, _audio_robot())

    stream._drain_output_queue()  # must not raise


def _rpc_robot() -> SimpleNamespace:
    """Return a robot mock whose audio pipeline supports clear_audio_queue()."""
    audio = SimpleNamespace(clear_player=MagicMock())
    return SimpleNamespace(media=SimpleNamespace(audio=audio))


def test_rpc_status_and_mic_over_websocket() -> None:
    """conversation.status/mic are reachable over the /rpc JSON-RPC WebSocket."""
    app = FastAPI()
    stream = LocalStream(MagicMock(), _rpc_robot(), settings_app=app)
    stream._init_settings_ui_if_needed()
    client = TestClient(app)
    with client.websocket_connect("/rpc") as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "1", "method": "conversation.status"})
        resp = ws.receive_json()
        assert resp["id"] == "1"
        assert "result" in resp

        ws.send_json({"jsonrpc": "2.0", "id": "2", "method": "conversation.mic", "params": {"muted": True}})
        resp = ws.receive_json()
        assert resp["result"] == {"muted": True}
    assert stream._mic_muted is True


@pytest.fixture
def stream_loop() -> Iterator[asyncio.AbstractEventLoop]:
    """Run an event loop in its own thread, like the stream loop in launch()."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, name="stream-loop", daemon=True)
    thread.start()
    try:
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()


def test_rpc_interrupt_broadcasts_turn_listening(stream_loop: asyncio.AbstractEventLoop) -> None:
    """conversation.interrupt cancels the response and pushes a turn:listening event."""
    handler = MagicMock()
    handler.output_queue = asyncio.Queue()
    handler._is_connected.return_value = True
    handler.interrupt = AsyncMock()
    app = FastAPI()
    stream = LocalStream(handler, _rpc_robot(), settings_app=app)
    stream._asyncio_loop = stream_loop  # type: ignore[assignment]
    stream._init_settings_ui_if_needed()
    with TestClient(app).websocket_connect("/rpc") as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "1", "method": "conversation.interrupt"})
        msgs = [ws.receive_json(), ws.receive_json()]
    results = [m for m in msgs if "result" in m]
    notes = [m for m in msgs if m.get("method") == "conversation.turn"]
    assert results and results[0]["result"] == {"ok": True}
    assert notes and notes[0]["params"] == {"state": "listening", "reason": "interrupted"}
    handler.interrupt.assert_awaited_once()


def test_rpc_say_and_interrupt_run_on_the_stream_loop(stream_loop: asyncio.AbstractEventLoop) -> None:
    """The realtime socket belongs to the stream loop: /rpc must not touch it from its own thread."""
    calls: list[tuple[str, asyncio.AbstractEventLoop]] = []

    async def interrupt() -> None:
        calls.append(("interrupt", asyncio.get_running_loop()))

    async def say(text: str) -> None:
        calls.append((f"say:{text}", asyncio.get_running_loop()))

    handler = MagicMock()
    handler._is_connected.return_value = True
    handler.interrupt = interrupt
    handler.say = say
    app = FastAPI()
    stream = LocalStream(handler, _rpc_robot(), settings_app=app)
    stream._asyncio_loop = stream_loop  # type: ignore[assignment]
    stream._init_settings_ui_if_needed()
    with TestClient(app).websocket_connect("/rpc") as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "1", "method": "conversation.say", "params": {"text": "hi"}})
        assert ws.receive_json()["result"] == {"ok": True}
        ws.send_json({"jsonrpc": "2.0", "id": "2", "method": "conversation.interrupt"})
        msgs = [ws.receive_json(), ws.receive_json()]
    assert any(m.get("result") == {"ok": True} for m in msgs)
    assert [name for name, _ in calls] == ["interrupt", "say:hi", "interrupt"]
    assert all(loop is stream_loop for _, loop in calls)


def test_rpc_say_without_stream_loop_is_not_running() -> None:
    """Without a running stream loop there is no session to speak on."""
    handler = MagicMock()
    handler._is_connected.return_value = True
    handler.interrupt = AsyncMock()
    handler.say = AsyncMock()
    app = FastAPI()
    stream = LocalStream(handler, _rpc_robot(), settings_app=app)
    stream._init_settings_ui_if_needed()
    with TestClient(app).websocket_connect("/rpc") as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "1", "method": "conversation.say", "params": {"text": "hi"}})
        resp = ws.receive_json()
    assert resp["error"]["data"]["reason"] == "not_running"
    handler.interrupt.assert_not_awaited()
    handler.say.assert_not_awaited()


def test_refresh_instructions_runs_on_the_stream_loop(stream_loop: asyncio.AbstractEventLoop) -> None:
    """memory.* refreshes send session.update, so they must run on the stream loop too."""
    loops: list[asyncio.AbstractEventLoop] = []

    async def refresh_instructions() -> bool:
        loops.append(asyncio.get_running_loop())
        return True

    handler = MagicMock()
    handler.refresh_instructions = refresh_instructions
    stream = LocalStream(handler, _rpc_robot())
    stream._asyncio_loop = stream_loop  # type: ignore[assignment]
    assert asyncio.run(stream._refresh_instructions()) is True
    assert loops == [stream_loop]


def test_run_on_stream_loop_timeout_is_a_json_rpc_error(stream_loop: asyncio.AbstractEventLoop) -> None:
    """A stuck stream loop gives clients a 'timeout' reason, not an empty error."""
    stream = LocalStream(MagicMock(), _rpc_robot())
    stream._asyncio_loop = stream_loop  # type: ignore[assignment]
    with pytest.raises(JsonRpcError) as exc_info:
        asyncio.run(stream._run_on_stream_loop(asyncio.sleep(1), timeout=0.05))
    assert exc_info.value.reason == "timeout"


def test_rpc_say_requires_active_session() -> None:
    """conversation.say fails with not_running when no session is connected."""
    handler = MagicMock()
    handler._is_connected.return_value = False
    app = FastAPI()
    stream = LocalStream(handler, _rpc_robot(), settings_app=app)
    stream._init_settings_ui_if_needed()
    with TestClient(app).websocket_connect("/rpc") as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "1", "method": "conversation.say", "params": {"text": "hi"}})
        resp = ws.receive_json()
    assert resp["error"]["data"]["reason"] == "not_running"


def test_rpc_transcript_notification_broadcast() -> None:
    """The handler's transcript observer pushes conversation.transcript events."""
    app = FastAPI()
    stream = LocalStream(MagicMock(), _rpc_robot(), settings_app=app)
    stream._init_settings_ui_if_needed()
    with TestClient(app).websocket_connect("/rpc") as ws:
        stream._dispatch_transcript("assistant", "hello there", True)
        msg = ws.receive_json()
    assert msg["method"] == "conversation.transcript"
    assert isinstance(msg["params"].pop("seq"), int)
    assert msg["params"] == {"role": "assistant", "text": "hello there", "final": True}


def test_rpc_latency_notification_broadcast() -> None:
    """The handler's latency observer pushes conversation.latency events."""
    handler = MagicMock()
    app = FastAPI()
    stream = LocalStream(handler, _rpc_robot(), settings_app=app)
    stream._init_settings_ui_if_needed()
    latency_observer = handler.set_latency_observer.call_args.args[0]
    latency: dict[str, int | str | None] = {
        "stt_ms": 210,
        "llm_ms": 480,
        "tts_ttfa_ms": 100,
        "e2e_ms": None,
        "status": "completed",
    }
    with TestClient(app).websocket_connect("/rpc") as ws:
        latency_observer(latency)
        msg = ws.receive_json()
    assert msg["method"] == "conversation.latency"
    assert isinstance(msg["params"].pop("seq"), int)
    assert msg["params"] == latency


def test_rpc_conversation_history_replays_final_events() -> None:
    """conversation.history returns this run's final transcripts and latencies in order, without partials."""
    handler = MagicMock()
    app = FastAPI()
    stream = LocalStream(handler, _rpc_robot(), settings_app=app)
    stream._init_settings_ui_if_needed()
    transcript_observer = handler.set_transcript_observer.call_args.args[0]
    latency_observer = handler.set_latency_observer.call_args.args[0]
    # Emitted before any page connects, like the startup greeting.
    transcript_observer("assistant", "Hi, I'm Reachy!", True)
    transcript_observer("user", "Hel", False)
    transcript_observer("user", "Hello", True)
    latency_observer({"e2e_ms": 900, "status": "completed"})

    with TestClient(app).websocket_connect("/rpc") as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "1", "method": "conversation.history"})
        events = ws.receive_json()["result"]["events"]

    seqs = [event["params"].pop("seq") for event in events]
    assert seqs == sorted(set(seqs))
    assert events == [
        {
            "method": "conversation.transcript",
            "params": {"role": "assistant", "text": "Hi, I'm Reachy!", "final": True},
        },
        {"method": "conversation.transcript", "params": {"role": "user", "text": "Hello", "final": True}},
        {"method": "conversation.latency", "params": {"e2e_ms": 900, "status": "completed"}},
    ]


def test_rpc_settings_methods() -> None:
    """Personality, voice, and tool settings are reachable over /rpc."""
    app = FastAPI()
    stream = LocalStream(MagicMock(), _rpc_robot(), settings_app=app)
    stream._init_settings_ui_if_needed()
    with TestClient(app).websocket_connect("/rpc") as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "1", "method": "personalities.list"})
        r1 = ws.receive_json()
        ws.send_json({"jsonrpc": "2.0", "id": "2", "method": "voices.list"})
        r2 = ws.receive_json()
        ws.send_json({"jsonrpc": "2.0", "id": "3", "method": "tool_spaces.list"})
        r3 = ws.receive_json()
        ws.send_json({"jsonrpc": "2.0", "id": "4", "method": "profile_tools.get"})
        r4 = ws.receive_json()
    assert "choices" in r1["result"] and "current" in r1["result"]
    assert isinstance(r2["result"], list)
    assert "spaces" in r3["result"]
    assert "enabled_tools" in r4["result"]


@pytest.mark.asyncio
async def test_a_personality_applied_by_the_reader_reaches_rpc_clients() -> None:
    """An accessory swaps the personality with no client asking, so clients must be told."""

    class FakeHandler:
        def set_vad_observer(self, _observer: Any) -> None:
            pass

    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(FakeHandler(), robot, settings_app=app)
    stream._init_settings_ui_if_needed()

    with TestClient(app).websocket_connect("/rpc") as ws:
        stream.notify_personality("user_personalities/bard")
        msg = ws.receive_json()

    assert msg["method"] == "conversation.personality"
    assert msg["params"] == {"profile": "user_personalities/bard"}


@pytest.mark.asyncio
@pytest.mark.parametrize("confirm", [False, True])
async def test_paced_playback_changes_gain_and_preserves_or_discards_remaining_audio(confirm: bool) -> None:
    """Ducking is reversible; clearing invalidates a partially submitted frame."""
    handler = MagicMock()
    handler.paced_playback = True
    handler.playback_pending_frames = 1
    handler.playback_epoch = 0
    handler.playback_frame_epochs = {}
    handler.playback_gain = 1.0
    handler.playback_ready = asyncio.Event()
    handler.playback_ready.set()
    handler.output_queue = asyncio.Queue()
    frame = np.full(960, 16384, dtype=np.int16)
    handler.emit = AsyncMock(return_value=(16000, frame))
    pushed: list[np.ndarray] = []
    second_chunk = asyncio.Event()
    robot = _audio_robot()
    robot.media.audio = SimpleNamespace(clear_player=MagicMock())
    stream = LocalStream(handler, robot)

    def push(chunk: np.ndarray) -> None:
        pushed.append(chunk.copy())
        if len(pushed) == 1:
            handler.playback_gain = 0.25
        elif len(pushed) == 2:
            handler.playback_gain = 1.0
            if confirm:
                handler.playback_ready.clear()
            second_chunk.set()
        else:
            stream._stop_event.set()

    robot.media.push_audio_sample = push

    playback = asyncio.create_task(stream.play_loop())
    await asyncio.wait_for(second_chunk.wait(), timeout=1)
    if confirm:
        await stream.clear_audio_queue()
        stream._stop_event.set()
    await asyncio.wait_for(playback, timeout=1)
    assert [chunk.size for chunk in pushed] == ([320, 320] if confirm else [320, 320, 320])
    np.testing.assert_array_equal(pushed[0], 0.5)
    np.testing.assert_array_equal(pushed[1], 0.125)
    if not confirm:
        np.testing.assert_array_equal(pushed[2], 0.5)


@pytest.mark.asyncio
async def test_clear_audio_queue_keeps_transcripts_and_does_not_block_event_loop() -> None:
    """A slow SDK flush does not erase metadata or stall microphone/event processing."""
    handler = MagicMock()
    handler.output_queue = asyncio.Queue()
    transcript = AdditionalOutputs({"role": "user", "content": "hello"})
    handler.output_queue.put_nowait(transcript)
    handler.output_queue.put_nowait((16000, np.zeros(512, dtype=np.int16)))
    flush_started = threading.Event()
    release_flush = threading.Event()

    def flush() -> None:
        flush_started.set()
        assert release_flush.wait(timeout=2)

    stream = LocalStream(handler, SimpleNamespace(media=SimpleNamespace(audio=SimpleNamespace(clear_player=flush))))
    clearing = asyncio.create_task(stream.clear_audio_queue())
    try:
        await _wait_until(flush_started.is_set)
        assert not clearing.done()
        assert handler.output_queue.get_nowait() is transcript
        assert handler.output_queue.empty()
    finally:
        release_flush.set()
        await clearing


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", [False, True])
async def test_playback_waiting_during_flush_keeps_only_current_frames(stale: bool) -> None:
    """A flush during emit must reject old audio without dropping the next response's first frame."""
    handler = MagicMock()
    handler.paced_playback = False
    handler.playback_epoch = 0
    handler.playback_frame_epochs = {}
    handler.playback_ready = asyncio.Event()
    handler.output_queue = asyncio.Queue()
    frame = np.ones(320, dtype=np.int16)
    waiting = asyncio.Event()
    release = asyncio.Event()
    robot = _audio_robot(push_audio_sample=MagicMock())
    stream = LocalStream(handler, robot)

    async def emit() -> tuple[int, np.ndarray]:
        waiting.set()
        await release.wait()
        handler.playback_frame_epochs[id(frame)] = 0 if stale else handler.playback_epoch
        stream._stop_event.set()
        return 16000, frame

    handler.emit = emit
    playback = asyncio.create_task(stream.play_loop())
    await asyncio.wait_for(waiting.wait(), timeout=1)
    await stream.clear_audio_queue()
    release.set()
    await asyncio.wait_for(playback, timeout=1)
    assert robot.media.push_audio_sample.call_count == (0 if stale else 1)


@pytest.mark.asyncio
async def test_unpaced_playback_waits_for_flush_to_finish() -> None:
    """Without pacing, a frame of the new epoch is not pushed while the SDK flush is running."""
    flushing = threading.Event()
    release = threading.Event()

    def clear_player() -> None:
        flushing.set()
        assert release.wait(timeout=2)

    pushed: list[np.ndarray] = []
    robot = _audio_robot(push_audio_sample=pushed.append)
    robot.media.audio = SimpleNamespace(clear_player=clear_player)
    handler = MagicMock()
    handler.paced_playback = False
    handler.playback_epoch = 0
    handler.playback_frame_epochs = {}
    handler.playback_ready = asyncio.Event()
    handler.playback_ready.set()
    handler.output_queue = asyncio.Queue()
    stream = LocalStream(handler, robot)
    flush = asyncio.create_task(stream.clear_audio_queue())
    assert await asyncio.to_thread(flushing.wait, 1)

    async def emit() -> tuple[int, np.ndarray]:
        stream._stop_event.set()
        return 16000, np.ones(320, dtype=np.int16)

    handler.emit = emit
    playback = asyncio.create_task(stream.play_loop())
    await asyncio.sleep(0.05)
    assert not pushed
    release.set()
    await asyncio.wait_for(asyncio.gather(flush, playback), timeout=2)
    assert len(pushed) == 1


@pytest.mark.asyncio
async def test_paced_playback_keeps_one_schedule_across_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow emit between frames is absorbed by the lead instead of pushing later chunks past their slot."""
    clock = [100.0]

    async def fake_sleep(delay: float) -> None:
        clock[0] += max(0.0, delay)

    monkeypatch.setattr(console_mod, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 123.0))
    monkeypatch.setattr(console_mod.asyncio, "sleep", fake_sleep)
    handler = MagicMock()
    handler.paced_playback = True
    handler.playback_pending_frames = 2
    handler.playback_epoch = 0
    handler.playback_frame_epochs = {}
    handler.playback_gain = 1.0
    handler.playback_ready = asyncio.Event()
    handler.playback_ready.set()
    frames = [(16000, np.ones(3200, dtype=np.int16)) for _ in range(2)]
    push_times: list[float] = []
    robot = _audio_robot(push_audio_sample=lambda _chunk: push_times.append(clock[0]))
    stream = LocalStream(handler, robot)

    async def emit() -> tuple[int, np.ndarray]:
        if not frames:
            stream._stop_event.set()
            return 16000, np.zeros(0, dtype=np.int16)
        if len(frames) == 1:
            clock[0] += 0.05  # slow delta between the two frames
        return frames.pop(0)

    handler.emit = emit
    await stream.play_loop()

    assert len(push_times) == 20
    assert all(pushed <= 100.0 + 0.02 * slot for slot, pushed in enumerate(push_times))
    assert stream._playback_clock == pytest.approx(100.4)


@pytest.mark.asyncio
async def test_paced_playback_continues_while_microphone_read_blocks() -> None:
    """Waiting for the next SDK microphone buffer cannot stall scheduled playback chunks."""
    handler = MagicMock()
    handler.paced_playback = True
    handler.playback_pending_frames = 1
    handler.playback_epoch = 0
    handler.playback_frame_epochs = {}
    handler.playback_gain = 1.0
    handler.playback_ready = asyncio.Event()
    handler.playback_ready.set()
    handler.receive = AsyncMock()
    handler.emit = AsyncMock(return_value=(16000, np.ones(960, dtype=np.int16)))
    read_started = threading.Event()
    release_read = threading.Event()

    def read_microphone() -> None:
        read_started.set()
        assert release_read.wait(timeout=2)

    pushed: list[np.ndarray] = []
    robot = _audio_robot(get_input_audio_samplerate=lambda: 16000, get_audio_sample=read_microphone)
    stream = LocalStream(handler, robot)

    def push(chunk: np.ndarray) -> None:
        pushed.append(chunk)
        if len(pushed) == 3:
            stream._stop_event.set()

    robot.media.push_audio_sample = push
    recording = asyncio.create_task(stream.record_loop())
    playback: asyncio.Task[None] | None = None
    try:
        await _wait_until(read_started.is_set)
        playback = asyncio.create_task(stream.play_loop())
        await asyncio.wait_for(playback, timeout=1)
        assert not recording.done()
        assert [chunk.size for chunk in pushed] == [320, 320, 320]
    finally:
        release_read.set()
        stream._stop_event.set()
        await recording
        if playback is not None:
            await playback


def test_rpc_vad_notification_broadcast() -> None:
    """Local VAD diagnostics reach browser clients through the handler observer."""
    handler = MagicMock()
    app = FastAPI()
    stream = LocalStream(handler, _rpc_robot(), settings_app=app)
    stream._init_settings_ui_if_needed()
    status = {
        "timestamp": 123.0,
        "available": True,
        "probability": 0.8,
        "local_speech": True,
        "server_speech": False,
        "listening": True,
        "barge_in_candidate": True,
        "playback_gain": 0.25,
    }
    observer = handler.set_vad_observer.call_args.args[0]
    with TestClient(app).websocket_connect("/rpc") as ws:
        observer(status)
        notification = ws.receive_json()
    assert notification["method"] == "conversation.vad"
    assert notification["params"] == status


def test_unchanged_speech_setting_keeps_the_conversation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Saving the current speech switch does not reconnect the conversation."""
    monkeypatch.setattr(config, "LOCAL_VAD_ENABLED", True)
    app = FastAPI()
    stream = LocalStream(
        MagicMock(), _rpc_robot(), settings_app=app, instance_path=tmp_path, handler_factory=lambda: MagicMock()
    )
    stream._init_settings_ui_if_needed()
    assert _rpc_call(app, "speech.config", {"local_vad_enabled": True})["result"]["local_vad_enabled"] is True
    assert not stream._restart_requested.is_set()


@pytest.mark.parametrize("local_vad", [False, True])
@pytest.mark.parametrize("barge_in", [False, True])
def test_saved_speech_switches_reconnect_and_control_new_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_vad: bool, barge_in: bool
) -> None:
    """Both saved switches reconnect the conversation, survive reload and gate barge-in on the new handler."""
    monkeypatch.setattr(config, "LOCAL_VAD_ENABLED", not local_vad)
    monkeypatch.setattr(config, "LOCAL_BARGE_IN_ENABLED", not barge_in)
    app = FastAPI()
    stream = LocalStream(
        MagicMock(), _rpc_robot(), settings_app=app, instance_path=tmp_path, handler_factory=lambda: MagicMock()
    )
    stream._init_settings_ui_if_needed()
    result = _rpc_call(app, "speech.config", {"local_vad_enabled": local_vad, "local_barge_in_enabled": barge_in})[
        "result"
    ]
    assert result["local_vad_enabled"] is local_vad and result["local_barge_in_enabled"] is barge_in
    assert not result["requires_restart"]
    assert stream._restart_requested.is_set()
    assert _rpc_call(app, "conversation.status")["result"]["local_vad_enabled"] is local_vad
    config.LOCAL_VAD_ENABLED = not local_vad
    config.LOCAL_BARGE_IN_ENABLED = not barge_in
    console_mod.load_settings_into_runtime(tmp_path)
    assert config.LOCAL_VAD_ENABLED is local_vad
    assert config.LOCAL_BARGE_IN_ENABLED is barge_in
    handler = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    assert handler.paced_playback is (local_vad and barge_in)


@pytest.mark.parametrize("enabled", [False, True])
def test_gesture_switch_applies_live_and_survives_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    """Switching gestures saves the choice and applies it without reconnecting the conversation."""
    monkeypatch.setattr(config, "GESTURES_ENABLED", not enabled)
    app = FastAPI()
    stream = LocalStream(MagicMock(), _rpc_robot(), settings_app=app, instance_path=tmp_path)
    stream._init_settings_ui_if_needed()

    assert _rpc_call(app, "gestures.set_enabled", {"enabled": enabled})["result"] == {"enabled": enabled}

    assert config.GESTURES_ENABLED is enabled
    assert not stream._restart_requested.is_set()
    assert _rpc_call(app, "conversation.status")["result"]["gestures_enabled"] is enabled
    config.GESTURES_ENABLED = not enabled
    console_mod.load_settings_into_runtime(tmp_path)
    assert config.GESTURES_ENABLED is enabled


@pytest.mark.parametrize("level", ["when_necessary", "every_sentence"])
def test_gestures_level_applies_live_and_survives_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    """The expressiveness control saves the level and applies it without reconnecting."""
    monkeypatch.setattr(config, "GESTURES_LEVEL", "when_sure")
    app = FastAPI()
    stream = LocalStream(MagicMock(), _rpc_robot(), settings_app=app, instance_path=tmp_path)
    stream._init_settings_ui_if_needed()

    assert _rpc_call(app, "gestures.set_level", {"level": level})["result"] == {"level": level}

    assert config.GESTURES_LEVEL == level
    assert not stream._restart_requested.is_set()
    assert _rpc_call(app, "conversation.status")["result"]["gestures_level"] == level
    config.GESTURES_LEVEL = "when_sure"
    console_mod.load_settings_into_runtime(tmp_path)
    assert config.GESTURES_LEVEL == level


@pytest.mark.parametrize("invalid", ["always", 0.4, None])
def test_invalid_gestures_level_saves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: object
) -> None:
    """Anything but one of the four levels is refused."""
    monkeypatch.setattr(config, "GESTURES_LEVEL", "when_sure")
    app = FastAPI()
    stream = LocalStream(MagicMock(), _rpc_robot(), settings_app=app, instance_path=tmp_path)
    stream._init_settings_ui_if_needed()

    error = _rpc_call(app, "gestures.set_level", {"level": invalid})["error"]

    assert error["data"]["reason"] == "invalid_params"
    assert config.GESTURES_LEVEL == "when_sure"
    assert read_settings(tmp_path).gestures_level is None


@pytest.mark.parametrize("invalid", ["true", 1, None])
def test_invalid_gesture_switch_saves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: object
) -> None:
    """A malformed value is refused instead of being read as on or off."""
    monkeypatch.setattr(config, "GESTURES_ENABLED", False)
    app = FastAPI()
    stream = LocalStream(MagicMock(), _rpc_robot(), settings_app=app, instance_path=tmp_path)
    stream._init_settings_ui_if_needed()

    error = _rpc_call(app, "gestures.set_enabled", {"enabled": invalid})["error"]

    assert error["data"]["reason"] == "invalid_params"
    assert config.GESTURES_ENABLED is False
    assert read_settings(tmp_path).gestures_enabled is None


@pytest.mark.parametrize("invalid", ["false", 0, None, []])
@pytest.mark.parametrize("field", ["local_vad_enabled", "local_barge_in_enabled"])
def test_invalid_speech_switch_saves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, invalid: object
) -> None:
    """An invalid switch value leaves both preferences and the live configuration untouched."""
    monkeypatch.setattr(config, "LOCAL_VAD_ENABLED", True)
    monkeypatch.setattr(config, "LOCAL_BARGE_IN_ENABLED", True)
    app = FastAPI()
    stream = LocalStream(MagicMock(), _rpc_robot(), settings_app=app, instance_path=tmp_path)
    stream._init_settings_ui_if_needed()
    params = {"local_vad_enabled": False, "local_barge_in_enabled": False, field: invalid}
    error = _rpc_call(app, "speech.config", params)["error"]
    assert error["data"]["reason"] == "invalid_params"
    assert config.LOCAL_VAD_ENABLED and config.LOCAL_BARGE_IN_ENABLED
    assert read_settings(tmp_path).local_vad_enabled is None
    assert read_settings(tmp_path).local_barge_in_enabled is None
    assert not stream._restart_requested.is_set()


@pytest.mark.parametrize(
    "error_code, error, shown",
    [
        ("NO_BOARD", "no NFC reader board found", None),  # no add-on: the usual state
        ("LINK_ERROR", "permission denied", "permission denied"),
    ],
)
def test_nfc_status_hides_only_the_missing_board(error_code: str, error: str, shown: str | None) -> None:
    """The panel tells a missing add-on from a fault by the daemon's code, not its wording."""
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(MagicMock(), robot)
    status = {
        "enabled": True,
        "connected": False,
        "driver_available": True,
        "error": error,
        "error_code": error_code,
    }
    stream._rfid_controller = SimpleNamespace(last_status=lambda: status)  # type: ignore[assignment]
    assert stream._nfc_status()["nfc_error"] == shown


def test_finish_speaking_blocks_the_caller_until_the_handler_is_done() -> None:
    """The sleep thread waits on the stream loop, where playback state lives."""
    handler = MagicMock()
    finished = threading.Event()

    async def finish_speaking(timeout: float) -> None:
        await asyncio.sleep(0.05)
        finished.set()

    handler.finish_speaking = finish_speaking
    stream = LocalStream(handler, _audio_robot())
    stream.finish_speaking()  # no loop yet: nothing can be playing
    assert not finished.is_set()

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        stream._asyncio_loop = loop  # type: ignore[assignment]
        stream.finish_speaking()
        assert finished.is_set()
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()


# --- signals for the idle routine -----------------------------------------------------------------------------------


def _signal_stream(nap: Any = None) -> tuple[LocalStream, MagicMock, FastAPI]:
    handler = MagicMock()
    handler.last_activity_time = 100.0
    handler.last_local_speech_at = None
    handler.playback_pending_frames = 0
    handler.playback_until = 0.0
    handler.response_active.return_value = False
    handler.listening.return_value = False
    app = FastAPI()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), nap=nap)
    stream = LocalStream(handler, robot, settings_app=app, tool_deps=deps)
    stream._init_settings_ui_if_needed()
    return stream, handler, app


def test_the_last_interaction_is_activity_local_speech_or_a_fresh_unmute() -> None:
    """Activity, speech heard locally and a wakeword unmute count; not an unmute during the robot's own sound."""
    nap = MagicMock(mic_held=False, rested_since=None)
    stream, handler, app = _signal_stream(nap)
    assert stream.last_interaction_at() == 100.0
    handler.last_local_speech_at = 150.0
    assert stream.last_interaction_at() == 150.0

    nap.mic_held = True
    _rpc_call(app, "conversation.mic", {"muted": False})
    assert stream.last_interaction_at() == 150.0
    nap.mic_held = False
    before = time.monotonic()
    _rpc_call(app, "conversation.mic", {"muted": False})
    assert stream.last_interaction_at() >= before


@pytest.mark.parametrize("busy", ["playing", "pending", "response", "listening"])
def test_the_conversation_is_busy_while_speaking_responding_or_listening(busy: str) -> None:
    """Audio still playing or queued, a response under way, or the user heard: the idle routine holds off."""
    stream, handler, _app = _signal_stream()
    assert not stream.conversation_busy()
    if busy == "playing":
        handler.playback_until = time.monotonic() + 1.0
    elif busy == "pending":
        handler.playback_pending_frames = 2
    elif busy == "response":
        handler.response_active.return_value = True
    else:
        handler.listening.return_value = True
    assert stream.conversation_busy()


@pytest.fixture
def effect_stream(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[LocalStream, MagicMock, list[np.ndarray]]]:
    """Yield a stream with its loop running on a thread, a quiet conversation and half a second of sound."""
    pushed: list[np.ndarray] = []
    media = SimpleNamespace(get_output_audio_samplerate=lambda: 16000, push_audio_sample=pushed.append)
    stream, handler, _app = _signal_stream()
    stream._robot = SimpleNamespace(media=media)
    handler.playback_ready = asyncio.Event()
    handler.playback_ready.set()
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: np.full(8000, 0.5, dtype=np.float32))
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    stream._asyncio_loop = loop  # type: ignore[assignment]
    try:
        yield stream, handler, pushed
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(2.0)
        loop.close()


def _quiet_recording(path: str, rate: int) -> np.ndarray:
    """Half a second of a sound recorded quietly, peaking at 0.128 like the yawn."""
    return (0.128 * np.sin(np.linspace(0.0, 40.0 * np.pi, 8000))).astype(np.float32)


@pytest.mark.parametrize(("volume", "peak"), [(0.6, 0.54), (1.0, 0.9), (4.0, 0.9), (0.05, 0.045)])
def test_an_effect_plays_relative_to_the_voice_however_it_was_recorded(
    effect_stream: tuple[LocalStream, MagicMock, list[np.ndarray]],
    monkeypatch: pytest.MonkeyPatch,
    volume: float,
    peak: float,
) -> None:
    """A sound's peak is scaled to its volume times the voice's peak: a quiet recording is heard, never clipped."""
    stream, _handler, pushed = effect_stream
    monkeypatch.setattr(console_mod, "decode_sound_file", _quiet_recording)
    assert stream.play_effect("/sounds/yawn.ogg", volume) == pytest.approx(0.5)
    assert len(pushed) == 1
    assert pushed[0].dtype == np.float32
    assert float(np.max(np.abs(pushed[0]))) == pytest.approx(peak, rel=1e-3)
    assert float(np.max(np.abs(pushed[0]))) <= console_mod.EFFECT_VOICE_PEAK + 1e-6  # a volume above 1 is 1
    np.testing.assert_allclose(pushed[0] / peak, _quiet_recording("", 0) / 0.128, atol=2e-3)  # the same sound


def test_an_effect_at_volume_zero_or_silent_is_not_played(
    effect_stream: tuple[LocalStream, MagicMock, list[np.ndarray]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Volume 0 is silent, and a file of silence is not blown up to the voice's loudness."""
    stream, _handler, pushed = effect_stream
    assert stream.play_effect("/sounds/yawn.ogg", 0.0) == 0.0
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: np.zeros(8000, dtype=np.float32))
    assert stream.play_effect("/sounds/silence.ogg", 0.6) == 0.0
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: np.full(8000, 1e-4, dtype=np.float32))
    assert stream.play_effect("/sounds/near_silence.ogg", 0.6) == 0.0
    assert pushed == []


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_an_effect_with_a_bad_sample_is_not_played(
    effect_stream: tuple[LocalStream, MagicMock, list[np.ndarray]], monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    """A NaN or Inf sample (a broken float file) is not turned into a buffer of noise."""
    stream, _handler, pushed = effect_stream
    samples = np.full(8000, 0.1, dtype=np.float32)
    samples[100] = bad
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: samples)
    assert stream.play_effect("/sounds/broken.wav", 0.6) == 0.0
    assert pushed == []


def test_an_effect_counts_as_playback(effect_stream: tuple[LocalStream, MagicMock, list[np.ndarray]]) -> None:
    """The playback clock runs past the effect: speech queued after it, and the echo check, know it plays."""
    stream, handler, _pushed = effect_stream
    before = time.monotonic()
    stream.play_effect("/sounds/yawn.ogg", 0.3)
    assert stream._playback_clock >= before + 0.5
    assert handler.playback_until == pytest.approx(stream._playback_clock + 0.1)
    assert stream.conversation_busy()


@pytest.mark.parametrize("busy", ["speaking", "response", "listening"])
def test_no_effect_while_the_conversation_is_busy(
    effect_stream: tuple[LocalStream, MagicMock, list[np.ndarray]], busy: str
) -> None:
    """The robot speaks, a response is under way or the user is heard: the effect is not played."""
    stream, handler, pushed = effect_stream
    if busy == "speaking":
        handler.playback_until = time.monotonic() + 5.0
    elif busy == "response":
        handler.response_active.return_value = True
    else:
        handler.listening.return_value = True
    assert stream.play_effect("/sounds/yawn.ogg", 0.3) == 0.0
    assert pushed == []


def test_an_effect_given_up_on_is_never_pushed_late(
    effect_stream: tuple[LocalStream, MagicMock, list[np.ndarray]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stream loop stalls past the wait: the effect is reported unplayed, and it stays unplayed once the loop runs."""
    stream, _handler, pushed = effect_stream
    monkeypatch.setattr(console_mod, "EFFECT_PUSH_TIMEOUT_S", 0.05)
    loop = stream._asyncio_loop
    assert loop is not None
    loop.call_soon_threadsafe(time.sleep, 0.3)  # the loop is busy elsewhere
    assert stream.play_effect("/sounds/yawn.ogg", 0.3) == 0.0
    done = threading.Event()
    time.sleep(0.4)
    loop.call_soon_threadsafe(done.set)
    assert done.wait(2.0)
    assert pushed == []


def test_an_effect_that_cannot_be_decoded_is_not_played(
    effect_stream: tuple[LocalStream, MagicMock, list[np.ndarray]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decoding failed: nothing is pushed (never the file at full volume), and it plays for no time."""
    stream, _handler, pushed = effect_stream

    def fail(path: str, rate: int) -> np.ndarray:
        raise RuntimeError("no decoder")

    monkeypatch.setattr(console_mod, "decode_sound_file", fail)
    assert stream.play_effect("/sounds/yawn.ogg", 0.3) == 0.0
    assert pushed == []


@pytest.mark.parametrize("failing", ["sample rate", "push", "no loop"])
def test_an_effect_that_cannot_reach_the_speaker_is_not_played(
    effect_stream: tuple[LocalStream, MagicMock, list[np.ndarray]], failing: str
) -> None:
    """No audio (the simulator), media closing, or no stream loop: a warning and 0.0, never an exception."""
    stream, _handler, _pushed = effect_stream

    def broken(*_args: Any) -> Any:
        raise RuntimeError("audio closed")

    if failing == "sample rate":
        stream._robot.media.get_output_audio_samplerate = broken
    elif failing == "push":
        stream._robot.media.push_audio_sample = broken
    else:
        stream._asyncio_loop = None
    assert stream.play_effect("/sounds/yawn.ogg", 0.3) == 0.0


def test_timers_and_the_speech_wobble_for_the_idle_routine() -> None:
    """A running timer is reported; the wobble switches through the robot, a failure only logged."""
    timers = MagicMock()
    timers.running.return_value = True
    robot = MagicMock()
    deps = ToolDependencies(reachy_mini=robot, movement_manager=MagicMock(), timers=timers)
    stream = LocalStream(MagicMock(), robot, tool_deps=deps)
    assert stream.timers_running()
    timers.running.return_value = False
    assert not stream.timers_running()
    assert not LocalStream(MagicMock(), robot).timers_running()
    stream.set_speech_wobble(False)
    stream.set_speech_wobble(True)
    robot.disable_wobbling.assert_called_once()
    robot.enable_wobbling.assert_called_once()
    robot.enable_wobbling.side_effect = RuntimeError("gone")
    stream.set_speech_wobble(True)  # logged, not raised


@pytest.mark.asyncio
async def test_muting_the_mic_tells_the_handler_once_so_listening_cannot_stick() -> None:
    """A mute (or the nap holding the mic) stops audio reaching the handler: it hears once that the mic closed."""
    stream, app, nap = _gated_stream(rpc_client=False)
    handler = stream.handler
    await _speak(stream)
    handler.mic_closed.assert_not_called()

    _rpc_call(app, "conversation.mic", {"muted": True})  # a wakeword service closing its turn
    for _ in range(3):
        await _speak(stream)
    handler.mic_closed.assert_called_once()

    _rpc_call(app, "conversation.mic", {"muted": False})
    await _speak(stream)
    nap.mic_held = True  # the robot's own sound plays
    await _speak(stream)
    assert handler.mic_closed.call_count == 2


@pytest.mark.asyncio
async def test_the_greeting_gate_opens_a_while_after_playback_is_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every handler the stream installs waits on its gate, which opens STARTUP_GREETING_DELAY_S after playback."""
    monkeypatch.setattr(config, "STARTUP_GREETING_DELAY_S", 0.05)
    stream = LocalStream(MagicMock(), SimpleNamespace(media=SimpleNamespace(audio=None, backend=None)))
    assert stream.handler.greeting_gate is stream._greeting_gate
    stream._install_handler(MagicMock())
    assert stream.handler.greeting_gate is stream._greeting_gate

    opening = asyncio.create_task(stream._open_greeting_gate())
    await asyncio.sleep(0.01)
    assert not stream._greeting_gate.is_set()
    await asyncio.wait_for(opening, 1.0)
    assert stream._greeting_gate.is_set()


def test_a_short_effect_plays_at_once_and_in_full(
    effect_stream: tuple[LocalStream, MagicMock, list[np.ndarray]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Effects bypass the reply's jitter buffer: a 0.2 s sound is pushed whole, straight away."""
    stream, _handler, pushed = effect_stream
    blip = (0.5 * np.sin(np.linspace(0.0, 20.0 * np.pi, 3200))).astype(np.float32)
    monkeypatch.setattr(console_mod, "decode_sound_file", lambda path, rate: blip)
    started = time.monotonic()
    assert stream.play_effect("/sounds/blip.ogg", 1.0) == pytest.approx(0.2)
    assert time.monotonic() - started < 0.5
    assert len(pushed) == 1 and pushed[0].size == 3200
