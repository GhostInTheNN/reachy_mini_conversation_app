"""FACE_FOLLOWING_ENABLED=false removes face following everywhere; true (the default) changes nothing."""

import importlib
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

import reachy_mini_conversation_app.config as config_mod
from reachy_mini_conversation_app.moves import MovementManager
from reachy_mini_conversation_app.personality import available_tool_catalog
from reachy_mini_conversation_app.profile_store import write_profile
from reachy_mini_conversation_app.profile_toolsets import write_profile_tool_override
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies, _read_profile_tool_names
from reachy_mini_conversation_app.profile_tool_routes import _profile_tool_payload
from reachy_mini_conversation_app.tools.head_tracking import HeadTracking
from reachy_mini_conversation_app.tools.create_accessory_personality import _DEFAULT_TOOLS as ACCESSORY_TOOLS


TOOL = "head_tracking"


@pytest.fixture
def instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use the bundled profiles and an empty instance directory."""
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", config_mod.DEFAULT_PROFILES_DIRECTORY)
    monkeypatch.setattr(config_mod.config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", None)
    return tmp_path


def _switch(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    monkeypatch.setattr(config_mod.config, "FACE_FOLLOWING_ENABLED", enabled)


def _custom_profile(monkeypatch: pytest.MonkeyPatch, root: Path, name: str, tools: list[str]) -> None:
    write_profile(name, root / "profiles" / name, "hello", tools)
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", root / "profiles")
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", name)


def test_the_switch_defaults_to_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset, face following stays available, as upstream."""
    monkeypatch.delenv("FACE_FOLLOWING_ENABLED", raising=False)
    config_mod.refresh_runtime_config_from_env()
    assert config_mod.config.FACE_FOLLOWING_ENABLED is True
    monkeypatch.setenv("FACE_FOLLOWING_ENABLED", "false")
    config_mod.refresh_runtime_config_from_env()
    assert config_mod.config.FACE_FOLLOWING_ENABLED is False
    monkeypatch.delenv("FACE_FOLLOWING_ENABLED")
    config_mod.refresh_runtime_config_from_env()


@pytest.mark.parametrize("enabled", [True, False])
def test_the_default_profile(instance: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """The bundled default profile lists head_tracking; it is offered only while the switch is on."""
    _switch(monkeypatch, enabled)
    assert (TOOL in _read_profile_tool_names(instance)) is enabled


@pytest.mark.parametrize("enabled", [True, False])
def test_a_profile_that_lists_it(instance: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """A custom profile listing head_tracking does not bring it back."""
    _custom_profile(monkeypatch, instance, "follower", [TOOL, "dance"])
    _switch(monkeypatch, enabled)
    names = _read_profile_tool_names(instance)
    assert (TOOL in names) is enabled
    assert "dance" in names


@pytest.mark.parametrize("enabled", [True, False])
def test_a_saved_tool_list_that_lists_it(instance: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """A saved profile_toolsets.json selection (the web UI's toggles) does not bring it back."""
    _custom_profile(monkeypatch, instance, "plain", ["dance"])
    write_profile_tool_override("plain", ["dance", TOOL], instance)
    _switch(monkeypatch, enabled)
    assert (TOOL in _read_profile_tool_names(instance)) is enabled


@pytest.mark.parametrize("enabled", [True, False])
def test_an_accessory_personality(instance: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """A personality made for an accessory gets head_tracking in its tools; it is still not offered."""
    assert TOOL in ACCESSORY_TOOLS
    _custom_profile(monkeypatch, instance, "accessory", list(ACCESSORY_TOOLS))
    _switch(monkeypatch, enabled)
    assert (TOOL in _read_profile_tool_names(instance)) is enabled


@pytest.mark.parametrize("enabled", [True, False])
def test_the_registered_tools(instance: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """What the model is actually given, built from the registry."""
    _custom_profile(monkeypatch, instance, "follower", [TOOL, "dance"])
    _switch(monkeypatch, enabled)
    # Other tests reload the tool modules: use the registry module the tools are loaded against now.
    core_tools = importlib.import_module("reachy_mini_conversation_app.tools.core_tools")
    monkeypatch.setattr(core_tools, "_TOOLS_SIGNATURE", None)
    monkeypatch.setattr(core_tools, "ALL_TOOLS", {})
    core_tools.initialize_tools(instance, force=True)
    specs = [spec["name"] for spec in core_tools.get_tool_specs()]
    assert (TOOL in specs) is enabled
    assert "dance" in specs


@pytest.mark.parametrize("enabled", [True, False])
def test_the_settings_ui(instance: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """Switched off, the tool toggles neither offer it nor list it as an unavailable selection."""
    _switch(monkeypatch, enabled)
    catalog = available_tool_catalog()
    assert (TOOL in [tool["id"] for tool in catalog]) is enabled
    payload = _profile_tool_payload("default", ["default"], catalog, [TOOL, "dance"], overridden=True)
    assert (TOOL in payload["enabled_tools"]) is enabled  # type: ignore[operator]
    assert TOOL not in payload["unavailable_enabled_tools"]  # type: ignore[operator]


def _manager() -> tuple[MovementManager, MagicMock]:
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.get_current_joint_positions.return_value = ([0.0] * 7, [0.0, 0.0])
    return MovementManager(robot), robot


@pytest.mark.parametrize("enabled", [True, False])
def test_the_movement_manager(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """Switched off, starting face following is refused on every path; stopping stays harmless."""
    _switch(monkeypatch, enabled)
    manager, robot = _manager()
    manager.set_head_tracking(True)
    assert (manager._command_queue.qsize() == 1) is enabled
    manager._poll_signals(0.0)
    manager._set_head_tracking_now(True)
    weights = [call.kwargs.get("weight", 1.0) for call in robot.start_head_tracking.call_args_list]
    assert (any(weight > 0.0 for weight in weights)) is enabled
    assert manager.head_tracking_enabled is enabled

    manager.set_head_tracking(False)
    manager._poll_signals(0.0)
    manager.set_speaking(True)
    manager.set_speaking(False)
    manager._poll_signals(0.0)
    assert not manager.head_tracking_enabled
    if not enabled:
        assert all(call.kwargs.get("weight", 1.0) == 0.0 for call in robot.start_head_tracking.call_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_the_tool_itself(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """If it is somehow called anyway, the tool refuses to start following."""
    _switch(monkeypatch, enabled)
    manager = MagicMock()
    result = await HeadTracking()(ToolDependencies(reachy_mini=MagicMock(), movement_manager=manager), enabled=True)
    assert manager.set_head_tracking.called is enabled
    assert ("switched off" in result["status"]) is not enabled
