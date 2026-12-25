from __future__ import annotations
from typing import Any

import pytest

import reachy_mini_conversation_app.idle_policy as idle_policy_mod
from reachy_mini_conversation_app.tools.move_head import MoveHead
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies
from reachy_mini_conversation_app.tools.idle_do_nothing import IdleDoNothing


class FakeIdleTool(Tool):
    """Tool with an idle tool name but not the idle tool class."""

    _auto_register = False
    name = "idle_do_nothing"
    description = "Fake idle tool with the same public name."
    parameters_schema: dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Return a fake result."""
        return {"status": "fake"}


def test_choose_idle_tool_call_uses_registered_name_for_matching_class() -> None:
    """A matching idle class should use the registered tool instance name."""
    tool = IdleDoNothing()
    tool.name = "profile_idle_do_nothing"

    selected = idle_policy_mod.choose_idle_tool_call(
        ["profile_idle_do_nothing"],
        tool_registry={"profile_idle_do_nothing": tool},
    )

    assert selected == ("profile_idle_do_nothing", {"reason": "random idle policy selected stillness"})


def test_choose_idle_tool_call_rejects_same_name_with_unmatched_class() -> None:
    """A matching public name alone should not make a tool eligible."""
    selected = idle_policy_mod.choose_idle_tool_call(
        ["idle_do_nothing"],
        tool_registry={"idle_do_nothing": FakeIdleTool()},
    )

    assert selected is None


def test_choose_idle_tool_call_keeps_args_with_weighted_candidate(monkeypatch) -> None:
    """Argument generation should stay attached to the weighted candidate."""
    monkeypatch.setattr(idle_policy_mod.random, "choice", lambda _choices: "right")

    selected = idle_policy_mod.choose_idle_tool_call(
        ["move_head"],
        tool_registry={"move_head": MoveHead()},
    )

    assert selected == ("move_head", {"direction": "right"})


@pytest.mark.asyncio
async def test_idle_does_not_look_around_while_following_a_face(monkeypatch) -> None:
    """move_head stops face following, so the idle policy leaves it out while following is on."""
    import asyncio
    from types import SimpleNamespace

    offered: list[list[str]] = []

    def choose(names: Any) -> None:
        offered.append(list(names))
        return None

    monkeypatch.setattr(idle_policy_mod, "choose_idle_tool_call", choose)
    for following in (True, False):
        deps = SimpleNamespace(movement_manager=SimpleNamespace(head_tracking_enabled=following))
        await idle_policy_mod.start_idle_tool_call(
            deps=deps,  # type: ignore[arg-type]
            tool_manager=None,  # type: ignore[arg-type]
            output_queue=asyncio.Queue(),
            available_tool_names=["move_head", "idle_do_nothing"],
            idle_duration=10.0,
        )
    assert offered == [["idle_do_nothing"], ["move_head", "idle_do_nothing"]]
