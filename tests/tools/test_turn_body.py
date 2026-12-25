from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from body_rig import Rig, FakeRobot

from reachy_mini_conversation_app.moves import MAX_WORLD_HEAD_YAW, MAX_RELATIVE_HEAD_YAW
from reachy_mini_conversation_app.tools.turn_body import TURN_LIMIT_DEG, TurnBody
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


def _rig(home_deg: float = 0.0) -> Rig:
    return Rig(FakeRobot(home_deg))


def _deps(rig: Rig) -> ToolDependencies:
    return ToolDependencies(reachy_mini=rig.robot, movement_manager=rig.manager)  # type: ignore[arg-type]


async def _turn(rig: Rig, **kwargs: Any) -> dict[str, Any]:
    return await TurnBody()(_deps(rig), **kwargs)


def test_turn_limit_leaves_room_for_the_head() -> None:
    """The limit plus the head's widest turn from the body stays short of facing straight back."""
    assert TURN_LIMIT_DEG == 90
    assert TURN_LIMIT_DEG + np.degrees(MAX_RELATIVE_HEAD_YAW) < np.degrees(MAX_WORLD_HEAD_YAW)
    assert f"{TURN_LIMIT_DEG}°" in TurnBody.description


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("home", "kwargs", "target"),
    [
        (0.0, {"direction": "left"}, 45.0),
        (0.0, {"direction": "right"}, -45.0),
        (0.0, {"direction": "left", "degrees": 90}, 90.0),
        (30.0, {"direction": "left", "degrees": 30}, 60.0),  # relative to where the body faces
        (60.0, {"direction": "right", "degrees": 90}, -30.0),
        (0.0, {"direction": "around"}, TURN_LIMIT_DEG),  # as far as the base goes, on the side with room
        (80.0, {"direction": "around"}, -TURN_LIMIT_DEG),
        (-60.0, {"direction": "around"}, TURN_LIMIT_DEG),
        (80.0, {"direction": "front"}, 0.0),
        (-45.0, {"direction": "center"}, 0.0),
    ],
)
async def test_turn_body_targets(home: float, kwargs: dict[str, Any], target: float) -> None:
    """Left/right/around turn relative to the body's direction; front goes back to front; the body gets there."""
    rig = _rig(home)
    result = await _turn(rig, **kwargs)
    assert result["body_yaw_deg"] == round(target)
    rig.run(7.0).assert_safe()
    assert rig.body_deg == pytest.approx(target, abs=0.5)
    assert np.degrees(rig.manager.body_home_yaw) == pytest.approx(target, abs=1e-6)


@pytest.mark.asyncio
async def test_turn_body_clamps_to_the_limit() -> None:
    """A turn past the limit stops there and says so."""
    rig = _rig(70.0)
    result = await _turn(rig, direction="left", degrees=90)
    assert result["body_yaw_deg"] == TURN_LIMIT_DEG
    assert "stopped at the limit" in result["status"]


@pytest.mark.asyncio
async def test_turn_body_at_the_limit_queues_nothing() -> None:
    """Already at the limit, a further turn that way moves nothing."""
    rig = _rig(TURN_LIMIT_DEG)
    result = await _turn(rig, direction="left")
    assert "already" in result["status"] and "limit" in result["status"]
    assert all(command != "queue_move" for command, _ in list(rig.manager._command_queue.queue))
    rig.run(1.0).assert_safe()
    assert rig.body_deg == pytest.approx(TURN_LIMIT_DEG, abs=0.5)


@pytest.mark.asyncio
async def test_turn_body_front_when_already_front_queues_nothing() -> None:
    """Turning to front while facing front is a no-op."""
    rig = _rig(0.0)
    result = await _turn(rig, direction="front")
    assert result == {"status": "already facing front", "body_yaw_deg": 0}
    assert rig.manager._command_queue.empty()


@pytest.mark.asyncio
async def test_turn_body_says_around_cannot_face_behind() -> None:
    """'around' is honest about stopping short of facing behind."""
    result = await _turn(_rig(0.0), direction="around")
    assert "cannot face fully behind" in result["status"]


def _mock_deps(start: float = 0.0, end: float = 0.5) -> ToolDependencies:
    movement_manager = MagicMock()
    movement_manager.queue_body_turn.return_value = (start, end)
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager)


@pytest.mark.asyncio
async def test_turn_body_stops_face_following_except_front() -> None:
    """Turning away stops face following; turning back to front leaves it alone (it turns front itself)."""
    deps = _mock_deps()
    await TurnBody()(deps, direction="right")
    deps.movement_manager.set_head_tracking.assert_called_once_with(False)

    deps = _mock_deps(0.5, 0.0)
    await TurnBody()(deps, direction="front")
    deps.movement_manager.set_head_tracking.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"direction": 1}, "direction must be a string"),
        ({"direction": "up"}, "direction must be one of"),
        ({"direction": "left", "degrees": "a lot"}, "degrees must be a number"),
        ({"direction": "left", "degrees": True}, "degrees must be a number"),
        ({"direction": "left", "degrees": float("nan")}, "degrees must be a number"),
    ],
)
async def test_turn_body_rejects_bad_arguments(kwargs: dict[str, Any], error: str) -> None:
    """Bad arguments are reported without moving the robot."""
    deps = _mock_deps()
    result = await TurnBody()(deps, **kwargs)
    assert error in result["error"]
    deps.movement_manager.queue_body_turn.assert_not_called()


@pytest.mark.asyncio
async def test_turn_body_reports_failure() -> None:
    """A failure is returned as an error, not raised into the loop."""
    deps = _mock_deps()
    deps.movement_manager.queue_body_turn.side_effect = RuntimeError("boom")
    result = await TurnBody()(deps, direction="left")
    assert "RuntimeError" in result["error"]
