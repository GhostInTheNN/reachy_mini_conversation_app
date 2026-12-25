from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.tools.turn_body import TURN_LIMIT_DEG, TurnBody
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.dance_emotion_moves import GotoQueueMove


def _deps(home_deg: float = 0.0, measured_deg: float | None = None) -> ToolDependencies:
    """Robot at rest facing ``home_deg``, or measured at ``measured_deg`` while getting there."""
    measured = np.deg2rad(home_deg if measured_deg is None else measured_deg)
    reachy_mini = MagicMock()
    reachy_mini.get_current_head_pose.return_value = create_head_pose(
        0, 0, 0, 0, 10, float(np.degrees(measured)), degrees=True
    )
    reachy_mini.get_current_joint_positions.return_value = ([measured, 0, 0, 0, 0, 0, 0], (0.1, 0.2))
    movement_manager = MagicMock()
    movement_manager.body_home_yaw = float(np.deg2rad(home_deg))
    return ToolDependencies(reachy_mini=reachy_mini, movement_manager=movement_manager)


def _queued(deps: ToolDependencies) -> GotoQueueMove:
    move = deps.movement_manager.queue_move.call_args.args[0]
    assert isinstance(move, GotoQueueMove)
    return move


async def _turn(deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
    return await TurnBody()(deps, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("home", "kwargs", "target"),
    [
        (0.0, {"direction": "left"}, 45.0),
        (0.0, {"direction": "right"}, -45.0),
        (0.0, {"direction": "left", "degrees": 90}, 90.0),
        (30.0, {"direction": "left", "degrees": 30}, 60.0),  # relative to where the body faces
        (60.0, {"direction": "right", "degrees": 90}, -30.0),
        (0.0, {"direction": "around"}, TURN_LIMIT_DEG),  # half a turn, as far as the base allows
        (90.0, {"direction": "around"}, -90.0),
        (-120.0, {"direction": "around"}, 60.0),
        (90.0, {"direction": "front"}, 0.0),
        (-45.0, {"direction": "center"}, 0.0),
    ],
)
async def test_turn_body_targets(home: float, kwargs: dict[str, Any], target: float) -> None:
    """Left/right/around turn relative to the body's direction; front goes back to front."""
    deps = _deps(home)
    result = await _turn(deps, **kwargs)
    assert result["body_yaw_deg"] == round(target)
    move = _queued(deps)
    assert move.target_body_yaw == pytest.approx(np.deg2rad(target))
    assert move.start_body_yaw == pytest.approx(np.deg2rad(home))
    deps.movement_manager.set_moving_state.assert_called_once_with(move.duration)


@pytest.mark.asyncio
async def test_turn_body_clamps_to_the_limit() -> None:
    """A turn past the limit stops there and says so."""
    deps = _deps(120.0)
    result = await _turn(deps, direction="left", degrees=90)
    assert result["body_yaw_deg"] == TURN_LIMIT_DEG
    assert "limit" in result["status"]
    assert _queued(deps).target_body_yaw == pytest.approx(np.deg2rad(TURN_LIMIT_DEG))


@pytest.mark.asyncio
async def test_turn_body_at_the_limit_queues_nothing() -> None:
    """Already at the limit, a further turn that way moves nothing."""
    deps = _deps(TURN_LIMIT_DEG)
    result = await _turn(deps, direction="left")
    assert "already" in result["status"] and "limit" in result["status"]
    deps.movement_manager.queue_move.assert_not_called()


@pytest.mark.asyncio
async def test_turn_body_front_when_already_front_queues_nothing() -> None:
    """Turning to front while facing front is a no-op."""
    deps = _deps(0.0)
    result = await _turn(deps, direction="front")
    assert result == {"status": "already facing front", "body_yaw_deg": 0}
    deps.movement_manager.queue_move.assert_not_called()


@pytest.mark.asyncio
async def test_turn_body_keeps_the_head_pose_relative_to_the_body() -> None:
    """The head turns with the body: its tilt is kept and its yaw follows the turn."""
    deps = _deps(0.0)
    await _turn(deps, direction="left", degrees=90)
    move = _queued(deps)
    np.testing.assert_allclose(move.target_head_pose, create_head_pose(0, 0, 0, 0, 10, 90, degrees=True), atol=1e-9)
    assert move.target_antennas == pytest.approx((0.1, 0.2))


@pytest.mark.asyncio
async def test_turn_body_duration_grows_with_the_angle() -> None:
    """Bigger turns take longer, measured from where the body is."""
    small, large = _deps(0.0), _deps(0.0)
    await _turn(small, direction="left", degrees=30)
    await _turn(large, direction="around")
    assert 1.0 <= _queued(small).duration < _queued(large).duration


@pytest.mark.asyncio
async def test_turn_body_stops_face_following_except_front() -> None:
    """Turning away stops face following; turning back to front leaves it alone."""
    deps = _deps(0.0)
    await _turn(deps, direction="right")
    deps.movement_manager.set_head_tracking.assert_called_once_with(False)

    deps = _deps(45.0)
    await _turn(deps, direction="front")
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
    deps = _deps()
    result = await _turn(deps, **kwargs)
    assert error in result["error"]
    deps.movement_manager.queue_move.assert_not_called()


@pytest.mark.asyncio
async def test_turn_body_reports_robot_failure() -> None:
    """A robot read failure is returned as an error, not raised into the loop."""
    deps = _deps()
    deps.reachy_mini.get_current_head_pose.side_effect = RuntimeError("boom")
    result = await _turn(deps, direction="left")
    assert "RuntimeError" in result["error"]
