from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.tools.move_head import MoveHead
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.dance_emotion_moves import GotoQueueMove


def _deps() -> ToolDependencies:
    reachy_mini = MagicMock()
    # get_current_joint_positions() -> (head_joints[7], antenna_joints[2]); body_yaw is
    # head_joints[0]. Distinct values below (0.05 vs 0.1/0.2) so a test can tell which
    # tuple start_body_yaw actually came from.
    reachy_mini.get_current_joint_positions.return_value = ([0.05, 0, 0, 0, 0, 0, 0], (0.1, 0.2))
    movement_manager = MagicMock()
    movement_manager.body_home_yaw = 0.0
    return ToolDependencies(reachy_mini=reachy_mini, movement_manager=movement_manager)


@pytest.mark.asyncio
async def test_move_head_rejects_non_string_direction() -> None:
    """A non-string direction is rejected without touching the robot."""
    result = await MoveHead()(_deps(), direction=42)
    assert result == {"error": "direction must be a string"}


@pytest.mark.asyncio
async def test_move_head_queues_goto_move() -> None:
    """A valid direction queues a GotoQueueMove and marks the robot moving."""
    deps = _deps()
    result = await MoveHead()(deps, direction="left")
    assert result == {"status": "looking left"}
    queued_move = deps.movement_manager.queue_move.call_args.args[0]
    assert isinstance(queued_move, GotoQueueMove)
    deps.movement_manager.set_moving_state.assert_called_once_with(deps.motion_duration_s)


@pytest.mark.asyncio
async def test_move_head_reads_body_yaw_from_head_joints() -> None:
    """start_body_yaw comes from the head-joints tuple, not the antenna-joints tuple."""
    deps = _deps()
    await MoveHead()(deps, direction="left")
    queued_move = deps.movement_manager.queue_move.call_args.args[0]
    assert queued_move.start_body_yaw == 0.05


@pytest.mark.asyncio
async def test_move_head_reports_robot_failure() -> None:
    """A robot read failure is returned as an error, not raised into the loop."""
    deps = _deps()
    deps.reachy_mini.get_current_head_pose.side_effect = RuntimeError("boom")
    result = await MoveHead()(deps, direction="up")
    assert "error" in result
    assert "RuntimeError" in result["error"]


@pytest.mark.asyncio
async def test_move_head_keeps_the_body_turned() -> None:
    """Looking around keeps the body facing where it was turned, and looks relative to it."""
    deps = _deps()
    deps.movement_manager.body_home_yaw = np.deg2rad(90.0)
    await MoveHead()(deps, direction="left")
    queued_move = deps.movement_manager.queue_move.call_args.args[0]
    assert queued_move.target_body_yaw == pytest.approx(np.deg2rad(90.0))
    np.testing.assert_allclose(
        queued_move.target_head_pose, create_head_pose(0, 0, 0, 0, 0, 130, degrees=True), atol=1e-9
    )
