from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.moves import REST_ANTENNAS, BodyGotoMove, turn_about_vertical
from reachy_mini_conversation_app.tools.move_head import MoveHead
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


def _deps() -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())


@pytest.mark.asyncio
async def test_move_head_rejects_non_string_direction() -> None:
    """A non-string direction is rejected without touching the robot."""
    result = await MoveHead()(_deps(), direction=42)
    assert result == {"error": "direction must be a string"}


@pytest.mark.asyncio
async def test_move_head_queues_a_body_goto_move() -> None:
    """A valid direction queues a move planned relative to the body and marks the robot moving."""
    deps = _deps()
    result = await MoveHead()(deps, direction="left")
    assert result == {"status": "looking left"}
    queued_move = deps.movement_manager.queue_move.call_args.args[0]
    assert isinstance(queued_move, BodyGotoMove) and not queued_move.sets_home
    deps.movement_manager.set_moving_state.assert_called_once_with(deps.motion_duration_s)


@pytest.mark.asyncio
async def test_move_head_keeps_the_body_turned() -> None:
    """Resolved as it starts, the look keeps the body where it faces and turns the head relative to it."""
    deps = _deps()
    await MoveHead()(deps, direction="left")
    queued_move = deps.movement_manager.queue_move.call_args.args[0]
    home = float(np.deg2rad(90.0))
    # The pose the robot holds when the move starts, mid-way through something else: body 5° off home.
    start_body = home + float(np.deg2rad(5.0))
    queued_move.begin((turn_about_vertical(np.eye(4), start_body), REST_ANTENNAS, start_body), home)
    head, antennas, body_yaw = queued_move.evaluate(queued_move.duration)
    assert body_yaw == pytest.approx(home)
    np.testing.assert_allclose(head, create_head_pose(0, 0, 0, 0, 0, 130, degrees=True), atol=1e-9)
    np.testing.assert_allclose(antennas, (0.0, 0.0))


@pytest.mark.asyncio
async def test_move_head_reports_failure() -> None:
    """A failure is returned as an error, not raised into the loop."""
    deps = _deps()
    deps.movement_manager.queue_move.side_effect = RuntimeError("boom")
    result = await MoveHead()(deps, direction="up")
    assert "error" in result
    assert "RuntimeError" in result["error"]
