"""Body turns stepped tick by tick through the SDK's kinematics (automatic body yaw on, as on the robot)."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from body_rig import Rig, Trace, FakeRobot, facing

from reachy_mini.utils import create_head_pose
from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics
from reachy_mini_conversation_app.moves import (
    SAFE_BODY_YAW,
    BODY_HOME_LIMIT,
    MAX_BODY_YAW_SPEED,
    MAX_WORLD_HEAD_YAW,
    MAX_RELATIVE_HEAD_YAW,
    head_yaw,
    guard_full_body_command,
)
from reachy_mini_conversation_app.tools.move_head import MoveHead
from reachy_mini_conversation_app.tools.turn_body import TurnBody
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.dance_emotion_moves import EmotionQueueMove


LIMIT_DEG = float(np.degrees(BODY_HOME_LIMIT))


def _deps(rig: Rig) -> ToolDependencies:
    return ToolDependencies(reachy_mini=rig.robot, movement_manager=rig.manager)  # type: ignore[arg-type]


def _monotonic(values: list[float], decreasing: bool) -> bool:
    steps = np.diff(np.asarray(values))
    return bool(np.all(steps <= 1e-9)) if decreasing else bool(np.all(steps >= -1e-9))


def test_the_guard_unwraps_a_head_past_the_back_instead_of_letting_the_body_swing() -> None:
    """A head at 185° on a body at 160° made the kinematics swing the body to -110°; guarded, the body stays put."""
    kinematics = AnalyticalKinematics(automatic_body_yaw=True)
    unsafe_head, unsafe_body = facing(185.0), float(np.deg2rad(160.0))
    assert np.degrees(kinematics.ik(unsafe_head, body_yaw=unsafe_body)[0]) == pytest.approx(-110.0, abs=1.0)

    previous = float(np.deg2rad(150.0))
    head, body = guard_full_body_command(unsafe_head, unsafe_body, previous, 1.0 / 60.0)
    assert body == pytest.approx(previous + MAX_BODY_YAW_SPEED / 60.0)
    assert abs(head_yaw(head)) <= MAX_WORLD_HEAD_YAW + 1e-9
    assert abs(head_yaw(head) - body) <= MAX_RELATIVE_HEAD_YAW + 1e-9
    assert float(kinematics.ik(head, body_yaw=body)[0]) == pytest.approx(body, abs=1e-6)


def test_the_guard_keeps_tilt_and_clamps_the_body() -> None:
    """Only the head's yaw is reduced; pitch survives, and the body never passes its limit."""
    tilted = create_head_pose(0, 0, 0, 0, 20, 100, degrees=True)
    head, body = guard_full_body_command(tilted, 0.0, 0.0, 1.0 / 60.0)
    assert body == 0.0
    assert np.degrees(head_yaw(head)) == pytest.approx(np.degrees(MAX_RELATIVE_HEAD_YAW))
    np.testing.assert_allclose(head[2, :3], tilted[2, :3], atol=1e-12)  # turning about vertical keeps the tilt
    _, body = guard_full_body_command(facing(170.0), np.deg2rad(170.0), np.deg2rad(155.0), 1.0)
    assert body == pytest.approx(SAFE_BODY_YAW)


@pytest.mark.asyncio
@pytest.mark.parametrize("home_deg", [LIMIT_DEG, -LIMIT_DEG])
async def test_around_from_the_limit_turns_smoothly_the_long_way(home_deg: float) -> None:
    """'around' at one limit turns through front to the other limit; the head follows the body, never the back way."""
    rig = Rig(FakeRobot(home_deg))
    result = await TurnBody()(_deps(rig), direction="around")
    assert result["body_yaw_deg"] == round(-home_deg)
    assert "cannot face fully behind" in result["status"]

    trace = rig.run(8.0)
    trace.assert_safe()
    assert rig.body_deg == pytest.approx(-home_deg, abs=0.5)
    assert _monotonic(trace.ik_body, decreasing=home_deg > 0)
    assert _monotonic(trace.head_yaw, decreasing=home_deg > 0)


@pytest.mark.asyncio
async def test_a_180_degree_turn_stops_at_the_limit_without_reversing() -> None:
    """Asking for 180° turns to the limit, in one direction only."""
    rig = Rig(FakeRobot(0.0))
    result = await TurnBody()(_deps(rig), direction="left", degrees=180)
    assert result["body_yaw_deg"] == round(LIMIT_DEG)
    assert "limit" in result["status"]
    trace = rig.run(5.0)
    trace.assert_safe()
    assert _monotonic(trace.ik_body, decreasing=False) and _monotonic(trace.head_yaw, decreasing=False)
    assert rig.body_deg == pytest.approx(LIMIT_DEG, abs=0.5)


@pytest.mark.asyncio
async def test_move_head_left_at_the_limit_keeps_the_body_still() -> None:
    """Looking left with the body at its limit leaves the body where it is and the head clear of the back."""
    rig = Rig(FakeRobot(LIMIT_DEG))
    trace = rig.run(1.0)
    await MoveHead()(_deps(rig), direction="left")
    trace = rig.run(3.0, trace)
    trace.assert_safe()
    assert np.ptp(trace.degrees()) < 0.5
    # The head reaches 40° left of the body (breathing then brings it back), clear of the back.
    assert np.degrees(max(trace.head_yaw)) == pytest.approx(LIMIT_DEG + 40.0, abs=1.0)


def test_an_emotion_at_the_limit_stays_safe() -> None:
    """An emotion that swings the body and head far, played with the body at its limit, is held inside the limits."""
    rig = Rig(FakeRobot(LIMIT_DEG))

    class Swing:
        duration = 3.0

        def evaluate(self, t: float):  # type: ignore[no-untyped-def]
            swing = np.sin(np.pi * t / self.duration)
            return facing(110.0 * swing), np.array([0.0, 0.0]), float(np.deg2rad(62.0)) * swing

    recorded = MagicMock()
    recorded.get.return_value = Swing()
    rig.manager.queue_move(EmotionQueueMove("swing", recorded))
    trace = rig.run(6.0)
    trace.assert_safe()
    assert trace.degrees().max() == pytest.approx(np.degrees(SAFE_BODY_YAW), abs=0.5)
    assert rig.body_deg == pytest.approx(LIMIT_DEG, abs=0.5)


@pytest.mark.asyncio
async def test_turns_queued_behind_a_move_add_up_and_run_smoothly() -> None:
    """Turns queued while something else plays plan from each other, so they add up; 'front' then really turns."""
    rig = Rig(FakeRobot(0.0))

    class Hold:
        duration = 2.0

        def evaluate(self, t: float):  # type: ignore[no-untyped-def]
            return facing(0.0), np.array([0.0, 0.0]), 0.0

    recorded = MagicMock()
    recorded.get.return_value = Hold()
    rig.manager.queue_move(EmotionQueueMove("hold", recorded))
    first = await TurnBody()(_deps(rig), direction="left", degrees=60)
    second = await TurnBody()(_deps(rig), direction="left", degrees=30)
    assert (first["body_yaw_deg"], second["body_yaw_deg"]) == (60, 90)
    front = await TurnBody()(_deps(rig), direction="front")
    assert front["body_yaw_deg"] == 0 and "already" not in front["status"]

    trace = rig.run(1.0)
    assert rig.body_deg == pytest.approx(0.0, abs=0.5)  # the turns wait for the move ahead of them
    trace = rig.run(12.0, trace)
    trace.assert_safe()
    assert trace.degrees().max() == pytest.approx(90.0, abs=0.5)
    assert rig.body_deg == pytest.approx(0.0, abs=0.5)


def test_clearing_mid_turn_keeps_where_the_turn_stopped() -> None:
    """A turn cut off midway leaves the body there: breathing then holds it instead of finishing or undoing it."""
    rig = Rig(FakeRobot(0.0))
    rig.manager.queue_body_turn(lambda _home: BODY_HOME_LIMIT)
    trace = rig.run(1.2)
    rig.manager.clear_move_queue()
    trace = rig.run(4.0, trace)
    trace.assert_safe()
    stopped = rig.manager.body_home_yaw
    assert 0.0 < stopped < BODY_HOME_LIMIT
    assert rig.robot.body_yaw == pytest.approx(stopped, abs=np.deg2rad(0.5))


def test_turning_to_front_before_sleep_is_smooth() -> None:
    """The turn back to front before the sleep move runs at the usual speed."""
    rig = Rig(FakeRobot(LIMIT_DEG))
    rig.manager.clear_move_queue()
    start, end = rig.manager.queue_body_turn(lambda _home: 0.0)
    assert (np.degrees(start), end) == (pytest.approx(LIMIT_DEG), 0.0)
    trace = rig.run(4.0)
    trace.assert_safe()
    assert rig.body_deg == pytest.approx(0.0, abs=0.5)
    # Not running its loop, the manager does not wait.
    assert rig.manager.turn_body_to_front(timeout=0.1) is False


def test_turn_body_to_front_waits_for_the_running_loop() -> None:
    """With the control loop running, turn_body_to_front returns once the body faces front."""
    robot = FakeRobot(30.0)
    from reachy_mini_conversation_app.moves import MovementManager

    manager = MovementManager(robot)  # type: ignore[arg-type]
    manager.start()
    try:
        assert manager.body_home_yaw == pytest.approx(np.deg2rad(30.0))
        assert manager.turn_body_to_front(timeout=5.0) is True
        assert abs(robot.body_yaw) <= np.deg2rad(1.0)
    finally:
        manager.stop(reset_to_neutral=False)


def test_starting_with_the_body_turned_does_not_snap_it_to_front() -> None:
    """A manager started on a turned body starts there, then brings a body past the limit back inside it slowly."""
    rig = Rig(FakeRobot(150.0))
    assert np.degrees(rig.manager.body_home_yaw) == pytest.approx(LIMIT_DEG)
    trace = rig.run(4.0)
    trace.assert_safe()
    assert trace.degrees()[0] == pytest.approx(150.0, abs=2.0)
    assert rig.body_deg == pytest.approx(LIMIT_DEG, abs=0.5)

    unseeded = Rig(FakeRobot(150.0), seed=False)
    # Even without the seed, the guard holds the body to its speed limit from where it is.
    unseeded.manager._guard_body_yaw = unseeded.robot.body_yaw
    unseeded.run(0.5).assert_safe()


def test_face_following_waits_for_the_body_to_face_front() -> None:
    """Enabling face following on a turned body turns it to front first, then starts following."""
    rig = Rig(FakeRobot(LIMIT_DEG))
    rig.manager.set_head_tracking(True)
    trace = rig.run(1.0)
    assert rig.robot.tracking == []
    trace = rig.run(5.0, trace)
    trace.assert_safe()
    assert [event for event, _ in rig.robot.tracking] == ["start"]
    assert abs(rig.robot.tracking[0][1]) <= np.deg2rad(5.0)
    assert rig.body_deg == pytest.approx(0.0, abs=0.5)


def test_disabling_face_following_cancels_a_deferred_start() -> None:
    """Turning following off while it waits for the body leaves it off."""
    rig = Rig(FakeRobot(LIMIT_DEG))
    rig.manager.set_head_tracking(True)
    rig.run(0.5)
    rig.manager.set_head_tracking(False)
    rig.run(5.0).assert_safe()
    assert rig.robot.tracking == []


def test_trace_records_only_the_guarded_commands() -> None:
    """Sanity check of the rig: a body at rest stays at rest."""
    trace: Trace = Rig(FakeRobot(-40.0)).run(2.0)
    trace.assert_safe()
    assert np.ptp(trace.degrees()) < 0.5
