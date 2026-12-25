"""Body motion stepped tick by tick through the SDK's kinematics, with the daemon's face following and wobble."""

import threading
from unittest.mock import MagicMock

import numpy as np
import pytest
from body_rig import TICK, Rig, Trace, FakeRobot, facing, assert_safe_bodies

from reachy_mini.utils import create_head_pose
from reachy_mini.utils.interpolation import compose_world_offset
from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics
import reachy_mini_conversation_app.moves as moves
from reachy_mini_conversation_app.moves import (
    SAFE_BODY_YAW,
    BODY_HOME_LIMIT,
    MAX_BODY_YAW_SPEED,
    MAX_WORLD_HEAD_YAW,
    MAX_RELATIVE_HEAD_YAW,
    BodyGotoMove,
    MovementManager,
    head_yaw,
    kinematics_body_yaw,
    guard_full_body_command,
)
from reachy_mini_conversation_app.tools.move_head import MoveHead
from reachy_mini_conversation_app.tools.turn_body import TurnBody
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.sweep_look import SweepLook
from reachy_mini_conversation_app.dance_emotion_moves import EmotionQueueMove


LIMIT_DEG = float(np.degrees(BODY_HOME_LIMIT))
KINEMATICS = AnalyticalKinematics(automatic_body_yaw=True)
IK_BODY = kinematics_body_yaw()
WOBBLES = [
    create_head_pose(0, 0, 0, r * 3.375, p * 6.75, y * 11.25, degrees=True)
    for y in (1, -1)
    for p in (1, -1)
    for r in (1, -1)
]


def _deps(rig: Rig) -> ToolDependencies:
    return ToolDependencies(reachy_mini=rig.robot, movement_manager=rig.manager)  # type: ignore[arg-type]


def _monotonic(values: list[float], decreasing: bool) -> bool:
    steps = np.diff(np.asarray(values))
    return bool(np.all(steps <= 1e-9)) if decreasing else bool(np.all(steps >= -1e-9))


def _follow_face(rig: Rig, face_deg: float, seconds: float) -> Trace:
    """Follow a face that walks from front to ``face_deg`` at 30°/s."""
    rig.robot.face_deg = 0.0
    rig.robot.face_target_deg = face_deg
    rig.manager.set_head_tracking(True)
    return rig.run(seconds)


# --- the guard on its own ----------------------------------------------------------------------------------------


def test_head_yaw_reads_as_the_kinematics_do() -> None:
    """The guard reads the head's yaw as atan2(-r01, r00), which is what the kinematics hold within 65° of the body."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        roll, pitch = rng.uniform(-35, 35, 2)
        yaw = rng.uniform(-60, 120)
        head = create_head_pose(0, 0, 0, roll, pitch, yaw, degrees=True)
        body = float(KINEMATICS.ik(head, body_yaw=np.deg2rad(yaw - 100))[0])
        assert body == pytest.approx(head_yaw(head) - np.deg2rad(65.0), abs=1e-6)


def test_the_guard_unwraps_a_head_past_the_back_instead_of_letting_the_body_swing() -> None:
    """A head at 185° on a body at 160° made the kinematics swing the body to -110°; guarded, the body stays put."""
    unsafe_head, unsafe_body = facing(185.0), float(np.deg2rad(160.0))
    assert np.degrees(KINEMATICS.ik(unsafe_head, body_yaw=unsafe_body)[0]) == pytest.approx(-110.0, abs=1.0)

    previous = float(np.deg2rad(150.0))
    head, body = guard_full_body_command(unsafe_head, unsafe_body, previous, TICK, IK_BODY)
    assert abs(body - previous) <= MAX_BODY_YAW_SPEED * TICK + 1e-9
    assert abs(head_yaw(head)) <= MAX_WORLD_HEAD_YAW + 1e-9
    assert float(KINEMATICS.ik(head, body_yaw=body)[0]) == pytest.approx(body, abs=1e-6)


def test_the_guard_caps_a_step_after_a_stall() -> None:
    """After a stall, the body moves at most 1.5 ticks' worth in one step."""
    _, body = guard_full_body_command(facing(90.0), np.deg2rad(90.0), 0.0, 0.5, IK_BODY)
    assert body == pytest.approx(MAX_BODY_YAW_SPEED * 1.5 / moves.CONTROL_LOOP_FREQUENCY_HZ)


def test_the_guard_keeps_tilt_and_draws_the_body_after_a_far_head() -> None:
    """A head turned far from the body draws the body after it within the rate limit; the tilt survives."""
    tilted = create_head_pose(0, 0, 0, 0, 20, 100, degrees=True)
    head, body = guard_full_body_command(tilted, 0.0, 0.0, TICK, IK_BODY)
    assert body == pytest.approx(MAX_BODY_YAW_SPEED * TICK)
    assert abs(head_yaw(head) - body) <= MAX_RELATIVE_HEAD_YAW + 1e-6
    np.testing.assert_allclose(head[2, :3], tilted[2, :3], atol=1e-6)  # turning about vertical keeps the tilt


@pytest.mark.parametrize("seed", range(4))
def test_tilted_heads_near_the_back_pass_the_kinematics_wobble_included(seed: int) -> None:
    """Heads pitched and rolled 25-40° near ±170°, bodies near the limit: the kinematics keep the guarded body."""
    rng = np.random.default_rng(seed)
    for _ in range(150):
        side = rng.choice([-1.0, 1.0])
        roll, pitch = rng.uniform(25, 40, 2) * rng.choice([-1.0, 1.0], 2)
        head = create_head_pose(0, 0, 0, roll, pitch, side * rng.uniform(160, 185), degrees=True)
        previous = side * float(np.deg2rad(rng.uniform(140, 155)))
        target = side * float(np.deg2rad(rng.uniform(140, 160)))
        guarded, body = guarded_pair = guard_full_body_command(head, target, previous, TICK, IK_BODY)
        assert guarded_pair[1] == body
        assert abs(body - previous) <= MAX_BODY_YAW_SPEED * TICK + 1e-9
        assert abs(body) <= max(SAFE_BODY_YAW, abs(previous)) + 1e-9
        for wobble in [np.eye(4), *WOBBLES]:
            solved = float(KINEMATICS.ik(compose_world_offset(guarded, wobble), body_yaw=body)[0])
            assert solved == pytest.approx(body, abs=np.deg2rad(0.1))


# --- turns ---------------------------------------------------------------------------------------------------------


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
async def test_move_head_left_at_the_limit_keeps_the_body_still_while_speaking() -> None:
    """Looking left with the body at its limit, with the speech wobble on, leaves the body where it is."""
    rig = Rig(FakeRobot(LIMIT_DEG))
    rig.robot.wobble = True
    trace = rig.run(1.0)
    await MoveHead()(_deps(rig), direction="left")
    trace = rig.run(3.0, trace)
    trace.assert_safe()
    assert np.ptp(trace.degrees()) < 0.5
    # The head looks 40° left of the body, with the wobble on top, clear of the back.
    assert LIMIT_DEG + 30.0 < np.degrees(max(trace.head_yaw)) < np.degrees(MAX_WORLD_HEAD_YAW) + 25.0


def test_a_tilted_emotion_at_the_limit_stays_safe_while_speaking() -> None:
    """An emotion that swings the body and a pitched, rolled head far, at the limit and with wobble, stays safe."""
    rig = Rig(FakeRobot(LIMIT_DEG))
    rig.robot.wobble = True

    class Swing:
        duration = 3.0

        def evaluate(self, t: float):  # type: ignore[no-untyped-def]
            swing = np.sin(np.pi * t / self.duration)
            head = create_head_pose(0, 0, 0, 35 * swing, -35 * swing, 110 * swing, degrees=True)
            return head, np.array([0.0, 0.0]), float(np.deg2rad(62.0)) * swing

    recorded = MagicMock()
    recorded.get.return_value = Swing()
    rig.manager.queue_move(EmotionQueueMove("swing", recorded))
    trace = rig.run(6.0)
    trace.assert_safe()
    assert trace.degrees().max() > LIMIT_DEG + 30.0  # the emotion did swing the body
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
    second = await TurnBody()(_deps(rig), direction="left", degrees=20)
    assert (first["body_yaw_deg"], second["body_yaw_deg"]) == (60, 80)
    front = await TurnBody()(_deps(rig), direction="front")
    assert front["body_yaw_deg"] == 0 and "already" not in front["status"]

    trace = rig.run(1.0)
    assert rig.body_deg == pytest.approx(0.0, abs=0.5)  # the turns wait for the move ahead of them
    trace = rig.run(12.0, trace)
    trace.assert_safe()
    assert trace.degrees().max() == pytest.approx(80.0, abs=0.5)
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


# --- face following ------------------------------------------------------------------------------------------------


def test_speaking_while_following_a_face_far_to_the_side_keeps_the_body_continuous() -> None:
    """Following a face to 100° turns the body to 60°; pausing to speak, with the wobble on, keeps it continuous."""
    rig = Rig(FakeRobot(0.0))
    trace = _follow_face(rig, 100.0, 8.0)
    assert rig.body_deg == pytest.approx(60.0, abs=1.0)  # the body turns to keep the head within 40° of it

    rig.robot.wobble = True
    rig.manager.set_speaking(True)
    trace = rig.run(4.0, trace)
    assert ("start", 0.0) in [(event, weight) for event, weight, _ in rig.robot.tracking]
    rig.manager.set_speaking(False)
    rig.robot.wobble = False
    trace = rig.run(4.0, trace)
    trace.assert_safe()


@pytest.mark.asyncio
async def test_a_sweep_while_following_stops_following_first_then_speaking_is_safe() -> None:
    """A sweep stops face following and waits for the hand-back; speech afterwards moves nothing suddenly."""
    rig = Rig(FakeRobot(0.0))
    trace = _follow_face(rig, 0.0, 2.0)
    await SweepLook()(_deps(rig))
    trace = rig.run(3.0, trace)
    assert [event for event, _, _ in rig.robot.tracking][-1] == "stop"
    rig.manager.set_speaking(True)
    rig.robot.wobble = True
    trace = rig.run(20.0, trace)
    trace.assert_safe()
    assert trace.degrees().max() > 100.0  # the sweep did run


def test_stopping_face_following_with_the_aim_far_from_the_body_eases_the_body() -> None:
    """The daemon drops its aim at once, with the head 40° off the body; the body eases back from where it is."""
    rig = Rig(FakeRobot(0.0))
    trace = _follow_face(rig, 100.0, 8.0)
    assert rig.body_deg == pytest.approx(60.0, abs=1.0)  # the body turns to keep the head within 40° of it
    rig.manager.set_head_tracking(False)
    trace = rig.run(4.0, trace)
    trace.assert_safe()
    assert rig.body_deg == pytest.approx(0.0, abs=0.5)


def test_face_following_waits_for_the_body_to_face_front() -> None:
    """Enabling face following on a turned body turns it to front first, then starts following."""
    rig = Rig(FakeRobot(LIMIT_DEG))
    rig.manager.set_head_tracking(True)
    trace = rig.run(1.0)
    assert rig.robot.tracking == []
    trace = rig.run(5.0, trace)
    trace.assert_safe()
    assert [event for event, _, _ in rig.robot.tracking] == ["start"]
    assert abs(rig.robot.tracking[0][2]) <= np.deg2rad(5.0)
    assert rig.body_deg == pytest.approx(0.0, abs=0.5)


def test_disabling_face_following_cancels_a_deferred_start() -> None:
    """Turning following off while it waits for the body leaves it off."""
    rig = Rig(FakeRobot(LIMIT_DEG))
    rig.manager.set_head_tracking(True)
    rig.run(0.5)
    rig.manager.set_head_tracking(False)
    rig.run(5.0).assert_safe()
    assert rig.robot.tracking == []


# --- sleep, shutdown and start -------------------------------------------------------------------------------------


def test_parking_for_sleep_refuses_moves_queued_during_the_wait() -> None:
    """While the body turns to front for sleep, new turns, moves and face following are refused."""
    robot = FakeRobot(60.0)
    manager = MovementManager(robot)  # type: ignore[arg-type]
    manager.start()
    parked: list[bool] = []
    refused: list[bool] = []
    parking = threading.Thread(target=lambda: parked.append(manager.park_body_at_front()))
    try:
        parking.start()
        while parking.is_alive():
            # Refused out loud, so a tool cannot report a move that never runs.
            for ask in (
                lambda: manager.queue_body_turn(lambda home: home + 0.5),
                lambda: manager.queue_move(BodyGotoMove(lambda home: home + 0.5, sets_home=True)),
            ):
                try:
                    ask()
                except moves.MoveRefused:
                    refused.append(True)
            manager.set_head_tracking(True)
            parking.join(timeout=0.05)
    finally:
        manager.stop(reset_to_neutral=False)
    assert parked == [True]
    assert refused
    assert abs(robot.body_yaw) <= np.deg2rad(1.0)
    assert robot.goto_calls == [] and robot.tracking == []
    # Real ticks vary: every step stays within 1.5 ticks' worth.
    assert_safe_bodies(robot.ik_bodies, MAX_BODY_YAW_SPEED * 1.5 / moves.CONTROL_LOOP_FREQUENCY_HZ)


def test_parking_without_the_loop_turns_the_body_slowly_before_sleep() -> None:
    """If the loop cannot turn the body, parking sends a goto sized to the turn instead of leaving it turned."""
    robot = FakeRobot(80.0)
    manager = MovementManager(robot)  # type: ignore[arg-type]
    assert manager.park_body_at_front() is True
    assert robot.goto_calls == [{"duration": pytest.approx(80.0 / 32.0), "body_yaw": 0.0}]


def test_parking_reports_a_body_it_could_not_turn_back() -> None:
    """If even the direct goto fails, parking says so, so the sleep move is skipped."""
    robot = FakeRobot(80.0)
    robot.goto_target = MagicMock(side_effect=RuntimeError("daemon busy"))  # type: ignore[method-assign]
    manager = MovementManager(robot)  # type: ignore[arg-type]
    assert manager.park_body_at_front() is False


def test_starting_with_the_body_turned_does_not_snap_it_to_front() -> None:
    """A manager started on a turned body starts there, then brings a body past the limit back inside it slowly."""
    rig = Rig(FakeRobot(150.0))
    assert np.degrees(rig.manager.body_home_yaw) == pytest.approx(LIMIT_DEG)
    trace = rig.run(4.0)
    trace.assert_safe()
    assert trace.degrees()[0] == pytest.approx(150.0, abs=2.0)
    assert rig.body_deg == pytest.approx(LIMIT_DEG, abs=0.5)


def test_start_waits_for_the_robot_pose_and_never_runs_unseeded(monkeypatch: pytest.MonkeyPatch) -> None:
    """start() retries until the robot reports its pose, and refuses to run without one."""
    robot = FakeRobot(70.0)
    real = robot.get_current_joint_positions
    failures = iter([RuntimeError("no state yet")] * 3)

    def flaky() -> tuple[list[float], list[float]]:
        error = next(failures, None)
        if error is not None:
            raise error
        return real()

    robot.get_current_joint_positions = flaky  # type: ignore[method-assign]
    manager = MovementManager(robot)  # type: ignore[arg-type]
    manager.start()
    try:
        assert np.degrees(manager.body_home_yaw) == pytest.approx(70.0)
        assert manager._guard_body_yaw == pytest.approx(np.deg2rad(70.0))
    finally:
        manager.stop(reset_to_neutral=False)

    monkeypatch.setattr(moves, "SEED_TIMEOUT_SECONDS", 0.3)
    broken = MagicMock()
    broken.get_current_joint_positions.side_effect = RuntimeError("no state")
    unseeded = MovementManager(broken)
    with pytest.raises(RuntimeError, match="no usable pose"):
        unseeded.start()
    assert unseeded._thread is None
    broken.set_target.assert_not_called()


def test_a_body_at_rest_stays_at_rest() -> None:
    """Sanity check of the rig."""
    trace = Rig(FakeRobot(-40.0)).run(2.0)
    trace.assert_safe()
    assert np.ptp(trace.degrees()) < 0.5
