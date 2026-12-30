"""Naps: the body parks safely, nothing moves while napping, and waking restarts from the measured pose."""

import time
import asyncio
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from body_rig import FakeRobot, assert_safe_bodies

import reachy_mini_conversation_app.moves as moves
import reachy_mini_conversation_app.napping as napping
from reachy_mini_conversation_app.moves import BODY_HOME_LIMIT, MAX_BODY_YAW_SPEED, MovementManager, head_yaw
from reachy_mini_conversation_app.tools import core_tools
from reachy_mini_conversation_app.napping import NapController
from reachy_mini_conversation_app.tools.nap import Nap
from reachy_mini_conversation_app.tools.wake_up import WakeUp
from reachy_mini_conversation_app.tools.move_head import MoveHead
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.go_to_sleep import GoToSleep


LIMIT_DEG = float(np.degrees(BODY_HOME_LIMIT))
# Real ticks vary: every step stays within 1.5 ticks' worth.
REAL_TICK_STEP = MAX_BODY_YAW_SPEED * 1.5 / moves.CONTROL_LOOP_FREQUENCY_HZ


@pytest.fixture(autouse=True)
def _no_settling_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Go limp straight after the sleep move (the robot's own wait is for a real move to come to rest)."""
    monkeypatch.setattr(napping, "SETTLE_BEFORE_LIMP_S", 0.0)


def _started(robot: FakeRobot) -> MovementManager:
    manager = MovementManager(robot)  # type: ignore[arg-type]
    manager.start()
    return manager


def _wait(condition: Any, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.mark.parametrize("body_deg", [LIMIT_DEG, -LIMIT_DEG])
def test_a_nap_parks_a_turned_body_then_sleeps_and_waking_starts_from_the_measured_pose(body_deg: float) -> None:
    """From ±90°, the body turns to front at the usual rate before the sleep move; waking snaps nothing."""
    robot = FakeRobot(body_deg)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        assert nap.nap()["status"].startswith("napping")
        assert nap.napping
        assert robot.calls == ["disable_wobbling", "goto_sleep", "disable_motors"]
        assert not robot.motors_on  # limp at the sleep pose, as the daemon rests
        assert nap.resting
        assert robot.goto_calls == []  # the loop turned the body, not a direct goto
        assert_safe_bodies(robot.ik_bodies, REAL_TICK_STEP)
        assert abs(robot.ik_bodies[-1]) <= np.deg2rad(1.0)
        assert manager._thread is None  # nothing moves the robot while it naps

        # Moves asked for while napping are refused, out loud, not queued for later.
        waiting = manager._command_queue.qsize()
        with pytest.raises(moves.MoveRefused):
            manager.queue_move(MagicMock())
        with pytest.raises(moves.MoveRefused):
            manager.queue_body_turn(lambda home: home + 0.5)
        manager.play_gesture(MagicMock())
        assert manager._command_queue.qsize() == waiting

        asleep_ticks = len(robot.ik_bodies)
        assert nap.wake() == {"status": "awake"}
        assert not nap.napping
        assert robot.calls == [
            "disable_wobbling",
            "goto_sleep",
            "disable_motors",
            "enable_motors",
            "wake_up",
            "enable_wobbling",
        ]
        assert robot.motors_on
        _wait(lambda: len(robot.ik_bodies) > asleep_ticks + 60)
        # The first command after waking is the pose the robot reports: the initial pose, facing front.
        np.testing.assert_allclose(robot.heads[asleep_ticks], np.eye(4), atol=1e-6)
        assert robot.ik_bodies[asleep_ticks] == pytest.approx(0.0, abs=1e-6)
        assert manager._guard_body_yaw == pytest.approx(0.0, abs=np.deg2rad(1.0))
        assert manager.body_home_yaw == pytest.approx(0.0, abs=1e-6)
        after = robot.heads[asleep_ticks:]
        steps = [float(np.abs(b[:3, :3] - a[:3, :3]).max()) for a, b in zip(after, after[1:])]
        assert max(steps) < 0.02  # no jump in the head: the return to rest eases in from where it is
        assert_safe_bodies(robot.ik_bodies[asleep_ticks:], REAL_TICK_STEP)
        assert all(abs(head_yaw(head)) < np.deg2rad(10.0) for head in after)
    finally:
        manager.stop(reset_to_neutral=False)


def test_the_mic_is_held_shut_while_the_sleep_and_wake_moves_play_and_opens_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The moves' sounds would be heard as the user: the input is dropped while they play, open while napping."""
    monkeypatch.setattr(napping, "MIC_TAIL_S", 0.1)
    monkeypatch.setattr(napping, "_GO_SLEEP_SOUND_S", napping._GO_SLEEP_MOVE_AFTER_SOUND_S)
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    held: list[bool] = []
    for name in ("goto_sleep", "wake_up"):
        move = getattr(robot, name)
        monkeypatch.setattr(robot, name, lambda move=move: held.append(nap.mic_held) or move())
    try:
        assert not nap.mic_held
        nap.nap()
        assert nap.mic_held  # the tail, for the echo
        _wait(lambda: not nap.mic_held, timeout=1.0)
        assert nap.napping  # open while napping: a turn still wakes it
        nap.wake()
        assert nap.mic_held
        _wait(lambda: not nap.mic_held, timeout=1.0)
        assert held == [True, True]
    finally:
        manager.stop(reset_to_neutral=False)


def test_the_mic_stays_shut_until_the_sleep_sound_has_played() -> None:
    """The sleep sound outlasts its move: the input stays dropped until it ends, then the tail."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        nap.nap()
        left = nap._mic_held_until - time.monotonic()
        expected = napping._GO_SLEEP_SOUND_S - napping._GO_SLEEP_MOVE_AFTER_SOUND_S + napping.MIC_TAIL_S
        assert expected - 0.2 < left <= expected
    finally:
        manager.stop(reset_to_neutral=False)


def test_a_failed_move_opens_the_mic_again() -> None:
    """A move that raises still lets the microphone open after its tail."""
    robot = MagicMock()
    robot.goto_sleep.side_effect = RuntimeError("busy")
    manager = MagicMock()
    manager.head_tracking_enabled = False
    manager.park_body_at_front.return_value = True
    nap = NapController(robot, manager)
    nap.nap()
    assert not nap._moving
    assert nap._mic_held_until < time.monotonic() + 3.0


def test_a_nap_tells_its_listeners_first() -> None:
    """A nap asked for calls its listeners (a ringing alarm stops) before the robot lies down; not once closed."""
    robot = FakeRobot(0.0)
    manager = MagicMock()
    manager.head_tracking_enabled = False
    manager.park_body_at_front.return_value = True
    nap = NapController(robot, manager)
    heard: list[list[str]] = []
    nap.on_nap(lambda: heard.append(list(robot.calls)))
    nap.on_nap(MagicMock(side_effect=RuntimeError("broken")))  # a failing listener does not stop the nap
    assert nap.nap()["status"].startswith("napping")
    assert heard == [[]]
    nap.wake()
    nap.close()
    assert "error" in nap.nap()
    assert len(heard) == 1


def test_speech_heard_while_the_nap_goes_down_does_not_wake_it() -> None:
    """The nap counts from when the robot is down: speech that began before that is the turn that asked for it."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        assert not nap.spoken_before_nap(time.monotonic())  # awake: nothing to compare with
        heard = []
        goto_sleep = robot.goto_sleep

        def lying_down() -> None:
            heard.append(time.monotonic())  # speech starting while the robot lies down
            assert nap.spoken_before_nap(time.monotonic())
            goto_sleep()

        robot.goto_sleep = lying_down  # type: ignore[method-assign]
        nap.nap()
        assert nap.spoken_before_nap(heard[0])
        assert not nap.spoken_before_nap(time.monotonic() + 0.01)
        assert not nap.spoken_before_nap(None)
    finally:
        manager.stop(reset_to_neutral=False)


@pytest.mark.parametrize("pushed_deg", [40.0, -120.0])
def test_a_body_pushed_round_while_limp_comes_back_to_front_gently_before_getting_up(pushed_deg: float) -> None:
    """Motors on first, then the body back to front at 32°/s at most with the head carried round, then wake-up."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        nap.nap()
        # Someone turns the limp robot by hand: the head goes round with the body.
        robot.body_yaw = float(np.deg2rad(pushed_deg))
        robot.head = moves.turn_about_vertical(robot.head, robot.body_yaw)
        held: list[bool] = []
        goto_target = robot.goto_target
        robot.goto_target = (  # type: ignore[method-assign]
            lambda *args, **kwargs: held.append(nap.mic_held) or goto_target(*args, **kwargs)
        )
        start = len(robot.calls)

        assert nap.wake() == {"status": "awake"}

        assert robot.calls[start:] == ["enable_motors", "goto_target", "wake_up", "enable_wobbling"]
        assert robot.goto_calls[-1] == {"duration": pytest.approx(abs(pushed_deg) / 32.0), "body_yaw": 0.0}
        assert held == [True]
        np.testing.assert_allclose(robot.head, np.eye(4), atol=1e-9)  # then the wake-up move
    finally:
        manager.stop(reset_to_neutral=False)


@pytest.mark.parametrize("pushed_deg", [90.0, -150.0])
def test_a_body_pushed_during_a_nap_comes_back_gently_before_the_app_exits(pushed_deg: float) -> None:
    """Powered for the turn only: front at 32°/s at most, head carried round, then limp again, still napping."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        nap.nap()
        robot.body_yaw = float(np.deg2rad(pushed_deg))
        robot.head = moves.turn_about_vertical(robot.head, robot.body_yaw)
        resting_head_in_body = moves.turn_about_vertical(robot.head, -robot.body_yaw)
        start = len(robot.calls)

        nap.front_before_exit()

        assert robot.calls[start:] == ["enable_motors", "goto_target", "disable_motors"]
        assert robot.goto_calls[-1] == {"duration": pytest.approx(abs(pushed_deg) / 32.0), "body_yaw": 0.0}
        assert robot.body_yaw == 0.0 and not robot.motors_on
        np.testing.assert_allclose(robot.head, resting_head_in_body, atol=1e-9)  # still in the sleep pose
        assert nap.resting
    finally:
        manager.stop(reset_to_neutral=False)


def test_nothing_moves_before_exit_unless_a_limp_body_was_pushed() -> None:
    """At front, awake, or never napped: the exit step does nothing."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        nap.front_before_exit()  # awake
        nap.nap()
        robot.body_yaw = float(np.deg2rad(1.5))
        start = len(robot.calls)
        nap.front_before_exit()
        assert robot.calls[start:] == []
    finally:
        manager.stop(reset_to_neutral=False)


def test_a_body_left_at_front_while_limp_needs_no_turn() -> None:
    """Within 2°, the wake-up move runs straight after the motors come on."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        nap.nap()
        robot.body_yaw = float(np.deg2rad(1.5))
        start = len(robot.calls)
        nap.wake()
        assert robot.calls[start:] == ["enable_motors", "wake_up", "enable_wobbling"]
    finally:
        manager.stop(reset_to_neutral=False)


def test_motors_that_do_not_come_on_leave_the_robot_napping() -> None:
    """No goto runs on limp motors, and the loop does not start."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        nap.nap()
        robot.enable_motors = MagicMock(side_effect=RuntimeError("no answer"))  # type: ignore[method-assign]
        start = len(robot.calls)
        assert "could not wake up" in nap.wake()["error"]
        assert nap.napping and robot.calls[start:] == []
        assert manager._thread is None
    finally:
        manager.stop(reset_to_neutral=False)


def test_a_turn_after_waking_runs_safely() -> None:
    """After a nap, the movement loop turns the body as before, within the rate limit."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        nap.nap()
        nap.wake()
        start = len(robot.ik_bodies)
        manager.queue_body_turn(lambda _home: BODY_HOME_LIMIT)
        _wait(lambda: manager.body_home_yaw == pytest.approx(BODY_HOME_LIMIT))
        _wait(lambda: robot.ik_bodies[-1] == pytest.approx(BODY_HOME_LIMIT, abs=np.deg2rad(0.5)), timeout=5.0)
        assert_safe_bodies(robot.ik_bodies[start:], REAL_TICK_STEP)
    finally:
        manager.stop(reset_to_neutral=False)


def test_face_following_stops_for_a_nap_and_comes_back_after(monkeypatch: pytest.MonkeyPatch) -> None:
    """Face following is stopped before parking and started again once awake."""
    monkeypatch.setattr(moves.config, "FACE_FOLLOWING_ENABLED", True)
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        manager.set_head_tracking(True)
        _wait(lambda: manager._head_tracking)
        nap.nap()
        assert [event for event, _, _ in robot.tracking] == ["start", "stop"]
        assert not manager._head_tracking
        nap.wake()
        _wait(lambda: manager._head_tracking)
        assert [event for event, _, _ in robot.tracking] == ["start", "stop", "start"]
    finally:
        manager.stop(reset_to_neutral=False)


def test_a_body_that_cannot_park_skips_the_sleep_move_and_keeps_moving() -> None:
    """If the body cannot be brought to front, there is no sleep move and the movement loop runs again."""
    robot = FakeRobot(80.0)
    manager = MagicMock()
    manager.head_tracking_enabled = False
    manager.park_body_at_front.return_value = False
    nap = NapController(robot, manager)

    result = nap.nap()

    assert "stayed up" in result["error"]
    assert not nap.napping
    assert "goto_sleep" not in robot.calls
    manager.start.assert_called_once()
    assert robot.calls == ["disable_wobbling", "enable_wobbling"]


def test_a_failed_wake_up_move_keeps_napping_without_starting_the_loop() -> None:
    """The loop would pull a robot still down in the sleep pose up with its return to rest: it stays stopped."""
    robot = MagicMock()
    robot.wake_up.side_effect = RuntimeError("busy")
    manager = MagicMock()
    manager.head_tracking_enabled = False
    nap = NapController(robot, manager)
    nap.nap()
    manager.start.reset_mock()

    assert "could not wake up" in nap.wake()["error"]
    assert nap.napping
    manager.start.assert_not_called()


def test_a_failed_sleep_move_gets_up_at_the_sdk_pace_before_the_loop_restarts() -> None:
    """The head may be partway down: the SDK's wake-up move lifts it before the return to rest would, quickly."""
    robot = MagicMock()
    robot.goto_sleep.side_effect = RuntimeError("timeout")
    manager = MagicMock()
    manager.head_tracking_enabled = False
    manager.park_body_at_front.return_value = True
    order: list[str] = []
    robot.wake_up.side_effect = lambda: order.append("wake_up")
    manager.start.side_effect = lambda: order.append("start")
    nap = NapController(robot, manager)

    assert "sleep move failed" in nap.nap()["error"]
    assert order == ["wake_up", "start"]
    assert not nap.napping


def test_a_failed_sleep_move_that_cannot_get_up_stays_down_until_woken() -> None:
    """If the wake-up move fails too, the loop stays stopped rather than pull the head up with its return to rest."""
    robot = MagicMock()
    robot.goto_sleep.side_effect = RuntimeError("timeout")
    robot.wake_up.side_effect = RuntimeError("timeout")
    manager = MagicMock()
    manager.head_tracking_enabled = False
    manager.park_body_at_front.return_value = True
    nap = NapController(robot, manager)

    assert "stay down" in nap.nap()["error"]
    assert nap.napping
    manager.start.assert_not_called()


def test_a_loop_that_will_not_restart_is_retried_by_the_next_wake() -> None:
    """Up, but the movement loop would not start: still napping, so the next wake only retries starting it."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        nap.nap()
        start = manager.start
        manager.start = MagicMock(side_effect=RuntimeError("no pose"))  # type: ignore[method-assign]
        assert "try again" in nap.wake()["error"]
        assert nap.napping and not nap.lying_down()
        with pytest.raises(moves.MoveRefused):  # and a tool hears it, rather than a move silently dropped
            manager.queue_move(MagicMock())
        wake_ups = robot.calls.count("wake_up")

        assert not nap.resting  # up: shutdown must not take it for lying in the sleep pose

        manager.start = start  # type: ignore[method-assign]
        assert nap.wake() == {"status": "awake"}
        assert robot.calls.count("wake_up") == wake_ups  # already up: no second wake-up move
        assert not nap.napping and manager._thread is not None
    finally:
        manager.stop(reset_to_neutral=False)


def test_a_nap_asked_for_while_up_with_the_loop_stopped_lies_down() -> None:
    """Up but stopped is not napping as far as the user can see: a nap goes down again, then wakes as usual."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    try:
        nap.nap()
        start = manager.start
        manager.start = MagicMock(side_effect=RuntimeError("no pose"))  # type: ignore[method-assign]
        nap.wake()
        assert nap.napping and not nap.resting
        sleeps = robot.calls.count("goto_sleep")

        assert nap.nap()["status"].startswith("napping")
        assert robot.calls.count("goto_sleep") == sleeps + 1 and nap.resting and not robot.motors_on

        manager.start = start  # type: ignore[method-assign]
        assert nap.wake() == {"status": "awake"}
        assert not nap.napping and manager._thread is not None
    finally:
        manager.stop(reset_to_neutral=False)


@pytest.mark.asyncio
async def test_a_moving_tool_retries_a_stopped_loop_then_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    """A moving tool after a failed restart gets the loop going and moves, or says it cannot."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    deps = ToolDependencies(reachy_mini=robot, movement_manager=manager, nap=nap)  # type: ignore[arg-type]
    monkeypatch.setattr(core_tools, "get_tools", lambda: {"move_head": MoveHead()})
    try:
        nap.nap()
        start = manager.start
        manager.start = MagicMock(side_effect=RuntimeError("no pose"))  # type: ignore[method-assign]
        nap.wake()
        result = await core_tools.dispatch_tool_call("move_head", '{"direction": "left"}', deps)
        assert "could not restart" in result["error"]

        manager.start = start  # type: ignore[method-assign]
        assert await core_tools.dispatch_tool_call("move_head", '{"direction": "left"}', deps) == {
            "status": "looking left"
        }
    finally:
        manager.stop(reset_to_neutral=False)


@pytest.mark.asyncio
async def test_a_move_refused_by_a_stopped_loop_is_a_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shutting down, the loop is stopped: a moving tool says so instead of reporting success."""
    from reachy_mini_conversation_app.tools.dance import Dance

    robot = FakeRobot(0.0)
    manager = _started(robot)
    manager.park_body_at_front()
    deps = ToolDependencies(reachy_mini=robot, movement_manager=manager)  # type: ignore[arg-type]
    monkeypatch.setattr(core_tools, "get_tools", lambda: {"move_head": MoveHead(), "dance": Dance()})
    for name, args in (("move_head", '{"direction": "left"}'), ("dance", "{}")):
        result = await core_tools.dispatch_tool_call(name, args, deps)
        assert "can't move right now" in result["error"], name


def test_the_turn_that_asked_for_the_nap_does_not_wake_it() -> None:
    """Speech that began before the nap asked for it; speech after it, or of unknown start, is new."""
    nap = NapController(MagicMock(), MagicMock(head_tracking_enabled=False))
    before = time.monotonic()
    nap.nap()
    assert nap.spoken_before_nap(before)
    assert not nap.spoken_before_nap(time.monotonic())
    assert not nap.spoken_before_nap(None)


def test_a_closed_controller_neither_naps_nor_wakes() -> None:
    """Once the app stops, naps and wakes are refused; a nap in place stays."""
    robot = MagicMock()
    nap = NapController(robot, MagicMock(head_tracking_enabled=False))
    nap.nap()
    nap.close()
    assert "shutting down" in nap.wake()["error"]
    assert nap.napping
    robot.wake_up.assert_not_called()


# --- the tools and what wakes the robot --------------------------------------------------------------------------


def _napping_deps() -> tuple[ToolDependencies, MagicMock]:
    nap = MagicMock()
    nap.napping = True
    nap.lying_down.return_value = False
    nap.wake.return_value = {"status": "awake"}
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), nap=nap)
    return deps, nap


@pytest.mark.asyncio
async def test_a_moving_tool_wakes_a_napping_robot_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """move_head while napping: the robot is woken, then the move is queued."""
    deps, nap = _napping_deps()
    order: list[str] = []
    nap.wake.side_effect = lambda: order.append("wake") or {"status": "awake"}
    deps.movement_manager.queue_move.side_effect = lambda _move: order.append("move")
    monkeypatch.setattr(core_tools, "get_tools", lambda: {"move_head": MoveHead()})

    result = await core_tools.dispatch_tool_call("move_head", '{"direction": "left"}', deps)

    assert result == {"status": "looking left"}
    assert order == ["wake", "move"]


@pytest.mark.asyncio
async def test_a_moving_tool_reports_a_failed_wake_and_does_not_move(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the robot cannot get up, the tool says so instead of queueing a move nobody runs."""
    deps, nap = _napping_deps()
    nap.wake.return_value = {"error": "busy"}
    monkeypatch.setattr(core_tools, "get_tools", lambda: {"move_head": MoveHead()})

    result = await core_tools.dispatch_tool_call("move_head", '{"direction": "left"}', deps)

    assert "napping" in result["error"]
    deps.movement_manager.queue_move.assert_not_called()


@pytest.mark.asyncio
async def test_a_tool_that_does_not_move_leaves_the_nap_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Asking for the time does not wake the robot."""
    deps, nap = _napping_deps()
    tool = MagicMock(moves_robot=False, return_value=asyncio.sleep(0, result={"ok": True}))
    tool.wakes_robot.return_value = False
    monkeypatch.setattr(core_tools, "get_tools", lambda: {"get_time": tool})

    assert await core_tools.dispatch_tool_call("get_time", "{}", deps) == {"ok": True}
    nap.wake.assert_not_called()


@pytest.mark.asyncio
async def test_a_moving_tool_called_with_the_nap_does_not_undo_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A gesture in the same reply as the nap is skipped instead of getting the robot straight back up."""
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    deps = ToolDependencies(reachy_mini=robot, movement_manager=manager, nap=nap)  # type: ignore[arg-type]
    monkeypatch.setattr(core_tools, "get_tools", lambda: {"move_head": MoveHead()})
    try:
        nap.nap()
        result = await core_tools.dispatch_tool_call("move_head", '{"direction": "left"}', deps)
        assert "lying down for a nap" in result["status"]
        assert nap.napping and "wake_up" not in robot.calls

        # Later, a moving tool is a new request: it wakes the robot.
        monkeypatch.setattr("reachy_mini_conversation_app.napping.NAP_SETTLE_S", 0.0)
        assert await core_tools.dispatch_tool_call("move_head", '{"direction": "left"}', deps) == {
            "status": "looking left"
        }
        assert not nap.napping and "wake_up" in robot.calls
    finally:
        manager.stop(reset_to_neutral=False)


@pytest.mark.asyncio
async def test_stopping_face_following_while_napping_does_not_wake_and_sticks(monkeypatch: pytest.MonkeyPatch) -> None:
    """'Stop following me' during a nap leaves the robot down, and following stays off once it wakes."""
    from reachy_mini_conversation_app.tools.head_tracking import HeadTracking

    monkeypatch.setattr(moves.config, "FACE_FOLLOWING_ENABLED", True)
    monkeypatch.setattr("reachy_mini_conversation_app.napping.NAP_SETTLE_S", 0.0)
    robot = FakeRobot(0.0)
    manager = _started(robot)
    nap = NapController(robot, manager)
    deps = ToolDependencies(reachy_mini=robot, movement_manager=manager, nap=nap)  # type: ignore[arg-type]
    monkeypatch.setattr(core_tools, "get_tools", lambda: {"head_tracking": HeadTracking()})
    try:
        manager.set_head_tracking(True)
        _wait(lambda: manager._head_tracking)
        nap.nap()
        result = await core_tools.dispatch_tool_call("head_tracking", '{"enabled": false}', deps)
        assert result == {"status": "stopped following"}
        assert nap.napping
        nap.wake()
        time.sleep(0.3)
        assert [event for event, _, _ in robot.tracking] == ["start", "stop"]
        assert not manager._head_tracking
    finally:
        manager.stop(reset_to_neutral=False)


def test_asking_to_follow_where_following_is_switched_off_does_not_wake(monkeypatch: pytest.MonkeyPatch) -> None:
    """head_tracking only refuses there: no reason to get up for it."""
    from reachy_mini_conversation_app.tools.head_tracking import HeadTracking

    monkeypatch.setattr(moves.config, "FACE_FOLLOWING_ENABLED", False)
    assert not HeadTracking().wakes_robot({"enabled": True})
    monkeypatch.setattr(moves.config, "FACE_FOLLOWING_ENABLED", True)
    assert HeadTracking().wakes_robot({"enabled": True})
    assert not HeadTracking().wakes_robot({"enabled": False})


def test_every_tool_that_moves_the_robot_wakes_it() -> None:
    """The built-in motion tools are marked; nap, wake_up and go_to_sleep handle the nap themselves."""
    from reachy_mini_conversation_app.tools.dance import Dance
    from reachy_mini_conversation_app.tools.turn_body import TurnBody
    from reachy_mini_conversation_app.tools.sweep_look import SweepLook
    from reachy_mini_conversation_app.tools.play_emotion import PlayEmotion
    from reachy_mini_conversation_app.tools.head_tracking import HeadTracking

    for tool in (Dance, TurnBody, SweepLook, PlayEmotion, HeadTracking, MoveHead):
        assert tool.moves_robot, tool.name
    for tool in (Nap, WakeUp, GoToSleep):
        assert not tool.moves_robot, tool.name


@pytest.mark.asyncio
async def test_the_camera_gets_a_napping_robot_up_to_look(monkeypatch: pytest.MonkeyPatch) -> None:
    """Asleep, the head faces the floor: a picture wakes the robot first, unless asked with the nap."""
    from reachy_mini_conversation_app.tools.camera import Camera

    deps, nap = _napping_deps()
    deps.camera_enabled = True
    deps.reachy_mini.media.get_frame_jpeg.return_value = b"jpeg"
    monkeypatch.setattr(core_tools, "get_tools", lambda: {"camera": Camera()})

    result = await core_tools.dispatch_tool_call("camera", '{"question": "what do you see?"}', deps)
    assert "b64_im" in result
    nap.wake.assert_called_once()

    nap.wake.reset_mock()
    nap.napping = True
    nap.lying_down.return_value = True
    result = await core_tools.dispatch_tool_call("camera", '{"question": "what do you see?"}', deps)
    assert "lying down for a nap" in result["status"]
    nap.wake.assert_not_called()


@pytest.mark.asyncio
async def test_nap_and_wake_up_tools_call_the_controller() -> None:
    """The tools hand over to the nap controller, off the event loop."""
    nap = MagicMock()
    nap.nap.return_value = {"status": "napping"}
    nap.wake.return_value = {"status": "awake"}
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), nap=nap)
    assert await Nap()(deps) == {"status": "napping"}
    assert await WakeUp()(deps) == {"status": "awake"}
    no_nap = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    assert "unavailable" in (await Nap()(no_nap))["error"]
    assert "unavailable" in (await WakeUp()(no_nap))["error"]


def test_the_descriptions_tell_a_nap_from_a_shutdown() -> None:
    """A plain 'go to sleep' is a nap; shutting down is go_to_sleep."""
    assert "go to sleep" in Nap.description and "go_to_sleep" in Nap.description
    assert "nap instead" in GoToSleep.description and "power off" in GoToSleep.description


def test_holding_the_mic_for_a_sound_keeps_the_longest_hold() -> None:
    """A sound the robot plays (the yawn) holds the mic for its length plus the tail; a shorter hold keeps it."""
    nap = NapController(FakeRobot(0.0), MagicMock())
    assert not nap.mic_held
    nap.hold_mic_for(5.0)
    assert nap.mic_held
    until = nap._mic_held_until
    assert until == pytest.approx(time.monotonic() + 5.0 + napping.MIC_TAIL_S, abs=0.1)
    nap.hold_mic_for(1.0)
    assert nap._mic_held_until == until
