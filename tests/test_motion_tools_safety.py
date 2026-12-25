"""The motion tools stepped tick by tick through the SDK's kinematics, from a body turned as far as it goes."""

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from body_rig import TICK, Rig, FakeRobot
from numpy.typing import NDArray

import reachy_mini_conversation_app.moves as moves
from reachy_mini_conversation_app.moves import (
    REST_ANTENNAS,
    BODY_HOME_LIMIT,
    ANTENNA_RAD_PER_S,
    MAX_RELATIVE_HEAD_YAW,
    head_yaw,
)
from reachy_mini_conversation_app.tools.look import HOLD_SECONDS, LOOK_DEG_PER_S, Look
from reachy_mini_conversation_app.tools.nod_yes import NodYes
from reachy_mini_conversation_app.tools.antennas import DROOPY, PERKED, CURIOUS, MoveAntennas
from reachy_mini_conversation_app.tools.shake_no import ShakeNo
from reachy_mini_conversation_app.tools.move_head import MoveHead
from reachy_mini_conversation_app.tools.turn_body import TurnBody
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


LIMIT_DEG = float(np.degrees(BODY_HOME_LIMIT))
BODIES = [0.0, LIMIT_DEG, -LIMIT_DEG]


def _deps(rig: Rig) -> ToolDependencies:
    return ToolDependencies(reachy_mini=rig.robot, movement_manager=rig.manager)  # type: ignore[arg-type]


def _relative_yaw_deg(rig: Rig) -> float:
    return float(np.degrees(head_yaw(rig.robot.head) - rig.robot.body_yaw))


def _elevation_deg(head: Any) -> float:
    """Return how far the head's forward axis points above the horizontal."""
    return float(np.degrees(np.arcsin(np.clip(head[2, 0], -1.0, 1.0))))


# --- look ----------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("body_deg", BODIES)
@pytest.mark.parametrize(("yaw", "pitch", "roll"), [(49, 30, 25), (-49, -30, -25), (49, -30, 25), (-49, 30, -25)])
async def test_look_to_its_limits_keeps_the_body_while_speaking(
    body_deg: float, yaw: float, pitch: float, roll: float
) -> None:
    """The furthest look, with the speech wobble on, leaves the body where it faces and the head clear of the back."""
    rig = Rig(FakeRobot(body_deg))
    rig.robot.wobble = True
    trace = rig.run(0.5)
    result = await Look()(_deps(rig), yaw=yaw, pitch=pitch, roll=roll)
    assert (result["yaw_deg"], result["pitch_deg"], result["roll_deg"]) == (yaw, pitch, roll)
    trace = rig.run(3.0, trace)
    trace.assert_safe()
    assert np.ptp(trace.degrees()) < 0.5  # the body never moved
    assert rig.body_deg == pytest.approx(body_deg, abs=0.5)


@pytest.mark.asyncio
@pytest.mark.parametrize("body_deg", BODIES)
async def test_look_reaches_the_pose_relative_to_the_body_holds_it_then_relaxes(body_deg: float) -> None:
    """Yaw left and pitch up are relative to the body; the pose holds, then breathing brings the head back."""
    rig = Rig(FakeRobot(body_deg))
    await Look()(_deps(rig), yaw=30, pitch=15)
    trace = rig.run(2.0)
    assert _relative_yaw_deg(rig) == pytest.approx(30.0, abs=1.0)
    assert _elevation_deg(rig.robot.head) == pytest.approx(15.0, abs=1.0)
    trace = rig.run(HOLD_SECONDS - 1.0, trace)
    assert _relative_yaw_deg(rig) == pytest.approx(30.0, abs=1.0)  # still held
    trace = rig.run(4.0, trace)
    trace.assert_safe()
    assert abs(_relative_yaw_deg(rig)) < 2.0 and abs(_elevation_deg(rig.robot.head)) < 2.0
    assert rig.body_deg == pytest.approx(body_deg, abs=0.5)


@pytest.mark.asyncio
async def test_look_after_turning_left_keeps_the_turned_body() -> None:
    """turn_body left, then a look right: the body stays turned, the head looks right of it."""
    rig = Rig(FakeRobot(0.0))
    await TurnBody()(_deps(rig), direction="left", degrees=90)
    trace = rig.run(4.0)
    await Look()(_deps(rig), yaw=-40, roll=-20)
    trace = rig.run(3.0, trace)
    trace.assert_safe()
    assert rig.body_deg == pytest.approx(LIMIT_DEG, abs=0.5)
    assert _relative_yaw_deg(rig) == pytest.approx(-40.0, abs=3.0)  # rolled, the head reads a little more yaw
    assert rig.manager.body_home_yaw == pytest.approx(BODY_HOME_LIMIT)


@pytest.mark.asyncio
async def test_a_move_queued_during_the_hold_cuts_it_short() -> None:
    """The next move does not wait for the hold to end."""
    rig = Rig(FakeRobot(0.0))
    await Look()(_deps(rig), yaw=30)
    trace = rig.run(1.5)
    await Look()(_deps(rig), yaw=-30)
    trace = rig.run(1.5, trace)
    trace.assert_safe()
    assert _relative_yaw_deg(rig) == pytest.approx(-30.0, abs=1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("body_deg", BODIES)
async def test_a_look_from_one_side_to_the_other_keeps_its_pace(body_deg: float) -> None:
    """A look across, cutting the hold of a look to the other side, is paced by the whole swing, not its end."""
    rig = Rig(FakeRobot(body_deg))
    await Look()(_deps(rig), yaw=-45)
    rig.run(2.5)
    start = len(rig.robot.heads)
    await Look()(_deps(rig), yaw=45)
    trace = rig.run(4.0)
    trace.assert_safe()
    speeds = _rotation_speeds_deg(rig.robot.heads[start:])
    # Minimum-jerk peaks at 1.875 times its average speed.
    assert speeds.max() < 1.875 * LOOK_DEG_PER_S * 1.1
    assert _relative_yaw_deg(rig) == pytest.approx(45.0, abs=1.5)
    assert np.ptp(trace.degrees()) < 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize("body_deg", BODIES)
async def test_a_glance_across_from_a_look_to_the_other_side_keeps_its_pace(body_deg: float) -> None:
    """move_head is paced by the whole swing too: from a look 45° right, a glance left turns 85° gently."""
    rig = Rig(FakeRobot(body_deg))
    await Look()(_deps(rig), yaw=-45)
    rig.run(2.5)
    start = len(rig.robot.heads)
    await MoveHead()(_deps(rig), direction="left")
    trace = rig.run(4.0)
    trace.assert_safe()
    speeds = _rotation_speeds_deg(rig.robot.heads[start:])
    assert speeds.max() < 1.875 * LOOK_DEG_PER_S * 1.1
    assert np.ptp(trace.degrees()) < 0.5


@pytest.mark.asyncio
async def test_look_clamps_to_its_limits_and_says_so() -> None:
    """Angles past the limits stop there; the yaw limit is the guard's limit for the head relative to the body."""
    manager = MagicMock()
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=manager)
    result = await Look()(deps, yaw=80, pitch=-60, roll=10)
    assert result["yaw_deg"] == np.floor(np.degrees(MAX_RELATIVE_HEAD_YAW)) == 49
    assert result["pitch_deg"] == -30 and result["roll_deg"] == 10
    assert "yaw" in result["note"] and "pitch" in result["note"]
    manager.set_head_tracking.assert_called_once_with(False)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [{"yaw": "left"}, {"pitch": True}, {"roll": float("nan")}])
async def test_look_rejects_angles_that_are_not_numbers(bad: dict[str, Any]) -> None:
    """Nothing is queued for a bad argument."""
    manager = MagicMock()
    result = await Look()(ToolDependencies(reachy_mini=MagicMock(), movement_manager=manager), **bad)
    assert "error" in result
    manager.queue_move.assert_not_called()


# --- antennas ------------------------------------------------------------------------------------------------------


def _assert_gentle_antennas(robot: FakeRobot, start: int = 0, seconds: float | None = None) -> None:
    """For ``seconds`` from tick ``start``, the antennas move no faster than an antenna step's minimum-jerk peak.

    Only the antenna move is checked: idle breathing has a jump of its own as it ends its glide to rest.
    """
    end = None if seconds is None else start + int(round(seconds / TICK))
    log = np.asarray(robot.antenna_log[start:end])
    assert np.abs(np.diff(log, axis=0)).max(initial=0.0) <= ANTENNA_RAD_PER_S * 1.875 * TICK * 1.05


@pytest.mark.asyncio
@pytest.mark.parametrize("body_deg", BODIES)
@pytest.mark.parametrize(("preset", "target"), [("up", PERKED), ("down", DROOPY), ("curious", CURIOUS)])
async def test_an_antenna_preset_leaves_the_head_and_body_alone(body_deg: float, preset: str, target: Any) -> None:
    """Only the antennas move, gently; the head keeps its pose relative to the body, which keeps its facing."""
    rig = Rig(FakeRobot(body_deg))
    trace = rig.run(0.5)
    head_before = rig.robot.head.copy()
    start = len(rig.robot.antenna_log)
    assert (await MoveAntennas()(_deps(rig), preset=preset))["status"] == f"antennas {preset}"
    trace = rig.run(2.0, trace)
    trace.assert_safe()
    assert rig.robot.antennas == pytest.approx(target, abs=1e-3)
    np.testing.assert_allclose(rig.robot.head, head_before, atol=1e-6)
    assert np.ptp(trace.degrees()) < 1e-6
    _assert_gentle_antennas(rig.robot, start, 2.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("body_deg", BODIES)
async def test_a_wiggle_while_speaking_is_safe_and_ends_at_rest(body_deg: float) -> None:
    """A wiggle with the speech wobble on moves nothing but the antennas, which end back at rest."""
    rig = Rig(FakeRobot(body_deg))
    rig.robot.wobble = True
    trace = rig.run(0.5)
    start = len(rig.robot.antenna_log)
    await MoveAntennas()(_deps(rig), preset="wiggle")
    trace = rig.run(4.0, trace)
    trace.assert_safe()
    assert np.ptp(trace.degrees()) < 0.5
    log = np.asarray(rig.robot.antenna_log)
    assert np.ptp(log[:, 0]) > 0.5  # it did wiggle
    _assert_gentle_antennas(rig.robot, start, 2.8)
    assert log[start + int(2.9 / TICK)] == pytest.approx(REST_ANTENNAS, abs=1e-3)


@pytest.mark.asyncio
async def test_antennas_after_turning_left_and_a_look_keep_both() -> None:
    """turn_body left, look, then antennas: the body stays turned and the head keeps the look while they move."""
    rig = Rig(FakeRobot(0.0))
    await TurnBody()(_deps(rig), direction="left", degrees=90)
    trace = rig.run(4.0)
    await Look()(_deps(rig), yaw=-30)
    trace = rig.run(2.0, trace)
    await MoveAntennas()(_deps(rig), preset="down")
    trace = rig.run(2.0, trace)
    trace.assert_safe()
    assert rig.body_deg == pytest.approx(LIMIT_DEG, abs=0.5)
    assert _relative_yaw_deg(rig) == pytest.approx(-30.0, abs=1.0)
    assert rig.robot.antennas == pytest.approx(DROOPY, abs=1e-3)


@pytest.mark.asyncio
async def test_antennas_hold_then_relax_to_breathing() -> None:
    """After its hold, the pose gives way to idle breathing, which brings the antennas back around rest."""
    rig = Rig(FakeRobot(0.0))
    await MoveAntennas()(_deps(rig), preset="down")
    rig.run(2.0)
    assert rig.robot.antennas == pytest.approx(DROOPY, abs=1e-3)
    rig.run(5.0)
    assert np.max(np.abs(np.subtract(rig.robot.antennas, REST_ANTENNAS))) < np.deg2rad(16.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("preset", ["up", "down", "curious"])
async def test_no_antenna_jumps_when_breathing_takes_over(preset: str) -> None:
    """From the hold back to idle breathing, through its glide and into its sway, every antenna step is small."""
    rig = Rig(FakeRobot(0.0))
    await MoveAntennas()(_deps(rig), preset=preset)
    rig.run(10.0)
    # From the end of the move's own swing (its speed is checked above) through the hold and the hand-over.
    log = np.asarray(rig.robot.antenna_log)[int(1.5 / TICK) :]
    assert np.abs(np.diff(log, axis=0)).max() < np.deg2rad(1.5)


@pytest.mark.asyncio
async def test_raw_antenna_angles_tip_forward_for_positive_and_are_clamped() -> None:
    """left/right degrees: positive tips each antenna forward; past 80° they stop there."""
    rig = Rig(FakeRobot(0.0))
    result = await MoveAntennas()(_deps(rig), left=30, right=-120)
    assert result == {"status": "antennas set", "left_deg": 30, "right_deg": -80}
    rig.run(2.0)
    assert rig.robot.antennas == pytest.approx((np.deg2rad(-80.0), np.deg2rad(-30.0)), abs=1e-3)
    _assert_gentle_antennas(rig.robot, 0, 2.0)


@pytest.mark.asyncio
async def test_antennas_keep_face_following(monkeypatch: pytest.MonkeyPatch) -> None:
    """The antennas do not set the head, so face following carries on through them."""
    monkeypatch.setattr(moves.config, "FACE_FOLLOWING_ENABLED", True)
    rig = Rig(FakeRobot(0.0))
    rig.manager.set_head_tracking(True)
    rig.run(0.5)
    await MoveAntennas()(_deps(rig), preset="up")
    rig.run(2.0)
    assert [event for event, _, _ in rig.robot.tracking] == ["start"]
    assert rig.robot.antennas == pytest.approx(PERKED, abs=1e-3)


@pytest.mark.asyncio
async def test_speaking_during_an_antenna_move_holds_the_head_on_the_followed_face(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Speech starting mid-move pauses following where the head looks now, not where it was when the move began."""
    monkeypatch.setattr(moves.config, "FACE_FOLLOWING_ENABLED", True)
    rig = Rig(FakeRobot(0.0))
    rig.robot.face_deg = 0.0
    rig.robot.face_target_deg = 35.0
    rig.manager.set_head_tracking(True)
    rig.run(0.5)
    await MoveAntennas()(_deps(rig), preset="up")
    trace = rig.run(1.5)  # following carries the head on toward the face
    start = len(rig.robot.heads)
    rig.manager.set_speaking(True)
    rig.robot.wobble = True
    trace = rig.run(4.0, trace)
    trace.assert_safe()
    assert _rotation_speeds_deg(rig.robot.heads[start - 1 :]).max() < 120.0


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [{}, {"preset": "sideways"}, {"left": "up"}, {"right": float("inf")}])
async def test_antennas_reject_bad_arguments(bad: dict[str, Any]) -> None:
    """Nothing is queued for a bad or missing argument."""
    manager = MagicMock()
    result = await MoveAntennas()(ToolDependencies(reachy_mini=MagicMock(), movement_manager=manager), **bad)
    assert "error" in result
    manager.queue_move.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("alias", "preset"), [("perked", "up"), ("droopy", "down")])
async def test_antenna_aliases(alias: str, preset: str) -> None:
    """'perked' and 'droopy' name the up and down presets."""
    manager = MagicMock()
    result = await MoveAntennas()(ToolDependencies(reachy_mini=MagicMock(), movement_manager=manager), preset=alias)
    assert result == {"status": f"antennas {preset}"}


# --- nod_yes / shake_no --------------------------------------------------------------------------------------------


def _rotation_speeds_deg(heads: list[Any]) -> NDArray[np.float64]:
    """Return how fast the head turned between ticks, in degrees per second, by the angle between rotations."""
    speeds = []
    for a, b in zip(heads, heads[1:]):
        relative = a[:3, :3].T @ b[:3, :3]
        speeds.append(np.degrees(np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))) / TICK)
    return np.asarray(speeds)


@pytest.mark.asyncio
@pytest.mark.parametrize("body_deg", BODIES)
@pytest.mark.parametrize("tool", [NodYes, ShakeNo])
async def test_a_nod_or_shake_while_speaking_keeps_the_body(body_deg: float, tool: Any) -> None:
    """Three swings with the speech wobble on: the body stays where it faces, within the limits."""
    rig = Rig(FakeRobot(body_deg))
    rig.manager.set_speaking(True)  # what the reply sends as it starts; face following is off, so it changes nothing
    rig.robot.wobble = True
    trace = rig.run(1.0)
    result = await tool()(_deps(rig), count=3)
    assert "3 times" in result["status"]
    trace = rig.run(3.5, trace)
    trace.assert_safe()
    assert np.ptp(trace.degrees()) < 0.5
    assert rig.body_deg == pytest.approx(body_deg, abs=0.5)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", [NodYes, ShakeNo])
async def test_a_nod_while_speaking_to_a_followed_face_stops_following_and_stays_safe(
    monkeypatch: pytest.MonkeyPatch, tool: Any
) -> None:
    """Speaking pauses face following on the user (the speaking anchor); a nod then stops following and plays."""
    monkeypatch.setattr(moves.config, "FACE_FOLLOWING_ENABLED", True)
    rig = Rig(FakeRobot(0.0))
    rig.robot.face_deg = 0.0
    rig.robot.face_target_deg = 30.0
    rig.manager.set_head_tracking(True)
    trace = rig.run(2.0)
    rig.manager.set_speaking(True)
    rig.robot.wobble = True
    trace = rig.run(0.5, trace)
    assert rig.manager._track_anchor is not None
    await tool()(_deps(rig))
    trace = rig.run(3.0, trace)
    trace.assert_safe()
    assert [event for event, _, _ in rig.robot.tracking][-1] == "stop"
    assert not rig.manager._head_tracking


@pytest.mark.asyncio
@pytest.mark.parametrize("body_deg", BODIES)
@pytest.mark.parametrize(("tool", "axis"), [(NodYes, "pitch"), (ShakeNo, "yaw")])
async def test_a_nod_or_shake_swings_gently_about_the_head_pose(body_deg: float, tool: Any, axis: str) -> None:
    """After a look to the side, a nod or shake swings about that pose, under 100°/s, and returns to it."""
    rig = Rig(FakeRobot(body_deg))
    await Look()(_deps(rig), yaw=30, pitch=10)
    rig.run(2.0)
    held = rig.robot.head.copy()
    start = len(rig.robot.heads)
    await tool()(_deps(rig), count=2)
    trace = rig.run(2.5)
    trace.assert_safe()
    seconds = 2 * (0.8 if axis == "pitch" else 1.0)
    # The gesture cuts the look's hold short; it is checked from its first tick to its last.
    heads = rig.robot.heads[start : start + int(round(seconds / TICK))]
    assert _rotation_speeds_deg(heads).max() < 100.0
    assert np.ptp(trace.degrees()) < 1e-6
    swings = [
        _elevation_deg(head) - _elevation_deg(held) if axis == "pitch" else np.degrees(head_yaw(head) - head_yaw(held))
        for head in heads
    ]
    assert min(swings) < -5.0 and max(swings) > 5.0
    first = swings[int(round(0.1 / TICK))]
    assert first < 0.0 if axis == "pitch" else first > 0.0  # a nod goes down first, a shake left first
    # It ended where it began, the look's pose; breathing relaxes the head from there.
    np.testing.assert_allclose(heads[-1], held, atol=2e-3)


@pytest.mark.asyncio
@pytest.mark.parametrize("body_deg", [LIMIT_DEG, -LIMIT_DEG])
async def test_a_shake_with_the_head_at_its_limit_shrinks_instead_of_drawing_the_body(body_deg: float) -> None:
    """With the head turned 49° from the body, the shake shrinks so the head stays inside the guard's limit."""
    rig = Rig(FakeRobot(body_deg))
    await Look()(_deps(rig), yaw=49 if body_deg > 0 else -49)
    rig.run(2.0)
    await ShakeNo()(_deps(rig), count=3)
    trace = rig.run(3.5)
    trace.assert_safe()
    assert np.ptp(trace.degrees()) < 1e-6
    relative = np.degrees(np.asarray(trace.head_yaw) - np.deg2rad(body_deg))
    assert np.abs(relative).max() <= np.degrees(MAX_RELATIVE_HEAD_YAW) + 1e-6


@pytest.mark.asyncio
async def test_a_nod_after_turning_left_keeps_the_turned_body() -> None:
    """turn_body left, then a nod: the body stays turned through it."""
    rig = Rig(FakeRobot(0.0))
    await TurnBody()(_deps(rig), direction="left", degrees=90)
    await NodYes()(_deps(rig))
    trace = rig.run(8.0)
    trace.assert_safe()
    assert rig.body_deg == pytest.approx(LIMIT_DEG, abs=0.5)
    assert rig.manager.body_home_yaw == pytest.approx(BODY_HOME_LIMIT)


@pytest.mark.asyncio
async def test_a_nod_waits_for_a_move_in_progress_and_no_speech_gesture_plays_over_it() -> None:
    """Queued behind a glance, the nod plays after it; a speech gesture asked for meanwhile is refused."""
    rig = Rig(FakeRobot(0.0))
    await MoveHead()(_deps(rig), direction="left")
    await NodYes()(_deps(rig), count=1)
    rig.run(0.5)
    rig.manager.play_gesture(MagicMock(duration=1.0))
    rig.run(0.1)
    assert rig.manager._gesture is None
    rig.run(1.0)
    assert getattr(rig.manager.state.current_move, "axis", None) == "pitch"


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "expected"), [(None, 2), (1, 1), (3, 3), (7, 3), (0, 1), (2.4, 2)])
async def test_the_count_is_kept_between_one_and_three(value: Any, expected: int) -> None:
    """The count defaults to 2 and is clamped to 1-3."""
    manager = MagicMock()
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=manager)
    kwargs = {} if value is None else {"count": value}
    await NodYes()(deps, **kwargs)
    assert manager.queue_move.call_args.args[0].count == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", [NodYes, ShakeNo])
async def test_a_bad_count_is_an_error(tool: Any) -> None:
    """Nothing is queued for a count that is not a number."""
    manager = MagicMock()
    result = await tool()(ToolDependencies(reachy_mini=MagicMock(), movement_manager=manager), count="lots")
    assert "error" in result
    manager.queue_move.assert_not_called()
