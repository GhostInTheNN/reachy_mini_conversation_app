"""The motion tools stepped tick by tick through the SDK's kinematics, from a body turned as far as it goes."""

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from body_rig import TICK, Rig, FakeRobot

import reachy_mini_conversation_app.moves as moves
from reachy_mini_conversation_app.moves import (
    REST_ANTENNAS,
    BODY_HOME_LIMIT,
    ANTENNA_RAD_PER_S,
    MAX_RELATIVE_HEAD_YAW,
    head_yaw,
)
from reachy_mini_conversation_app.tools.look import HOLD_SECONDS, Look
from reachy_mini_conversation_app.tools.antennas import DROOPY, PERKED, CURIOUS, MoveAntennas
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
