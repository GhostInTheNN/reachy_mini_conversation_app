"""A simulated robot and daemon to step the movement manager tick by tick, through the SDK's kinematics.

The fake daemon does what the real one does after the app's command: face following replaces the head with its
aim, which it eases toward the face and drops at once when stopped or paused; the speech wobble is added on top;
then the kinematics, with automatic body yaw on, set the body. The robot then holds exactly that.
"""

from __future__ import annotations
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from reachy_mini.utils import create_head_pose
from reachy_mini.reachy_mini import SLEEP_HEAD_POSE, INIT_ANTENNAS_JOINT_POSITIONS, SLEEP_ANTENNAS_JOINT_POSITIONS
from reachy_mini.utils.interpolation import compose_world_offset, linear_pose_interpolation
from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics
from reachy_mini_conversation_app.moves import (
    REST_ANTENNAS,
    SAFE_BODY_YAW,
    MAX_BODY_YAW_SPEED,
    MovementManager,
    head_yaw,
    turn_about_vertical,
)


TICK = 1.0 / 60.0
TRACKING_ALPHA = 0.15  # the daemon's aim easing per tick
CAMERA_HALF_FOV_DEG = 49.0  # atan(638 / 550) from the camera's intrinsics
_KINEMATICS = AnalyticalKinematics(automatic_body_yaw=True)


def facing(yaw_deg: float) -> NDArray[np.float64]:
    """Return a neutral head turned to ``yaw_deg`` from front."""
    return turn_about_vertical(np.eye(4), float(np.deg2rad(yaw_deg)))


class FakeRobot:
    """A robot and daemon that track their targets perfectly; see the module docstring."""

    def __init__(self, body_deg: float = 0.0, head: NDArray[Any] | None = None) -> None:
        """Start with the body at ``body_deg`` and the head facing the same way, unless ``head`` is given."""
        self.body_yaw = float(np.deg2rad(body_deg))
        self.head = facing(body_deg) if head is None else np.asarray(head, dtype=np.float64)
        self.antennas: tuple[float, float] = REST_ANTENNAS
        self.tracking: list[tuple[str, float, float]] = []  # (event, weight, body yaw then)
        self.ik_bodies: list[float] = []
        self.heads: list[NDArray[np.float64]] = []  # the head each tick, as the robot holds it
        self.antenna_log: list[tuple[float, float]] = []  # the antennas each tick
        self.calls: list[str] = []  # sleep, wake-up and wobble calls, in order
        self.command_times: list[float] = []
        self.goto_calls: list[dict[str, Any]] = []
        self.motors_on = True
        # The daemon's face following
        self.tracking_enabled = False
        self.weight = 0.0
        self.aim: NDArray[np.float64] | None = None
        self.aim_target_deg: float | None = None  # the face as last seen
        self.face_deg: float | None = None  # where a face is, in degrees from front
        self.face_target_deg: float | None = None  # where it walks to, at face_speed
        self.face_speed = 30.0  # degrees per second
        # The daemon's speech wobble
        self.wobble = False
        self._wobble_t = 0.0

    def set_target(self, head: NDArray[Any], antennas: Any, body_yaw: float) -> None:
        """Run one daemon tick on the app's command."""
        self.antennas = (float(antennas[0]), float(antennas[1]))
        self.antenna_log.append(self.antennas)
        pose = np.asarray(head, dtype=np.float64)
        if self.face_deg is not None and self.face_target_deg is not None:
            step = self.face_speed * TICK
            self.face_deg += float(np.clip(self.face_target_deg - self.face_deg, -step, step))
        if self.tracking_enabled and self.weight > 0.0:
            looking = head_yaw(self.head if self.aim is None else self.aim)
            if self.face_deg is not None and abs(self.face_deg - np.degrees(looking)) <= CAMERA_HALF_FOV_DEG:
                self.aim_target_deg = self.face_deg  # in view: the daemon latches it
            if self.aim_target_deg is not None:
                start = self.head if self.aim is None else self.aim
                self.aim = linear_pose_interpolation(start, facing(self.aim_target_deg), TRACKING_ALPHA)
        if self.aim is not None and self.weight > 0.0:
            pose = linear_pose_interpolation(pose, self.aim, min(self.weight, 1.0))
        if self.wobble:
            self._wobble_t += TICK
            t = self._wobble_t
            offset = create_head_pose(
                0,
                0,
                0,
                3.375 * np.sin(2 * np.pi * 1.3 * t),
                6.75 * np.sin(2 * np.pi * 2.2 * t),
                11.25 * np.sin(2 * np.pi * 0.6 * t),
                degrees=True,
            )
            pose = compose_world_offset(pose, offset)
        self.head = pose
        self.body_yaw = float(_KINEMATICS.ik(pose, body_yaw=float(body_yaw))[0])
        self.ik_bodies.append(self.body_yaw)
        self.heads.append(self.head.copy())
        self.command_times.append(time.monotonic())

    def get_current_head_pose(self) -> NDArray[np.float64]:
        """Return the head pose held."""
        return self.head.copy()

    def get_current_joint_positions(self) -> tuple[list[float], list[float]]:
        """Return the joints held, body yaw first."""
        return [self.body_yaw, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], list(self.antennas)

    def start_head_tracking(self, weight: float = 1.0) -> None:
        """Start face following at ``weight``; weight 0 drops the aim at once, as the daemon does."""
        self.tracking.append(("start", weight, self.body_yaw))
        self.tracking_enabled = True
        self.weight = weight
        if weight <= 0.0:
            self.aim = None
            self.aim_target_deg = None

    def stop_head_tracking(self) -> None:
        """Stop face following, dropping the aim at once."""
        self.tracking.append(("stop", 0.0, self.body_yaw))
        self.tracking_enabled = False
        self.weight = 0.0
        self.aim = None
        self.aim_target_deg = None

    def get_tracked_face(self, wait: bool = False) -> Any:
        """Report the face while following."""
        return SimpleNamespace(detected=self.tracking_enabled and self.face_deg is not None)

    def goto_target(
        self,
        head: Any = None,
        antennas: Any = None,
        duration: float = 0.5,
        method: Any = None,
        body_yaw: float | None = 0.0,
    ) -> None:
        """Record a goto and end at its target, as a daemon goto would; None keeps that part as it is."""
        self.calls.append("goto_target")
        self.goto_calls.append({"duration": duration, "body_yaw": body_yaw})
        if head is not None:
            self.head = np.asarray(head, dtype=np.float64).copy()
        if antennas is not None:
            self.antennas = (float(antennas[0]), float(antennas[1]))
        if body_yaw is not None:
            self.body_yaw = float(body_yaw)

    def enable_motors(self) -> None:
        """Turn the motors on; the daemon holds the pose it finds."""
        self.calls.append("enable_motors")
        self.motors_on = True

    def disable_motors(self) -> None:
        """Turn the motors off: limp."""
        self.calls.append("disable_motors")
        self.motors_on = False

    def goto_sleep(self) -> None:
        """End in the SDK's sleep pose; its gotos leave the body yaw at front."""
        self.calls.append("goto_sleep")
        self.head = np.asarray(SLEEP_HEAD_POSE, dtype=np.float64).copy()
        self.antennas = (float(SLEEP_ANTENNAS_JOINT_POSITIONS[0]), float(SLEEP_ANTENNAS_JOINT_POSITIONS[1]))
        self.body_yaw = 0.0

    def wake_up(self) -> None:
        """End in the SDK's initial pose; its gotos leave the body yaw at front."""
        self.calls.append("wake_up")
        self.head = np.eye(4)
        self.antennas = (float(INIT_ANTENNAS_JOINT_POSITIONS[0]), float(INIT_ANTENNAS_JOINT_POSITIONS[1]))
        self.body_yaw = 0.0

    def enable_wobbling(self) -> None:
        """Record the speech wobble being turned on."""
        self.calls.append("enable_wobbling")

    def disable_wobbling(self) -> None:
        """Record the speech wobble being turned off."""
        self.calls.append("disable_wobbling")


def assert_safe_bodies(bodies: list[float], max_step: float = MAX_BODY_YAW_SPEED * TICK) -> None:
    """Check the body stayed within its limit and moved at most ``max_step`` per tick."""
    body = np.asarray(bodies)
    assert np.all(np.abs(body) <= SAFE_BODY_YAW + 1e-6), f"body left the limit: {np.degrees(body).max():.1f}°"
    steps = np.abs(np.diff(body))
    worst = int(np.argmax(steps)) if steps.size else 0
    assert steps.max(initial=0.0) <= max_step + 1e-6, (
        f"body moved {np.degrees(steps.max()):.2f}° in one tick ({np.degrees(body[worst]):.1f}° -> "
        f"{np.degrees(body[worst + 1]):.1f}°)"
    )


class Trace:
    """What the kinematics made of each tick's command."""

    def __init__(self, robot: FakeRobot) -> None:
        """Record from the robot's next command on."""
        self.robot = robot
        self.start = len(robot.ik_bodies)
        self.head_yaw: list[float] = []  # radians, unwrapped

    @property
    def ik_body(self) -> list[float]:
        """Return the body yaw the kinematics gave each tick, in radians."""
        return self.robot.ik_bodies[self.start :]

    def degrees(self) -> NDArray[np.float64]:
        """Return the body yaws in degrees."""
        return np.degrees(np.asarray(self.ik_body))

    def assert_safe(self, max_step: float = MAX_BODY_YAW_SPEED * TICK) -> None:
        """Check the body moved no faster than the guard allows and stayed in its limit, and the head never wrapped."""
        assert_safe_bodies(self.ik_body, max_step)
        assert np.all(np.abs(np.asarray(self.head_yaw)) < np.deg2rad(180.0))


class Rig:
    """A movement manager driving a FakeRobot on a simulated clock."""

    def __init__(self, robot: FakeRobot, *, seed: bool = True) -> None:
        """Drive ``robot``; ``seed`` starts from its pose as ``MovementManager.start`` does."""
        self.robot = robot
        self.t = time.monotonic()
        self.manager = MovementManager(robot)  # type: ignore[arg-type]
        self.manager._now = lambda: self.t
        self.manager.state.last_activity_time = self.t
        self.manager._last_listening_blend_time = self.t
        if seed:
            assert self.manager._seed_from_robot()

    def run(self, seconds: float, trace: Trace | None = None) -> Trace:
        """Step the control loop for ``seconds``."""
        trace = trace if trace is not None else Trace(self.robot)
        for _ in range(int(round(seconds / TICK))):
            self.t += TICK
            self.manager._tick(self.t)
            yaw = head_yaw(self.robot.head)
            if trace.head_yaw:
                yaw = float(np.unwrap([trace.head_yaw[-1], yaw])[1])
            trace.head_yaw.append(yaw)
        return trace

    @property
    def body_deg(self) -> float:
        """Return the body yaw the robot holds, in degrees."""
        return float(np.degrees(self.robot.body_yaw))
