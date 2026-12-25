"""A simulated robot and clock to step the movement manager tick by tick, checked through the SDK's kinematics."""

from __future__ import annotations
import time
from types import SimpleNamespace
from typing import Any
from dataclasses import field, dataclass

import numpy as np
from numpy.typing import NDArray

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
_KINEMATICS = AnalyticalKinematics(automatic_body_yaw=True)


def facing(yaw_deg: float) -> NDArray[np.float64]:
    """Return a neutral head turned to ``yaw_deg`` from front."""
    return turn_about_vertical(np.eye(4), float(np.deg2rad(yaw_deg)))


class FakeRobot:
    """Holds whatever it was last told, as a robot that tracks its targets perfectly."""

    def __init__(self, body_deg: float = 0.0, head: NDArray[Any] | None = None) -> None:
        """Start with the body at ``body_deg`` and the head facing the same way, unless ``head`` is given."""
        self.body_yaw = float(np.deg2rad(body_deg))
        self.head = facing(body_deg) if head is None else np.asarray(head, dtype=np.float64)
        self.antennas: tuple[float, float] = REST_ANTENNAS
        self.tracking: list[tuple[str, float]] = []

    def set_target(self, head: NDArray[Any], antennas: Any, body_yaw: float) -> None:
        """Take the commanded pose as the pose held."""
        self.head = np.asarray(head, dtype=np.float64).copy()
        self.antennas = (float(antennas[0]), float(antennas[1]))
        self.body_yaw = float(body_yaw)

    def get_current_head_pose(self) -> NDArray[np.float64]:
        """Return the head pose held."""
        return self.head.copy()

    def get_current_joint_positions(self) -> tuple[list[float], list[float]]:
        """Return the joints held, body yaw first."""
        return [self.body_yaw, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], list(self.antennas)

    def start_head_tracking(self, weight: float = 1.0) -> None:
        """Record that face following started, and the body yaw then."""
        self.tracking.append(("start", self.body_yaw))

    def stop_head_tracking(self) -> None:
        """Record that face following stopped, and the body yaw then."""
        self.tracking.append(("stop", self.body_yaw))

    def get_tracked_face(self, wait: bool = False) -> Any:
        """Report no face."""
        return SimpleNamespace(detected=False)


@dataclass
class Trace:
    """What the kinematics made of each tick's command."""

    ik_body: list[float] = field(default_factory=list)  # radians
    head_yaw: list[float] = field(default_factory=list)  # radians, unwrapped

    def degrees(self) -> NDArray[np.float64]:
        """Return the body yaws in degrees."""
        return np.degrees(np.asarray(self.ik_body))

    def assert_safe(self, max_step: float = MAX_BODY_YAW_SPEED * TICK + 1e-6) -> None:
        """Check the body moved no faster than the guard allows and stayed in its limit, and the head never wrapped."""
        body = np.asarray(self.ik_body)
        assert np.all(np.abs(body) <= SAFE_BODY_YAW + 1e-6), f"body left the limit: {np.degrees(body).max():.1f}°"
        steps = np.abs(np.diff(body))
        assert steps.max(initial=0.0) <= max_step, f"body moved {np.degrees(steps.max()):.2f}° in one tick"
        assert np.all(np.abs(np.asarray(self.head_yaw)) < np.deg2rad(171.0))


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
            self.manager._seed_from_robot()

    def run(self, seconds: float, trace: Trace | None = None) -> Trace:
        """Step the control loop for ``seconds``, recording the body the kinematics would give each tick."""
        trace = trace if trace is not None else Trace()
        for _ in range(int(round(seconds / TICK))):
            self.t += TICK
            self.manager._tick(self.t)
            joints = _KINEMATICS.ik(self.robot.head, body_yaw=self.robot.body_yaw)
            trace.ik_body.append(float(joints[0]))
            yaw = head_yaw(self.robot.head)
            if trace.head_yaw:
                yaw = float(np.unwrap([trace.head_yaw[-1], yaw])[1])
            trace.head_yaw.append(yaw)
        return trace

    @property
    def body_deg(self) -> float:
        """Return the body yaw the robot holds, in degrees."""
        return float(np.degrees(self.robot.body_yaw))
