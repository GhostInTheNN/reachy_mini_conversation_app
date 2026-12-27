"""Movement system driving sequential primary moves.

Design overview
- Primary moves (emotions, dances, goto, rest) are mutually exclusive and run
  sequentially.
- There is a single control point to the robot: `ReachyMini.set_target`.
- The control loop runs near 100 Hz and is phase-aligned via a monotonic clock.
- Idle, the robot holds still at rest: a pose left elsewhere returns there with a quick `RestMove`, then every
  tick sends the same target. Slow continuous motion makes the head shake (stick-slip in the head's ball joints,
  upstream issue pollen-robotics/reachy_mini_conversation_app#224), so the upstream `BreathingMove` only runs with
  `IDLE_MODE=breathing`. The idle routine (`idle_routine.py`) offers short moves of its own (`IdleMove`), which
  play only while nothing else does and give way to anything else.

Threading model
- A dedicated worker thread owns all real-time state and issues `set_target`
  commands.
- Other threads communicate via a command queue (enqueue moves, mark activity,
  toggle listening).

Units and frames
- Antennas and `body_yaw` are in radians.
- Head poses are in the world frame. The body has a home direction (`body_home_yaw`), within
  `BODY_HOME_LIMIT` of front: what the body faces when the app starts, then the end of the last
  body turn (`queue_body_turn`). The return to rest and the listening settle rest facing it, recorded
  emotions, gestures and dances play turned toward it, and `BodyGotoMove`s are planned relative to
  it, so a body turn stays until another turn.

Safety
- Listening freezes antennas, then blends them back on unfreeze.
- While listening, a pose left behind by a cut-off move glides slowly back to rest (`SettleMove`).
- Interpolations and blends are used to avoid jumps at all times.
- `set_target` errors are rate-limited in logs.
- Every command passes one final guard (`guard_full_body_command`): the body stays within
  `SAFE_BODY_YAW` and turns no faster than `MAX_BODY_YAW_SPEED`, and the head stays within
  `MAX_RELATIVE_HEAD_YAW` of the body and `MAX_WORLD_HEAD_YAW` of front. Past 65° from the body the
  SDK's kinematics move the body themselves, and past 180° the head's yaw wraps round, which made
  them swing the body the other way.
"""

from __future__ import annotations
import time
import logging
import threading
from queue import Empty, Queue
from typing import Any, Dict, Tuple, Callable, ClassVar, Sequence
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
from reachy_mini.motion.move import Move
from reachy_mini.utils.interpolation import compose_world_offset, linear_pose_interpolation
from reachy_mini.motion.recorded_move import RecordedMoves
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.dance_emotion_moves import DanceQueueMove, EmotionQueueMove


logger = logging.getLogger(__name__)

# Configuration constants
CONTROL_LOOP_FREQUENCY_HZ = 60.0  # Hz - Target frequency for the movement control loop

# Type definitions
FullBodyPose = Tuple[NDArray[np.float32], Tuple[float, float], float]  # (head_pose_4x4, antennas, body_yaw)

REST_ANTENNAS = (-0.1745, 0.1745)  # ~10° offset to reduce shaking
# Limits every command keeps to (see `guard_full_body_command`). The SDK's kinematics allow the body 160° either
# way and the head 65° from the body, moving the body to keep it there. They read the head's yaw as
# atan2(-r01, r00), without wrapping it, so a head past 180° swings the body the other way. The daemon adds its
# speech wobble (up to 7.5° x 1.5 of yaw, with some pitch and roll) to the head after the app; that moves the yaw
# the kinematics read by up to 15° with the head tilted 25°, 21° at 40°. These limits leave room for it up to 25°
# of tilt; past that, the kinematics check below turns the head in further.
SAFE_BODY_YAW = float(np.deg2rad(155.0))
MAX_RELATIVE_HEAD_YAW = float(np.deg2rad(49.0))
MAX_WORLD_HEAD_YAW = float(np.deg2rad(163.0))
MAX_BODY_YAW_SPEED = float(np.deg2rad(90.0))  # radians per second
# After a stall the body moves at most this many ticks' worth in one step.
_MAX_GUARD_STEP_SECONDS = 1.5 / CONTROL_LOOP_FREQUENCY_HZ
_SDK_MAX_RELATIVE_HEAD_YAW = float(np.deg2rad(65.0))
# How far the wobble can move the yaw the kinematics read; within this of their limits, the guard checks it.
_WOBBLE_REACH = float(np.deg2rad(25.0))
_WOBBLE_OFFSETS = tuple(
    create_head_pose(0, 0, 0, roll * 3.375, pitch * 6.75, yaw * 11.25, degrees=True)
    for yaw in (1, -1)
    for pitch in (1, -1)
    for roll in (1, -1)
)
_IK_BODY_TOLERANCE = float(np.deg2rad(0.1))
# The body's home direction stays this close to front: far enough to face either side squarely. The daemon returns
# a body left turned by a crashed or killed app to front in 0.3 to 1.5 s, timed from the head alone, so the
# further it may be turned, the faster that return.
BODY_HOME_LIMIT = float(np.deg2rad(90.0))
# After face following hands the head back, or is paused, the guard starts from the measured pose for this long.
HANDOFF_SECONDS = 0.3
# While the daemon follows a face, the body turns to keep the head within this of it.
TRACKING_BODY_LEAD = float(np.deg2rad(40.0))
# ... and the app's head, which shows until a face is seen, keeps within this of the body. The camera sees about
# 49° either side of the head and the speech wobble turns it up to 11°, so a face is first seen within 65° of it.
TRACKING_HEAD_YAW = float(np.deg2rad(5.0))
# How long start() waits for the robot's first pose.
SEED_TIMEOUT_SECONDS = 5.0
# Average speed of planned body motions; their minimum-jerk profile peaks at 1.875 times it, 75°/s.
BODY_TURN_DEG_PER_S = 40.0
# The body counts as facing front within this.
BODY_FRONT_TOLERANCE = float(np.deg2rad(5.0))
# Breathing brings the body back to its home direction at this constant speed.
BREATHING_BODY_DEG_PER_S = 60.0
# While the robot listens, a held pose returns to rest at these average speeds: slow, so the motors stay quiet
# near the microphones. The minimum-jerk profile peaks at about twice the average.
SETTLE_HEAD_DEG_PER_S = 8.0
SETTLE_HEAD_MM_PER_S = 10.0
SETTLE_ANTENNA_DEG_PER_S = 45.0
SETTLE_BODY_DEG_PER_S = 10.0
SETTLE_MIN_SECONDS = 1.0
SETTLE_MAX_SECONDS = 4.0
# Otherwise a pose left away from rest returns quickly (RestMove), at these average speeds and in at least
# REST_MIN_SECONDS; the body at BODY_TURN_DEG_PER_S. Quick, purposeful motion stays clean where a slow glide shakes.
REST_HEAD_DEG_PER_S = 40.0
REST_HEAD_MM_PER_S = 40.0
REST_ANTENNA_DEG_PER_S = 110.0  # within ANTENNA_RAD_PER_S
REST_MIN_SECONDS = 0.35
MOVE_BLEND_SECONDS = 0.6
# Average speed of a planned antenna step (AntennaMove), radians per second; minimum jerk peaks at 1.875 times it.
ANTENNA_RAD_PER_S = 2.0
# A shake keeps this far inside MAX_RELATIVE_HEAD_YAW, and a nod within this of level (HeadGestureMove).
HEAD_GESTURE_MARGIN = float(np.deg2rad(4.0))
HEAD_GESTURE_MAX_PITCH = float(np.deg2rad(35.0))


def turn_about_vertical(pose: NDArray[Any], yaw: float) -> NDArray[Any]:
    """Return a world-frame head ``pose`` carried round the vertical axis by ``yaw`` radians, as a body turn does.

    Head poses are in the world frame, so a pose authored for a body facing front points the same way after the
    body turns. Composing it with the turn keeps the head where it was relative to the body.
    """
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    rotation = np.eye(4)
    rotation[:2, :2] = ((c, -s), (s, c))
    return np.asarray(rotation @ np.asarray(pose, dtype=np.float64), dtype=np.float64)


def head_yaw(pose: NDArray[Any]) -> float:
    """Return the yaw of a world-frame head pose in radians, in (-pi, pi], as the SDK's kinematics read it."""
    return float(np.arctan2(-pose[0, 1], pose[0, 0]))


def _wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


IkBody = Callable[[NDArray[Any], float], float]


def kinematics_body_yaw() -> IkBody | None:
    """Return the SDK's kinematics as the daemon runs them (automatic body yaw on): pose, body yaw -> body yaw."""
    try:
        from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics

        kinematics = AnalyticalKinematics(automatic_body_yaw=True)
    except Exception as e:  # the guard still bounds the yaw, without the check
        logger.warning("Kinematics unavailable; body commands are bounded but not checked: %s", e)
        return None

    def body_yaw(pose: NDArray[Any], body: float) -> float:
        return float(kinematics.ik(np.asarray(pose, dtype=np.float64), body_yaw=body)[0])

    return body_yaw


def _bound_head_yaw(head: NDArray[Any], body: float, margin: float = 0.0) -> NDArray[Any]:
    """Turn the head about the vertical toward the body until it is within the relative and world limits.

    ``margin`` tightens both limits.
    """
    relative_limit = max(0.0, MAX_RELATIVE_HEAD_YAW - margin)
    world_limit = MAX_WORLD_HEAD_YAW - margin
    for _ in range(4):  # with the head tilted, a turn about the vertical moves the read yaw only roughly as much
        relative = _wrap_angle(head_yaw(head) - body)
        safe = float(np.clip(relative, -relative_limit, relative_limit))
        safe = float(np.clip(safe, -world_limit - body, world_limit - body))
        if abs(safe - relative) < 1e-9:
            break
        head = turn_about_vertical(head, safe - relative)
    return head


def bound_head_in_body(head_in_body: NDArray[Any], margin: float = float(np.deg2rad(2.0))) -> NDArray[Any]:
    """Return a head pose relative to the body, its yaw kept ``margin`` inside ``MAX_RELATIVE_HEAD_YAW``.

    The yaw is the guard's reading: a tilted head reads more yaw than it was posed with, and past the limit the
    guard would draw the body along.
    """
    return _bound_head_yaw(np.asarray(head_in_body, dtype=np.float64), 0.0, margin)


def _kinematics_keep_body(ik_body: IkBody, head: NDArray[Any], body: float) -> bool:
    """Return True if the kinematics leave the body at ``body`` for ``head``, and for it with the wobble near limits."""
    poses = [head]
    relative = _wrap_angle(head_yaw(head) - body)
    if abs(relative) > _SDK_MAX_RELATIVE_HEAD_YAW - _WOBBLE_REACH or abs(body + relative) > np.pi - _WOBBLE_REACH:
        poses += [compose_world_offset(head, offset) for offset in _WOBBLE_OFFSETS]
    for pose in poses:
        try:
            solved = ik_body(pose, body)
        except Exception:
            return False
        if not np.isfinite(solved) or abs(solved - body) > _IK_BODY_TOLERANCE:
            return False
    return True


def guard_full_body_command(
    head: NDArray[Any],
    body_yaw: float,
    previous_body_yaw: float,
    dt: float,
    ik_body: IkBody | None = None,
) -> tuple[NDArray[Any], float]:
    """Return ``head`` and ``body_yaw`` made safe to command, ``dt`` seconds after commanding ``previous_body_yaw``.

    - The body stays within ``SAFE_BODY_YAW``. A head turned further than ``MAX_RELATIVE_HEAD_YAW`` from it (a
      face looked at while speaking) draws it along, as the kinematics would.
    - The body moves at most ``MAX_BODY_YAW_SPEED``, with ``dt`` capped at 1.5 ticks.
    - The head's yaw, read as the kinematics read it and taken the short way round from the body, is brought
      within ``MAX_RELATIVE_HEAD_YAW`` of the body and ``MAX_WORLD_HEAD_YAW`` of front.
    - With ``ik_body``, the kinematics are run on the result, wobble included near the limits. If they would move
      the body, the head is turned further toward the body, a few degrees at a time, then brought toward neutral
      facing the body, until they don't.
    """
    body = float(np.clip(body_yaw, -SAFE_BODY_YAW, SAFE_BODY_YAW))
    relative = _wrap_angle(head_yaw(head) - body)
    if abs(relative) > MAX_RELATIVE_HEAD_YAW:
        body = float(
            np.clip(body + relative - np.copysign(MAX_RELATIVE_HEAD_YAW, relative), -SAFE_BODY_YAW, SAFE_BODY_YAW)
        )
    max_step = MAX_BODY_YAW_SPEED * float(np.clip(dt, 0.0, _MAX_GUARD_STEP_SECONDS))
    body = previous_body_yaw + float(np.clip(body - previous_body_yaw, -max_step, max_step))
    head = _bound_head_yaw(head, body)
    if ik_body is not None and not _kinematics_keep_body(ik_body, head, body):
        candidates = [_bound_head_yaw(head, body, float(np.deg2rad(extra))) for extra in (3.0, 6.0, 10.0, 15.0)]
        neutral = turn_about_vertical(np.eye(4), body)
        candidates += [
            _bound_head_yaw(linear_pose_interpolation(neutral, np.asarray(candidates[-1]), keep), body)
            for keep in (0.5, 0.0)
        ]
        for candidate in candidates:
            if candidate is candidates[-1] or _kinematics_keep_body(ik_body, candidate, body):
                head = candidate
                break
    return head, body


class BreathingMove(Move):  # type: ignore
    """Breathing move with interpolation to neutral and then continuous breathing patterns."""

    def __init__(
        self,
        interpolation_start_pose: NDArray[np.float32],
        interpolation_start_antennas: Tuple[float, float],
        interpolation_duration: float = 1.0,
        body_yaw: float = 0.0,
        interpolation_start_body_yaw: float | None = None,
    ):
        """Initialize breathing move.

        Args:
            interpolation_start_pose: 4x4 matrix of current head pose to interpolate from
            interpolation_start_antennas: Current antenna positions to interpolate from
            interpolation_duration: Duration of interpolation to neutral (seconds)
            body_yaw: Direction the body faces while breathing (radians); neutral is relative to it
            interpolation_start_body_yaw: Current body yaw to interpolate from; defaults to ``body_yaw``

        """
        self.interpolation_start_pose = interpolation_start_pose
        self.interpolation_start_antennas = np.array(interpolation_start_antennas)
        self.interpolation_duration = interpolation_duration
        self.body_yaw = float(body_yaw)
        self.interpolation_start_body_yaw = (
            self.body_yaw if interpolation_start_body_yaw is None else float(interpolation_start_body_yaw)
        )

        # The start pose relative to the body, so the head is carried round with the body as it moves
        self._start_head_in_body = turn_about_vertical(interpolation_start_pose, -self.interpolation_start_body_yaw)

        # Neutral positions for breathing base, relative to the body
        self.neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        self.neutral_antennas = np.array([-0.1745, 0.1745])  # ~10° offset to reduce shaking

        # Breathing parameters
        self.breathing_z_amplitude = 0.005  # 5mm gentle breathing
        self.breathing_frequency = 0.1  # Hz (6 breaths per minute)
        self.antenna_sway_amplitude = np.deg2rad(15)  # 15 degrees
        self.antenna_frequency = 0.5  # Hz (faster antenna sway)

    @property
    def duration(self) -> float:
        """Duration property required by official Move interface."""
        return float("inf")  # Continuous breathing (never ends naturally)

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Evaluate breathing move at time t."""
        if t < self.interpolation_duration:
            # Phase 1: Interpolate to neutral base position
            interpolation_t = t / self.interpolation_duration

            body_yaw = (1 - interpolation_t) * self.interpolation_start_body_yaw + interpolation_t * self.body_yaw

            # Interpolate head pose relative to the body
            head_pose = turn_about_vertical(
                linear_pose_interpolation(self._start_head_in_body, self.neutral_head_pose, interpolation_t),
                body_yaw,
            )

            # Interpolate antennas
            antennas_interp = (
                1 - interpolation_t
            ) * self.interpolation_start_antennas + interpolation_t * self.neutral_antennas
            antennas = antennas_interp.astype(np.float64)

        else:
            # Phase 2: Breathing patterns from neutral base
            breathing_time = t - self.interpolation_duration

            # Gentle z-axis breathing
            z_offset = self.breathing_z_amplitude * np.sin(2 * np.pi * self.breathing_frequency * breathing_time)
            head_pose = turn_about_vertical(
                create_head_pose(x=0, y=0, z=z_offset, roll=0, pitch=0, yaw=0, degrees=True, mm=False), self.body_yaw
            )

            # Antenna sway (opposite directions) about the neutral antennas phase 1 ended at, so nothing jumps
            antenna_sway = self.antenna_sway_amplitude * np.sin(2 * np.pi * self.antenna_frequency * breathing_time)
            antennas = (self.neutral_antennas + np.array([antenna_sway, -antenna_sway])).astype(np.float64)
            body_yaw = self.body_yaw

        # Return in official Move interface format: (head_pose, antennas_array, body_yaw)
        return (head_pose, antennas, body_yaw)


def _minimum_jerk(progress: float) -> float:
    """Minimum-jerk easing of 0..1."""
    p = min(1.0, max(0.0, progress))
    return p**3 * (10.0 - 15.0 * p + 6.0 * p**2)


def blend_full_body_pose(start: FullBodyPose, target: FullBodyPose, progress: float) -> FullBodyPose:
    """Interpolate from ``start`` to ``target``."""
    eased = _minimum_jerk(progress)
    head = linear_pose_interpolation(np.asarray(start[0]), np.asarray(target[0]), eased)
    antennas = (
        (1.0 - eased) * start[1][0] + eased * target[1][0],
        (1.0 - eased) * start[1][1] + eased * target[1][1],
    )
    return head, antennas, (1.0 - eased) * start[2] + eased * target[2]


def _distance_from_rest(pose: FullBodyPose, home_body_yaw: float) -> tuple[float, float, float, float] | None:
    """Return how far ``pose`` is from rest: head degrees and mm, antenna and body degrees; None when it is there.

    Rest has the head neutral relative to the body and the body facing ``home_body_yaw``.
    """
    head = turn_about_vertical(pose[0], -pose[2])
    antennas = pose[1]
    body_yaw = pose[2] - home_body_yaw
    head_degrees = float(np.degrees(np.arccos(np.clip((np.trace(head[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))
    head_mm = float(np.linalg.norm(head[:3, 3])) * 1000.0
    antenna_degrees = float(np.degrees(np.max(np.abs(np.asarray(antennas) - np.asarray(REST_ANTENNAS)))))
    body_degrees = abs(float(np.degrees(body_yaw)))
    if head_degrees < 1.0 and head_mm < 1.0 and antenna_degrees < 2.0 and body_degrees < 1.0:
        return None
    return head_degrees, head_mm, antenna_degrees, body_degrees


def _settle_seconds(pose: FullBodyPose, home_body_yaw: float = 0.0) -> float:
    """Return how long a slow glide from ``pose`` back to rest takes, or 0.0 when it is already there."""
    distance = _distance_from_rest(pose, home_body_yaw)
    if distance is None:
        return 0.0
    head_degrees, head_mm, antenna_degrees, body_degrees = distance
    seconds = max(
        head_degrees / SETTLE_HEAD_DEG_PER_S,
        head_mm / SETTLE_HEAD_MM_PER_S,
        antenna_degrees / SETTLE_ANTENNA_DEG_PER_S,
        body_degrees / SETTLE_BODY_DEG_PER_S,
    )
    seconds = float(np.clip(seconds, SETTLE_MIN_SECONDS, SETTLE_MAX_SECONDS))
    return max(seconds, body_degrees / BODY_TURN_DEG_PER_S)


def _rest_seconds(pose: FullBodyPose, home_body_yaw: float = 0.0) -> float:
    """Return how long a quick return from ``pose`` to rest takes, or 0.0 when it is already there."""
    distance = _distance_from_rest(pose, home_body_yaw)
    if distance is None:
        return 0.0
    head_degrees, head_mm, antenna_degrees, body_degrees = distance
    return max(
        REST_MIN_SECONDS,
        head_degrees / REST_HEAD_DEG_PER_S,
        head_mm / REST_HEAD_MM_PER_S,
        antenna_degrees / REST_ANTENNA_DEG_PER_S,
        body_degrees / BODY_TURN_DEG_PER_S,
    )


class SettleMove(Move):  # type: ignore
    """Glide from a held pose back to rest, starting and stopping gently, while the robot listens."""

    def __init__(self, start: FullBodyPose, home_body_yaw: float = 0.0) -> None:
        """Glide from ``start`` to the rest pose facing ``home_body_yaw``; the duration grows with the distance."""
        self._start_head = np.asarray(start[0], dtype=np.float64).copy()
        self._start_antennas = np.asarray(start[1], dtype=np.float64)
        self._start_body_yaw = float(start[2])
        self._home_body_yaw = float(home_body_yaw)
        self._start_head_in_body = turn_about_vertical(self._start_head, -self._start_body_yaw)
        self._rest_head = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        self._duration = self._glide_seconds(start, self._home_body_yaw)

    @staticmethod
    def _glide_seconds(start: FullBodyPose, home_body_yaw: float) -> float:
        """Return how long the glide from ``start`` takes, or 0.0 when it is already at rest."""
        return _settle_seconds(start, home_body_yaw)

    @property
    def duration(self) -> float:
        """Length of the glide in seconds."""
        return self._duration

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Evaluate the glide at time t."""
        eased = _minimum_jerk(t / self._duration) if self._duration > 0 else 1.0
        body_yaw = (1.0 - eased) * self._start_body_yaw + eased * self._home_body_yaw
        head = turn_about_vertical(
            linear_pose_interpolation(self._start_head_in_body, self._rest_head, eased), body_yaw
        )
        antennas = (1.0 - eased) * self._start_antennas + eased * np.asarray(REST_ANTENNAS)
        return head, antennas, body_yaw


class RestMove(SettleMove):
    """Return quickly from a held pose to rest facing the body's home direction, starting and stopping gently.

    The idle return to rest, in place of the slow glide of breathing: after a look, an antenna pose, an emotion, or
    an idle move cut short. Like the listening glide, it gives way to any other move.
    """

    @staticmethod
    def _glide_seconds(start: FullBodyPose, home_body_yaw: float) -> float:
        """Return how long the return from ``start`` takes, or 0.0 when it is already at rest."""
        return _rest_seconds(start, home_body_yaw)


def _face_following_allowed() -> bool:
    """Return False, logging why, while face following is switched off by configuration."""
    if config.FACE_FOLLOWING_ENABLED:
        return True
    logger.info("Face following is switched off (FACE_FOLLOWING_ENABLED=false); not starting it")
    return False


class PlannedMove(Move):  # type: ignore
    """A move resolved as it starts, from the pose last commanded (``begin``), so it needs no blend in.

    ``drives_head``: the move sets the head, so face following stops before it starts (the daemon's aim would
    hold the head instead). ``holding``: past its motion, the move only holds a pose, and a queued move cuts it
    short.
    """

    drives_head: ClassVar[bool] = True

    def begin(self, start: FullBodyPose, home_body_yaw: float) -> None:
        """Resolve the move from the pose last commanded and the body's home direction, as it starts."""
        raise NotImplementedError

    def holding(self, t: float) -> bool:
        """Return True once the move, at time t, only holds its end pose."""
        return False


class BodyGotoMove(PlannedMove):
    """A goto planned relative to the body, resolved when it starts, from the pose last commanded.

    ``body_target`` maps the body's home direction when the move starts to the body yaw to end at. The head ends
    at ``head_in_body``, a pose relative to the body, or keeps its pose relative to the body when None. Each tick
    the head is carried round with the body, so it never takes the short way round across the back while the body
    goes the other way. A body turn (``sets_home``) makes where it ends the body's new home direction.

    With ``hold_seconds``, the move then holds its end pose that long, so the idle return to rest does not take
    the head straight back; a move queued behind it cuts the hold short.
    """

    def __init__(
        self,
        body_target: Callable[[float], float],
        *,
        head_in_body: NDArray[Any] | None = None,
        antennas: Tuple[float, float] | None = None,
        min_duration: float = 1.0,
        sets_home: bool = False,
        hold_seconds: float = 0.0,
        head_deg_per_s: float | None = None,
    ) -> None:
        """Plan the move; ``begin`` resolves it when it starts.

        With ``head_deg_per_s``, the move also takes long enough for the head's rotation, from where it is when
        the move starts, to average that speed.
        """
        self.body_target = body_target
        self.head_deg_per_s = head_deg_per_s
        self.head_in_body = None if head_in_body is None else np.asarray(head_in_body, dtype=np.float64)
        self.target_antennas = antennas
        self.min_duration = float(min_duration)
        self.sets_home = sets_home
        self.hold_seconds = max(0.0, float(hold_seconds))
        self._duration = self.min_duration
        self._start_body_yaw: float | None = None
        self._target_body_yaw = 0.0
        self._start_head_in_body = np.eye(4)
        self._end_head_in_body = np.eye(4)
        self._start_antennas = np.zeros(2)
        self._end_antennas = np.zeros(2)

    def begin(self, start: FullBodyPose, home_body_yaw: float) -> None:
        """Resolve the move from the pose last commanded and the body's home direction, as it starts."""
        start_body_yaw = float(start[2])
        target = float(np.clip(self.body_target(home_body_yaw), -SAFE_BODY_YAW, SAFE_BODY_YAW))
        self._start_body_yaw = start_body_yaw
        self._target_body_yaw = target
        self._start_head_in_body = turn_about_vertical(start[0], -start_body_yaw)
        self._end_head_in_body = self._start_head_in_body if self.head_in_body is None else self.head_in_body
        self._start_antennas = np.asarray(start[1], dtype=np.float64)
        self._end_antennas = (
            self._start_antennas
            if self.target_antennas is None
            else np.asarray(self.target_antennas, dtype=np.float64)
        )
        turn_degrees = abs(float(np.degrees(target - start_body_yaw)))
        self._duration = max(self.min_duration, turn_degrees / BODY_TURN_DEG_PER_S)
        if self.head_deg_per_s:
            relative = self._start_head_in_body[:3, :3].T @ self._end_head_in_body[:3, :3]
            head_degrees = float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))))
            self._duration = max(self._duration, head_degrees / self.head_deg_per_s)

    @property
    def target_body_yaw(self) -> float:
        """Body yaw the move ends at, once it has begun."""
        return self._target_body_yaw

    @property
    def duration(self) -> float:
        """Length of the move in seconds, its hold included; final once it has begun."""
        return self._duration + self.hold_seconds

    def holding(self, t: float) -> bool:
        """Return True once the move, at time t, only holds its end pose."""
        return self.hold_seconds > 0.0 and t >= self._duration

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Evaluate the move at time t."""
        if self._start_body_yaw is None:
            raise RuntimeError("BodyGotoMove evaluated before it began")
        eased = _minimum_jerk(t / self._duration) if self._duration > 0 else 1.0
        body_yaw = self._start_body_yaw + (self._target_body_yaw - self._start_body_yaw) * eased
        head = turn_about_vertical(
            linear_pose_interpolation(self._start_head_in_body, self._end_head_in_body, eased), body_yaw
        )
        antennas = (1.0 - eased) * self._start_antennas + eased * self._end_antennas
        return head, antennas, body_yaw


class AntennaMove(PlannedMove):
    """Move the antennas through ``keyframes`` and hold the last, keeping the head and body where they are.

    Each keyframe is (seconds to reach it from the one before, (right, left) in radians); every step eases in and
    out, and takes longer if need be to keep its average speed within ``rad_per_s`` (``ANTENNA_RAD_PER_S`` unless
    given; timed from where the antennas are when the move starts). The head and body hold the pose last commanded,
    so face following, if on, keeps the head.
    """

    drives_head: ClassVar[bool] = False

    def __init__(
        self,
        keyframes: Sequence[tuple[float, Tuple[float, float]]],
        hold_seconds: float = 0.0,
        rad_per_s: float = ANTENNA_RAD_PER_S,
    ) -> None:
        """Plan the antenna motion; ``begin`` takes the head, body and starting antennas when it starts."""
        if not keyframes:
            raise ValueError("AntennaMove needs at least one keyframe")
        self.keyframes = [(max(1e-3, float(seconds)), (float(a[0]), float(a[1]))) for seconds, a in keyframes]
        self.hold_seconds = max(0.0, float(hold_seconds))
        self.rad_per_s = float(rad_per_s)
        self._head = np.eye(4)
        self._body_yaw = 0.0
        self._points: list[tuple[float, NDArray[np.float64]]] = []
        self._motion_seconds = sum(seconds for seconds, _ in self.keyframes)

    def begin(self, start: FullBodyPose, home_body_yaw: float) -> None:
        """Hold the head and body as last commanded; the antennas start from where they were told to be."""
        self._head = np.asarray(start[0], dtype=np.float64).copy()
        self._body_yaw = float(start[2])
        at = 0.0
        previous = np.asarray(start[1], dtype=np.float64)
        self._points = [(0.0, previous)]
        for seconds, antennas in self.keyframes:
            target = np.asarray(antennas, dtype=np.float64)
            at += max(seconds, float(np.max(np.abs(target - previous))) / self.rad_per_s)
            self._points.append((at, target))
            previous = target
        self._motion_seconds = at

    @property
    def duration(self) -> float:
        """Length of the move in seconds, its hold included; final once it has begun."""
        return self._motion_seconds + self.hold_seconds

    def holding(self, t: float) -> bool:
        """Return True once only the last keyframe is held."""
        return t >= self._motion_seconds

    def antennas_at(self, t: float) -> NDArray[np.float64]:
        """Return the antennas at time t."""
        if not self._points:
            raise RuntimeError("AntennaMove evaluated before it began")
        for (t0, a0), (t1, a1) in zip(self._points, self._points[1:]):
            if t < t1:
                eased = _minimum_jerk((t - t0) / (t1 - t0))
                return np.asarray((1.0 - eased) * a0 + eased * a1, dtype=np.float64)
        return self._points[-1][1].copy()

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Evaluate the move at time t."""
        return self._head.copy(), self.antennas_at(t), self._body_yaw


class HeadGestureMove(PlannedMove):
    """Nod (``axis`` "pitch", down first) or shake (``axis`` "yaw", left first) the head ``count`` times.

    The gesture swings about the head's pose when it starts, relative to the body, which keeps its yaw; the
    antennas hold. The swing eases in from rest and out to it: amplitude times sin(2 pi count s) times sin(pi s),
    s from 0 to 1, so the head starts and ends still, where it was. The amplitude shrinks if need be so a shake
    stays ``HEAD_GESTURE_MARGIN`` inside ``MAX_RELATIVE_HEAD_YAW``, and a nod within ``HEAD_GESTURE_MAX_PITCH``
    of level.
    """

    def __init__(self, axis: str, amplitude: float, count: int, cycle_seconds: float) -> None:
        """Plan the gesture; ``amplitude`` in radians, ``count`` swings of ``cycle_seconds`` each."""
        if axis not in ("pitch", "yaw"):
            raise ValueError("axis must be 'pitch' or 'yaw'")
        self.axis = axis
        self.amplitude = abs(float(amplitude))
        self.count = max(1, int(count))
        self._duration = self.count * max(0.1, float(cycle_seconds))
        self._amplitude = self.amplitude
        self._start_head_in_body = np.eye(4)
        self._body_yaw = 0.0
        self._antennas = np.asarray(REST_ANTENNAS, dtype=np.float64)

    def begin(self, start: FullBodyPose, home_body_yaw: float) -> None:
        """Swing about the pose last commanded, relative to the body, which keeps its yaw."""
        self._body_yaw = float(start[2])
        self._start_head_in_body = turn_about_vertical(start[0], -self._body_yaw)
        self._antennas = np.asarray(start[1], dtype=np.float64)
        if self.axis == "yaw":
            room = MAX_RELATIVE_HEAD_YAW - HEAD_GESTURE_MARGIN - abs(head_yaw(self._start_head_in_body))
        else:
            elevation = float(np.arcsin(np.clip(self._start_head_in_body[2, 0], -1.0, 1.0)))
            room = HEAD_GESTURE_MAX_PITCH - abs(elevation)
        self._amplitude = float(np.clip(self.amplitude, 0.0, max(0.0, room)))

    @property
    def amplitude_used(self) -> float:
        """The amplitude the gesture swings by, in radians, once it has begun."""
        return self._amplitude

    @property
    def duration(self) -> float:
        """Length of the gesture in seconds."""
        return self._duration

    def angle_at(self, t: float) -> float:
        """Return the swing at time t, in radians."""
        s = float(np.clip(t / self._duration, 0.0, 1.0))
        return self._amplitude * float(np.sin(2.0 * np.pi * self.count * s) * np.sin(np.pi * s))

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Evaluate the gesture at time t."""
        angle = self.angle_at(t)
        head = self._start_head_in_body.copy()
        if self.axis == "pitch":
            # About the head's own sideways axis: positive pitches the head down.
            c, s = float(np.cos(angle)), float(np.sin(angle))
            pitch = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
            head[:3, :3] = head[:3, :3] @ pitch
        else:
            head = turn_about_vertical(head, angle)
        return turn_about_vertical(head, self._body_yaw), self._antennas.copy(), self._body_yaw


class IdleMove:
    """A move the idle routine offers (``MovementManager.offer_idle_move``): it plays only while nothing else does.

    ``started`` is set once the control loop plays it; ``finished`` once it is over, played through (``completed``),
    cut short (any other move, listening, speaking or parking cuts it) or refused. Whichever comes first is final: a
    move withdrawn before the loop takes it never plays, and one withdrawn while it plays is cut.
    """

    name: str = "idle"

    def __init__(self) -> None:
        """Start the move's lifecycle: neither started nor finished."""
        self.started = threading.Event()
        self.finished = threading.Event()
        self.completed = False
        self._lifecycle_lock = threading.Lock()

    def _start(self) -> bool:
        """Mark the move started, unless it is already over; return whether it may play."""
        with self._lifecycle_lock:
            if self.finished.is_set():
                return False
            self.started.set()
            return True

    def _retire(self, completed: bool = False) -> None:
        """Mark the move over, played through or not; the first call wins."""
        with self._lifecycle_lock:
            if self.finished.is_set():
                return
            self.completed = completed
            self.finished.set()

    def withdraw(self) -> None:
        """Give the move up: unless it is over already, it is over now, not completed (the loop cuts it if playing)."""
        self._retire(False)

    @property
    def duration(self) -> float:
        """Length of the move in seconds (the move class defines it)."""
        raise NotImplementedError


@dataclass(frozen=True)
class GlancePose:
    """One keyframe of a ``GlanceMove``, reached ``seconds`` after the one before, easing in and out.

    ``head_in_body`` is relative to the body, ``body_offset`` (radians) relative to the body's home direction.
    The same pose twice holds it.
    """

    seconds: float
    head_in_body: NDArray[np.float64]
    body_offset: float = 0.0
    antennas: Tuple[float, float] = REST_ANTENNAS


class GlanceMove(PlannedMove, IdleMove):
    """An idle fidget: through ``poses`` (out, hold, maybe elsewhere and hold), then back to rest facing home.

    One keyframed move rather than a move per pose: a queued move would cut a planned move's hold short. Each
    keyframe eases in and out, and takes longer if need be to keep the body within ``BODY_TURN_DEG_PER_S`` on
    average; the head is carried round with the body.
    """

    def __init__(self, name: str, poses: Sequence[GlancePose], back_seconds: float) -> None:
        """Plan the fidget; ``begin`` resolves it from the pose last commanded and the body's home direction."""
        IdleMove.__init__(self)
        if not poses:
            raise ValueError("GlanceMove needs at least one pose")
        self.name = name
        rest = GlancePose(back_seconds, np.eye(4))
        self.poses = [*poses, rest]
        self._points: list[tuple[float, NDArray[np.float64], NDArray[np.float64], float]] = []
        self._duration = sum(max(1e-3, float(pose.seconds)) for pose in self.poses)

    def begin(self, start: FullBodyPose, home_body_yaw: float) -> None:
        """Resolve the keyframes' times and body yaws from the pose last commanded and the body's home direction."""
        start_body_yaw = float(start[2])
        self._points = [
            (
                0.0,
                turn_about_vertical(start[0], -start_body_yaw),
                np.asarray(start[1], dtype=np.float64),
                start_body_yaw,
            )
        ]
        at, previous_body_yaw = 0.0, start_body_yaw
        for pose in self.poses:
            body_yaw = float(np.clip(home_body_yaw + pose.body_offset, -SAFE_BODY_YAW, SAFE_BODY_YAW))
            turn_degrees = abs(float(np.degrees(body_yaw - previous_body_yaw)))
            at += max(1e-3, float(pose.seconds), turn_degrees / BODY_TURN_DEG_PER_S)
            head = np.asarray(pose.head_in_body, dtype=np.float64)
            self._points.append((at, head, np.asarray(pose.antennas, dtype=np.float64), body_yaw))
            previous_body_yaw = body_yaw
        self._duration = at

    @property
    def duration(self) -> float:
        """Length of the fidget in seconds; final once it has begun."""
        return self._duration

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Evaluate the fidget at time t."""
        if not self._points:
            raise RuntimeError("GlanceMove evaluated before it began")
        for (t0, head0, antennas0, body0), (t1, head1, antennas1, body1) in zip(self._points, self._points[1:]):
            if t < t1:
                eased = _minimum_jerk((t - t0) / (t1 - t0))
                break
        else:
            _, head0, antennas0, body0 = self._points[-1]
            head1, antennas1, body1, eased = head0, antennas0, body0, 1.0
        body_yaw = (1.0 - eased) * body0 + eased * body1
        head = turn_about_vertical(linear_pose_interpolation(head0, head1, eased), body_yaw)
        return head, (1.0 - eased) * antennas0 + eased * antennas1, body_yaw


class IdleTwitchMove(AntennaMove, IdleMove):
    """An idle antenna twitch: the antennas flick through ``keyframes`` and back, the head and body held."""

    def __init__(self, name: str, keyframes: Sequence[tuple[float, Tuple[float, float]]], rad_per_s: float) -> None:
        """Plan the twitch; the last keyframe should be the rest antennas."""
        AntennaMove.__init__(self, keyframes, rad_per_s=rad_per_s)
        IdleMove.__init__(self)
        self.name = name


class IdleEmotionMove(EmotionQueueMove, IdleMove):
    """A recorded emotion the idle routine plays (a bored move, the yawn), silent: the loop never plays its sound."""

    def __init__(self, emotion_name: str, recorded_moves: RecordedMoves) -> None:
        """Wrap the recorded emotion ``emotion_name``."""
        EmotionQueueMove.__init__(self, emotion_name, recorded_moves)
        IdleMove.__init__(self)
        self.name = emotion_name

    @property
    def sound_path(self) -> str | None:
        """Return the emotion's sound file, for the idle routine to play at a volume of its own, or None."""
        path = self.emotion_move.sound_path
        return None if path is None else str(path)


def clone_full_body_pose(pose: FullBodyPose) -> FullBodyPose:
    """Create a deep copy of a full body pose tuple."""
    head, antennas, body_yaw = pose
    return (head.copy(), (float(antennas[0]), float(antennas[1])), float(body_yaw))


@dataclass
class MovementState:
    """State tracking for the movement system."""

    # Primary move state
    current_move: Move | None = None
    move_start_time: float | None = None
    last_activity_time: float = 0.0

    # Status flags
    last_primary_pose: FullBodyPose | None = None

    def update_activity(self) -> None:
        """Update the last activity time."""
        self.last_activity_time = time.monotonic()


@dataclass
class LoopFrequencyStats:
    """Track rolling loop frequency statistics."""

    mean: float = 0.0
    m2: float = 0.0
    min_freq: float = float("inf")
    count: int = 0
    last_freq: float = 0.0
    potential_freq: float = 0.0

    def reset(self) -> None:
        """Reset accumulators while keeping the last potential frequency."""
        self.mean = 0.0
        self.m2 = 0.0
        self.min_freq = float("inf")
        self.count = 0


class MoveRefused(RuntimeError):
    """A move asked for while the movement loop is stopped (a nap, shutdown) or the body is being parked."""

    def __init__(self) -> None:
        """Say why, for the model."""
        super().__init__("I can't move right now: my movement is stopped (napping or shutting down)")


class MovementManager:
    """Coordinate sequential moves and robot output at 100 Hz.

    Responsibilities:
    - Own a real-time loop that samples the current primary move (if any) and calls
      `set_target` exactly once per tick.
    - After `idle_inactivity_delay` with nothing playing or queued, return a pose left away from rest to it
      (`RestMove`) and hold it still, or breathe with `idle_mode` "breathing".
    - Play the idle routine's moves while nothing else plays, and cut them for anything else.
    - Expose thread-safe APIs so other threads can enqueue moves or mark activity
      without touching internal state.

    Timing:
    - All elapsed-time calculations rely on `time.monotonic()` through `self._now`
      to avoid wall-clock jumps.
    - The loop attempts 100 Hz

    Concurrency:
    - External threads communicate via `_command_queue` messages.
    """

    def __init__(
        self,
        current_robot: ReachyMini,
    ):
        """Initialize movement manager."""
        self.current_robot = current_robot
        self._head_tracking = False

        # Single timing source for durations
        self._now = time.monotonic

        # Movement state
        self.state = MovementState()
        self.state.last_activity_time = self._now()
        neutral_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        self.state.last_primary_pose = (neutral_pose, (0.0, 0.0), 0.0)

        # Move queue (primary moves)
        self.move_queue: deque[Move] = deque()
        self._gesture: Move | None = None
        self._blend: tuple[Move, FullBodyPose] | None = None
        # Direction the body rests facing; recorded moves play turned by it (see the module docstring).
        self._body_home_yaw = 0.0
        # Where the body will face once the turns queued so far have run, or None for its home direction.
        self._plan_lock = threading.Lock()
        self._planned_body_home_yaw: float | None = None
        # The final guard's state: the body yaw last commanded, and when.
        self._guard_body_yaw = 0.0
        self._guard_time: float | None = None
        # Face following waits for a turn back to front to finish.
        self._tracking_deferred = False
        # Until then, the guard starts from the measured pose (see `_issue_control_command`).
        self._handoff_until = 0.0
        # Set once the body is being parked for sleep or shutdown: no new moves from then on.
        self._parking = False
        # The SDK's kinematics, to check every command against (see `guard_full_body_command`).
        self._ik_body = kinematics_body_yaw()

        # Configuration
        self.idle_inactivity_delay = 0.3  # seconds
        # "routine" and "still" hold still at rest; "breathing" runs BreathingMove (see the module docstring).
        self.idle_mode = config.IDLE_MODE
        self.target_frequency = CONTROL_LOOP_FREQUENCY_HZ
        self.target_period = 1.0 / self.target_frequency

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._is_listening = False
        # Speaking pauses tracking; the captured look-at pose anchors queued moves.
        self._is_speaking = False
        self._track_anchor: NDArray[np.float64] | None = None
        self._last_commanded_pose: FullBodyPose = clone_full_body_pose(self.state.last_primary_pose)
        self._listening_antennas: Tuple[float, float] = self._last_commanded_pose[1]
        self._antenna_unfreeze_blend = 1.0
        self._antenna_blend_duration = 0.4  # seconds to blend back after listening
        self._last_listening_blend_time = self._now()
        self._breathing_active = False  # true when breathing move is running or queued
        # The assistant is speaking, recorded whether or not face following is on: idle moves wait for it to end.
        self._speaking = False
        self._last_set_target_err = 0.0
        self._set_target_err_interval = 1.0  # seconds between error logs
        self._set_target_err_suppressed = 0

        # Cross-thread signalling
        self._command_queue: "Queue[Tuple[str, Any]]" = Queue()

        self._shared_state_lock = threading.Lock()
        self._shared_last_activity_time = self.state.last_activity_time
        self._shared_is_listening = self._is_listening
        self._shared_at_rest = False
        self._status_lock = threading.Lock()
        self._freq_stats = LoopFrequencyStats()
        self._freq_snapshot = LoopFrequencyStats()

    @property
    def body_home_yaw(self) -> float:
        """Direction the body rests facing, in radians (0.0 is front, positive is left)."""
        return self._body_home_yaw

    @property
    def planned_body_home_yaw(self) -> float:
        """Direction the body will rest facing once the body turns queued so far have run, in radians."""
        with self._plan_lock:
            planned = self._planned_body_home_yaw
        return self._body_home_yaw if planned is None else planned

    @property
    def head_tracking_enabled(self) -> bool:
        """Return True while face following is on, or waiting for the body to turn back to front."""
        return self._head_tracking or self._tracking_deferred

    def queue_body_turn(self, target_for: Callable[[float], float]) -> tuple[float, float]:
        """Queue a body turn to ``target_for(home)``, kept within ``BODY_HOME_LIMIT``; return (from, to) in radians.

        ``home`` is where the body will face once the turns already queued have run, so turns queued one after
        another add up. The move resolves the target again from the actual home when it starts, which differs only
        if the queue was cleared meanwhile. Nothing is queued when the body would turn less than a degree.
        Raises ``MoveRefused`` while the body is being parked or the loop is stopped. Thread-safe.
        """

        def target(home: float) -> float:
            return float(np.clip(target_for(home), -BODY_HOME_LIMIT, BODY_HOME_LIMIT))

        with self._plan_lock:
            start = self._body_home_yaw if self._planned_body_home_yaw is None else self._planned_body_home_yaw
            end = target(start)
            if self._parking:
                raise MoveRefused()
            if abs(end - start) < np.deg2rad(1.0):
                return start, start
            self._planned_body_home_yaw = end
            self._command_queue.put(("queue_move", BodyGotoMove(target, sets_home=True)))
        return start, end

    def _turn_to_front_unless_parking(self) -> None:
        """Queue a turn back to front for face following; parking turns the body to front anyway."""
        try:
            self.queue_body_turn(lambda _home: 0.0)
        except MoveRefused:
            pass

    def turn_body_to_front(self, timeout: float | None = None) -> bool:
        """Park the body: turn it back to front at the usual speed and wait; return True once it faces front.

        From the call on, nothing new is queued (moves, turns, gestures, face following), so nothing can turn
        the body again before the sleep pose or shutdown it prepares for. Anything already queued is dropped.
        Returns False at once when the control loop is not running.
        """
        with self._plan_lock:
            self._parking = True
        if self._thread is None or not self._thread.is_alive():
            return False
        self._command_queue.put(("clear_queue", None))
        # Let the clear run first: a turn it cuts off moves the home direction this turn starts from.
        cleared = threading.Event()
        self._command_queue.put(("sync", cleared))
        if not cleared.wait(timeout=1.0):
            logger.warning("The control loop did not answer; not turning the body to front")
            return False
        with self._plan_lock:
            self._planned_body_home_yaw = 0.0
            self._command_queue.put(("queue_move", BodyGotoMove(lambda _home: 0.0, sets_home=True)))
        with self._status_lock:
            body_yaw = float(self._last_commanded_pose[2])
        if timeout is None:
            timeout = abs(float(np.degrees(body_yaw))) / BODY_TURN_DEG_PER_S + 3.0
        deadline = self._now() + timeout
        while self._now() < deadline:
            with self._status_lock:
                body_yaw = float(self._last_commanded_pose[2])
            if abs(body_yaw) <= np.deg2rad(1.0) and abs(self._body_home_yaw) <= np.deg2rad(1.0):
                return True
            time.sleep(0.02)
        logger.warning("The body did not reach front within %.1f s", timeout)
        return False

    def park_body_at_front(self) -> bool:
        """Turn the body to front and stop the control loop; return True if the body then faces front.

        For the sleep pose and shutdown, which take a turned body to front faster. Tries the usual turn first; if
        that fails, stops the loop and sends the robot a goto sized to the body's turn, at most 60°/s at its peak.
        """
        if self.turn_body_to_front():
            self.stop(reset_to_neutral=False)
            return True
        self.stop(reset_to_neutral=False)
        try:
            head_joints, _ = self.current_robot.get_current_joint_positions()
            body_degrees = abs(float(np.degrees(float(head_joints[0]))))
            if body_degrees <= 2.0:
                return True
            logger.warning("Turning the body %.0f° back to front directly", body_degrees)
            # Minimum jerk peaks at 1.875 times the average speed: 32°/s on average stays under 60°/s.
            self.current_robot.goto_target(
                head=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
                antennas=list(REST_ANTENNAS),
                duration=max(1.5, body_degrees / 32.0),
                body_yaw=0.0,
            )
            head_joints, _ = self.current_robot.get_current_joint_positions()
            return abs(float(np.degrees(float(head_joints[0])))) <= 2.0
        except Exception as e:
            logger.error("Could not turn the body back to front: %s", e)
            return False

    def queue_move(self, move: Move) -> None:
        """Queue a primary move to run after the currently executing one.

        Thread-safe: the move is enqueued via the worker command queue so the
        control loop remains the sole mutator of movement state. Refused, raising ``MoveRefused``, once the body
        is being parked, until the loop starts again: the caller must not report the move as done.
        """
        with self._plan_lock:
            if self._parking:
                logger.info("Not queueing a move: the body is being parked for sleep or shutdown")
                raise MoveRefused()
            self._command_queue.put(("queue_move", move))

    def play_gesture(self, move: Move) -> None:
        """Play a speech gesture now, unless a move other than an idle or rest move is already playing or queued."""
        if not self._parking:
            self._command_queue.put(("play_gesture", move))

    def offer_idle_move(self, move: IdleMove) -> None:
        """Play an idle move now if the robot is idle, else retire it unplayed (see ``IdleMove``). Thread-safe.

        Idle: nothing plays or waits in the queue, and the robot is neither listening, speaking, following a face
        nor being parked, with the control loop running.
        """
        if self._parking or self._thread is None or not self._thread.is_alive():
            move._retire(False)
            return
        self._command_queue.put(("offer_idle_move", move))

    def cancel_gesture(self) -> None:
        """Stop the speech gesture, playing or queued, and leave every other move alone."""
        self._command_queue.put(("cancel_gesture", None))

    def clear_move_queue(self) -> None:
        """Stop the active move and discard any queued primary moves.

        Thread-safe: executed by the worker thread via the command queue.
        """
        with self._plan_lock:
            self._planned_body_home_yaw = None
            self._command_queue.put(("clear_queue", None))

    def set_moving_state(self, duration: float) -> None:
        """Mark the robot as actively moving for the provided duration.

        Legacy hook used by goto helpers to keep inactivity and breathing logic
        aware of manual motions. Thread-safe via the command queue.
        """
        self._command_queue.put(("set_moving_state", duration))

    def is_idle(self) -> bool:
        """Return True when the robot has been inactive longer than the idle delay."""
        with self._shared_state_lock:
            last_activity = self._shared_last_activity_time
            listening = self._shared_is_listening

        if listening:
            return False

        return self._now() - last_activity >= self.idle_inactivity_delay

    def is_at_rest(self) -> bool:
        """Return True while the robot holds its rest pose, facing the body's home, and would take an idle move.

        False while anything plays or waits, and while the loop refuses idle moves (listening, speaking, face
        following, parking), so the idle routine waits rather than offering moves bound to be refused.
        """
        with self._shared_state_lock:
            return self._shared_at_rest

    def set_listening(self, listening: bool) -> None:
        """Enable or disable listening mode without touching shared state directly.

        While listening:
        - Antenna positions are frozen at the last commanded values.
        - Blending is reset so that upon unfreezing the antennas return smoothly.
        - Idle moves are cut short, and no new one starts.

        Thread-safe: the change is posted to the worker command queue.
        """
        self._command_queue.put(("set_listening", listening))

    def set_head_tracking(self, enabled: bool) -> None:
        """Start or stop following the user's face; thread-safe via the command queue.

        Starting is refused once the body is being parked. On a turned body, following starts once a turn back to
        front has run.
        """
        if enabled and self._parking:
            return
        if enabled and not _face_following_allowed():
            return
        self._command_queue.put(("set_head_tracking", enabled))

    def set_speaking(self, speaking: bool) -> None:
        """Record that the assistant speaks; pause head tracking meanwhile, resume it afterwards.

        Speaking cuts idle moves short. On speaking, the current look-at pose is captured as an anchor so queued
        moves stay on the user; when speaking stops the head is handed back to
        daemon tracking. Thread-safe: posted to the worker command queue.
        """
        self._command_queue.put(("set_speaking", speaking))

    def _poll_signals(self, current_time: float) -> None:
        """Apply queued commands."""
        while True:
            try:
                command, payload = self._command_queue.get_nowait()
            except Empty:
                break
            self._handle_command(command, payload, current_time)

    def _handle_command(self, command: str, payload: Any, current_time: float) -> None:
        """Handle a single cross-thread command."""
        if command == "queue_move":
            if isinstance(payload, Move):
                self.move_queue.append(payload)
                self.state.update_activity()
                duration = getattr(payload, "duration", None)
                if duration is not None:
                    try:
                        duration_str = f"{float(duration):.2f}"
                    except (TypeError, ValueError):
                        duration_str = str(duration)
                else:
                    duration_str = "?"
                logger.debug(
                    "Queued move with duration %ss, queue size: %s",
                    duration_str,
                    len(self.move_queue),
                )
            else:
                logger.warning("Ignored queue_move command with invalid payload: %s", payload)
        elif command == "play_gesture":
            if any(
                move is not None and not isinstance(move, (BreathingMove, SettleMove, IdleMove))
                for move in (self.state.current_move, *self.move_queue)
            ):
                return
            self._gesture = payload
            self.move_queue.append(payload)
            self.state.update_activity()
        elif command == "offer_idle_move":
            if not isinstance(payload, IdleMove):
                logger.warning("Ignored offer_idle_move command with invalid payload: %s", payload)
                return
            if (
                self.state.current_move is not None
                or self.move_queue
                or self._is_listening
                or self._speaking
                or self.head_tracking_enabled
                or self._parking
            ):
                payload._retire(False)
            elif payload._start():
                self._begin_move(payload, current_time)
                logger.debug("Idle move %s, %.1f s", payload.name, payload.duration)
        elif command == "cancel_gesture":
            if self._gesture in self.move_queue:
                self.move_queue.remove(self._gesture)
            elif self._gesture is not None and self.state.current_move is self._gesture:
                self.state.current_move = None
                self.state.move_start_time = None
                self.state.update_activity()
            self._gesture = None
        elif command == "clear_queue":
            move = self.state.current_move
            if isinstance(move, BodyGotoMove) and move.sets_home:
                # A body turn cut off midway leaves the body facing where it stopped; other moves leave home alone.
                self._body_home_yaw = float(np.clip(self._last_commanded_pose[2], -BODY_HOME_LIMIT, BODY_HOME_LIMIT))
            self.move_queue.clear()
            self._retire_move(self.state.current_move, completed=False)
            self.state.current_move = None
            self.state.move_start_time = None
            self._breathing_active = False
            logger.info("Cleared move queue and stopped current move")
        elif command == "set_moving_state":
            try:
                duration = float(payload)
            except (TypeError, ValueError):
                logger.warning("Invalid moving state duration: %s", payload)
                return
            self.state.update_activity()
        elif command == "sync":
            if isinstance(payload, threading.Event):
                payload.set()
        elif command == "mark_activity":
            self.state.update_activity()
        elif command == "set_listening":
            desired_state = bool(payload)
            now = self._now()
            if self._is_listening == desired_state:
                return

            self._is_listening = desired_state
            self._last_listening_blend_time = now
            if desired_state:
                # Freeze: snapshot current commanded antennas and reset blend
                self._listening_antennas = (
                    float(self._last_commanded_pose[1][0]),
                    float(self._last_commanded_pose[1][1]),
                )
                self._antenna_unfreeze_blend = 0.0
            else:
                # Unfreeze: restart blending from frozen pose
                self._antenna_unfreeze_blend = 0.0
            self.state.update_activity()
        elif command == "set_head_tracking":
            enabled = bool(payload) and _face_following_allowed()
            if enabled and not self._head_tracking and self._body_turned_or_turning():
                # Following a face moves the head toward the face and the kinematics drag the body after it:
                # turn the body back to front first, then start following.
                if abs(self.planned_body_home_yaw) > BODY_FRONT_TOLERANCE:
                    self._turn_to_front_unless_parking()
                self._tracking_deferred = True
                return
            self._tracking_deferred = False
            self._set_head_tracking_now(enabled)
        elif command == "set_speaking":
            self._speaking = bool(payload)
            if not self._head_tracking:
                return
            speaking = bool(payload)
            if self._is_speaking == speaking:
                return
            self._is_speaking = speaking
            try:
                if speaking and self.current_robot.get_tracked_face(wait=False).detected:
                    # Pause only once a face is locked, else speech blocks acquisition. The anchor is where the
                    # head is; the guard draws the body after it from where the body is, not where it was told.
                    self._track_anchor = self.current_robot.get_current_head_pose()
                    self._handoff_until = current_time + HANDOFF_SECONDS
                    self.current_robot.start_head_tracking(weight=0.0)
                elif not speaking:
                    self._track_anchor = None
                    self._handoff_until = current_time + HANDOFF_SECONDS
                    if _face_following_allowed():
                        self.current_robot.start_head_tracking(weight=1.0)
                    else:
                        self._set_head_tracking_now(False)
            except Exception as e:
                logger.warning("Head-tracking speaking handoff failed: %s", e)
        else:
            logger.warning("Unknown command received by MovementManager: %s", command)

    def _set_head_tracking_now(self, enabled: bool) -> None:
        """Start or stop daemon face following; starting is refused while it is switched off by configuration."""
        if enabled and not _face_following_allowed():
            enabled = False
        if self._head_tracking == enabled:
            return
        self._head_tracking = enabled
        self._track_anchor = None
        # The daemon drops or takes up its aim at once: start the guard from the measured pose.
        self._handoff_until = self._now() + HANDOFF_SECONDS
        # set_speaking is gated off while disabled, so its state would go stale across a toggle.
        self._is_speaking = False
        try:
            if enabled:
                self.current_robot.start_head_tracking(weight=1.0)
            else:
                self.current_robot.stop_head_tracking()
        except Exception as e:
            logger.warning("Head-tracking toggle failed: %s", e)

    def _body_move_pending(self) -> bool:
        """Return True while a move that turns the body (a turn, look or sweep) runs or waits in the queue."""
        return any(isinstance(move, BodyGotoMove) for move in (self.state.current_move, *self.move_queue))

    def _body_turned_or_turning(self) -> bool:
        """Return True unless the body faces front, as planned and as commanded, with no body move running or queued."""
        with self._status_lock:
            commanded_body = float(self._last_commanded_pose[2])
        return (
            abs(self._body_home_yaw) > BODY_FRONT_TOLERANCE
            or abs(self.planned_body_home_yaw) > BODY_FRONT_TOLERANCE
            or abs(commanded_body) > BODY_FRONT_TOLERANCE
            or self._body_move_pending()
        )

    def _manage_deferred_tracking(self) -> None:
        """Start face following that waited for the body to face front, once it does."""
        if not self._tracking_deferred or self._body_move_pending():
            return
        with self._status_lock:
            commanded_body = float(self._last_commanded_pose[2])
        if abs(commanded_body) > BODY_FRONT_TOLERANCE and abs(self._body_home_yaw) <= BODY_FRONT_TOLERANCE:
            return  # something else (an emotion) swings the body: wait for it to come back
        if abs(self._body_home_yaw) > BODY_FRONT_TOLERANCE:
            # The turn back to front was cleared: queue it again.
            self._turn_to_front_unless_parking()
            return
        self._tracking_deferred = False
        self._set_head_tracking_now(True)

    def _publish_shared_state(self) -> None:
        """Expose idle-related state for external threads."""
        at_rest = (
            self.state.current_move is None
            and not self.move_queue
            and not self._is_listening
            and not self._speaking
            and not self.head_tracking_enabled
            and not self._parking
            and _distance_from_rest(self._last_commanded_pose, self._body_home_yaw) is None
        )
        with self._shared_state_lock:
            self._shared_last_activity_time = self.state.last_activity_time
            self._shared_is_listening = self._is_listening
            self._shared_at_rest = at_rest

    @staticmethod
    def _retire_move(move: Move | None, completed: bool) -> None:
        """Report an idle move over as it leaves the loop (see ``IdleMove``); other moves need nothing."""
        if isinstance(move, IdleMove):
            move._retire(completed)

    def _begin_move(self, move: Move, current_time: float) -> None:
        """Make ``move`` the current move from ``current_time``."""
        self.state.current_move = move
        self.state.move_start_time = current_time
        if isinstance(move, PlannedMove):
            # Planned from what the robot was last told, so it needs no blend in.
            move.begin(clone_full_body_pose(self._last_commanded_pose), self._body_home_yaw)
        if isinstance(move, BodyGotoMove) and move.sets_home:
            self._body_home_yaw = float(np.clip(move.target_body_yaw, -BODY_HOME_LIMIT, BODY_HOME_LIMIT))
        if isinstance(move, (BreathingMove, SettleMove, PlannedMove)) or self.state.last_primary_pose is None:
            self._blend = None
        else:
            self._blend = (move, clone_full_body_pose(self.state.last_primary_pose))
        # Any real move cancels breathing mode flag
        self._breathing_active = isinstance(move, BreathingMove)

    def _manage_move_queue(self, current_time: float) -> None:
        """Manage the primary move queue (sequential execution)."""
        current = self.state.current_move
        if (
            current is None
            # A glide to rest, breathing or an idle move gives way to any other move.
            or (isinstance(current, (SettleMove, BreathingMove, IdleMove)) and self.move_queue)
            or (
                # A pose held after a look gives way to the next move.
                isinstance(current, PlannedMove)
                and self.move_queue
                and self.state.move_start_time is not None
                and current.holding(current_time - self.state.move_start_time)
            )
            or (
                self.state.move_start_time is not None
                and current_time - self.state.move_start_time >= current.duration
            )
        ):
            if current is not None:
                elapsed = None if self.state.move_start_time is None else current_time - self.state.move_start_time
                self._retire_move(current, completed=elapsed is not None and elapsed >= current.duration)
            self.state.current_move = None
            self.state.move_start_time = None

            following = self.move_queue[0] if self.move_queue else None
            if isinstance(following, PlannedMove) and following.drives_head:
                if self._head_tracking:
                    # The daemon's aim would hold the head and drag the body: stop following first, and wait
                    # for the hand-back before planning the move from the pose.
                    logger.info("Stopping face following for a move that sets the head")
                    self._set_head_tracking_now(False)
                if current_time < self._handoff_until:
                    return
            if self.move_queue:
                move = self.move_queue.popleft()
                self._begin_move(move, current_time)
                logger.debug(f"Starting new move, duration: {move.duration}s")

    def _manage_idle(self, current_time: float) -> None:
        """Cut an idle move the robot must not make now, then hold still at rest, or breathe (``idle_mode``).

        Listening, speaking, face following, parking or a withdrawal cut an idle move short, and a quick return to
        rest replaces it (another move takes over in the queue instead). Otherwise, idle past
        ``idle_inactivity_delay``, a pose left away from rest returns there quickly; at rest nothing plays, so every
        tick sends the same target.
        """
        current = self.state.current_move
        if isinstance(current, IdleMove) and (
            self._is_listening
            or self._speaking
            or self.head_tracking_enabled
            or self._parking
            or current.finished.is_set()
        ):
            self._retire_move(current, completed=False)
            self.state.current_move = None
            self.state.move_start_time = None
            logger.debug("Idle move %s cut short", current.name)
            # The quick return to rest, not the slow listening settle, even as the user starts to talk: slow
            # motion makes the head shake on this robot (stick-slip in its joints), which is louder than a quick
            # move of under a second.
            self._start_rest(current_time)
            return
        if self.idle_mode == "breathing":
            self._manage_breathing(current_time)
            return
        # While the daemon aims the head at a face, the pose kept is the measured head, never at rest: a return
        # from it would only fight the aim, and start again as soon as it ended.
        aiming = self._head_tracking and self._track_anchor is None
        if (
            current is None
            and not self.move_queue
            and not self._is_listening
            and not aiming
            and current_time - self.state.last_activity_time >= self.idle_inactivity_delay
        ):
            self._start_rest(current_time)

    def _start_rest(self, current_time: float) -> None:
        """Return quickly to rest facing the body's home direction, unless the robot is there already."""
        rest = RestMove(self._last_commanded_pose, self._body_home_yaw)
        if rest.duration > 0:
            self._begin_move(rest, current_time)
            logger.debug("Returning to rest over %.2f s", rest.duration)

    def _manage_breathing(self, current_time: float) -> None:
        """Manage automatic breathing when idle (``idle_mode`` "breathing")."""
        if (
            self.state.current_move is None
            and not self.move_queue
            and not self._is_listening
            and not self._breathing_active
        ):
            idle_for = current_time - self.state.last_activity_time
            if idle_for >= self.idle_inactivity_delay:
                try:
                    # These 2 functions return the latest available sensor data from the robot, but don't perform I/O synchronously.
                    # Therefore, we accept calling them inside the control loop.
                    _, current_antennas = self.current_robot.get_current_joint_positions()
                    # The head as last commanded (or as the daemon's aim holds it), not as measured: the measured
                    # head carries the speech wobble, which would otherwise feed back into the commands.
                    current_head_pose = self._last_commanded_pose[0]

                    self._breathing_active = True
                    self.state.update_activity()

                    home = self._body_home_yaw
                    start_body_yaw = float(self._last_commanded_pose[2])
                    breathing_move = BreathingMove(
                        interpolation_start_pose=current_head_pose,
                        interpolation_start_antennas=current_antennas,
                        interpolation_duration=max(
                            1.0, abs(float(np.degrees(start_body_yaw - home))) / BREATHING_BODY_DEG_PER_S
                        ),
                        body_yaw=home,
                        interpolation_start_body_yaw=start_body_yaw,
                    )
                    self.move_queue.append(breathing_move)
                    logger.debug("Started breathing after %.1fs of inactivity", idle_for)
                except Exception as e:
                    self._breathing_active = False
                    logger.error("Failed to start breathing: %s", e)

        if self.state.current_move is not None and not isinstance(self.state.current_move, BreathingMove):
            self._breathing_active = False

    def _get_primary_pose(self, current_time: float) -> FullBodyPose:
        """Get the primary full body pose from current move or neutral."""
        # When a primary move is playing, sample it and cache the resulting pose
        if self.state.current_move is not None and self.state.move_start_time is not None:
            move_time = current_time - self.state.move_start_time
            head, antennas, body_yaw = self.state.current_move.evaluate(move_time)

            if head is None:
                head = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            if antennas is None:
                antennas = np.array([-0.1745, 0.1745])  # ~10° offset
            if body_yaw is None:
                body_yaw = 0.0

            antennas_tuple = (float(antennas[0]), float(antennas[1]))
            head_copy = head.copy()
            if self._plays_toward_home(self.state.current_move):
                # Recorded moves are authored facing front: play them facing where the body rests.
                head_copy = turn_about_vertical(head_copy, self._body_home_yaw)
                body_yaw = float(np.clip(body_yaw + self._body_home_yaw, -SAFE_BODY_YAW, SAFE_BODY_YAW))
            primary_full_body_pose = (
                head_copy,
                antennas_tuple,
                float(body_yaw),
            )
            if self._blend is not None and self._blend[0] is self.state.current_move:
                if move_time < MOVE_BLEND_SECONDS:
                    primary_full_body_pose = blend_full_body_pose(
                        self._blend[1], primary_full_body_pose, move_time / MOVE_BLEND_SECONDS
                    )
                else:
                    self._blend = None

            self.state.last_primary_pose = clone_full_body_pose(primary_full_body_pose)
        # Otherwise reuse the last primary pose so we avoid jumps between moves
        elif self.state.last_primary_pose is not None:
            primary_full_body_pose = clone_full_body_pose(self.state.last_primary_pose)
        else:
            neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            primary_full_body_pose = (neutral_head_pose, (0.0, 0.0), 0.0)
            self.state.last_primary_pose = clone_full_body_pose(primary_full_body_pose)

        # Speaking pauses tracking: hold the look-at anchor, overlay emotions on it, dance from neutral.
        if self._track_anchor is not None:
            head_pose, antennas, body_yaw = primary_full_body_pose
            move = self.state.current_move
            if move is None or isinstance(move, (BreathingMove, RestMove, AntennaMove)):
                # The idle return to rest gives way too: the head stays on the user, so following resumes from there
                # instead of the daemon re-aiming fast and dragging the body after the head. An antenna move
                # holds the head where it was when it began, which following has carried on from since.
                head_pose = self._track_anchor.copy()
            elif isinstance(move, EmotionQueueMove):
                # The anchor already faces the user: overlay the emotion as authored, not turned toward home.
                head_pose = compose_world_offset(
                    self._track_anchor, turn_about_vertical(head_pose, -self._body_home_yaw)
                )
            primary_full_body_pose = (head_pose, antennas, body_yaw)

        return primary_full_body_pose

    @staticmethod
    def _plays_toward_home(move: Move | None) -> bool:
        """Return True for moves authored facing front, which play turned toward the body's home direction."""
        return isinstance(move, (EmotionQueueMove, DanceQueueMove))

    def _manage_listening_settle(self, current_time: float) -> None:
        """While listening with nothing playing, glide a pose left away from rest back to it, slowly."""
        if not self._is_listening or self.state.current_move is not None or self.move_queue:
            return
        settle = SettleMove(self._last_commanded_pose, self._body_home_yaw)
        if settle.duration > 0:
            self.state.current_move = settle
            self.state.move_start_time = current_time
            logger.debug("Settling back to rest over %.1f s while listening", settle.duration)

    def _update_primary_motion(self, current_time: float) -> None:
        """Advance queue state and idle behaviours for this tick."""
        self._manage_deferred_tracking()
        self._manage_move_queue(current_time)
        self._manage_idle(current_time)
        self._manage_listening_settle(current_time)

    def _calculate_blended_antennas(self, target_antennas: Tuple[float, float]) -> Tuple[float, float]:
        """Blend target antennas with listening freeze state and update blending."""
        now = self._now()
        listening = self._is_listening
        listening_antennas = self._listening_antennas
        blend = self._antenna_unfreeze_blend
        blend_duration = self._antenna_blend_duration
        last_update = self._last_listening_blend_time
        self._last_listening_blend_time = now

        if listening:
            if isinstance(self.state.current_move, SettleMove):
                listening_antennas = self._listening_antennas = (float(target_antennas[0]), float(target_antennas[1]))
            antennas_cmd = listening_antennas
            new_blend = 0.0
        else:
            dt = max(0.0, now - last_update)
            if blend_duration <= 0:
                new_blend = 1.0
            else:
                new_blend = min(1.0, blend + dt / blend_duration)
            antennas_cmd = (
                listening_antennas[0] * (1.0 - new_blend) + target_antennas[0] * new_blend,
                listening_antennas[1] * (1.0 - new_blend) + target_antennas[1] * new_blend,
            )

        if listening:
            self._antenna_unfreeze_blend = 0.0
        else:
            self._antenna_unfreeze_blend = new_blend
            if new_blend >= 1.0:
                self._listening_antennas = (
                    float(target_antennas[0]),
                    float(target_antennas[1]),
                )

        return antennas_cmd

    def _issue_control_command(
        self, head: NDArray[np.float32], antennas: Tuple[float, float], body_yaw: float
    ) -> None:
        """Send the pose to the robot, through the final safety guard, with throttled error logging."""
        now = self._now()
        dt = self.target_period if self._guard_time is None else now - self._guard_time
        # While the daemon may be aiming the head (face following), its kinematics set the body from that aim, not
        # from what the app last told it; around a hand-off the aim comes or goes at once. Then start from the
        # measured pose, so the body eases on from where it really is.
        aim_active = self._head_tracking and self._track_anchor is None
        measured = self._read_measured_pose() if aim_active or now < self._handoff_until else None
        if measured is not None:
            self._guard_body_yaw = measured[1]
        if aim_active and measured is not None:
            # The daemon's aim owns the head, and its kinematics drag the body after it once the head is 65° off.
            # Driving the body as well (an emotion's swing, say) would fight the aim. Instead, keep the body
            # within TRACKING_BODY_LEAD of where the head is, so the kinematics rarely have to drag it, and the
            # rate limit below turns it smoothly.
            # Upstream: the aim eases toward the face by a fixed fraction per tick with no bound on its yaw or
            # speed, so a face first seen (or lost) far to the side moves the head fast, and past 65° (less with
            # the speech wobble) the kinematics drag the body just as fast. The daemon should bound the aim's yaw
            # relative to the body, and its speed.
            relative = _wrap_angle(head_yaw(measured[0]) - measured[1])
            body_yaw = measured[1] + relative - float(np.clip(relative, -TRACKING_BODY_LEAD, TRACKING_BODY_LEAD))
            # Until a face is seen, the robot shows the app's head. Keep it facing the body, so a face does not
            # come into view far to the side and the aim swing over to it (moves keep their tilt, not their turn).
            head = _bound_head_yaw(head, body_yaw, MAX_RELATIVE_HEAD_YAW - TRACKING_HEAD_YAW)
        head, body_yaw = guard_full_body_command(head, body_yaw, self._guard_body_yaw, dt, self._ik_body)
        try:
            self.current_robot.set_target(head=head, antennas=antennas, body_yaw=body_yaw)
        except Exception as e:
            now = self._now()
            if now - self._last_set_target_err >= self._set_target_err_interval:
                msg = f"Failed to set robot target: {e}"
                if self._set_target_err_suppressed:
                    msg += f" (suppressed {self._set_target_err_suppressed} repeats)"
                    self._set_target_err_suppressed = 0
                logger.error(msg)
                self._last_set_target_err = now
            else:
                self._set_target_err_suppressed += 1
        else:
            self._guard_body_yaw = body_yaw
            self._guard_time = now
            # While the daemon aims the head, record where it really is, for moves planned from it.
            held_head: NDArray[Any] = measured[0] if aim_active and measured is not None else head
            with self._status_lock:
                self._last_commanded_pose = clone_full_body_pose((held_head, antennas, body_yaw))

    def _read_measured_pose(self) -> tuple[NDArray[np.float64], float] | None:
        """Return the head pose and body yaw the robot reports, or None if it reports nothing usable."""
        try:
            head = np.asarray(self.current_robot.get_current_head_pose(), dtype=np.float64)
            head_joints, _ = self.current_robot.get_current_joint_positions()
            body_yaw = float(head_joints[0])
        except Exception:
            return None
        if head.shape != (4, 4) or not np.all(np.isfinite(head)) or not np.isfinite(body_yaw):
            return None
        return head, body_yaw

    def _update_frequency_stats(
        self,
        loop_start: float,
        prev_loop_start: float,
        stats: LoopFrequencyStats,
    ) -> LoopFrequencyStats:
        """Update frequency statistics based on the current loop start time."""
        period = loop_start - prev_loop_start
        if period > 0:
            stats.last_freq = 1.0 / period
            stats.count += 1
            delta = stats.last_freq - stats.mean
            stats.mean += delta / stats.count
            stats.m2 += delta * (stats.last_freq - stats.mean)
            stats.min_freq = min(stats.min_freq, stats.last_freq)
        return stats

    def _schedule_next_tick(self, loop_start: float, stats: LoopFrequencyStats) -> Tuple[float, LoopFrequencyStats]:
        """Compute sleep time to maintain target frequency and update potential freq."""
        computation_time = self._now() - loop_start
        stats.potential_freq = 1.0 / computation_time if computation_time > 0 else float("inf")
        sleep_time = max(0.0, self.target_period - computation_time)
        return sleep_time, stats

    def _record_frequency_snapshot(self, stats: LoopFrequencyStats) -> None:
        """Store a thread-safe snapshot of current frequency statistics."""
        with self._status_lock:
            self._freq_snapshot = LoopFrequencyStats(
                mean=stats.mean,
                m2=stats.m2,
                min_freq=stats.min_freq,
                count=stats.count,
                last_freq=stats.last_freq,
                potential_freq=stats.potential_freq,
            )

    def _maybe_log_frequency(self, loop_count: int, print_interval_loops: int, stats: LoopFrequencyStats) -> None:
        """Emit frequency telemetry when enough loops have elapsed."""
        if loop_count % print_interval_loops != 0 or stats.count == 0:
            return

        variance = stats.m2 / stats.count if stats.count > 0 else 0.0
        lowest = stats.min_freq if stats.min_freq != float("inf") else 0.0
        logger.debug(
            "Loop freq - avg: %.2fHz, variance: %.4f, min: %.2fHz, last: %.2fHz, potential: %.2fHz, target: %.1fHz",
            stats.mean,
            variance,
            lowest,
            stats.last_freq,
            stats.potential_freq,
            self.target_frequency,
        )
        stats.reset()

    def start(self) -> None:
        """Start the worker thread that drives the 100 Hz control loop."""
        if self._thread is not None and self._thread.is_alive():
            logger.warning("Move worker already running; start() ignored")
            return
        # Never run unseeded: the guard would start from front and could not limit a first step from elsewhere.
        deadline = time.monotonic() + SEED_TIMEOUT_SECONDS
        while not self._seed_from_robot():
            if time.monotonic() >= deadline:
                raise RuntimeError("The robot reported no usable pose; not starting the movement loop")
            time.sleep(0.1)
        # Started again after a stop (a nap): nothing left over from before plays.
        self.move_queue.clear()
        self._retire_move(self.state.current_move, completed=False)
        self.state.current_move = None
        self.state.move_start_time = None
        self.state.last_activity_time = self._now()
        self._breathing_active = False
        self._blend = None
        self._gesture = None
        with self._plan_lock:
            self._parking = False
        self._stop_event.clear()
        self._thread = threading.Thread(target=self.working_loop, daemon=True)
        self._thread.start()
        logger.debug("Move worker started")

    def _seed_from_robot(self) -> bool:
        """Start from the pose the robot holds, so a body left turned is not snapped to front on the first tick.

        The body's home direction is where it faces, within ``BODY_HOME_LIMIT``; past that, the return to rest
        brings it back inside at the usual speed. Returns False, changing nothing, if the robot reports no usable pose.
        """
        try:
            head = np.asarray(self.current_robot.get_current_head_pose(), dtype=np.float64)
            head_joints, antenna_joints = self.current_robot.get_current_joint_positions()
            body_yaw = float(head_joints[0])
            antennas = (float(antenna_joints[0]), float(antenna_joints[1]))
        except Exception as e:
            logger.info("Waiting for the robot's pose: %s", e)
            return False
        if head.shape != (4, 4) or not np.all(np.isfinite(head)) or not np.all(np.isfinite((body_yaw, *antennas))):
            logger.info("Waiting for a usable pose from the robot")
            return False
        pose: FullBodyPose = (head, antennas, body_yaw)
        self.state.last_primary_pose = clone_full_body_pose(pose)
        with self._status_lock:
            self._last_commanded_pose = clone_full_body_pose(pose)
        self._listening_antennas = antennas
        self._guard_body_yaw = body_yaw
        self._guard_time = None
        self._body_home_yaw = float(np.clip(body_yaw, -BODY_HOME_LIMIT, BODY_HOME_LIMIT))
        with self._plan_lock:
            self._planned_body_home_yaw = None
        if abs(body_yaw) > BODY_FRONT_TOLERANCE:
            logger.info("The body starts turned %.0f° from front", float(np.degrees(body_yaw)))
        return True

    def stop(self, reset_to_neutral: bool = True) -> None:
        """Request the worker thread to stop and wait for it to exit.

        Optionally resets the robot to a neutral position after stopping.
        """
        if self._thread is None or not self._thread.is_alive():
            logger.debug("Move worker not running; stop() ignored")
            return

        if reset_to_neutral:
            logger.info("Stopping movement manager and resetting to neutral position...")
        else:
            logger.info("Stopping movement manager...")

        # Clear any queued moves and stop current move
        self.clear_move_queue()

        # Stop the worker thread first so it doesn't interfere
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        logger.debug("Move worker stopped")
        # The clear may not have run before the loop stopped: an idle move left playing is over all the same.
        self._retire_move(self.state.current_move, completed=False)

        if self._head_tracking:
            try:
                self.current_robot.stop_head_tracking()
            except Exception as e:
                logger.warning("Failed to stop head tracking: %s", e)
        # A later start() begins with face following off, as the daemon now has it.
        self._head_tracking = False
        self._tracking_deferred = False
        self._track_anchor = None
        self._is_speaking = False

        if not reset_to_neutral:
            return

        # Reset to neutral position using goto_target (same approach as wake_up)
        try:
            neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            neutral_antennas = [-0.1745, 0.1745]  # ~10° offset to reduce shaking
            neutral_body_yaw = 0.0
            # A turned body comes back at the usual speed for body turns.
            body_degrees = abs(float(np.degrees(self._last_commanded_pose[2])))

            # Use goto_target directly on the robot
            self.current_robot.goto_target(
                head=neutral_head_pose,
                antennas=neutral_antennas,
                duration=max(2.0, body_degrees / BODY_TURN_DEG_PER_S),
                body_yaw=neutral_body_yaw,
            )

            logger.info("Reset to neutral position completed")

        except Exception as e:
            logger.error(f"Failed to reset to neutral position: {e}")

    def get_status(self) -> Dict[str, Any]:
        """Return a lightweight status snapshot for observability."""
        with self._status_lock:
            pose_snapshot = clone_full_body_pose(self._last_commanded_pose)
            freq_snapshot = LoopFrequencyStats(
                mean=self._freq_snapshot.mean,
                m2=self._freq_snapshot.m2,
                min_freq=self._freq_snapshot.min_freq,
                count=self._freq_snapshot.count,
                last_freq=self._freq_snapshot.last_freq,
                potential_freq=self._freq_snapshot.potential_freq,
            )

        head_matrix = pose_snapshot[0].tolist() if pose_snapshot else None
        antennas = pose_snapshot[1] if pose_snapshot else None
        body_yaw = pose_snapshot[2] if pose_snapshot else None

        current = self.state.current_move
        return {
            "queue_size": len(self.move_queue),
            "is_listening": self._is_listening,
            "breathing_active": self._breathing_active,
            "idle_move": current.name if isinstance(current, IdleMove) else None,
            "last_commanded_pose": {
                "head": head_matrix,
                "antennas": antennas,
                "body_yaw": body_yaw,
            },
            "loop_frequency": {
                "last": freq_snapshot.last_freq,
                "mean": freq_snapshot.mean,
                "min": freq_snapshot.min_freq,
                "potential": freq_snapshot.potential_freq,
                "samples": freq_snapshot.count,
            },
        }

    def _tick(self, now: float) -> None:
        """Run one control step: everything the loop does each tick up to the single set_target call."""
        # 1) Poll external commands
        self._poll_signals(now)

        # 2) Manage the primary move queue (start new move, end finished move, idle behaviour)
        self._update_primary_motion(now)

        # 3) Build the primary full-body pose for this tick
        head, antennas, body_yaw = self._get_primary_pose(now)

        # 4) Apply listening antenna freeze or blend-back
        antennas_cmd = self._calculate_blended_antennas(antennas)

        # 5) Single set_target call - the only control point
        self._issue_control_command(head, antennas_cmd, body_yaw)

    def working_loop(self) -> None:
        """Run the primary-move control loop with a single set_target() call per tick."""
        logger.debug("Starting enhanced movement control loop (100Hz)")

        loop_count = 0
        prev_loop_start = self._now()
        print_interval_loops = max(1, int(self.target_frequency * 2))
        freq_stats = self._freq_stats

        while not self._stop_event.is_set():
            loop_start = self._now()
            loop_count += 1

            if loop_count > 1:
                freq_stats = self._update_frequency_stats(loop_start, prev_loop_start, freq_stats)
            prev_loop_start = loop_start

            # 1-5) Poll commands, advance moves, build the pose and send it
            self._tick(loop_start)

            # 6) Adaptive sleep to align to next tick, then publish shared state
            sleep_time, freq_stats = self._schedule_next_tick(loop_start, freq_stats)
            self._publish_shared_state()
            self._record_frequency_snapshot(freq_stats)

            # 7) Periodic telemetry on loop frequency
            self._maybe_log_frequency(loop_count, print_interval_loops, freq_stats)

            if sleep_time > 0:
                time.sleep(sleep_time)

        logger.debug("Movement control loop stopped")
