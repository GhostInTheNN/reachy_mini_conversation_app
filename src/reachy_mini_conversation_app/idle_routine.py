"""The idle routine: what the robot does while nobody talks to it (``IDLE_MODE=routine``).

Idle, the robot holds still at rest (see moves.py): slow continuous motion makes the head shake, quick purposeful
moves with holds do not. Once it has been quiet for ``home_after_s`` (no conversation activity, no speech heard, no
fresh wakeword unmute), the body turns back to front if a conversation left it turned, and the routine starts:

- fidgets, every ``fidget_s`` seconds: a glance to the side, a look up or down, a curious tilt, a look round with
  the body, now and then a double glance; each a quick move out, a hold, and back to rest facing home (``GlanceMove``);
- antenna twitches, every ``twitch_s`` seconds and never within ``TWITCH_GAP_S`` of a fidget: the "alive" signal;
- boredom, every ``boredom_step_s`` of quiet: a silent bored emotion for each of ``boredom_moves`` but the last;
  with the last, the robot dozes off: the bored move, a yawn a bit quieter than its voice (``yawn_volume``), then
  a nap. It does not doze off while a kitchen timer runs, so it is up when the timer rings; it dozes off once none
  does.

Nothing plays during a conversation: the routine holds off while the robot speaks, a response is under way or the
user is heard, and the movement loop cuts an idle move short for any of these or any other move. Nothing plays
while napping either: only the user wakes the robot.

The routine runs on its own thread, five times a second (``step``); moves play on the movement loop, which only
accepts one while nothing else plays (``MovementManager.offer_idle_move``). Dozing off waits for its moves and naps
on this thread: ``NapController.nap`` waits on the movement loop, so it must never run there.
"""

import time
import random
import logging
import threading
from typing import Protocol
from dataclasses import dataclass
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from reachy_mini.utils import create_head_pose
from reachy_mini.motion.recorded_move import RecordedMoves
from reachy_mini_conversation_app.moves import (
    REST_ANTENNAS,
    BODY_FRONT_TOLERANCE,
    IdleMove,
    GlanceMove,
    GlancePose,
    MoveRefused,
    IdleTwitchMove,
    IdleEmotionMove,
    MovementManager,
    head_yaw,
)
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.napping import NapController
from reachy_mini_conversation_app.dance_emotion_moves import emotions_library


logger = logging.getLogger(__name__)

STEP_SECONDS = 0.2
# How long an offered move may wait for the movement loop to take it, and to end past its duration.
OFFER_TIMEOUT_S = 1.0
FINISH_MARGIN_S = 2.0
# After the movement loop refused a move (something else played), wait this long before offering another.
RETRY_S = 2.0
# The robot dozes off once its yawn's sound has played and the playback clock has passed it (0.1 s after).
SOUND_TAIL_S = 0.2
# How long stopping waits for the routine's thread: a nap it started may still be going down.
STOP_TIMEOUT_S = 15.0

# Fidgets: every head move turns at least 12° at an average of at least 25°/s (FIDGET_DEG_PER_S, minimum jerk
# peaks at 1.875 times it, and at least FIDGET_MIN_STEP_S), with no change of height: quick moves look clean.
FIDGET_DEG_PER_S = (30.0, 45.0)
FIDGET_MIN_STEP_S = 0.3
FIDGET_HOLD_S = (1.5, 4.0)
GLANCE_YAW_DEG = (20.0, 35.0)
LOOK_PITCH_DEG = (12.0, 18.0)
TILT_ROLL_DEG = (12.0, 15.0)
BODY_LOOK_DEG = (20.0, 30.0)
BODY_LOOK_HEAD_DEG = (10.0, 15.0)
DOUBLE_GLANCE_YAW_DEG = (20.0, 30.0)
DOUBLE_GLANCE_HOLD_S = (1.5, 2.5)
# Antenna twitches: a quick flick forward and back (positive raw angles tip the right antenna forward, negative
# the left one), each step at least TWITCH_STEP_S long, at most TWITCH_RAD_PER_S on average. Quick, because slow
# motion shakes on this hardware, but these motors twitch for hours: 3 rad/s (172°/s) is 1.5 times the app's
# ANTENNA_RAD_PER_S for posed antennas, a flick of 25-40° taking 0.15-0.23 s each way.
TWITCH_DEG = (25.0, 40.0)
TWITCH_STEP_S = (0.12, 0.2)
TWITCH_RAD_PER_S = 3.0
TWITCH_GAP_S = 6.0


class IdleSignals(Protocol):
    """What the routine reads of the conversation (``LocalStream`` provides it)."""

    def last_interaction_at(self) -> float:
        """Return when someone last interacted with the robot (``time.monotonic()``)."""
        ...

    def conversation_busy(self) -> bool:
        """Return True while the robot speaks, a response is under way, or the user is heard speaking."""
        ...

    def play_effect(self, path: str, volume: float) -> float:
        """Play a sound file at ``volume`` relative to the robot's voice; return how long it plays, 0.0 if not."""
        ...

    def timers_running(self) -> bool:
        """Return True while a kitchen timer runs."""
        ...

    def set_speech_wobble(self, enabled: bool) -> None:
        """Turn the speech wobble on or off."""
        ...


@dataclass(frozen=True)
class Stimulus:
    """Something the robot could react to while idle: a sound, a change of light, motion."""

    kind: str
    at: float  # time.monotonic()
    direction: float | None = None  # radians from front, positive left, when known
    strength: float = 0.0


class StimulusSource(Protocol):
    """A source of stimuli (the microphone array's direction of arrival, the camera), polled every step."""

    def poll(self, now: float) -> Stimulus | None:
        """Return a stimulus that came up since the last poll, or None."""
        ...


@dataclass(frozen=True)
class IdleSettings:
    """When the routine plays what (see the module docstring); seconds unless named otherwise."""

    fidget_s: tuple[float, float] = (30.0, 180.0)
    twitch_s: tuple[float, float] = (12.0, 45.0)
    home_after_s: float = 60.0
    boredom_step_s: float = 1200.0  # 0 turns boredom off
    boredom_moves: tuple[str, ...] = ("boredom1", "boredom2", "boredom1")
    yawn_move: str = "tired1"  # empty: no yawn
    yawn_volume: float = 0.6
    auto_nap: bool = True

    @classmethod
    def from_config(cls) -> "IdleSettings":
        """Read the IDLE_* settings; a maximum below its minimum is taken as the minimum."""
        return cls(
            fidget_s=(config.IDLE_FIDGET_MIN_S, max(config.IDLE_FIDGET_MIN_S, config.IDLE_FIDGET_MAX_S)),
            twitch_s=(config.IDLE_TWITCH_MIN_S, max(config.IDLE_TWITCH_MIN_S, config.IDLE_TWITCH_MAX_S)),
            home_after_s=config.IDLE_HOME_AFTER_S,
            boredom_step_s=config.IDLE_BOREDOM_STEP_MINUTES * 60.0,
            boredom_moves=tuple(config.IDLE_BOREDOM_MOVES),
            yawn_move=config.IDLE_YAWN_MOVE,
            yawn_volume=config.IDLE_YAWN_VOLUME,
            auto_nap=config.IDLE_AUTO_NAP,
        )


def _head(roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> NDArray[np.float64]:
    """Return a head pose relative to the body, in degrees: positive pitch looks down, positive yaw left."""
    return np.asarray(create_head_pose(0, 0, 0, roll, pitch, yaw, degrees=True), dtype=np.float64)


def _step_seconds(rng: random.Random, degrees: float) -> float:
    """Return how long a fidget's head move of ``degrees`` takes, at a random speed in ``FIDGET_DEG_PER_S``."""
    return max(FIDGET_MIN_STEP_S, abs(degrees) / rng.uniform(*FIDGET_DEG_PER_S))


def _side(rng: random.Random) -> float:
    return rng.choice((-1.0, 1.0))


def glance_side(rng: random.Random) -> GlanceMove:
    """Glance to one side, hold, and back."""
    yaw = _side(rng) * rng.uniform(*GLANCE_YAW_DEG)
    head = _head(yaw=yaw)
    poses = [GlancePose(_step_seconds(rng, yaw), head), GlancePose(rng.uniform(*FIDGET_HOLD_S), head)]
    return GlanceMove("glance_side", poses, _step_seconds(rng, yaw))


def look_up_or_down(rng: random.Random) -> GlanceMove:
    """Look up or down, hold, and back."""
    pitch = _side(rng) * rng.uniform(*LOOK_PITCH_DEG)
    head = _head(pitch=pitch)
    poses = [GlancePose(_step_seconds(rng, pitch), head), GlancePose(rng.uniform(*FIDGET_HOLD_S), head)]
    return GlanceMove("look_down" if pitch > 0 else "look_up", poses, _step_seconds(rng, pitch))


def curious_tilt(rng: random.Random) -> GlanceMove:
    """Tilt the head to one side, hold, and back."""
    roll = _side(rng) * rng.uniform(*TILT_ROLL_DEG)
    head = _head(roll=roll)
    poses = [GlancePose(_step_seconds(rng, roll), head), GlancePose(rng.uniform(*FIDGET_HOLD_S), head)]
    return GlanceMove("curious_tilt", poses, _step_seconds(rng, roll))


def body_look(rng: random.Random) -> GlanceMove:
    """Turn the body to one side, the head a little further, hold, and back."""
    side = _side(rng)
    body = side * rng.uniform(*BODY_LOOK_DEG)
    head = _head(yaw=side * rng.uniform(*BODY_LOOK_HEAD_DEG))
    turn = abs(body) + abs(float(np.degrees(head_yaw(head))))
    offset = float(np.deg2rad(body))
    poses = [GlancePose(_step_seconds(rng, turn), head, offset), GlancePose(rng.uniform(*FIDGET_HOLD_S), head, offset)]
    return GlanceMove("body_look", poses, _step_seconds(rng, turn))


def double_glance(rng: random.Random) -> GlanceMove:
    """Glance to one side, hold, to the other, hold, and back."""
    first = _side(rng) * rng.uniform(*DOUBLE_GLANCE_YAW_DEG)
    second = -np.sign(first) * rng.uniform(*DOUBLE_GLANCE_YAW_DEG)
    there, back_there = _head(yaw=first), _head(yaw=second)
    poses = [
        GlancePose(_step_seconds(rng, first), there),
        GlancePose(rng.uniform(*DOUBLE_GLANCE_HOLD_S), there),
        GlancePose(_step_seconds(rng, second - first), back_there),
        GlancePose(rng.uniform(*DOUBLE_GLANCE_HOLD_S), back_there),
    ]
    return GlanceMove("double_glance", poses, _step_seconds(rng, second))


FIDGETS: tuple[tuple[Callable[[random.Random], GlanceMove], float], ...] = (
    (glance_side, 0.3),
    (look_up_or_down, 0.2),
    (curious_tilt, 0.2),
    (body_look, 0.2),
    (double_glance, 0.1),
)


def fidget(rng: random.Random) -> GlanceMove:
    """Return a random fidget from the repertoire."""
    build = rng.choices([build for build, _ in FIDGETS], weights=[weight for _, weight in FIDGETS])[0]
    return build(rng)


def _flick(
    rng: random.Random, right: bool, left: bool, swivel: bool = False
) -> list[tuple[float, tuple[float, float]]]:
    """Return keyframes tipping the chosen antennas forward (``swivel``: the left one back) and back to rest."""
    rest_right, rest_left = REST_ANTENNAS
    swing = float(np.deg2rad(rng.uniform(*TWITCH_DEG)))
    out = (
        rest_right + swing if right else rest_right,
        rest_left + (swing if swivel else -swing) if left else rest_left,
    )
    return [(rng.uniform(*TWITCH_STEP_S), out), (rng.uniform(*TWITCH_STEP_S), REST_ANTENNAS)]


def twitch(rng: random.Random) -> IdleTwitchMove:
    """Return a random antenna twitch: both or one antenna flicked, a double flick, or a swivel."""
    kind = rng.choices(("flick_both", "flick_one", "double_flick", "swivel"), weights=(0.35, 0.3, 0.2, 0.15))[0]
    if kind == "flick_both":
        keyframes = _flick(rng, True, True)
    elif kind == "flick_one":
        right = rng.random() < 0.5
        keyframes = _flick(rng, right, not right)
    elif kind == "double_flick":
        keyframes = _flick(rng, True, True) + _flick(rng, True, True)
    else:
        keyframes = _flick(rng, True, True, swivel=True)
    return IdleTwitchMove(kind, keyframes, TWITCH_RAD_PER_S)


class IdleRoutine:
    """Fidgets, antenna twitches and boredom while the robot is idle; see the module docstring."""

    def __init__(
        self,
        movement_manager: MovementManager,
        signals: IdleSignals,
        nap: NapController | None,
        settings: IdleSettings | None = None,
        *,
        sources: Sequence[StimulusSource] = (),
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
        emotions: Callable[[], RecordedMoves] = emotions_library,
    ) -> None:
        """Play idle moves on ``movement_manager``, reading ``signals``; ``nap`` puts the robot down when bored."""
        self._manager = movement_manager
        self._signals = signals
        self._nap = nap
        self._settings = IdleSettings.from_config() if settings is None else settings
        self._sources = tuple(sources)
        self._clock = clock
        self._rng = random.Random() if rng is None else rng
        self._emotions = emotions
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # Quiet since when; held while napping or in a conversation, and restarted from where that ends.
        self._quiet_since = clock()
        self._held = True
        self._boredom_stage = 0
        # The last boredom stage is over: the robot yawns and naps once at rest, and no timer runs.
        self._doze_due = False
        self._timer_logged = False
        self._homed = False
        self._next_fidget_at = float("inf")
        self._next_twitch_at = float("inf")
        self._last_fidget_end = float("-inf")
        self._last_twitch_end = float("-inf")
        self._not_before = float("-inf")

    def start(self) -> None:
        """Start the routine's thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="idle-routine", daemon=True)
        self._thread.start()
        logger.info("Idle routine started")

    def stop(self, timeout: float = STOP_TIMEOUT_S) -> None:
        """Stop the routine, cutting a move it plays short, and wait for its thread (a nap going down finishes)."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
            if thread.is_alive():
                logger.warning("The idle routine did not stop within %.0f s", timeout)
        self._thread = None

    def _run(self) -> None:
        while not self._stop.wait(STEP_SECONDS):
            try:
                self.step(self._clock())
            except Exception:
                logger.exception("Idle routine step failed")

    def notice(self, stimulus: Stimulus) -> None:
        """Take note of a stimulus; the routine does not react to any yet."""
        direction = "" if stimulus.direction is None else f" from {np.degrees(stimulus.direction):.0f}°"
        logger.info("Noticed %s%s (strength %.2f)", stimulus.kind, direction, stimulus.strength)

    def step(self, now: float) -> None:
        """Make one decision at ``now``: hold off, or play what is due. Blocks while a move it starts plays."""
        for source in self._sources:
            stimulus = source.poll(now)
            if stimulus is not None:
                self.notice(stimulus)
        if (self._nap is not None and self._nap.napping) or self._signals.conversation_busy():
            self._held = True
            self._quiet_since = now
            return
        last_interaction = self._signals.last_interaction_at()
        if self._held or last_interaction > self._quiet_since:
            self._restart(max(last_interaction, self._quiet_since))
        if now - self._quiet_since < self._settings.home_after_s or now < self._not_before:
            return
        if not self._homed:
            self._homed = True
            self._turn_body_home()
        if not self._manager.is_at_rest():
            return
        if self._doze_due and not self._timer_keeps_awake():
            self._doze_off(self._quiet_since)
            return
        settings = self._settings
        if (
            settings.boredom_step_s > 0
            and self._boredom_stage < len(settings.boredom_moves)
            and now - self._quiet_since >= (self._boredom_stage + 1) * settings.boredom_step_s
        ):
            self._be_bored(now)
        elif now >= self._next_fidget_at:
            if now - self._last_twitch_end < TWITCH_GAP_S:
                self._next_fidget_at = self._last_twitch_end + TWITCH_GAP_S
            elif self._play(fidget(self._rng), now):
                self._last_fidget_end = self._clock()
                self._next_fidget_at = self._last_fidget_end + self._rng.uniform(*settings.fidget_s)
        elif now >= self._next_twitch_at:
            if now - self._last_fidget_end < TWITCH_GAP_S:
                self._next_twitch_at = self._last_fidget_end + TWITCH_GAP_S
            elif self._next_fidget_at - now < TWITCH_GAP_S:
                self._next_twitch_at = self._next_fidget_at + TWITCH_GAP_S
            elif self._play(twitch(self._rng), now):
                self._last_twitch_end = self._clock()
                self._next_twitch_at = self._last_twitch_end + self._rng.uniform(*settings.twitch_s)

    def _restart(self, since: float) -> None:
        """Start counting quiet from ``since``: fidgets and twitches after ``home_after_s``, boredom from scratch."""
        settings = self._settings
        self._held = False
        self._quiet_since = since
        self._boredom_stage = 0
        self._doze_due = False
        self._homed = False
        self._next_fidget_at = since + settings.home_after_s + self._rng.uniform(*settings.fidget_s)
        self._next_twitch_at = since + settings.home_after_s + self._rng.uniform(*settings.twitch_s)

    def _turn_body_home(self) -> None:
        """Turn the body back to front, once after a conversation left it turned."""
        if abs(self._manager.planned_body_home_yaw) <= BODY_FRONT_TOLERANCE:
            return
        try:
            self._manager.queue_body_turn(lambda _home: 0.0)
            logger.info("Quiet for %.0f s: turning the body back to front", self._settings.home_after_s)
        except MoveRefused:
            logger.debug("Not turning the body back to front: the movement loop is stopped")

    def _be_bored(self, now: float) -> None:
        """Play the boredom stage due: a silent bored move, and with the last one, doze off."""
        settings = self._settings
        name = settings.boredom_moves[self._boredom_stage]
        final = self._boredom_stage == len(settings.boredom_moves) - 1
        move = self._emotion(name)
        if move is None:
            # Skipped (not in the library, or the library unavailable offline): the last stage still dozes off.
            self._boredom_stage += 1
            self._doze_due = final
            return
        since = self._quiet_since
        if not self._offer(move, now):
            return
        logger.info("Quiet for %.0f min: %s", (now - since) / 60.0, name)
        self._boredom_stage += 1
        # Cut short, the move gave way to the conversation, which restarts the quiet anyway.
        self._doze_due = self._await(move) and final

    def _timer_keeps_awake(self) -> bool:
        """Return True while a timer runs: dozing off waits, so the robot is up when it rings."""
        if not self._signals.timers_running():
            self._timer_logged = False
            return False
        if not self._timer_logged:
            logger.info("Not dozing off while a timer runs")
            self._timer_logged = True
        return True

    def _doze_off(self, since: float) -> None:
        """Yawn, then nap; a cut, an interaction or a stop on the way keeps the robot up.

        Called at rest. A yawn the loop refuses is offered again later; anything else settles it.
        """
        settings, nap = self._settings, self._nap
        if nap is None or not settings.auto_nap:
            self._doze_due = False
            return
        yawn = self._emotion(settings.yawn_move) if settings.yawn_move else None
        if yawn is not None:
            if self._interrupted(since) or not self._offer(yawn, self._clock()):
                logger.debug("The yawn could not play; trying again later")
                return
            self._doze_due = False
            wobble_paused = False
            try:
                sound_ends, wobble_paused = self._play_yawn_sound(yawn, nap)
                if not self._await(yawn):
                    logger.info("Not dozing off: the yawn was cut short")
                    return
                # The sound outlasts the move: nap once it has played, so the two do not overlap.
                if self._stop.wait(max(0.0, sound_ends - time.monotonic())):
                    return
            finally:
                # Not when stopping: the app's shutdown has turned the wobble off for its sleep move.
                if wobble_paused and not self._stop.is_set() and not (self._nap is not None and self._nap.napping):
                    self._signals.set_speech_wobble(True)
        self._doze_due = False
        if self._interrupted(since):
            logger.info("Not dozing off: interrupted")
            return
        logger.info("Dozing off after %.0f min of quiet", (self._clock() - since) / 60.0)
        result = nap.nap()
        if "error" in result:
            logger.warning("Could not doze off: %s", result["error"])

    def _play_yawn_sound(self, yawn: IdleEmotionMove, nap: NapController) -> tuple[float, bool]:
        """Play the yawn's sound at ``yawn_volume``; return when it ends, and whether the speech wobble is off.

        It ends at a ``time.monotonic()`` time. The speech wobble is off while it plays: the yawn moves the head
        itself. The microphone is held shut meanwhile, so the sound is not heard as the user. The SDK has no volume per
        sound: the app decodes it and scales it to ``yawn_volume`` of the voice's loudness. One that cannot be decoded
        is not played; it never plays past that.
        """
        volume = self._settings.yawn_volume
        path = yawn.sound_path
        if path is None or volume <= 0.0:
            return time.monotonic(), False
        nap.hold_mic_for(yawn.duration)
        self._signals.set_speech_wobble(False)
        seconds = self._signals.play_effect(path, volume)
        if seconds <= 0.0:
            self._signals.set_speech_wobble(True)
            return time.monotonic(), False
        nap.hold_mic_for(seconds)
        return time.monotonic() + seconds + SOUND_TAIL_S, True

    def _interrupted(self, since: float) -> bool:
        """Return True if the routine stopped, the robot naps, or someone interacted since ``since``."""
        return (
            self._stop.is_set()
            or (self._nap is not None and self._nap.napping)
            or self._signals.conversation_busy()
            or self._signals.last_interaction_at() > since
        )

    def _emotion(self, name: str) -> IdleEmotionMove | None:
        """Return the recorded emotion ``name`` as an idle move, or None (logged) if it cannot be loaded."""
        try:
            return IdleEmotionMove(name, self._emotions())
        except Exception as e:
            logger.warning("Idle move %r unavailable: %s", name, e)
            return None

    def _play(self, move: IdleMove, now: float) -> bool:
        """Offer ``move`` and wait for it to end; return whether it played (through or cut short)."""
        if not self._offer(move, now):
            return False
        self._await(move)
        return True

    def _offer(self, move: IdleMove, now: float) -> bool:
        """Offer ``move`` to the movement loop and return whether it started; if not, hold off for ``RETRY_S``."""
        self._manager.offer_idle_move(move)
        deadline = time.monotonic() + OFFER_TIMEOUT_S
        while not move.started.wait(0.02):
            if move.finished.is_set() or time.monotonic() >= deadline:
                move.withdraw()
                self._not_before = now + RETRY_S
                return False
        return True

    def _await(self, move: IdleMove) -> bool:
        """Wait for a started move to end; return whether it played through. Stopping the routine cuts it short."""
        deadline = time.monotonic() + move.duration + FINISH_MARGIN_S
        while not move.finished.wait(0.05):
            if self._stop.is_set() or time.monotonic() >= deadline:
                move.withdraw()
                return False
        return move.completed
