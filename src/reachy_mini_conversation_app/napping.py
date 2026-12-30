"""Napping: the robot lies down in its sleep pose while the app keeps running and listening.

A nap parks the body at front (the usual safe turn), stops the movement loop, so nothing moves it (no idle moves,
gestures or emotions), runs the SDK's sleep move and turns the motors off: it rests limp at the sleep
pose, as the daemon does. Waking turns the motors back on (the daemon holds the pose it finds), brings a body pushed
round while limp back to front gently, runs the SDK's wake-up move, then starts the movement loop again from the pose
the robot reports, so nothing snaps.

The SDK's sleep and wake moves play a sound the microphone would hear: it could cut the reply just begun, or be
transcribed as the user and wake the robot. The microphone input is held shut while they play (``mic_held``), apart
from the user's own mute, and open again for the nap itself, so a turn still wakes the robot.

The robot wakes when the user has spoken to it again (once the turn is transcribed, so the microphone hold of
the wake never drops the request; with a wakeword service running the mic, only after its fresh unmute: see
``LocalStream.nap_gate``), with the ``wake_up`` tool, and before any tool that moves it runs (see ``Tool.wakes_robot``). A moving tool called
with the request for the nap (while it goes down, or within ``NAP_SETTLE_S``) is skipped instead.
"""

from __future__ import annotations
import time
import wave
import logging
import threading
from typing import Any, Callable, Iterator
from contextlib import contextmanager

import numpy as np

from reachy_mini.utils.constants import ASSETS_ROOT_PATH
from reachy_mini_conversation_app.moves import turn_about_vertical


logger = logging.getLogger(__name__)


def _sound_seconds(name: str, fallback: float) -> float:
    """Return how long one of the SDK's sounds plays, read from its asset."""
    try:
        with wave.open(f"{ASSETS_ROOT_PATH}/{name}", "rb") as sound:
            return sound.getnframes() / float(sound.getframerate())
    except Exception:
        return fallback


# The SDK's sleep move starts its sound, then runs a 2 s goto; its wake move ends with its sound and a 0.4 s flick.
# The sound can outlast the move: the microphone stays shut until it has played, then a short tail for the echo.
_GO_SLEEP_SOUND_S = _sound_seconds("go_sleep.wav", 3.6)
_WAKE_UP_SOUND_S = _sound_seconds("wake_up.wav", 0.41)
_GO_SLEEP_MOVE_AFTER_SOUND_S = 2.0
_WAKE_UP_MOVE_AFTER_SOUND_S = 0.4
MIC_TAIL_S = 0.5
# Let the sleep move come to rest before the torque goes.
SETTLE_BEFORE_LIMP_S = 0.3
# A body pushed round while limp, further than this, is brought back to front before the wake-up move, on average at
# most this fast (minimum jerk peaks at 1.875 times that, 60°/s).
PUSHED_BODY_DEG = 2.0
PUSHED_BODY_DEG_PER_S = 32.0

# A tool that moves the robot, called while a nap is going down or this soon after, came with the request for the
# nap (the same reply): it is skipped rather than getting the robot straight back up.
NAP_SETTLE_S = 5.0


class NapController:
    """Put the robot down for a nap and wake it up again; thread-safe, nap and wake never overlap."""

    def __init__(self, robot: Any, movement_manager: Any) -> None:
        """Nap ``robot``, whose movement loop ``movement_manager`` runs."""
        self._robot = robot
        self._movement_manager = movement_manager
        self._lock = threading.Lock()
        self._napping = False
        self._closed = False
        # Up again, but the movement loop would not start: still ``napping``, so the next wake trigger (a turn, a
        # moving tool, wake_up) retries starting it.
        self._up_but_stopped = False
        self._limp = False  # the motors are off for the nap
        self._nap_settled_at: float | None = None
        # The microphone input gate: shut while a move plays, and until its sound has played out.
        self._moving = False
        self._mic_held_until = 0.0
        self._mic_hold_lock = threading.Lock()
        self._follow_face_on_wake = False
        self._on_nap: list[Callable[[], None]] = []

    @property
    def napping(self) -> bool:
        """Return True from the moment a nap is asked for until the robot is awake and its movement loop runs."""
        return self._napping

    @property
    def resting(self) -> bool:
        """Return True while the robot is down in its sleep pose (napping, and not up with its loop stopped)."""
        return self._napping and not self._up_but_stopped

    @property
    def rested_since(self) -> float | None:
        """Return when the robot came to rest in its sleep pose (``time.monotonic()``), or None unless it rests now.

        None too once the app is shutting down (``close``).
        """
        if self._closed or not self.resting:
            return None
        return self._nap_settled_at

    @property
    def mic_held(self) -> bool:
        """Return True while the sleep or wake move, or its sound, plays: the microphone input is dropped."""
        return self._moving or time.monotonic() < self._mic_held_until

    def hold_mic_for(self, seconds: float) -> None:
        """Hold the microphone input shut for ``seconds`` from now, then a tail for the echo: a sound the robot plays.

        Thread-safe; a hold already longer is kept.
        """
        with self._mic_hold_lock:
            self._mic_held_until = max(self._mic_held_until, time.monotonic() + max(0.0, seconds) + MIC_TAIL_S)

    @contextmanager
    def _holding_mic(self, sound_outlasts_move_s: float) -> Iterator[None]:
        """Hold the microphone shut for a move, and after it until its sound has played, plus a tail."""
        self._moving = True
        try:
            yield
        finally:
            self.hold_mic_for(sound_outlasts_move_s)
            self._moving = False

    def lying_down(self) -> bool:
        """Return True while a nap is going down and for ``NAP_SETTLE_S`` after it is down."""
        if not self._napping or self._up_but_stopped:
            return False
        settled = self._nap_settled_at
        return settled is None or time.monotonic() - settled < NAP_SETTLE_S

    def keep_face_following_off(self) -> None:
        """Do not restart face following on waking (the user asked to stop it during the nap)."""
        self._follow_face_on_wake = False

    def spoken_before_nap(self, speech_started_at: float | None) -> bool:
        """Return True if speech that began at ``speech_started_at`` (``time.monotonic()``) predates the nap's rest.

        The user turn that asked for the nap, and anything heard while the robot lies down, must not wake it: the
        nap counts from when it is down. Speech of unknown start counts as new.
        """
        if not self._napping or speech_started_at is None:
            return False
        settled = self._nap_settled_at
        return settled is None or speech_started_at < settled

    def on_nap(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` (quick, on the napping thread) whenever a nap is asked for: an alarm stops ringing."""
        self._on_nap.append(callback)

    def nap(self) -> dict[str, Any]:
        """Park the body at front, stop the movement loop and run the sleep move; blocks until done."""
        with self._lock:
            if self._closed:
                return {"error": "the app is shutting down"}
            for callback in self._on_nap:
                try:
                    callback()
                except Exception as e:
                    logger.warning("A nap listener failed: %s", e)
            if self.resting:
                return {"status": "already napping"}
            # Up with the movement loop stopped (it would not restart): lie down from there, loop already down.
            was_up_but_stopped = self._up_but_stopped
            self._up_but_stopped = False
            self._napping = True
            self._nap_settled_at = None
            logger.info("Taking a nap")
            manager = self._movement_manager
            if not was_up_but_stopped:  # stopped, the manager no longer says whether it followed a face
                self._follow_face_on_wake = bool(manager.head_tracking_enabled)
            if self._follow_face_on_wake and not was_up_but_stopped:
                # Ahead of the parking, which clears the queue behind it: the daemon stops aiming the head first.
                manager.set_head_tracking(False)
            try:
                self._robot.disable_wobbling()
            except Exception as e:
                logger.debug("Could not stop the speech wobble for a nap: %s", e)

            # The sleep move takes the body to front quickly: park it at the usual speed first, which also stops
            # the movement loop. A body that cannot be brought to front does not run the sleep move.
            try:
                parked = bool(manager.park_body_at_front())
            except Exception as e:
                logger.error("Could not turn the body back to front for a nap: %s", e)
                manager.stop(reset_to_neutral=False)
                parked = False
            error: str | None = None
            if not parked:
                error = "the body could not be turned back to front, so I stayed up"
            else:
                try:
                    with self._holding_mic(_GO_SLEEP_SOUND_S - _GO_SLEEP_MOVE_AFTER_SOUND_S):
                        self._robot.goto_sleep()
                except Exception as e:
                    error = f"the sleep move failed: {type(e).__name__}: {e}"
                    # The head may be partway down: get up at the SDK's pace before the loop takes over, or
                    # its return to rest would pull it up in a second.
                    try:
                        with self._holding_mic(_WAKE_UP_SOUND_S - _WAKE_UP_MOVE_AFTER_SOUND_S):
                            self._robot.wake_up()
                    except Exception as wake_error:
                        logger.error("Not napping: %s; the wake-up move failed too: %s", error, wake_error)
                        self._nap_settled_at = time.monotonic()
                        return {"error": f"{error}; I could not get back up, so I stay down until woken"}
            if error is not None:
                logger.error("Not napping: %s", error)
                resumed = self._resume()
                if resumed is not None:
                    self._stopped_while_up()
                    return {"error": f"{error}; {resumed}"}
                self._napping = False
                return {"error": error}
            # Rest limp at the sleep pose, as the daemon does.
            time.sleep(SETTLE_BEFORE_LIMP_S)
            try:
                self._robot.disable_motors()
                self._limp = True
            except Exception as e:
                logger.warning("Could not turn the motors off for the nap; resting powered: %s", e)
            self._nap_settled_at = time.monotonic()
            return {"status": "napping; I wake up when spoken to"}

    def wake(self) -> dict[str, Any]:
        """Run the wake-up move and restart the movement loop from the measured pose; blocks until done."""
        with self._lock:
            if not self._napping:
                return {"status": "already awake"}
            if self._closed:
                return {"error": "the app is shutting down"}
            if self._up_but_stopped:
                logger.info("Up from a nap already: starting the movement loop again")
            else:
                logger.info("Waking up from a nap")
                try:
                    with self._holding_mic(_WAKE_UP_SOUND_S - _WAKE_UP_MOVE_AFTER_SOUND_S):
                        self._get_up()
                except Exception as e:
                    # The robot is still down: starting the loop now would pull it up with its return to rest.
                    logger.error("The wake-up move failed; still napping: %s", e)
                    return {"error": f"could not wake up: {type(e).__name__}: {e}"}
            resumed = self._resume()
            if resumed is not None:
                self._stopped_while_up()
                return {"error": f"awake, but {resumed}; I will try again when asked to move"}
            self._napping = False
            self._up_but_stopped = False
            self._nap_settled_at = None
            return {"status": "awake"}

    def close(self) -> None:
        """Refuse naps and wakes from now on (the app is stopping); waits for one in progress to finish.

        ``napping`` then stays as it is: True if the robot is down in its sleep pose.
        """
        with self._lock:
            self._closed = True

    def _stopped_while_up(self) -> None:
        """Stay ``napping``, up, with the movement loop down, so the next wake trigger retries starting it."""
        self._up_but_stopped = True
        self._napping = True
        if self._nap_settled_at is None:
            self._nap_settled_at = time.monotonic()  # speech from now on is a new turn, which retries

    def _get_up(self) -> None:
        """Power the motors, bring a body pushed while limp back to front, then run the SDK's wake-up move."""
        robot = self._robot
        robot.enable_motors()  # the daemon pins every target to the measured pose first: nothing snaps
        self._limp = False
        self._bring_pushed_body_to_front()
        robot.wake_up()

    def _pushed_body_yaw(self) -> float | None:
        """Return the body yaw if it was turned more than ``PUSHED_BODY_DEG`` from front, else None."""
        head_joints, _ = self._robot.get_current_joint_positions()
        body_yaw = float(head_joints[0])
        return body_yaw if abs(float(np.degrees(body_yaw))) > PUSHED_BODY_DEG else None

    def _bring_pushed_body_to_front(self) -> None:
        """Turn a body pushed round while limp back to front gently, the head carried round with it; powered."""
        body_yaw = self._pushed_body_yaw()
        if body_yaw is None:
            return
        body_degrees = abs(float(np.degrees(body_yaw)))
        logger.info("The body was turned %.0f° while napping; bringing it back to front", body_degrees)
        # The head turned with the body: carry it round, so it keeps its pose relative to the body.
        head = np.asarray(self._robot.get_current_head_pose(), dtype=np.float64)
        self._robot.goto_target(
            head=turn_about_vertical(head, -body_yaw),
            duration=max(1.0, body_degrees / PUSHED_BODY_DEG_PER_S),
            body_yaw=0.0,
        )

    def front_before_exit(self) -> None:
        """Before the app exits, bring a body pushed round during the nap back to front gently, then go limp again.

        Left turned, the daemon would not find the robot at rest and would bring it back itself, much faster.
        Does nothing unless the robot rests limp in its sleep pose with its body turned more than 2°.
        """
        with self._lock:
            if not self.resting or not self._limp:
                return
            try:
                if self._pushed_body_yaw() is None:
                    return
                self._robot.enable_motors()
                self._limp = False
                self._bring_pushed_body_to_front()
            except Exception as e:
                logger.error("Could not bring the body back to front before exiting: %s", e)
            finally:
                if not self._limp:
                    try:
                        self._robot.disable_motors()
                        self._limp = True
                    except Exception as e:
                        logger.warning("Could not turn the motors off again before exiting: %s", e)

    def _resume(self) -> str | None:
        """Start the movement loop again from the measured pose and the speech wobble; return what failed."""
        manager = self._movement_manager
        try:
            manager.start()
        except Exception as e:
            logger.error("Could not restart the movement loop: %s", e)
            return f"my movement could not restart ({e})"
        try:
            self._robot.enable_wobbling()
        except Exception as e:
            logger.warning("Could not restart the speech wobble: %s", e)
        if self._follow_face_on_wake:
            manager.set_head_tracking(True)
        return None
