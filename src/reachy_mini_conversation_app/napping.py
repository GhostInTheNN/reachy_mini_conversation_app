"""Napping: the robot lies down in its sleep pose while the app keeps running and listening.

A nap parks the body at front (the usual safe turn), stops the movement loop, so nothing moves it (no breathing,
idle moves, gestures or emotions), and runs the SDK's sleep move. Waking runs the SDK's wake-up move, then starts
the movement loop again from the pose the robot reports, so nothing snaps.

The robot wakes when the user speaks to it again, when the microphone is unmuted (a wakeword service does this),
with the ``wake_up`` tool, and before any tool that moves it runs (see ``Tool.wakes_robot``). A moving tool called
with the request for the nap (while it goes down, or within ``NAP_SETTLE_S``) is skipped instead.
"""

from __future__ import annotations
import time
import logging
import threading
from typing import Any


logger = logging.getLogger(__name__)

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
        self._nap_began_at: float | None = None
        self._nap_settled_at: float | None = None
        self._follow_face_on_wake = False

    @property
    def napping(self) -> bool:
        """Return True from the moment a nap is asked for until the robot is awake again."""
        return self._napping

    def lying_down(self) -> bool:
        """Return True while a nap is going down and for ``NAP_SETTLE_S`` after it is down."""
        if not self._napping:
            return False
        settled = self._nap_settled_at
        return settled is None or time.monotonic() - settled < NAP_SETTLE_S

    def keep_face_following_off(self) -> None:
        """Do not restart face following on waking (the user asked to stop it during the nap)."""
        self._follow_face_on_wake = False

    def spoken_before_nap(self, speech_started_at: float | None) -> bool:
        """Return True if speech that began at ``speech_started_at`` (``time.monotonic()``) predates this nap.

        The user turn that asked for the nap can be transcribed after the nap began: it must not wake the robot.
        Speech of unknown start counts as new.
        """
        began = self._nap_began_at
        return began is not None and speech_started_at is not None and speech_started_at < began

    def nap(self) -> dict[str, Any]:
        """Park the body at front, stop the movement loop and run the sleep move; blocks until done."""
        with self._lock:
            if self._closed:
                return {"error": "the app is shutting down"}
            if self._napping:
                return {"status": "already napping"}
            self._napping = True
            self._nap_began_at = time.monotonic()
            self._nap_settled_at = None
            logger.info("Taking a nap")
            manager = self._movement_manager
            self._follow_face_on_wake = bool(manager.head_tracking_enabled)
            if self._follow_face_on_wake:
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
                    self._robot.goto_sleep()
                except Exception as e:
                    error = f"the sleep move failed: {type(e).__name__}: {e}"
                    # The head may be partway down: get up at the SDK's pace before the loop takes over, or
                    # breathing would pull it up in a second.
                    try:
                        self._robot.wake_up()
                    except Exception as wake_error:
                        logger.error("Not napping: %s; the wake-up move failed too: %s", error, wake_error)
                        self._nap_settled_at = time.monotonic()
                        return {"error": f"{error}; I could not get back up, so I stay down until woken"}
            if error is not None:
                logger.error("Not napping: %s", error)
                resumed = self._resume()
                self._napping = False
                return {"error": error if resumed is None else f"{error}; {resumed}"}
            self._nap_settled_at = time.monotonic()
            return {"status": "napping; I wake up when spoken to"}

    def wake(self) -> dict[str, Any]:
        """Run the wake-up move and restart the movement loop from the measured pose; blocks until done."""
        with self._lock:
            if not self._napping:
                return {"status": "already awake"}
            if self._closed:
                return {"error": "the app is shutting down"}
            logger.info("Waking up from a nap")
            try:
                self._robot.wake_up()
            except Exception as e:
                # The robot is still down: starting the loop now would pull it up at breathing speed.
                logger.error("The wake-up move failed; still napping: %s", e)
                return {"error": f"could not wake up: {type(e).__name__}: {e}"}
            resumed = self._resume()
            self._napping = False
            self._nap_began_at = None
            self._nap_settled_at = None
            if resumed is not None:
                return {"error": f"awake, but {resumed}"}
            return {"status": "awake"}

    def wake_in_background(self, reason: str) -> None:
        """Wake from a nap on a worker thread; does nothing when awake."""
        if not self._napping or self._closed:
            return
        logger.info("Waking from a nap: %s", reason)
        threading.Thread(target=self.wake, name="nap-wake", daemon=True).start()

    def close(self) -> None:
        """Refuse naps and wakes from now on (the app is stopping); waits for one in progress to finish.

        ``napping`` then stays as it is: True if the robot is down in its sleep pose.
        """
        with self._lock:
            self._closed = True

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
