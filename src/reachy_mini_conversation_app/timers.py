"""Kitchen timers that announce themselves out loud when they end.

Timers live in memory, on the app's event loop: they outlast a reconnect of the realtime session, unlike the
session's background tools, and are lost when the app stops. When one ends, the board hands its announcement to
the announcer the active conversation handler registered, which starts a reply on its own, whether or not anyone
is talking and whether or not the microphone is muted.

A timer that has ended stays listed, ringing, until it has been announced, and can still be cancelled then: the
announcer asks whether it is still wanted just before it speaks. The announcer rings the chime before it speaks.
"""

from __future__ import annotations
import time
import asyncio
import logging
from typing import Callable, Protocol, Awaitable
from dataclasses import field, dataclass


logger = logging.getLogger(__name__)

MAX_TIMERS = 10
MAX_SECONDS = 24 * 3600


class Announcer(Protocol):
    """Tells the user about a background event out loud (the conversation handler's ``announce``)."""

    def __call__(self, text: str, still_wanted: Callable[[], bool], *, chime: bool = False) -> Awaitable[bool]:
        """Say ``text`` unless ``still_wanted()`` is False just before; with ``chime``, ring the chime first.

        Returns whether it spoke.
        """
        ...


_sleep = asyncio.sleep  # tests make time pass faster


def describe_duration(seconds: float) -> str:
    """Say a duration the way a person would: '10 minutes', '1 hour 30 minutes', '45 seconds'."""
    total = max(0, int(round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    parts = [
        f"{value} {unit}{'s' if value != 1 else ''}"
        for value, unit in ((hours, "hour"), (minutes, "minute"), (secs, "second"))
        if value
    ]
    return " ".join(parts) or "0 seconds"


@dataclass
class Timer:
    """One running timer."""

    id: str
    label: str
    seconds: float
    ends_at: float  # time.monotonic()
    task: asyncio.Task[None] | None = field(default=None, repr=False)
    ringing: bool = False  # ended, not announced yet
    cancelled: bool = False

    def remaining(self, now: float | None = None) -> float:
        """Return the seconds left."""
        return max(0.0, self.ends_at - (time.monotonic() if now is None else now))

    def describe(self, now: float | None = None) -> dict[str, object]:
        """Return the timer for the model."""
        described: dict[str, object] = {
            "id": self.id,
            "label": self.label,
            "duration": describe_duration(self.seconds),
            "remaining": describe_duration(self.remaining(now)),
        }
        if self.ringing:
            described["status"] = "ringing: finished, about to be announced"
        return described

    def announcement(self) -> str:
        """Return what the robot is told when the timer ends."""
        what = f" for {self.label}" if self.label else ""
        return f"The {describe_duration(self.seconds)} timer{what} has finished."


class TimerBoard:
    """The app's running timers; use it from the app's event loop."""

    def __init__(self) -> None:
        """Start with no timers and no announcer."""
        self._timers: dict[str, Timer] = {}
        self._next_id = 1
        self._announcer: Announcer | None = None

    def set_announcer(self, announcer: Announcer | None) -> None:
        """Make ``announcer`` speak the timers that end from now on (the active conversation handler's)."""
        self._announcer = announcer

    def announces_with(self, announcer: Announcer) -> bool:
        """Return True if ``announcer`` is the one timers are announced with."""
        return self._announcer == announcer

    def start(self, seconds: float, label: str = "") -> Timer | str:
        """Start a timer on the running event loop; return it, or why it cannot start."""
        if not 1 <= seconds <= MAX_SECONDS:
            return f"a timer runs from 1 second to {describe_duration(MAX_SECONDS)}"
        if len(self._timers) >= MAX_TIMERS:
            return f"there are already {MAX_TIMERS} timers running; cancel one first"
        timer = Timer(f"t{self._next_id}", label.strip(), float(seconds), time.monotonic() + float(seconds))
        self._next_id += 1
        self._timers[timer.id] = timer
        timer.task = asyncio.get_running_loop().create_task(self._run(timer), name=f"timer-{timer.id}")
        logger.info("Timer %s started: %s%s", timer.id, describe_duration(seconds), f" ({label})" if label else "")
        return timer

    def running(self) -> bool:
        """Return True while any timer runs; unlike the rest, safe from any thread (it reads the count once)."""
        return len(self._timers) > 0

    def timers(self) -> list[Timer]:
        """Return the running timers, the soonest to end first."""
        return sorted(self._timers.values(), key=lambda timer: timer.ends_at)

    def find(self, query: str) -> list[Timer]:
        """Return the timers whose id is ``query`` or whose label contains it (any case)."""
        wanted = query.strip().lower()
        if not wanted:
            return []
        by_id = [timer for timer in self.timers() if timer.id == wanted]
        return by_id or [timer for timer in self.timers() if wanted in timer.label.lower()]

    def cancel(self, timers: list[Timer]) -> None:
        """Stop ``timers`` without announcing them, a ringing one included."""
        for timer in timers:
            if self._timers.pop(timer.id, None) is None:
                continue
            timer.cancelled = True  # a ringing timer's announcer sees it before it speaks
            if not timer.ringing and timer.task is not None:
                timer.task.cancel()
            logger.info("Timer %s cancelled%s", timer.id, " while ringing" if timer.ringing else "")

    async def _run(self, timer: Timer) -> None:
        await _sleep(timer.seconds)
        timer.ringing = True
        text = timer.announcement()
        logger.info("Timer %s finished: %s", timer.id, text)
        try:
            tried: list[Announcer] = []
            while not timer.cancelled and (announcer := self._announcer) is not None and announcer not in tried:
                # A handler replaced while it waited for a session gives up: the one that took over tries next.
                tried.append(announcer)
                try:
                    if await announcer(text, lambda: not timer.cancelled, chime=True):
                        return
                except Exception as e:
                    logger.error("Announcing timer %s failed: %s", timer.id, e)
            if timer.cancelled:
                logger.info("Timer %s was cancelled before it was announced", timer.id)
            else:
                logger.warning("Timer %s could not be announced: %s", timer.id, text)
        finally:
            self._timers.pop(timer.id, None)
