"""The idle routine: when it fidgets, twitches and gets bored, what holds it off, and what its moves look like."""

import random
import logging
import threading
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from numpy.typing import NDArray

import reachy_mini_conversation_app.idle_routine as idle_routine
from reachy_mini_conversation_app.moves import (
    REST_ANTENNAS,
    IdleMove,
    GlanceMove,
    MoveRefused,
    IdleTwitchMove,
    IdleEmotionMove,
    kinematics_body_yaw,
    turn_about_vertical,
    guard_full_body_command,
)
from reachy_mini_conversation_app.idle_routine import (
    TWITCH_GAP_S,
    Stimulus,
    IdleRoutine,
    IdleSettings,
    fidget,
    twitch,
)


class FakeManager:
    """Plays every offered move through at once, unless told to refuse or cut it."""

    def __init__(self, events: list[tuple[Any, ...]], clock: Any) -> None:
        """Log what happens to ``events``, timed by ``clock``."""
        self.events = events
        self.clock = clock
        self.offered: list[tuple[float, IdleMove]] = []  # when, what
        self.at_rest = True
        self.refuse = False
        self.cut: set[str] = set()  # names of moves cut short
        self.planned_body_home_yaw = 0.0
        self.turns: list[float] = []
        self.parked = False
        self.returning = False  # a move just ended away from rest: the next check sees the return to rest

    def is_at_rest(self) -> bool:
        """Return whether the robot rests (settable); not straight after a move, while it returns to rest."""
        if self.returning:
            self.returning = False
            return False
        return self.at_rest

    def offer_idle_move(self, move: IdleMove) -> None:
        """Play the move through at once, cut it, or refuse it."""
        self.offered.append((self.clock(), move))
        self.events.append(("move", move.name))
        if self.refuse:
            move._retire(False)
            return
        assert self.is_at_rest(), "the loop only takes an idle move at rest"
        assert move._start()
        move._retire(move.name not in self.cut)
        self.returning = True

    def queue_body_turn(self, target_for: Any) -> tuple[float, float]:
        """Turn the body home at once, or refuse while parked."""
        if self.parked:
            raise MoveRefused()
        start = self.planned_body_home_yaw
        self.planned_body_home_yaw = float(target_for(start))
        self.turns.append(self.planned_body_home_yaw)
        return start, self.planned_body_home_yaw


class FakeSignals:
    """The conversation's signals, set by the test."""

    def __init__(self, events: list[tuple[Any, ...]]) -> None:
        """Log to ``events``."""
        self.events = events
        self.last = 0.0
        self.busy = False
        self.timers = False
        self.sound_seconds = 0.05  # the routine waits it out, really, before the nap
        self.during_sound: Any = None  # called while the yawn's sound starts

    def last_interaction_at(self) -> float:
        """Return the last interaction set."""
        return self.last

    def conversation_busy(self) -> bool:
        """Return whether a conversation is going on (settable)."""
        return self.busy

    def timers_running(self) -> bool:
        """Return whether a timer runs (settable)."""
        return self.timers

    def set_speech_wobble(self, enabled: bool) -> None:
        """Log the change."""
        self.events.append(("wobble", enabled))

    def play_effect(self, path: str, gain: float) -> float:
        """Log the sound and return its length."""
        self.events.append(("sound", path, gain))
        if self.during_sound is not None:
            self.during_sound()
        return self.sound_seconds


class FakeNap:
    """A nap controller that naps at once."""

    def __init__(self, events: list[tuple[Any, ...]]) -> None:
        """Log to ``events``."""
        self.events = events
        self.napping = False

    def hold_mic_for(self, seconds: float) -> None:
        """Log the hold."""
        self.events.append(("hold_mic", seconds))

    def nap(self) -> dict[str, Any]:
        """Log the nap and lie down."""
        self.events.append(("nap",))
        self.napping = True
        return {"status": "napping"}


class FakeRecorded:
    """A recorded emotion: a few seconds long, with a sound file."""

    def __init__(self, name: str) -> None:
        """Name the sound file after the emotion."""
        self.duration = 4.0
        self.sound_path = f"/sounds/{name}.ogg"

    def evaluate(self, t: float) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        """Hold the rest pose."""
        return np.eye(4), np.asarray(REST_ANTENNAS), 0.0


class FakeLibrary:
    """The recorded emotions; "missing" is not there."""

    def get(self, name: str) -> FakeRecorded:
        """Return the emotion ``name``."""
        if name == "missing":
            raise KeyError(name)
        return FakeRecorded(name)


NO_FIDGETS = (1e9, 1e9)


class Bench:
    """A routine wired to fakes on a simulated clock."""

    def __init__(self, seed: int = 0, nap: bool = True, **settings: Any) -> None:
        """Build the routine with ``settings`` and a seeded random generator."""
        self.events: list[tuple[Any, ...]] = []
        self.manager = FakeManager(self.events, lambda: self.t)
        self.signals = FakeSignals(self.events)
        self.nap = FakeNap(self.events) if nap else None
        self.t = 1000.0
        self.signals.last = self.t
        self.routine = IdleRoutine(
            self.manager,  # type: ignore[arg-type]
            self.signals,
            self.nap,  # type: ignore[arg-type]
            IdleSettings(**settings),
            clock=lambda: self.t,
            rng=random.Random(seed),
            emotions=FakeLibrary,
        )

    def run(self, seconds: float, step: float = 1.0) -> None:
        """Step the routine for ``seconds`` of simulated time."""
        for _ in range(int(round(seconds / step))):
            self.t += step
            self.routine.step(self.t)


def _bench(**kwargs: Any) -> Bench:
    return Bench(**kwargs)


# --- scheduling -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_fidgets_and_twitches_keep_to_their_intervals_and_apart(seed: int) -> None:
    """Nothing in the first minute of quiet; then fidgets every 30-180 s, twitches every 12-45 s, never close."""
    bench = _bench(seed=seed, boredom_step_s=0.0)
    quiet_since = bench.t
    bench.run(2 * 3600.0)
    fidgets = [at for at, move in bench.manager.offered if isinstance(move, GlanceMove)]
    twitches = [at for at, move in bench.manager.offered if isinstance(move, IdleTwitchMove)]
    assert fidgets and twitches
    assert fidgets[0] >= quiet_since + 60.0 + 30.0
    assert twitches[0] >= quiet_since + 60.0 + 12.0
    # Steps of a second; a fidget may wait out the gap after a twitch.
    assert all(30.0 <= b - a <= 180.0 + TWITCH_GAP_S + 1.0 for a, b in zip(fidgets, fidgets[1:]))
    assert all(b - a >= 12.0 for a, b in zip(twitches, twitches[1:]))
    assert max(b - a for a, b in zip(twitches, twitches[1:])) <= 45.0 + 2 * TWITCH_GAP_S + 1.0
    assert min(abs(f - t) for f in fidgets for t in twitches) >= TWITCH_GAP_S


def test_an_interaction_or_a_conversation_restarts_the_quiet() -> None:
    """While the robot talks or listens nothing plays; after it, or any interaction, a minute of quiet first."""
    bench = _bench(boredom_step_s=0.0, twitch_s=(5.0, 5.0), fidget_s=NO_FIDGETS)
    bench.run(64.0)
    assert len(bench.manager.offered) == 0
    bench.run(1.0)
    assert len(bench.manager.offered) == 1
    bench.signals.busy = True
    bench.run(300.0)
    assert len(bench.manager.offered) == 1
    bench.signals.busy = False
    bench.run(64.0)
    assert len(bench.manager.offered) == 1  # quiet counts from the end of the conversation
    bench.run(1.0)
    assert len(bench.manager.offered) == 2
    bench.signals.last = bench.t  # a wakeword unmute, speech heard, activity
    bench.run(64.0)
    assert len(bench.manager.offered) == 2
    bench.run(1.0)
    assert len(bench.manager.offered) == 3


def test_nothing_is_offered_while_a_move_plays() -> None:
    """Not at rest (a tool's move, the body turning): the routine waits, then plays what is due."""
    bench = _bench(boredom_step_s=0.0, twitch_s=(1.0, 1.0), fidget_s=NO_FIDGETS)
    bench.manager.at_rest = False
    bench.run(120.0)
    assert bench.manager.offered == []
    bench.manager.at_rest = True
    bench.run(1.0)
    assert len(bench.manager.offered) == 1


def test_a_refused_move_is_offered_again_after_a_pause() -> None:
    """The loop refused (something else started): the routine holds off a moment rather than ask every step."""
    bench = _bench(boredom_step_s=0.0, twitch_s=(1.0, 1.0), fidget_s=NO_FIDGETS)
    bench.manager.refuse = True
    bench.run(61.0, step=0.2)
    assert len(bench.manager.offered) == 1
    bench.run(idle_routine.RETRY_S - 0.4, step=0.2)
    assert len(bench.manager.offered) == 1
    bench.run(0.6, step=0.2)
    assert len(bench.manager.offered) == 2


def test_the_body_turns_back_to_front_once_after_a_conversation() -> None:
    """A conversation left the body turned: after a minute of quiet it turns to front, once; a refusal is fine."""
    bench = _bench(boredom_step_s=0.0, fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS)
    bench.manager.planned_body_home_yaw = 0.8
    bench.run(59.0)
    assert bench.manager.turns == []
    bench.run(2.0)
    assert bench.manager.turns == [0.0]
    bench.manager.planned_body_home_yaw = 0.5  # turned again without a conversation: left alone
    bench.run(600.0)
    assert bench.manager.turns == [0.0]

    bench.signals.last = bench.t
    bench.manager.parked = True
    bench.run(61.0)  # refused (the loop is stopping): no error, no retry
    bench.run(61.0)
    assert bench.manager.turns == [0.0]


def test_the_routine_is_off_while_napping() -> None:
    """Napping, nothing plays however long; on waking, quiet counts from there."""
    bench = _bench(twitch_s=(5.0, 5.0), fidget_s=NO_FIDGETS)
    assert bench.nap is not None
    bench.nap.napping = True
    bench.run(3 * 3600.0, step=5.0)
    assert bench.manager.offered == []
    bench.nap.napping = False
    bench.run(64.0)
    assert bench.manager.offered == []
    bench.run(1.0)
    assert len(bench.manager.offered) == 1


# --- boredom --------------------------------------------------------------------------------------------------------


def test_boredom_then_a_quiet_yawn_then_a_nap() -> None:
    """Every 20 min a silent bored move; with the third, a yawn a bit quieter than the voice, the mic held, then a nap."""
    bench = _bench(fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS)
    quiet_since = bench.t
    bench.run(1199.0)
    assert bench.events == []
    bench.run(3700.0 - 1199.0)
    moves = [(at - quiet_since, move.name) for at, move in bench.manager.offered]
    assert [name for _, name in moves] == ["boredom1", "boredom2", "boredom1", "tired1"]
    assert [at for at, _ in moves[:3]] == [pytest.approx(1200.0, abs=1.0), pytest.approx(2400.0, abs=1.0)] + [
        pytest.approx(3600.0, abs=1.0)
    ]
    assert all(isinstance(move, IdleEmotionMove) for _, move in bench.manager.offered)
    yawn_at = bench.events.index(("move", "tired1"))
    assert bench.events[:yawn_at] == [("move", "boredom1"), ("move", "boredom2"), ("move", "boredom1")]  # silent
    assert bench.events[yawn_at + 1 :] == [
        ("hold_mic", 4.0),  # the mic is shut before the sound starts...
        ("wobble", False),  # the yawn moves the head itself
        ("sound", "/sounds/tired1.ogg", 0.6),
        ("hold_mic", 0.05),  # ...and stays shut while it plays
        ("wobble", True),  # back on once the sound has played, before the nap
        ("nap",),
    ]
    bench.run(3600.0)
    assert bench.events[-1] == ("nap",)  # off while napping


def test_without_auto_nap_the_last_bored_move_is_all() -> None:
    """IDLE_AUTO_NAP off: the third bored move plays, then nothing more: no yawn, no nap."""
    bench = _bench(fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS, auto_nap=False)
    bench.run(3 * 3600.0, step=5.0)
    assert bench.events == [("move", "boredom1"), ("move", "boredom2"), ("move", "boredom1")]


def test_a_silent_yawn_when_the_volume_is_zero() -> None:
    """A yawn volume of 0 plays the yawn without a sound, then naps."""
    bench = _bench(fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS, yawn_volume=0.0)
    bench.run(3700.0, step=5.0)
    assert bench.events[-2:] == [("move", "tired1"), ("nap",)]


@pytest.mark.parametrize("interruption", ["bored move cut", "yawn cut", "interaction", "conversation", "stop"])
def test_an_interruption_on_the_way_to_the_nap_keeps_the_robot_up(interruption: str) -> None:
    """Dozing off stops at a cut move, an interaction, a conversation starting or the routine stopping."""
    bench = _bench(fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS, boredom_moves=("boredom1",))
    if interruption == "bored move cut":
        bench.manager.cut.add("boredom1")
    elif interruption == "yawn cut":
        bench.manager.cut.add("tired1")
    elif interruption == "interaction":
        bench.signals.during_sound = lambda: setattr(bench.signals, "last", bench.t + 0.5)
    elif interruption == "conversation":
        bench.signals.during_sound = lambda: setattr(bench.signals, "busy", True)
    else:
        bench.signals.during_sound = bench.routine._stop.set
    bench.run(1201.0)
    assert ("move", "boredom1") in bench.events
    assert ("nap",) not in bench.events


def test_an_unknown_boredom_move_is_skipped() -> None:
    """A move the library does not have is logged and skipped; the next stage still comes."""
    bench = _bench(fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS, boredom_moves=("missing", "boredom2"), auto_nap=False)
    bench.run(2500.0, step=5.0)
    assert bench.events == [("move", "boredom2")]


def test_a_missing_last_bored_move_still_dozes_off() -> None:
    """The last stage's move is not in the library: it is skipped, and the robot still yawns and naps."""
    bench = _bench(fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS, boredom_moves=("boredom1", "missing"))
    bench.run(2500.0, step=5.0)
    moves = [event[1] for event in bench.events if event[0] == "move"]
    assert moves == ["boredom1", "tired1"]
    assert bench.events[-1] == ("nap",)


def test_the_robot_naps_even_with_the_emotions_unavailable() -> None:
    """The emotion library fails to load (offline at first start): no bored move, no yawn, but still a nap."""
    bench = _bench(fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS)

    def offline() -> Any:
        raise OSError("no network")

    bench.routine._emotions = offline
    bench.run(3700.0, step=5.0)
    assert bench.events == [("nap",)]


def test_a_yawn_sound_that_cannot_play_still_ends_in_a_nap() -> None:
    """The sound is not played (busy, undecodable, no audio): the wobble comes back at once, and the robot naps."""
    bench = _bench(fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS, boredom_moves=("boredom1",))
    bench.signals.sound_seconds = 0.0
    bench.run(1203.0)
    yawn_at = bench.events.index(("move", "tired1"))
    assert bench.events[yawn_at + 1 :] == [
        ("hold_mic", 4.0),
        ("wobble", False),
        ("sound", "/sounds/tired1.ogg", 0.6),
        ("wobble", True),
        ("nap",),
    ]


def test_stopping_during_the_yawn_leaves_the_wobble_off_and_does_not_nap() -> None:
    """The app shuts down mid-yawn: its sleep move runs with the wobble off, so the routine must not turn it back on."""
    bench = _bench(fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS, boredom_moves=("boredom1",))
    bench.signals.during_sound = bench.routine._stop.set
    bench.run(1203.0)
    yawn_at = bench.events.index(("move", "tired1"))
    after = bench.events[yawn_at + 1 :]
    assert ("wobble", False) in after
    assert ("wobble", True) not in after
    assert ("nap",) not in after


def test_a_running_timer_puts_off_dozing_off() -> None:
    """While a timer runs the robot stays up, fidgeting as usual; once none runs, it yawns and naps."""
    bench = _bench(fidget_s=(30.0, 30.0), twitch_s=NO_FIDGETS, boredom_moves=("boredom1",))
    bench.signals.timers = True
    bench.run(1500.0)
    names = [move.name for _, move in bench.manager.offered]
    assert names.count("boredom1") == 1 and "tired1" not in names
    assert names[-1] != "boredom1"  # fidgets go on meanwhile
    assert ("nap",) not in bench.events
    bench.signals.timers = False
    bench.run(31.0)
    assert ("move", "tired1") in bench.events and bench.events[-1] == ("nap",)


def test_the_yawn_waits_for_the_robot_to_be_back_at_rest() -> None:
    """After the last bored move the yawn is only offered at rest; until then, nothing."""
    bench = _bench(fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS, boredom_moves=("boredom1",))
    bench.run(1201.0 - 1.0)
    bench.manager.at_rest = False
    bench.run(30.0)
    assert [event[1] for event in bench.events if event[0] == "move"] == ["boredom1"]
    assert ("nap",) not in bench.events
    bench.manager.at_rest = True
    bench.run(1.0)
    assert ("move", "tired1") in bench.events and bench.events[-1] == ("nap",)


def test_no_doze_without_a_nap_controller() -> None:
    """Without a nap controller the robot gets bored but never dozes off."""
    bench = _bench(fidget_s=NO_FIDGETS, twitch_s=NO_FIDGETS, nap=False)
    bench.run(3 * 3600.0, step=5.0)
    assert [event[0] for event in bench.events] == ["move"] * 3


# --- the repertoire -------------------------------------------------------------------------------------------------


def _world_rotation_deg(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    relative = a[:3, :3].T @ b[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))))


def _head_moves(samples: list[NDArray[np.float64]], dt: float) -> list[tuple[float, float]]:
    """Split a sampled path into its head moves, between holds; return each one's rotation and duration."""
    moving = [_world_rotation_deg(a, b) > 1e-4 for a, b in zip(samples, samples[1:])]
    moves, start = [], None
    for i, flag in enumerate([*moving, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            moves.append((_world_rotation_deg(samples[start], samples[i]), (i - start) * dt))
            start = None
    return moves


@pytest.mark.parametrize("home", [0.0, 0.6])
@pytest.mark.parametrize("seed", range(40))
def test_every_fidget_is_quick_clear_and_ends_at_rest_without_the_guard_stepping_in(home: float, seed: int) -> None:
    """Every head move is 12°+ at 25°/s+, with no change of height, and ends at rest; the guard never steps in.

    The guard runs with the kinematics check, from rest facing front or a turned home direction.
    """
    move = fidget(random.Random(seed))
    rest = (turn_about_vertical(np.eye(4), home), REST_ANTENNAS, home)
    move.begin(rest, home)
    dt = 1.0 / 60.0
    ik_body = kinematics_body_yaw()
    samples, previous_body = [], home
    for t in np.arange(0.0, move.duration + dt, dt):
        head, antennas, body_yaw = move.evaluate(float(t))
        assert head is not None and body_yaw is not None
        np.testing.assert_allclose(head[:3, 3], 0.0, atol=1e-12)
        guarded_head, guarded_body = guard_full_body_command(head, body_yaw, previous_body, dt, ik_body)
        np.testing.assert_allclose(guarded_head, head, atol=1e-9)
        assert guarded_body == pytest.approx(body_yaw, abs=1e-9)
        previous_body = body_yaw
        samples.append(head)
    head_moves = _head_moves(samples, dt)
    assert head_moves, move.name
    for degrees, seconds in head_moves:
        assert degrees >= 12.0, move.name
        assert degrees / seconds >= 25.0, move.name
    head, antennas, body_yaw = move.evaluate(move.duration)
    np.testing.assert_allclose(head, rest[0], atol=1e-9)
    np.testing.assert_allclose(antennas, REST_ANTENNAS)
    assert body_yaw == pytest.approx(home)


def test_the_repertoire_has_every_kind_of_fidget() -> None:
    """Glances, looks up and down, tilts, body looks and double glances all come up."""
    rng = random.Random(1)
    names = {fidget(rng).name for _ in range(300)}
    assert names == {"glance_side", "look_up", "look_down", "curious_tilt", "body_look", "double_glance"}


@pytest.mark.parametrize("seed", range(20))
def test_every_twitch_flicks_clearly_and_ends_at_rest_holding_the_head(seed: int) -> None:
    """A twitch moves an antenna 25° or more, quickly, and ends at rest; the head and body hold."""
    move = twitch(random.Random(seed))
    held = turn_about_vertical(np.eye(4), 0.3)
    move.begin((held, REST_ANTENNAS, 0.3), 0.3)
    times = np.arange(0.0, move.duration + 1e-9, 1.0 / 60.0)
    antennas = np.asarray([move.evaluate(float(t))[1] for t in times])
    assert np.max(np.abs(antennas - np.asarray(REST_ANTENNAS))) >= np.deg2rad(25.0) - 1e-9
    assert move.duration < 1.5
    travel = np.max(np.sum(np.abs(np.diff(antennas, axis=0)), axis=0))
    assert travel / move.duration <= idle_routine.TWITCH_RAD_PER_S + 1e-6  # gentle on motors that twitch for hours
    head, end_antennas, body_yaw = move.evaluate(move.duration)
    np.testing.assert_allclose(head, held)
    np.testing.assert_allclose(end_antennas, REST_ANTENNAS)
    assert body_yaw == 0.3


# --- hooks, settings and the thread ---------------------------------------------------------------------------------


def test_a_stimulus_is_only_noted(caplog: pytest.LogCaptureFixture) -> None:
    """A stimulus source is polled every step; for now the routine logs what it notices and plays nothing for it."""
    bench = _bench()
    source = MagicMock()
    source.poll.side_effect = [Stimulus("sound", bench.t, direction=np.deg2rad(30.0), strength=0.8), None]
    bench.routine._sources = (source,)
    with caplog.at_level(logging.INFO, logger=idle_routine.__name__):
        bench.run(2.0)
    assert "Noticed sound from 30°" in caplog.text
    assert bench.manager.offered == []


def test_settings_follow_the_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """The IDLE_* knobs map onto the settings; a maximum below its minimum is the minimum."""
    config = idle_routine.config
    monkeypatch.setattr(config, "IDLE_FIDGET_MIN_S", 50.0)
    monkeypatch.setattr(config, "IDLE_FIDGET_MAX_S", 10.0)
    monkeypatch.setattr(config, "IDLE_BOREDOM_STEP_MINUTES", 1.5)
    monkeypatch.setattr(config, "IDLE_BOREDOM_MOVES", ("a", "b"))
    settings = IdleSettings.from_config()
    assert settings.fidget_s == (50.0, 50.0)
    assert settings.boredom_step_s == 90.0
    assert settings.boredom_moves == ("a", "b")


def test_stopping_the_routine_joins_its_thread_and_cuts_a_move_it_waits_on() -> None:
    """Stop ends the thread promptly; a move it was waiting on is withdrawn, so the loop cuts it."""
    bench = _bench(boredom_step_s=0.0)
    playing = threading.Event()
    held: list[IdleMove] = []

    def offer(move: IdleMove) -> None:
        assert move._start()  # started, but it never ends by itself
        held.append(move)
        playing.set()

    bench.manager.offer_idle_move = offer  # type: ignore[method-assign]
    bench.routine._next_fidget_at = float("-inf")
    bench.routine._held = False
    bench.routine._quiet_since = bench.t - 3600.0
    bench.signals.last = bench.t - 3600.0
    bench.routine.start()
    assert playing.wait(2.0)
    bench.routine.stop(timeout=2.0)
    assert bench.routine._thread is None
    assert held[0].finished.is_set() and not held[0].completed
