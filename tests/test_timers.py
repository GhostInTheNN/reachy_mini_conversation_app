"""Timers: set, listed, cancelled, capped, and announced out loud by the conversation handler when they end."""

import json
import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import reachy_mini_conversation_app.timers as timers_module
import reachy_mini_conversation_app.huggingface_realtime as hf_mod
from reachy_mini_conversation_app.timers import MAX_TIMERS, MAX_SECONDS, TimerBoard, describe_duration
from reachy_mini_conversation_app.tools.set_timer import SetTimer
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.list_timers import ListTimers
from reachy_mini_conversation_app.tools.cancel_timer import CancelTimer
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler
from reachy_mini_conversation_app.tools.background_tool_manager import ToolCallRoutine, BackgroundToolManager


@pytest.fixture
def fast_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make a timer's second last a millisecond."""
    real_sleep = asyncio.sleep
    monkeypatch.setattr(timers_module, "_sleep", lambda seconds: real_sleep(seconds / 1000.0))


def _deps(board: TimerBoard | None) -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), timers=board)


def _announcer(board: TimerBoard) -> list[str]:
    said: list[str] = []

    async def announce(text: str, still_wanted: Any, *, chime: bool = False) -> bool:
        if not still_wanted():
            return False
        assert chime  # a timer that ends rings the chime before it is announced
        said.append(text)
        return True

    board.set_announcer(announce)
    return said


@pytest.mark.parametrize(
    ("seconds", "said"),
    [(45, "45 seconds"), (60, "1 minute"), (600, "10 minutes"), (5400, "1 hour 30 minutes"), (86400, "24 hours")],
)
def test_durations_read_naturally(seconds: int, said: str) -> None:
    """Durations come out as a person says them."""
    assert describe_duration(seconds) == said


@pytest.mark.asyncio
@pytest.mark.usefixtures("fast_time")
async def test_a_timer_announces_itself_when_it_ends() -> None:
    """A 20 s pasta timer ends and is handed to the announcer with its label; it is then gone."""
    board = TimerBoard()
    said = _announcer(board)
    result = await SetTimer()(_deps(board), seconds=20, label="the pasta")
    assert result["status"] == "timer set" and result["duration"] == "20 seconds" and result["id"] == "t1"
    await asyncio.sleep(0.1)
    assert said == ["The 20 seconds timer for the pasta has finished."]
    assert board.timers() == []


@pytest.mark.asyncio
async def test_units_add_up_and_the_list_shows_the_soonest_first() -> None:
    """hours, minutes and seconds add up; list_timers says what is left, soonest first."""
    board = TimerBoard()
    await SetTimer()(_deps(board), minutes=10, label="pasta")
    await SetTimer()(_deps(board), hours=1, minutes=30, label="bread")
    await SetTimer()(_deps(board), minutes=2, seconds=30)
    listed = await ListTimers()(_deps(board))
    assert listed["count"] == 3
    assert [(t["label"], t["duration"]) for t in listed["timers"]] == [
        ("", "2 minutes 30 seconds"),
        ("pasta", "10 minutes"),
        ("bread", "1 hour 30 minutes"),
    ]
    board.cancel(board.timers())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"seconds": 0},
        {"hours": 25},
        {"minutes": -1},
        {"seconds": True},
        {"minutes": "ten"},
        {"seconds": float("nan")},
        {"hours": float("inf")},
        {"hours": 1e308},
        {"hours": 1e300, "minutes": 1e300},
    ],
)
async def test_a_timer_outside_the_limits_is_refused(arguments: dict[str, Any]) -> None:
    """Nothing, negative, non-numbers and more than a day are refused."""
    board = TimerBoard()
    assert "error" in await SetTimer()(_deps(board), **arguments)
    assert board.timers() == []


@pytest.mark.asyncio
async def test_at_most_ten_timers_run_at_once() -> None:
    """The eleventh is refused until one is cancelled."""
    board = TimerBoard()
    for _ in range(MAX_TIMERS):
        assert (await SetTimer()(_deps(board), minutes=5))["status"] == "timer set"
    assert "already 10 timers" in (await SetTimer()(_deps(board), minutes=5))["error"]
    await CancelTimer()(_deps(board), timer="t1")
    assert (await SetTimer()(_deps(board), seconds=MAX_SECONDS))["status"] == "timer set"
    board.cancel(board.timers())


@pytest.mark.asyncio
@pytest.mark.usefixtures("fast_time")
async def test_cancelling_by_label_stops_it_without_an_announcement() -> None:
    """'cancel the pasta timer' stops that one; it never goes off; the other still does."""
    board = TimerBoard()
    said = _announcer(board)
    await SetTimer()(_deps(board), seconds=30, label="the pasta")
    await SetTimer()(_deps(board), seconds=40, label="tea")
    result = await CancelTimer()(_deps(board), timer="PASTA")
    assert result["status"] == "cancelled" and result["cancelled"][0]["label"] == "the pasta"
    await asyncio.sleep(0.15)
    assert said == ["The 40 seconds timer for tea has finished."]


@pytest.mark.asyncio
async def test_cancel_needs_to_know_which_when_several_run() -> None:
    """With several timers, an unnamed or ambiguous cancel asks which; all cancels them all; one needs no name."""
    board = TimerBoard()
    await SetTimer()(_deps(board), minutes=1, label="egg one")
    await SetTimer()(_deps(board), minutes=2, label="egg two")
    assert "say which" in (await CancelTimer()(_deps(board)))["error"]
    assert "say which" in (await CancelTimer()(_deps(board), timer="egg"))["error"]
    assert "no running timer" in (await CancelTimer()(_deps(board), timer="rice"))["error"]
    assert (await CancelTimer()(_deps(board), timer="t2"))["cancelled"][0]["label"] == "egg two"
    assert (await CancelTimer()(_deps(board)))["cancelled"][0]["label"] == "egg one"
    assert (await CancelTimer()(_deps(board)))["status"] == "no timers running"
    await SetTimer()(_deps(board), minutes=1)
    await SetTimer()(_deps(board), minutes=1)
    assert len((await CancelTimer()(_deps(board), all=True))["cancelled"]) == 2
    assert (await ListTimers()(_deps(board)))["status"] == "no timers running"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fast_time")
async def test_a_timer_outlives_the_realtime_session_that_set_it() -> None:
    """Set through the session's background tools, the timer keeps running when the session ends."""
    board = TimerBoard()
    said = _announcer(board)
    manager = BackgroundToolManager()
    manager.start_up(tool_callbacks=[])
    routine = ToolCallRoutine(tool_name="set_timer", args_json_str='{"seconds": 50}', deps=_deps(board))

    async def dispatch(tool_name: str, args_json: str, deps: ToolDependencies) -> dict[str, Any]:
        return await SetTimer()(deps, **json.loads(args_json))

    with pytest.MonkeyPatch.context() as patch:
        # The module the routine was defined in (other tests may have dropped it from sys.modules).
        patch.setitem(ToolCallRoutine.__call__.__globals__, "dispatch_tool_call", dispatch)
        await manager.start_tool(call_id="c1", tool_call_routine=routine, is_idle_tool_call=False)
        await asyncio.sleep(0.01)
    assert manager.get_all_tools()[0].result["status"] == "timer set"
    await manager.shutdown()
    assert len(board.timers()) == 1
    await asyncio.sleep(0.15)
    assert said == ["The 50 seconds timer has finished."]


@pytest.mark.asyncio
async def test_timer_tools_without_a_board_say_so() -> None:
    """A runtime with no timer board reports it instead of failing."""
    for tool, args in ((SetTimer(), {"minutes": 1}), (ListTimers(), {}), (CancelTimer(), {})):
        assert "unavailable" in (await tool(_deps(None), **args))["error"]


def test_the_description_says_timers_are_lost_on_restart() -> None:
    """The model can tell the user timers do not survive a restart."""
    assert "lost if the app restarts" in SetTimer.description


# --- announcing --------------------------------------------------------------------------------------------------


def _handler(board: TimerBoard | None = None) -> HuggingFaceRealtimeHandler:
    return HuggingFaceRealtimeHandler(_deps(board))


@pytest.mark.asyncio
async def test_the_handler_registers_to_announce_timers() -> None:
    """The handler in charge speaks the timers; a newer handler takes over."""
    board = TimerBoard()
    first = _handler(board)
    assert board._announcer == first.announce
    second = _handler(board)
    assert board._announcer == second.announce


@pytest.mark.asyncio
async def test_an_announcement_adds_a_background_event_and_asks_for_a_reply() -> None:
    """With nobody talking, the event goes in marked as not the user's words, then a reply is asked for."""
    handler = _handler()
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    handler._safe_response_create = AsyncMock()  # type: ignore[method-assign]

    assert await handler.announce("The 10 minutes timer for the pasta has finished.")

    item = handler.connection.conversation.item.create.call_args.kwargs["item"]
    text = item["content"][0]["text"]
    assert item["role"] == "user"
    assert text.startswith("[background event, not said by the user] The 10 minutes timer for the pasta")
    handler._safe_response_create.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_an_announcement_with_the_chime_rings_it_first() -> None:
    """With chime, the chime is queued on the playback path just before the event goes in; without, it is not."""
    handler = _handler()
    order: list[str] = []
    sounds = MagicMock()
    sounds.queue_chime = AsyncMock(side_effect=lambda: order.append("chime") or 1.2)
    handler.deps.sounds = sounds
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock(side_effect=lambda **_kw: order.append("event"))
    handler._safe_response_create = AsyncMock()  # type: ignore[method-assign]

    assert await handler.announce("done", chime=True)
    assert order == ["chime", "event"]
    assert await handler.announce("done again")
    assert order == ["chime", "event", "event"]
    sounds.queue_chime.side_effect = RuntimeError("no speaker")
    assert await handler.announce("still said", chime=True)  # a chime that fails does not stop the announcement
    assert order[-1] == "event"


@pytest.mark.asyncio
async def test_a_cancelled_event_rings_no_chime() -> None:
    """The event is no longer wanted when its turn comes: neither the chime nor the announcement plays."""
    handler = _handler()
    handler.deps.sounds = MagicMock(queue_chime=AsyncMock(return_value=1.2))
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    assert not await handler.announce("done", lambda: False, chime=True)
    handler.deps.sounds.queue_chime.assert_not_awaited()
    handler.connection.conversation.item.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_announcement_waits_for_the_reply_in_progress_and_for_the_user(monkeypatch: Any) -> None:
    """It does not cut in: it waits until the reply in progress is done and the user stops speaking."""
    monkeypatch.setattr(hf_mod, "_ANNOUNCE_POLL_S", 0.01)
    handler = _handler()
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    handler._safe_response_create = AsyncMock()  # type: ignore[method-assign]
    handler._response_done_event.clear()
    handler._server_speech = True

    task = asyncio.create_task(handler.announce("done"))
    await asyncio.sleep(0.05)
    assert not task.done()
    handler._server_speech = False
    await asyncio.sleep(0.05)
    assert not task.done()
    handler._response_done_event.set()
    assert await asyncio.wait_for(task, 1.0)


@pytest.mark.asyncio
async def test_an_announcement_with_no_session_gives_up(monkeypatch: Any) -> None:
    """With no session coming up, it says it could not announce."""
    monkeypatch.setattr(hf_mod, "_ANNOUNCE_SESSION_WAIT_S", 0.05)
    monkeypatch.setattr(hf_mod, "_ANNOUNCE_POLL_S", 0.01)
    assert not await _handler().announce("done")


@pytest.mark.asyncio
@pytest.mark.usefixtures("fast_time")
async def test_a_handler_replaced_while_waiting_hands_the_announcement_to_the_new_one(monkeypatch: Any) -> None:
    """A settings change rebuilds the handler: the old one, still waiting for a session, gives up; the new one speaks."""
    monkeypatch.setattr(hf_mod, "_ANNOUNCE_POLL_S", 0.01)
    board = TimerBoard()
    old = _handler(board)  # no session yet: it waits
    await SetTimer()(_deps(board), seconds=10)
    await asyncio.sleep(0.03)  # the timer ended; the old handler is waiting
    new = _handler(board)
    new.connection = MagicMock()
    new.connection.conversation.item.create = AsyncMock()
    new._safe_response_create = AsyncMock()  # type: ignore[method-assign]
    await asyncio.sleep(0.1)
    assert old.connection is None
    new._safe_response_create.assert_awaited_once_with()
    assert "10 seconds timer" in new.connection.conversation.item.create.call_args.kwargs["item"]["content"][0]["text"]


@pytest.mark.asyncio
async def test_an_announcement_waits_out_a_personality_switch(monkeypatch: Any) -> None:
    """During an NFC switch replies are dropped: the announcement waits for it to end instead of going unheard."""
    monkeypatch.setattr(hf_mod, "_ANNOUNCE_POLL_S", 0.01)
    handler = _handler()
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    handler._safe_response_create = AsyncMock()  # type: ignore[method-assign]
    handler._nfc_transition = True

    task = asyncio.create_task(handler.announce("done"))
    await asyncio.sleep(0.05)
    assert not task.done()
    handler.connection.conversation.item.create.assert_not_awaited()
    handler._nfc_transition = False
    assert await asyncio.wait_for(task, 1.0)
    handler._safe_response_create.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.usefixtures("fast_time")
async def test_a_ringing_timer_stays_listed_and_can_still_be_cancelled(monkeypatch: Any) -> None:
    """Ended but not yet announced (the user is speaking), it is listed as ringing; cancelled then, it stays quiet."""
    monkeypatch.setattr(hf_mod, "_ANNOUNCE_POLL_S", 0.01)
    board = TimerBoard()
    handler = _handler(board)
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    handler._safe_response_create = AsyncMock()  # type: ignore[method-assign]
    handler._server_speech = True  # the user is talking: the announcement waits
    await SetTimer()(_deps(board), seconds=20, label="the tea")
    await asyncio.sleep(0.1)

    listed = await ListTimers()(_deps(board))
    assert listed["timers"][0]["status"].startswith("ringing")
    assert (await CancelTimer()(_deps(board), timer="tea"))["status"] == "cancelled"
    handler._server_speech = False
    await asyncio.sleep(0.1)

    handler.connection.conversation.item.create.assert_not_awaited()
    handler._safe_response_create.assert_not_awaited()
    assert (await ListTimers()(_deps(board)))["status"] == "no timers running"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fast_time")
async def test_an_announced_timer_leaves_the_list() -> None:
    """Once spoken, the timer is gone; while the announcer works, it is still there, ringing."""
    board = TimerBoard()
    seen: list[list[str]] = []

    async def announce(_text: str, still_wanted: Any, *, chime: bool = False) -> bool:
        seen.append([str(timer.describe().get("status", "")) for timer in board.timers()])
        return bool(still_wanted())

    board.set_announcer(announce)
    await SetTimer()(_deps(board), seconds=10)
    await asyncio.sleep(0.1)
    assert seen and seen[0][0].startswith("ringing")
    assert board.timers() == []


@pytest.mark.asyncio
async def test_no_announcement_after_the_goodbye(monkeypatch: Any) -> None:
    """Once the robot says goodbye before stopping, a timer ending is not announced, even one already waiting."""
    monkeypatch.setattr(hf_mod, "_ANNOUNCE_POLL_S", 0.01)
    handler = _handler()
    handler.connection = MagicMock()
    handler.connection.conversation.item.create = AsyncMock()
    handler._safe_response_create = AsyncMock()  # type: ignore[method-assign]
    handler._server_speech = True
    waiting = asyncio.create_task(handler.announce("done"))
    await asyncio.sleep(0.03)
    handler._finishing_speech = True
    handler._server_speech = False

    assert not await asyncio.wait_for(waiting, 1.0)
    assert not await handler.announce("done again")
    handler.connection.conversation.item.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_timer_ends_at_the_robot_local_time_from_tz_set_after_start(monkeypatch: Any) -> None:
    """ends_at follows TZ from the instance .env, set after import, not the system's zone."""
    from datetime import UTC, datetime

    import reachy_mini_conversation_app.local_time as local_time_module

    instant = datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC)
    clock = MagicMock(
        now=MagicMock(side_effect=lambda zone=None: instant if zone is None else instant.astimezone(zone))
    )
    monkeypatch.setattr(local_time_module, "datetime", clock)
    monkeypatch.setattr(
        local_time_module, "system_timezone", lambda: (local_time_module.ZoneInfo("Europe/London"), "Europe/London")
    )
    monkeypatch.delenv("TZ", raising=False)
    board = TimerBoard()
    assert (await SetTimer()(_deps(board), minutes=10))["ends_at"] == "13:10:00"  # London, summer time

    monkeypatch.setenv("TZ", "America/New_York")
    assert (await SetTimer()(_deps(board), minutes=10))["ends_at"] == "08:10:00"
    board.cancel(board.timers())


@pytest.mark.asyncio
async def test_running_says_whether_any_timer_runs() -> None:
    """``running`` is what the idle routine reads, from its own thread, before dozing off."""
    board = TimerBoard()
    assert not board.running()
    timer = board.start(60)
    assert board.running()
    assert not isinstance(timer, str)
    board.cancel([timer])
    assert not board.running()
