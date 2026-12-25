import sys
import time
from pathlib import Path
from datetime import UTC, datetime
from zoneinfo import ZoneInfo
from unittest.mock import MagicMock

import httpx
import pytest

from reachy_mini_conversation_app import local_time as local_time_module
from reachy_mini_conversation_app.tools import get_time as get_time_module
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


@pytest.fixture(autouse=True)
def _isolate_network_and_timezone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.setattr(httpx, "AsyncClient", MagicMock(side_effect=AssertionError("Unexpected network access")))
    # No system timezone unless a test sets one.
    monkeypatch.setattr(local_time_module, "_LOCALTIME_PATH", tmp_path / "missing-localtime")
    monkeypatch.setattr(local_time_module, "_TIMEZONE_FILE_PATH", tmp_path / "missing-timezone")


def _deps() -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())


def _host_timezone(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    instant = datetime(2026, 7, 1, 12, tzinfo=UTC)
    host_zone = ZoneInfo(name)
    host_clock = MagicMock(wraps=instant)
    host_clock.astimezone.side_effect = lambda zone=None: instant.astimezone(host_zone if zone is None else zone)
    clock = MagicMock(now=MagicMock(return_value=host_clock))
    monkeypatch.setattr(get_time_module, "datetime", clock)
    monkeypatch.setattr(local_time_module, "datetime", clock)
    monkeypatch.setattr(local_time_module.time, "tzset", lambda: None)  # the host clock is the fake one


def _link_localtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str) -> None:
    """Make /etc/localtime a link into a zoneinfo tree, as most systems have it."""
    zone_file = tmp_path / "usr" / "share" / "zoneinfo" / name
    zone_file.parent.mkdir(parents=True, exist_ok=True)
    zone_file.write_bytes(b"TZif")
    link = tmp_path / "localtime"
    link.symlink_to(zone_file)
    monkeypatch.setattr(local_time_module, "_LOCALTIME_PATH", link)


@pytest.mark.asyncio
async def test_get_time_reports_an_explicit_timezone() -> None:
    """A named IANA timezone should be reported with its own offset."""
    result = await get_time_module.GetTime()(_deps(), timezone="Asia/Tokyo")

    assert result["timezone"] == "Asia/Tokyo"
    assert result["utc_offset_minutes"] == 540
    assert result["iso"].startswith(f"{result['date']}T{result['time']}")
    assert result["iso"].endswith("+09:00")


@pytest.mark.asyncio
async def test_get_time_compares_two_timezones() -> None:
    """The difference should be signed from the base timezone to the compared one."""
    result = await get_time_module.GetTime()(_deps(), timezone="Asia/Tokyo", compare_timezone="Asia/Kolkata")

    assert result["compare"]["timezone"] == "Asia/Kolkata"
    assert result["time_difference_minutes"] == -210
    assert result["time_difference_hours"] == -3.5
    assert result["time_difference_summary"] == "Asia/Kolkata is 3 hours 30 minutes behind Asia/Tokyo."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"timezone": "Mars/Olympus_Mons"},
        {"timezone": "Canada"},
        {"timezone": "Asia/Tokyo", "compare_timezone": "../etc/passwd"},
    ],
)
async def test_get_time_rejects_unknown_timezones(arguments: dict[str, str]) -> None:
    """An invalid timezone name should come back as a tool error."""
    result = await get_time_module.GetTime()(_deps(), **arguments)

    assert list(result) == ["error"]


def test_get_time_has_no_network_access() -> None:
    """The tool works from the robot's own clock and timezone: nothing to look up over the network."""
    assert not hasattr(get_time_module, "httpx")
    assert "ipwho" not in Path(get_time_module.__file__).read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_get_time_names_a_zone_in_the_posix_or_right_tree_plainly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """/etc/localtime linked into zoneinfo/posix/ or zoneinfo/right/ still reads Europe/Zurich."""
    _host_timezone(monkeypatch, "UTC")
    for tree in ("posix", "right"):
        _link_localtime(monkeypatch, tmp_path / tree, f"{tree}/Europe/Zurich")
        result = await get_time_module.GetTime()(_deps())
        assert result["timezone"] == "Europe/Zurich"


@pytest.mark.asyncio
@pytest.mark.parametrize("host_timezone", ["UTC", "Europe/London"])
async def test_get_time_reads_the_local_timezone_from_etc_localtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host_timezone: str
) -> None:
    """An empty timezone is the system's, named by the zoneinfo file /etc/localtime links to."""
    _host_timezone(monkeypatch, host_timezone)
    _link_localtime(monkeypatch, tmp_path, "Europe/Zurich")

    result = await get_time_module.GetTime()(_deps(), compare_timezone="Asia/Tokyo")

    assert result["timezone"] == "Europe/Zurich"
    assert result["time"] == "14:00"
    assert result["utc_offset_minutes"] == 120
    assert result["time_difference_minutes"] == 420
    assert "note" not in result


@pytest.mark.asyncio
async def test_get_time_reads_etc_timezone_when_localtime_is_no_link(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without a link, the Debian /etc/timezone file names the zone."""
    _host_timezone(monkeypatch, "UTC")
    timezone_file = tmp_path / "timezone"
    timezone_file.write_text("America/New_York\n", encoding="utf-8")
    monkeypatch.setattr(local_time_module, "_TIMEZONE_FILE_PATH", timezone_file)

    result = await get_time_module.GetTime()(_deps())

    assert result["timezone"] == "America/New_York"
    assert result["time"] == "08:00"


@pytest.mark.asyncio
@pytest.mark.parametrize(("host_timezone", "name", "offset"), [("GMT", "GMT", 0), ("Asia/Tokyo", "JST", 540)])
async def test_get_time_falls_back_to_the_c_library_local_time(
    monkeypatch: pytest.MonkeyPatch, host_timezone: str, name: str, offset: int
) -> None:
    """With nothing naming the zone, the host's local time is used, named by its abbreviation."""
    _host_timezone(monkeypatch, host_timezone)

    result = await get_time_module.GetTime()(_deps())

    assert result["timezone"] == name
    assert result["utc_offset_minutes"] == offset


@pytest.mark.asyncio
@pytest.mark.parametrize("timezone", ["Europe/London", "UTC", ":Asia/Tokyo"])
async def test_get_time_honors_an_explicit_process_timezone_without_lookup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    timezone: str,
) -> None:
    """A deliberately supplied process timezone takes precedence over the system's."""
    _link_localtime(monkeypatch, tmp_path, "Europe/Zurich")
    monkeypatch.setenv("TZ", timezone)
    expected_zone = ZoneInfo(timezone.removeprefix(":"))

    result = await get_time_module.GetTime()(_deps())

    assert result["timezone"] == expected_zone.key
    assert "note" not in result


@pytest.mark.asyncio
async def test_get_time_argument_takes_precedence_over_the_process_timezone(monkeypatch: pytest.MonkeyPatch) -> None:
    """A named location should override the process timezone without making a lookup."""
    monkeypatch.setenv("TZ", "UTC")

    result = await get_time_module.GetTime()(_deps(), timezone="Asia/Tokyo")

    assert result["timezone"] == "Asia/Tokyo"
    assert result["utc_offset_minutes"] == 540
    assert "note" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("timezone", ["UTC", "Europe/London"])
async def test_get_time_does_not_qualify_explicit_timezones(timezone: str) -> None:
    """An explicitly requested timezone should not be treated as an uncertain host default."""
    result = await get_time_module.GetTime()(_deps(), timezone=timezone)

    assert result["timezone"] == timezone
    assert "note" not in result


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX TZ overrides are not supported on Windows")
async def test_get_time_honors_a_process_timezone_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process timezone override should apply without changing system configuration."""
    try:
        with monkeypatch.context() as environment:
            environment.setenv("TZ", "Asia/Tokyo")
            time.tzset()
            result = await get_time_module.GetTime()(_deps())
    finally:
        time.tzset()

    assert result["utc_offset_minutes"] == 540
    assert result["timezone"] == "Asia/Tokyo"


@pytest.mark.asyncio
async def test_a_tz_set_after_start_is_followed_without_tzset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The instance .env sets TZ after the process started: the system says London, the robot reads New York."""
    _host_timezone(monkeypatch, "Europe/London")
    _link_localtime(monkeypatch, tmp_path, "Europe/London")
    monkeypatch.setattr(local_time_module.time, "tzset", MagicMock(side_effect=AssertionError("no tzset needed")))
    assert (await get_time_module.GetTime()(_deps()))["timezone"] == "Europe/London"

    monkeypatch.setenv("TZ", "America/New_York")  # as load_dotenv(override=True) does, after import
    result = await get_time_module.GetTime()(_deps())

    assert result["timezone"] == "America/New_York"
    assert result["time"] == "08:00"  # 12:00 UTC in July
    assert result["utc_offset_minutes"] == -240


@pytest.mark.skipif(sys.platform == "win32", reason="time.tzset is not on Windows")
def test_applying_the_process_timezone_moves_log_timestamps_to_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the instance .env sets TZ, logging's local time (time.localtime) follows it once applied."""
    import logging

    try:
        monkeypatch.setenv("TZ", "UTC")
        local_time_module.apply_process_timezone()
        monkeypatch.setenv("TZ", "Asia/Tokyo")  # set late, as load_dotenv(override=True) does
        assert time.localtime().tm_gmtoff == 0  # the C library has not read it yet

        local_time_module.apply_process_timezone()

        assert time.localtime().tm_gmtoff == 9 * 3600
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "m", None, None)
        stamp = logging.Formatter("%(asctime)s").format(record)
        assert stamp.startswith(time.strftime("%Y-%m-%d %H", time.localtime(record.created)))
        assert time.localtime(record.created).tm_hour == (time.gmtime(record.created).tm_hour + 9) % 24
    finally:
        monkeypatch.undo()
        time.tzset()
