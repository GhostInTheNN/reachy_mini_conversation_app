import os
import logging
from typing import Any
from pathlib import Path
from datetime import UTC, tzinfo, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

# The system's local timezone: a link into the zoneinfo tree names it; /etc/timezone (Debian) as well.
_LOCALTIME_PATH = Path("/etc/localtime")
_TIMEZONE_FILE_PATH = Path("/etc/timezone")


def _load_timezone(name: str) -> ZoneInfo | None:
    """Return the IANA timezone with this name, or None when it is unknown."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        # OSError: region folders like "Canada" or "US" exist in the zoneinfo tree but are not zones.
        return None


def _system_timezone() -> tuple[tzinfo | None, str]:
    """Return the host's local timezone and its name, read locally; (None, "") if it cannot be named."""
    try:
        target = str(_LOCALTIME_PATH.resolve(strict=True))
    except OSError:
        target = ""
    if "zoneinfo/" in target:
        name = target.split("zoneinfo/", 1)[1]
        # The posix/ and right/ trees hold the same zones (right/ counting leap seconds): name them plainly.
        for tree in ("posix/", "right/"):
            name = name.removeprefix(tree)
        zone = _load_timezone(name)
        if zone is not None:
            return zone, zone.key
    try:
        zone = _load_timezone(_TIMEZONE_FILE_PATH.read_text(encoding="utf-8").strip())
    except (OSError, UnicodeDecodeError):
        zone = None
    if zone is not None:
        return zone, zone.key
    # The C library's idea of local time: a fixed offset, named by an abbreviation like "CET" or "UTC".
    return datetime.now().astimezone().tzinfo, ""


def _offset_minutes(now: datetime) -> int:
    offset = now.utcoffset()
    return int(offset.total_seconds() // 60) if offset else 0


def _format_time(now: datetime, timezone_name: str) -> dict[str, object]:
    return {
        "iso": now.isoformat(timespec="seconds"),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M"),
        "weekday": now.strftime("%A"),
        "timezone": timezone_name,
        "utc_offset_minutes": _offset_minutes(now),
        "summary": now.strftime("%A, %d %B %Y, %H:%M"),
    }


class GetTime(Tool):
    """Report the current date and time, optionally compared with a second timezone."""

    name = "get_time"
    description = (
        "Get the current date and time for an IANA timezone, and optionally the difference to a second timezone. "
        "Call this directly whenever the user asks what time it is or the time somewhere. Pass an IANA name like "
        "'Europe/Paris' or 'Asia/Tokyo' for a named place (derive it from the place), or leave the timezone empty "
        "for the robot's local time (its configured timezone)."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "timezone": {
                "type": "string",
                "default": "",
                "description": "IANA timezone like 'Europe/Paris'. Empty uses the robot's local timezone.",
            },
            "compare_timezone": {
                "type": "string",
                "default": "",
                "description": "Optional second IANA timezone to compare against.",
            },
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: object) -> dict[str, object]:
        """Return the time in the requested or local timezone, with an optional comparison."""
        timezone_name = str(kwargs.get("timezone") or "").strip()
        compare_name = str(kwargs.get("compare_timezone") or "").strip()
        logger.info("Tool call: get_time timezone=%s compare_timezone=%s", timezone_name, compare_name)

        compare_zone = _load_timezone(compare_name) if compare_name else None
        if compare_name and compare_zone is None:
            return {"error": f"unknown timezone '{compare_name}'; pass an IANA name like 'Asia/Tokyo'"}

        zone: tzinfo | None = None
        if timezone_name:
            zone = _load_timezone(timezone_name)
            if zone is None:
                return {"error": f"unknown timezone '{timezone_name}'; pass an IANA name like 'Europe/Paris'"}
        elif process_timezone := os.environ.get("TZ"):
            # An explicit process timezone wins; one that is no IANA name (a POSIX rule) is left to the C library.
            zone = _load_timezone(process_timezone.removeprefix(":"))
            if zone is None:
                zone = datetime.now().astimezone().tzinfo
            else:
                timezone_name = str(zone)
        else:
            zone, timezone_name = _system_timezone()

        now_utc = datetime.now(UTC)
        base_now = now_utc.astimezone(zone)
        timezone_name = timezone_name or base_now.tzname() or "local"

        result: dict[str, Any] = _format_time(base_now, timezone_name)

        if compare_zone is not None:
            compare_now = now_utc.astimezone(compare_zone)
            difference_minutes = _offset_minutes(compare_now) - _offset_minutes(base_now)
            if difference_minutes == 0:
                difference_summary = f"{compare_name} has the same current UTC offset as {timezone_name}."
            else:
                hours, minutes = divmod(abs(difference_minutes), 60)
                duration = f"{hours} hour{'s' if hours != 1 else ''}"
                if minutes:
                    duration = f"{duration} {minutes} minute{'s' if minutes != 1 else ''}"
                direction = "ahead of" if difference_minutes > 0 else "behind"
                difference_summary = f"{compare_name} is {duration} {direction} {timezone_name}."
            result["compare"] = _format_time(compare_now, compare_name)
            result["time_difference_minutes"] = difference_minutes
            result["time_difference_hours"] = difference_minutes / 60
            result["time_difference_summary"] = difference_summary

        return result
