"""The robot's local time zone, resolved at call time, read locally (no network).

The app loads its instance ``.env`` after the process has started, so ``TZ`` can appear in ``os.environ`` after
the C library read it: ``datetime.now().astimezone()`` and ``time.localtime()`` would ignore it. The zone is
resolved from ``TZ`` each time instead, through ``zoneinfo``.
"""

from __future__ import annotations
import os
import time
from pathlib import Path
from datetime import UTC, tzinfo, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


# The system's local timezone: a link into the zoneinfo tree names it; /etc/timezone (Debian) as well.
_LOCALTIME_PATH = Path("/etc/localtime")
_TIMEZONE_FILE_PATH = Path("/etc/timezone")


def apply_process_timezone() -> None:
    """Have the C library read ``TZ`` again, after the instance ``.env`` set it: log timestamps follow it."""
    tzset = getattr(time, "tzset", None)  # not on Windows
    if tzset is not None:
        tzset()


def load_timezone(name: str) -> ZoneInfo | None:
    """Return the IANA timezone with this name, or None when it is unknown."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        # OSError: region folders like "Canada" or "US" exist in the zoneinfo tree but are not zones.
        return None


def system_timezone() -> tuple[ZoneInfo | None, str]:
    """Return the host's configured timezone and its name, or (None, "") if nothing names it."""
    try:
        target = str(_LOCALTIME_PATH.resolve(strict=True))
    except OSError:
        target = ""
    if "zoneinfo/" in target:
        name = target.split("zoneinfo/", 1)[1]
        # The posix/ and right/ trees hold the same zones (right/ counting leap seconds): name them plainly.
        for tree in ("posix/", "right/"):
            name = name.removeprefix(tree)
        zone = load_timezone(name)
        if zone is not None:
            return zone, zone.key
    try:
        zone = load_timezone(_TIMEZONE_FILE_PATH.read_text(encoding="utf-8").strip())
    except (OSError, UnicodeDecodeError):
        zone = None
    if zone is not None:
        return zone, zone.key
    return None, ""


def _c_library_timezone() -> tzinfo | None:
    """Return the C library's idea of local time, after it has read ``TZ`` again (a fixed offset)."""
    time.tzset()
    return datetime.now().astimezone().tzinfo


def local_timezone() -> tuple[tzinfo | None, str]:
    """Return the robot's local timezone and its IANA name ("" when it has none), resolved now.

    In order: ``TZ`` from the environment as an IANA name (a leading ":" allowed); a ``TZ`` that is a POSIX rule,
    through the C library; the system's configured zone; the C library's local time.
    """
    process_timezone = os.environ.get("TZ", "").strip()
    if process_timezone:
        zone = load_timezone(process_timezone.removeprefix(":"))
        if zone is not None:
            return zone, zone.key
        return _c_library_timezone(), ""
    system_zone, name = system_timezone()
    if system_zone is not None:
        return system_zone, name
    return _c_library_timezone(), ""


def local_now() -> tuple[datetime, str]:
    """Return the time now in the robot's local timezone, and the zone's name (its abbreviation if unnamed)."""
    zone, name = local_timezone()
    now = datetime.now(UTC).astimezone(zone)
    return now, name or now.tzname() or "local"
