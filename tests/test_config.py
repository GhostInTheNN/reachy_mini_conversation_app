"""Tests for configuration helpers."""

import sys
import subprocess

import pytest

from reachy_mini_conversation_app import config


@pytest.mark.parametrize(
    "raw_value, expected",
    [
        ("45", 45.0),
        ("", config.DEFAULT_APP_TIMEOUT_MINUTES),  # unset/blank falls back to the default
        ("soon", config.DEFAULT_APP_TIMEOUT_MINUTES),  # unparseable falls back to the default
        ("0", None),  # non-positive disables the watchdog
        ("-1", None),
    ],
)
def test_resolve_app_timeout_minutes(monkeypatch, raw_value, expected) -> None:
    """The env timeout parses to minutes, falls back to the default, or disables on non-positive."""
    monkeypatch.setenv(config.APP_TIMEOUT_MINUTES_ENV, raw_value)

    assert config.resolve_app_timeout_minutes() == expected


@pytest.mark.parametrize(
    "raw_language, expected_language",
    [(None, "auto"), ("", "auto"), (" \t ", "auto"), ("auto", "auto"), ("en", "en"), (" zh ", "zh")],
)
def test_transcription_language_at_startup_and_reload(
    monkeypatch: pytest.MonkeyPatch, raw_language: str | None, expected_language: str
) -> None:
    """Startup and environment reloads default to auto while preserving explicit languages."""
    if raw_language is None:
        monkeypatch.delenv(config.REALTIME_TRANSCRIPTION_LANGUAGE_ENV, raising=False)
    else:
        monkeypatch.setenv(config.REALTIME_TRANSCRIPTION_LANGUAGE_ENV, raw_language)
    monkeypatch.setenv("PYTHONPATH", str(config.PROJECT_ROOT / "src"))

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from reachy_mini_conversation_app.config import config; "
            f"assert config.REALTIME_TRANSCRIPTION_LANGUAGE == {expected_language!r}",
        ],
        check=True,
    )

    monkeypatch.setattr(config.config, "REALTIME_TRANSCRIPTION_LANGUAGE", "stale")
    config.refresh_runtime_config_from_env()

    assert config.config.REALTIME_TRANSCRIPTION_LANGUAGE == expected_language


@pytest.mark.parametrize("name", ["LOCAL_VAD_ENABLED", "LOCAL_BARGE_IN_ENABLED", "GESTURES_ENABLED"])
@pytest.mark.parametrize("raw_value, expected", [(None, True), ("true", True), ("false", False)])
def test_speech_and_gesture_flags_default_on_and_follow_environment(
    monkeypatch: pytest.MonkeyPatch, name: str, raw_value: str | None, expected: bool
) -> None:
    """Local detection, barge-in and gestures are on by default and follow an explicit environment value."""
    if raw_value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw_value)
    monkeypatch.setattr(config.config, name, not expected)
    config.refresh_runtime_config_from_env()
    assert getattr(config.config, name) is expected


@pytest.mark.parametrize("raw_value", [None, "realtime-key"])
def test_realtime_api_key_follows_environment(monkeypatch: pytest.MonkeyPatch, raw_value: str | None) -> None:
    """REALTIME_API_KEY is read again when the instance .env is reloaded."""
    if raw_value is None:
        monkeypatch.delenv(config.REALTIME_API_KEY_ENV, raising=False)
    else:
        monkeypatch.setenv(config.REALTIME_API_KEY_ENV, raw_value)
    monkeypatch.setattr(config.config, "REALTIME_API_KEY", "stale")
    config.refresh_runtime_config_from_env()
    assert config.config.REALTIME_API_KEY == raw_value


@pytest.mark.parametrize(
    "raw_value, expected",
    [
        (None, "when_sure"),
        ("every_sentence", "every_sentence"),
        (" When-Unsure ", "when_unsure"),
        ("lots", "when_sure"),
    ],
)
def test_gestures_level_follows_environment(
    monkeypatch: pytest.MonkeyPatch, raw_value: str | None, expected: str
) -> None:
    """GESTURES_LEVEL defaults to the shipped level, is forgiving about spelling and ignores unknown values."""
    if raw_value is None:
        monkeypatch.delenv("GESTURES_LEVEL", raising=False)
    else:
        monkeypatch.setenv("GESTURES_LEVEL", raw_value)
    monkeypatch.setattr(config.config, "GESTURES_LEVEL", "unset")
    config.refresh_runtime_config_from_env()
    assert config.config.GESTURES_LEVEL == expected


@pytest.mark.parametrize(("raw_value", "expected"), [(None, "routine"), (" Still ", "still"), ("dance", "routine")])
def test_idle_mode_follows_environment(monkeypatch: pytest.MonkeyPatch, raw_value: str | None, expected: str) -> None:
    """IDLE_MODE defaults to the idle routine, accepts any case and ignores unknown modes."""
    if raw_value is None:
        monkeypatch.delenv("IDLE_MODE", raising=False)
    else:
        monkeypatch.setenv("IDLE_MODE", raw_value)
    monkeypatch.setattr(config.config, "IDLE_MODE", "unset")
    config.refresh_runtime_config_from_env()
    assert config.config.IDLE_MODE == expected


def test_idle_knobs_default_and_follow_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The idle routine's knobs have their defaults; set values are read, invalid or negative ones ignored."""
    for name in (
        "IDLE_FIDGET_MIN_S",
        "IDLE_FIDGET_MAX_S",
        "IDLE_TWITCH_MIN_S",
        "IDLE_TWITCH_MAX_S",
        "IDLE_HOME_AFTER_S",
        "IDLE_BOREDOM_STEP_MINUTES",
        "IDLE_BOREDOM_MOVES",
        "IDLE_YAWN_MOVE",
        "IDLE_YAWN_VOLUME",
        "IDLE_AUTO_NAP",
    ):
        monkeypatch.delenv(name, raising=False)
    config.refresh_runtime_config_from_env()
    cfg = config.config
    assert (cfg.IDLE_FIDGET_MIN_S, cfg.IDLE_FIDGET_MAX_S, cfg.IDLE_TWITCH_MIN_S, cfg.IDLE_TWITCH_MAX_S) == (
        30.0,
        180.0,
        12.0,
        45.0,
    )
    assert (cfg.IDLE_HOME_AFTER_S, cfg.IDLE_BOREDOM_STEP_MINUTES) == (60.0, 20.0)
    assert cfg.IDLE_BOREDOM_MOVES == ("boredom1", "boredom2", "boredom1")
    assert (cfg.IDLE_YAWN_MOVE, cfg.IDLE_YAWN_VOLUME, cfg.IDLE_AUTO_NAP) == ("tired1", 0.6, True)

    monkeypatch.setenv("IDLE_FIDGET_MIN_S", "5")
    monkeypatch.setenv("IDLE_TWITCH_MIN_S", "soon")
    monkeypatch.setenv("IDLE_HOME_AFTER_S", "-1")
    monkeypatch.setenv("IDLE_BOREDOM_STEP_MINUTES", "0")
    monkeypatch.setenv("IDLE_BOREDOM_MOVES", " sad1 , ,boredom2 ")
    monkeypatch.setenv("IDLE_YAWN_MOVE", "")
    monkeypatch.setenv("IDLE_YAWN_VOLUME", "3")
    monkeypatch.setenv("IDLE_AUTO_NAP", "false")
    config.refresh_runtime_config_from_env()
    assert (cfg.IDLE_FIDGET_MIN_S, cfg.IDLE_TWITCH_MIN_S, cfg.IDLE_HOME_AFTER_S) == (5.0, 12.0, 60.0)
    assert cfg.IDLE_BOREDOM_STEP_MINUTES == 0.0  # boredom off
    assert cfg.IDLE_BOREDOM_MOVES == ("sad1", "boredom2")
    assert (cfg.IDLE_YAWN_MOVE, cfg.IDLE_YAWN_VOLUME, cfg.IDLE_AUTO_NAP) == ("", 1.0, False)


@pytest.mark.parametrize(
    ("name", "raw_value", "expected"),
    [
        ("IDLE_FIDGET_MIN_S", "0.5", 3.0),
        ("IDLE_FIDGET_MIN_S", "3", 3.0),
        ("IDLE_TWITCH_MIN_S", "1", 3.0),
        ("IDLE_HOME_AFTER_S", "0", 5.0),
        ("IDLE_HOME_AFTER_S", "5", 5.0),
        ("IDLE_BOREDOM_STEP_MINUTES", "0.1", 0.5),
        ("IDLE_BOREDOM_STEP_MINUTES", "0", 0.0),
        ("IDLE_BOREDOM_STEP_MINUTES", "1", 1.0),
    ],
)
def test_idle_intervals_have_floors(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, name: str, raw_value: str, expected: float
) -> None:
    """Too short an interval is raised to its floor, with a warning; boredom 0 stays off; robot tests still fit."""
    monkeypatch.setenv(name, raw_value)
    with caplog.at_level("WARNING"):
        config.refresh_runtime_config_from_env()
    assert getattr(config.config, name) == expected
    raised = float(raw_value) != expected
    assert any("floor" in record.getMessage() for record in caplog.records) == raised


def test_idle_floors_allow_quick_robot_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fidgets every 3-8 s and a one-minute boredom step are kept as set."""
    monkeypatch.setenv("IDLE_FIDGET_MIN_S", "3")
    monkeypatch.setenv("IDLE_FIDGET_MAX_S", "8")
    monkeypatch.setenv("IDLE_BOREDOM_STEP_MINUTES", "1")
    config.refresh_runtime_config_from_env()
    assert (config.config.IDLE_FIDGET_MIN_S, config.config.IDLE_FIDGET_MAX_S) == (3.0, 8.0)
    assert config.config.IDLE_BOREDOM_STEP_MINUTES == 1.0


def test_startup_greeting_delay_follows_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The greeting waits 5 s after playback is ready by default; a set value is read, a negative one ignored."""
    monkeypatch.delenv("STARTUP_GREETING_DELAY_S", raising=False)
    config.refresh_runtime_config_from_env()
    assert config.config.STARTUP_GREETING_DELAY_S == 5.0
    monkeypatch.setenv("STARTUP_GREETING_DELAY_S", "8")
    config.refresh_runtime_config_from_env()
    assert config.config.STARTUP_GREETING_DELAY_S == 8.0
    monkeypatch.setenv("STARTUP_GREETING_DELAY_S", "-1")
    config.refresh_runtime_config_from_env()
    assert config.config.STARTUP_GREETING_DELAY_S == 5.0


def test_playback_prebuffer_follows_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second of reply audio is held by default; 0 turns the jitter buffer off."""
    monkeypatch.delenv("PLAYBACK_PREBUFFER_S", raising=False)
    config.refresh_runtime_config_from_env()
    assert config.config.PLAYBACK_PREBUFFER_S == 1.0
    monkeypatch.setenv("PLAYBACK_PREBUFFER_S", "0")
    config.refresh_runtime_config_from_env()
    assert config.config.PLAYBACK_PREBUFFER_S == 0.0


def test_later_replies_have_a_shorter_prebuffer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replies after the session's first are held for 0.6 s by default; 0 turns that off."""
    monkeypatch.delenv("PLAYBACK_PREBUFFER_LATER_S", raising=False)
    config.refresh_runtime_config_from_env()
    assert config.config.PLAYBACK_PREBUFFER_LATER_S == 0.6
    monkeypatch.setenv("PLAYBACK_PREBUFFER_LATER_S", "0")
    config.refresh_runtime_config_from_env()
    assert config.config.PLAYBACK_PREBUFFER_LATER_S == 0.0
