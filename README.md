---
title: Reachy Mini Conversation App
emoji: 🎤
colorFrom: red
colorTo: blue
sdk: static
pinned: false
short_description: Talk with Reachy Mini!
suggested_storage: large
tags:
 - reachy_mini
 - reachy_mini_python_app
---

# Reachy Mini conversation app

Conversational app for the Reachy Mini robot combining realtime voice, vision, personality-aware tools, and choreographed motion.

![Reachy Mini Dance](docs/assets/reachy_mini_dance.gif)

## Table of contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the app](#running-the-app)
- [LLM tools](#llm-tools-exposed-to-the-assistant)
- [Creating and adding tools](#creating-and-adding-tools)
- [Advanced features](#advanced-features)
- [Contributing](#contributing)
- [License](#license)

## Overview

- Low-latency audio conversation through the Hugging Face realtime backend, using the built-in server or a local endpoint.
- Vision is handled by the realtime backend when the `camera` tool is used.
- Layered motion system queues primary moves (dances, emotions, goto poses) while blending speech-reactive wobble. Idle, the robot holds still and now and then glances round, twitches its antennas, and gets bored (see [Idle behaviour](#idle-behaviour)).
- Async tools integrate motion, camera capture, and MCP Tool Spaces. The optional web UI (`--ui`) manages conversations, personalities, tools, and settings, and its Talk view can show the live transcript. The backend's per-turn latencies appear there when **Settings → Developer options → Show response latencies** is on; the choice is saved across launches.

## Architecture

The app connects the user, AI services, and robot hardware:

<p align="center">
  <img src="docs/assets/conversation_app_arch.svg" alt="Architecture Diagram" width="600"/>
</p>

## Installation

> [!IMPORTANT]
> Install [Reachy Mini's SDK](https://github.com/pollen-robotics/reachy_mini/) before using this app.<br>
> Windows support is currently experimental and has not been extensively tested. Use with caution.

<details open>
<summary>Using uv (recommended)</summary>

Set up with [uv](https://docs.astral.sh/uv/):

```bash
# macOS (Homebrew)
uv venv --python /opt/homebrew/bin/python3.12 .venv

# Linux / Windows (Python in PATH)
uv venv --python python3.12 .venv

source .venv/bin/activate
uv sync
```

Include dev dependencies:
```bash
uv sync --group dev
```

</details>

> [!NOTE]
> Run `uv sync --frozen` to install the exact dependency set from `uv.lock` without re-resolving versions.

<details>
<summary>Using pip</summary>

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install dev dependencies:
```bash
pip install -e .[dev]                   # Development tools
```

</details>

## Configuration

The default setup uses the Hugging Face backend and does not require an API key.

Copy `.env.example` to `.env` when you want to point Hugging Face at your own local endpoint.

| Variable | Description |
|----------|-------------|
| `REALTIME_TRANSCRIPTION_LANGUAGE` | Conversation language for every personality. Defaults to `auto` for automatic language detection; set to a backend-supported code such as `en` for English or `zh` for Chinese to fix the language. A fixed language forces speech recognition and synthesis, and the model is told to greet and answer in it. |
| `LOCAL_BARGE_IN_ENABLED` | Local audio interruption. Defaults to `true`; requires `LOCAL_VAD_ENABLED=true`. |
| `GESTURES_ENABLED` | Speech-driven gestures. Defaults to `true`. The robot plays a matching recorded emotion as it starts an expressive sentence and reacts to what the user says, with no tool call; neutral sentences get none. A 118 MB multilingual gesture model (MiniLM fine-tuned to pick a move) is downloaded on first use, after the greeting, to the app's cache folder; from then on it is loaded at startup, before the conversation opens. It runs on CPU with ONNX Runtime and uses about 120 MB of RAM, growing towards 220 MB as conversations reach more of its vocabulary; that part is memory-mapped from disk, so the system can reclaim it. The **Movement** switch in the settings UI overrides it and applies without a restart. |
| `GESTURES_LEVEL` | How readily the robot gestures: `when_necessary`, `when_sure` (default), `when_unsure` or `every_sentence`. Each level sets how sure the gesture model must be before a gesture plays. `every_sentence` also fills the robot's plain sentences with a calm nod or thinking look, unless it already reacted to what the user said, and lets a reaction and a confident reply gesture play one after the other. The **Expressiveness** control under **Movement** in the settings UI overrides it. |
| `FACE_FOLLOWING_ENABLED` | Face following (the `head_tracking` tool). Defaults to `true`. Face following can move the body sharply in some situations; set `false` to disable it. Then the tool is never offered to the model, whatever the personality, saved tool selection or accessory personality lists, it is hidden from the tool toggles in the settings UI, and the app never starts following. |
| `LOCAL_VAD_ENABLED` | Local Silero speech detection for faster physical listening reactions. Defaults to `true`; set to `false` to use server VAD alone for movement. |
| `HF_REALTIME_CONNECTION_MODE` | Hugging Face connection selector: `deployed` uses the built-in Hugging Face server; `local` uses `HF_REALTIME_WS_URL`. Defaults to `deployed`. |
| `HF_REALTIME_WS_URL` | Direct websocket endpoint for your own Hugging Face backend. Accepts either a base URL like `ws://127.0.0.1:8765/v1` or the full websocket URL `ws://127.0.0.1:8765/v1/realtime`. Used when `HF_REALTIME_CONNECTION_MODE=local`. |
| `HF_TOKEN` | Optional token for Hugging Face access. Local endpoints receive only this explicitly configured token, and only when `REALTIME_API_KEY` is unset. |
| `REALTIME_API_KEY` | Optional bearer token for a local endpoint (`HF_REALTIME_CONNECTION_MODE=local`), sent as `Authorization: Bearer <key>`. When set, it is sent instead of `HF_TOKEN`, so your Hugging Face token never reaches a self-hosted server. Ignored in deployed mode. |
| `STARTUP_GREETING_DELAY_S` | Seconds the startup greeting waits once audio playback is ready, so start-up (pipelines, models, the daemon) has settled and the greeting does not cut in and out. Defaults to `5`. It is skipped if the user speaks or types first, or the robot naps; if start-up never settles, it comes after 30 s. |
| `PLAYBACK_PREBUFFER_S` | Seconds of the session's first reply's audio held back before it starts playing: a jitter buffer for replies streamed slower than real time (often the first) or with a pause after a short first sentence. A fast stream starts as soon as that much has arrived; a reply shorter than it plays once its audio is done; no reply waits more than 2.5 s. If playback runs dry mid-reply, 0.3 s is buffered again before it resumes. Sound effects are not held. Defaults to `1.0`; `0` turns it off. The log shows when each reply's first audio reaches the speaker ("first audio played"). |
| `PLAYBACK_PREBUFFER_LATER_S` | The same for every later reply in the session. Defaults to `0.6`, still more than a short first sentence ("Hello.") so the pause before the next one is covered; `0` turns it off. |
| `IDLE_MODE` | What the robot does while idle: `routine` (default) holds still at rest, with the idle routine's fidgets, antenna twitches and boredom; `still` only holds still; `breathing` is the upstream continuous breathing. See [Idle behaviour](#idle-behaviour). |
| `IDLE_FIDGET_MIN_S` / `IDLE_FIDGET_MAX_S` | Seconds between fidgets, drawn at random between the two. Default `30` / `180`; the minimum is at least `3`. |
| `IDLE_TWITCH_MIN_S` / `IDLE_TWITCH_MAX_S` | Seconds between antenna twitches. Default `12` / `45`; the minimum is at least `3`. |
| `IDLE_HOME_AFTER_S` | Seconds of quiet before the routine starts, and the body turns back to front. Default `60`, at least `5`. |
| `IDLE_BOREDOM_STEP_MINUTES` | Minutes of quiet between boredom stages; `0` turns boredom off, otherwise at least `0.5`. Default `20`. |
| `IDLE_BOREDOM_MOVES` | Recorded emotions played as boredom stages, comma-separated; with the last one the robot dozes off. Default `boredom1,boredom2,boredom1`. |
| `IDLE_YAWN_MOVE` | The recorded emotion yawned before dozing off; empty for none. Default `tired1`. |
| `IDLE_YAWN_VOLUME` | Loudness of the yawn's sound relative to the robot's voice, from `0` (silent) to `1` (as loud): its peak is scaled to that of the voice, however loud the file is. Default `0.6`, clearly audible but a bit quieter than the voice. |
| `IDLE_AUTO_NAP` | Doze off (yawn, then nap) after the last boredom stage. Default `true`. |
| `SOUND_EFFECT_VOLUME` | Loudness of the sound effects the model plays with the `play_sound` tool (the SDK's own sounds: `confused`, `impatient`, `ta_da`, `count`, `wake_up`, `go_to_sleep`), relative to the robot's voice, from `0` (off) to `1` (as loud). A sound plays after what the robot is saying, never over it, with the microphone held shut meanwhile so it cannot be heard as the user; an interruption drops it with the reply. Default `0.6`. |
| `ALARMS_ENABLED` | Alarms and reminders (see [Alarms and reminders](#alarms-and-reminders)). Default `true`; `false` removes their tools whatever the personality lists. |
| `ALARM_RING_MAX_S` | Seconds an unanswered alarm keeps ringing (a chime and a few words every 12 s) before it stops on its own. Default `60`, at least `10`. |
| `ALARM_SNOOZE_MIN` | Minutes an alarm is snoozed for when the user does not say how long. Default `9`, from `1` to `60`. |
| `REMINDER_MISSED_GRACE_MIN` | Minutes late an alarm or reminder is still announced (as missed) when it came due while the app was not running; older ones are dropped with a log line. Default `60`; `0` announces nothing missed. |
| `REACHY_MINI_APP_TIMEOUT_MINUTES` | Minutes of inactivity before Reachy goes to sleep and the app stops. Defaults to `1440` (one day); set to `0` to disable. |
| `REACHY_MINI_INSTANCE_PATH` | Directory for this instance's data: long-term memory, user personalities, settings, alarms and reminders. Defaults to `conversation_app` beside the daemon's own config (`~/.config/reachy_mini` on Linux). Data written by an older version inside the installed package is copied over once. |
| `REACHY_MINI_MEMORY_ENABLED` | Long-term memory. When `false`, remembered facts stay on disk but are not injected into the prompt, and the `remember` / `forget` tools decline. Defaults to `true`. |
| `REACHY_MINI_CAMERA_ENABLED` | Camera tool. `--no-camera` forces it off regardless. Defaults to `true`. |

These variables are the starting value. What you change through the settings UI
(or from the mobile app) is written to `settings.json` in the instance directory
and wins over them, so a toggle always does what it says.

Pick the conversation language with the flag button next to the personality on the Talk view. **Save for** chooses between the active personality only and all personalities; saving for all also clears the languages saved for single personalities. A personality's own language wins over the shared one and applies from the startup greeting on, so switching personality switches the language with it. Saving reconnects the conversation, and Reachy greets you again in the new language.

`LOCAL_VAD_ENABLED` defaults to `true`. Change **Local speech detection** in the gear-wheel **Settings → Speech behavior** view. Saved choices take precedence over environment defaults and persist across launches; saving reconnects the conversation to apply the change. Local Silero VAD and server VAD both control physical listening: either detector freezes the antennas and suppresses idle movement. Movement resumes smoothly once both report silence. Local detection holds through 400 ms of silence and clears after 500 ms without microphone frames. Model history clears after each completed speech segment and after 500 ms of consecutive low-confidence idle audio (512 ms at the 32 ms inference cadence). These resets preserve pending microphone samples and context during speech and within-segment pauses. It uses the SDK's 16 kHz microphone audio; conversation turns continue to use server VAD. If local detection fails, the app logs a warning and uses server VAD alone.

Local barge-in defaults to enabled. Change **Local barge-in** in **Settings → Speech behavior**, or set `LOCAL_BARGE_IN_ENABLED=false` to disable it when no saved preference exists. It requires local speech detection; disabling that switch also disables local interruption while preserving the saved barge-in preference. While audio is buffered or being submitted for playback (plus a 100 ms trailing margin), a Silero speech candidate lowers upcoming playback to 25% amplitude. Playback only stops once server VAD confirms the user turn, so loud background speech ducks the robot without dropping its answer; late audio from the interrupted response is discarded. A rejected candidate restores normal volume after 64 ms of silence. Server interruptions remain enabled, and microphone audio continues streaming to the backend. Playback is fed to the SDK in paced 20 ms chunks; already-submitted audio and SDK/transport latency delay audible volume changes. This is experimental: speaker echo, motor noise, audible latency and CPU overhead still need robot testing. With `--debug`, open `/static/vad-monitor.html` on the app settings server for a read-only live monitor with completed user and robot transcripts. The transcript view keeps the last 100 turns received while the page is open and clears on refresh. The `/rpc` WebSocket emits `conversation.vad` diagnostics with a Unix timestamp, the latest Silero speech probability, local/server/combined listening states, barge-in candidate and playback gain. Probability updates are limited to 10 Hz; state changes are reported immediately. Diagnostics reuse existing inference and do not change the inactivity timer.

On the first startup with local VAD enabled, the app downloads the [Silero VAD v6.2.1 model and MIT license](https://github.com/snakers4/silero-vad/tree/v6.2.1) directly from the pinned upstream commit and verifies their SHA-256 checksums. They are stored in the Hugging Face assets cache (`HF_HOME/assets`, or `HF_ASSETS_CACHE` when set), like the cached emotion recordings. Later starts reuse the files without a network request. The model runs on CPU with ONNX Runtime. If the download or model load fails, the app logs a warning and continues with server VAD alone.

### Idle behaviour

Slow continuous motion makes the head shake (stick-slip in the head's ball joints, see upstream issue pollen-robotics/reachy_mini_conversation_app#224), while quick, purposeful moves with holds look clean. So, idle, the robot holds still at rest: after a look, an antenna pose or an emotion it returns to rest quickly, then sends the same target every tick. Upstream's always-on breathing is kept as `IDLE_MODE=breathing`.

With `IDLE_MODE=routine`, once nobody has interacted for `IDLE_HOME_AFTER_S` (no conversation activity, no speech heard, no fresh wakeword unmute through `/rpc` `conversation.mic`), a body a conversation left turned comes back to front, then:

- **Fidgets** every 30 to 180 s: a glance to the side, a look up or down, a curious tilt, a look round with the body, now and then a double glance. Each is a quick move out (at least 12° at 25°/s on average), a hold of 1.5 to 4 s, and a return to rest.
- **Antenna twitches** every 12 to 45 s, never within 6 s of a fidget: one or both antennas flicked, a double flick or a swivel.
- **Boredom** every 20 minutes of quiet: a silent `boredom1`, then a silent `boredom2`; at 60 minutes another bored move, the `tired1` yawn played a bit quieter than the voice (the app decodes its sound and plays it at `IDLE_YAWN_VOLUME`, with the microphone held shut so it cannot be heard as the user), then a nap. A sound that cannot be decoded, or that would play over the conversation, is not played; the speech wobble is off while it plays. The robot does not doze off while a kitchen timer runs, so it is up when the timer rings; it dozes off once none does. An alarm or reminder gets it up from a nap itself. If the last bored move is missing, the robot still dozes off.

Nothing plays while the robot speaks, a response is under way or the user is heard, and listening, speaking or any other move cuts an idle move short. Nothing plays while napping either. The routine replaces upstream's random idle actions (a dance, emotion or head move every few minutes): apart from boredom, emotions come only from the conversation.

### Alarms and reminders

The model sets them with `set_alarm` (a time of day, once or repeating daily, on weekdays, weekends or chosen days; or once, after a delay) and `set_reminder` (at a time, or after a delay), lists them with `list_alarms_and_reminders` and removes them with `cancel_alarm_or_reminder`. They are kept in `alarms.json` in the instance directory, so they survive a restart. Times are the robot's local time (`TZ`, else the system's zone): a repeating alarm keeps its wall time across daylight saving changes. "In 10 minutes" is given as a delay (`in_minutes`, `in_hours`), never as a clock time the model works out. A time of day with no day that passed less than two hours ago is not quietly set for tomorrow: the tool returns `needs confirmation` with the time now, and the model asks the user, then calls again with the day `tomorrow` (or with a delay). Both tools return the local time now (`now`, HH:MM) with what they set.

When one comes due, the robot waits for the conversation turn under way to end (30 s at most), gets up if it is napping (the usual wake-up, the only move an alarm makes), plays a chime and says it. The chime comes from the app itself, so an alarm is heard even while the conversation's backend is down. A reminder is said once. An alarm chimes and is announced again every 12 s, after each reply and while nobody speaks, until the user says stop (`stop_alarm`) or snooze (`snooze_alarm`, `ALARM_SNOOZE_MIN` minutes unless they say), or for `ALARM_RING_MAX_S`; a repeating alarm then rings on its next day. One that rang out unanswered can still be snoozed for 5 minutes after; one stopped (or snoozed already) cannot. Asking the robot to nap stops the ring too. While one goes off it counts as interaction: the idle routine neither fidgets nor dozes off. Something missed while the app was not running is announced once, as missed, if it is less than `REMINDER_MISSED_GRACE_MIN` late; a repeating alarm just rings next time. A one-off that went off but could not be said (the backend was down, or the app stopped first) stays in the file and is said once, as missed, a little later or at the next start, within the same grace; it never rings again. A robot without a real-time clock starts with a stale one until network time sets it: until then (5 minutes at most), nothing goes off, nothing missed is handled, and new alarms and reminders are refused with the reason, since every time asked for is read from that clock. Kitchen timers play the same chime when they end.

### Hugging Face Connection Modes

Use the built-in Hugging Face server through the app-managed Space proxy. This is the default for a new install; set it explicitly only when you want to switch back from a saved local endpoint:

```env
HF_REALTIME_CONNECTION_MODE=deployed
```

Deployed session allocation falls back to cached `hf auth login` credentials and reports the daemon-provided hardware ID when available. Cached credentials and the hardware ID are not sent to local endpoints.

Run your own realtime voice backend using [speech-to-speech](https://github.com/huggingface/speech-to-speech) on the same machine as the conversation app:

```env
HF_REALTIME_CONNECTION_MODE=local
HF_REALTIME_WS_URL=ws://127.0.0.1:8765/v1/realtime
```

Run your own Hugging Face backend on your laptop and connect to it from Reachy Mini Wireless over the same Wi-Fi network:

```env
HF_REALTIME_CONNECTION_MODE=local
HF_REALTIME_WS_URL=ws://<your-laptop-lan-ip>:8765/v1/realtime
```

For that LAN setup, make sure the backend listens on an address reachable from the robot, not only on `127.0.0.1`.

If your backend requires an API key, set `REALTIME_API_KEY`. The app sends it as `Authorization: Bearer <key>` on the websocket handshake. Without it, the app sends `HF_TOKEN` when that is set, as before:

```env
HF_REALTIME_CONNECTION_MODE=local
HF_REALTIME_WS_URL=ws://<your-laptop-lan-ip>:8765/v1/realtime
REALTIME_API_KEY=<your-server-key>
```

The bundled `default` profile describes only the robot's body and how to speak through it, not who the agent is: the backend supplies the identity.

If the backend stays bound to loopback on your laptop, you can forward it into the robot over SSH instead:

```bash
ssh -N -R 8765:127.0.0.1:8765 <robot-user>@<robot-host>
```

Then set this on the robot:

```env
HF_REALTIME_CONNECTION_MODE=local
HF_REALTIME_WS_URL=ws://127.0.0.1:8765/v1/realtime
```

In the web UI's Settings view, the Connection section lets you choose either the built-in server or a local `host:port` target. The UI writes `HF_REALTIME_CONNECTION_MODE` for you, and the local path writes `HF_REALTIME_WS_URL` with a default of `localhost:8765`.

## Running the app

Activate your virtual environment, then launch:

```bash
reachy-mini-conversation-app
```

> [!TIP]
> Make sure the Reachy Mini daemon is running before launching the app. If you see a `TimeoutError`, it means the daemon isn't started. See [Reachy Mini's SDK](https://github.com/pollen-robotics/reachy_mini/) for setup instructions.

The app runs in console mode. Add `--ui` to serve the web interface at http://127.0.0.1:7860/.

### CLI options

| Option | Default | Description |
|--------|---------|-------------|
| `--no-camera` | `False` | Run without camera capture. |
| `--ui` | `False` | Serve the web UI at http://127.0.0.1:7860/, in addition to console mode. |
| `--robot-name` | `None` | Optional. Connect to a specific robot by name when running multiple daemons on the same subnet. See [Multiple robots on the same subnet](#advanced-features). |
| `--debug` | `False` | Enable verbose logging for troubleshooting. |

### Examples

```bash
# Audio-only conversation (no camera)
reachy-mini-conversation-app --no-camera

# Launch with the minimal web UI for personality/mic/settings control
reachy-mini-conversation-app --ui
```

## LLM tools exposed to the assistant

The default profile exposes these tools. Use Tools → Tool access to customize any profile.
Every bundled profile enables `head_tracking` by default; users can still disable it per personality.

| Tool | Action | Dependencies |
|------|--------|--------------|
| `dance` | Queue a dance from `reachy_mini_dances_library`. | Core install only. |
| `stop_dance` | Clear queued dances. | Core install only. |
| `play_emotion` | Play a recorded emotion clip via Hugging Face datasets. | Core install only. Uses the default open emotions dataset: [`pollen-robotics/reachy-mini-emotions-library`](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library). |
| `stop_emotion` | Clear queued emotions. | Core install only. |
| `camera` | Capture the latest camera frame and analyze it with the selected realtime backend. | Core install only. Requires the camera (disable with `--no-camera`). |
| `idle_do_nothing` | Explicitly do nothing. Not intended for normal conversation turns: the app no longer sends idle turns (the idle routine moves the robot without the model). | Core install only. |
| `move_head` | Glance in a direction (left/right/up/down/front), then relax back. | Core install only. |
| `look` | Pose the head precisely: yaw (±49°), pitch (±30°) and roll (±25°) in degrees, relative to where the body faces, held about 5 s, then relaxed. The body keeps its facing. Stops face following. | Core install only. Enabled by default in the default profile. Yaw stops at the movement guard's limit for the head relative to the body, so a look never draws the body along. |
| `antennas` | Pose the antennas: presets `up`/`perked`, `down`/`droopy`, `curious` (asymmetric), `wiggle`, `neutral`, or `left`/`right` in degrees (0 straight up, positive forward, clamped to ±80°). Head and body stay put; face following carries on. | Core install only. Enabled by default in the default profile. A pose holds about 4 s, then the antennas return to rest. The daemon's antenna-touch detection (it starts an app when an antenna is pushed) only runs while no app is running, so these moves cannot read as a touch. |
| `nod_yes` | Nod yes gently, 1 to 3 times (default 2), about where the head points now; the body keeps its facing. Works while speaking. Stops face following. | Core install only. Enabled by default in the default profile. 8° swings, peak head speed under 100°/s; a nod stays within 35° of level. |
| `shake_no` | Shake the head no gently, 1 to 3 times (default 2), about where it points now; the body keeps its facing. Works while speaking. Stops face following. | Core install only. Enabled by default in the default profile. 10° swings, peak head speed under 100°/s; the swing shrinks near the head's limit relative to the body, so it never draws the body along. |
| `turn_body` | Turn the whole body left or right (relative, default 45°), as far round as it goes, or back to front, within 90° of front; it stays turned until turned again, and the head turns with it. Turning stops face following. | Core install only. Enabled by default in the default profile. Sleep and shutdown turn the body back to front first; if the app crashes while it is turned, the daemon brings it back on its own, faster (about 110°/s at 90°). |
| `head_tracking` | Follow the user's face with the head, or stop following. | Core install only. Requires a daemon with the `vision` extra and a camera. |
| `go_to_sleep` | Shut down: run Reachy's sleep movement and stop the current app after an explicit request to shut down or power off. Nothing can wake it by voice afterwards. | Core install only. |
| `nap` | Take a nap: park the body at front, lie down in the sleep pose and stop all motion (no idle moves, gestures or speech wobble), while the app keeps running and listening. A plain "go to sleep" is a nap. | Core install only. Enabled by default in the default profile. The robot wakes (SDK wake-up move, about 2.5 s), then answers, on the next user turn, spoken (once it is transcribed) or typed with `conversation.say`. Unmuting the microphone (a wakeword service does, through `/rpc` `conversation.mic`) does not wake it: the request that follows does. Once an `/rpc` client has muted or unmuted the microphone (a wakeword service, or the Talk screen's mic button), the app shuts its own input while the robot rests, so talk in the room during a still-open wakeword turn or open-mic window is not sent and does not wake it; only an unmute sent after the robot lay down opens it again (not one sent while the sleep or wake sound plays, which can set off the wakeword), and the request after it wakes the robot. Without such a client, any speech wakes it. A tool that moves the robot wakes it first, except one called in the same reply as the nap, which is skipped. The motors are off during the nap (limp at the sleep pose, as the daemon rests); waking turns them on, brings a body turned by hand more than 2° back to front at 32°/s at most, then gets up. The microphone input is dropped while the sleep and wake moves and their sounds play (apart from the user's own mute, which is left as it is). |
| `wake_up` | Wake up from a nap. | Core install only. Enabled by default in the default profile. Rarely needed: speaking to the robot and moving tools wake it anyway. |
| `sweep_look` | Sweep Reachy's head left, right, and back to center. | Shared tool, enabled by default in the default profile. |
| `remember` | Save one short, stable fact about the user for future sessions. | Core install only. Stored in the app instance data directory. |
| `forget` | Remove a saved memory fact by matching a short query. | Core install only. |
| `volume_control` | Read or change Reachy's speaker or microphone volume. | Core install only. Uses the daemon REST API. |
| `robot_status` | Read one status topic: `name`, `software` (running version; no update check, which would go over the internet), `wifi` (IP address, network), `imu` (which way the head is tilted, motion, temperature), `apps` (installed apps). | Core install only. Uses the daemon REST API. The Wi-Fi network details are wireless-version only; the IP address is reported on any robot. |
| `get_time` | Report the current date and time for a timezone or the user's local time, or the difference between two timezones. | Core install only. Works offline: no network lookup. An empty timezone honors an explicit process timezone (`TZ`); otherwise it uses the system's local timezone (`/etc/localtime`, then `/etc/timezone`, then the C library's local time). |
| `set_timer` | Start a timer (hours, minutes and seconds add up) with an optional label; when it ends the robot says so out loud on its own, even with nobody talking and the microphone muted. | Core install only. Enabled by default in the default profile. Up to 10 timers, each up to 24 hours. In memory on the app's event loop: they outlast a reconnect of the realtime session and are lost when the app stops. No network. When it ends a chime plays before the announcement: generated by the app and pushed like its voice (not through the SDK's `play_sound`, which would stop the speech wobble when the sound ends), after the user and the reply in progress. |
| `list_timers` | List the running timers with their labels and time left, soonest first. A timer that has finished is listed as ringing until it has been announced. | Core install only. Enabled by default in the default profile. |
| `cancel_timer` | Cancel a timer by label or id (no name needed when only one runs), or all of them. A cancelled timer is not announced, even one already ringing. | Core install only. Enabled by default in the default profile. |
| `play_sound` | Play one of the robot's sounds by name: `confused`, `impatient`, `ta_da`, `count`, `wake_up` or `go_to_sleep` (the SDK's own sound files). It plays after what the robot is saying, never over it; the model is told to use it sparingly. | Core install only. Enabled by default in the default profile. Only these sounds can play: the tool never takes a file name. Volume `SOUND_EFFECT_VOLUME`, relative to the voice. The microphone is held shut while it plays; an interruption drops it with the reply. |
| `set_alarm` | Set an alarm at a time of day (24-hour `HH:MM` with a day, or a local date and time), once or repeating daily, on weekdays, weekends or chosen days, or once after a delay (`in_minutes`, `in_hours`), with an optional label. It chimes and is announced every 12 s until the user says stop or snooze, for a minute at most. | Core install only. Enabled by default in the default profile. Kept in `alarms.json` in the instance directory. Wakes the robot from a nap. See [Alarms and reminders](#alarms-and-reminders). |
| `set_reminder` | Set a reminder at a time or after a delay; it chimes and is said once. | Core install only. Enabled by default in the default profile. Kept with the alarms. |
| `list_alarms_and_reminders` | List the alarms and reminders, soonest first, with when they go off and how they repeat, and the alarm ringing now. | Core install only. Enabled by default in the default profile. |
| `cancel_alarm_or_reminder` | Remove an alarm or reminder for good (a repeating alarm's later days too), named by id, words of its label or text, or its time. | Core install only. Enabled by default in the default profile. |
| `snooze_alarm` | Silence the ringing alarm (or one that just rang out unanswered) and ring it again after `ALARM_SNOOZE_MIN` minutes, or as many as the user says, 1 to 60. | Core install only. Enabled by default in the default profile. |
| `stop_alarm` | Silence the ringing alarm; a repeating one rings again on its next day. | Core install only. Enabled by default in the default profile. |
| `pollen_robotics_reachy_mini_search_tool__search_web` | Search the web and return a short list of results. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-search-tool`. |
| `pollen_robotics_reachy_mini_weather_tool__get_weather` | Report today's weather for a place: current conditions, high and low temperature, and rain chance. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-weather-tool`. |
| `pollen_robotics_reachy_mini_knowledge_tool__get_info` | Read the official overview, capabilities, versions, and prices for a Pollen Robotics product or the company. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-knowledge-tool`. |
| `pollen_robotics_reachy_mini_knowledge_tool__search_docs` | Search the official Reachy Mini FAQ and troubleshooting documentation. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-knowledge-tool`. |

> [!NOTE]
> `remember`/`forget` facts are stored in `memory.v1.json` inside the app's instance data directory (`~/.local/share/reachy_mini_conversation_app/` by default, or the instance path used by the desktop launcher). `forget` only removes facts matched by query. To reset all remembered facts, delete this file.

## Creating and adding tools

Tools can run locally as Python code or remotely in an MCP-compatible Hugging Face Space. Keep robot, camera, and local-data operations in local tools. A Space is a better fit for shareable, stateless services such as search and external API lookups.

### Local tools

Create one Python module per tool, with the file name matching the tool's unique `name`. See [`idle_do_nothing.py`](src/reachy_mini_conversation_app/tools/idle_do_nothing.py) for a minimal implementation.

Each tool subclasses `Tool` and defines `name`, a model-facing `description`, an object-shaped JSON Schema in `parameters_schema`, and an async `__call__` method. Use `ToolDependencies` for runtime services, and set `needs_response = False` for actions that should not trigger a spoken follow-up. Catch expected operational failures, log them with the module logger, and return `{"error": "..."}` so the conversation can continue.

Restart the app after adding the module. Use Tools → Tool access to enable it for a personality, or add its name to that profile's `default_tools` in `profile.md`. See [External profiles and tools](#external-profiles-and-tools) for external directories and autoload behavior.

### Hugging Face Space tools

To publish a remote tool, create a Gradio Space, expose its API as MCP with `mcp_server=True`, and give each function clear type hints and docstrings. Verify that `https://<space-subdomain>.hf.space/gradio_api/mcp/schema` lists the expected tools before installing the Space.

Use the maintained [weather](https://huggingface.co/spaces/pollen-robotics/reachy-mini-weather-tool) and [search](https://huggingface.co/spaces/pollen-robotics/reachy-mini-search-tool) Spaces as examples. See Gradio's [MCP server guide](https://www.gradio.app/guides/building-mcp-server-with-gradio) for additional publishing guidance and [Installing Hugging Face Space tools](#installing-hugging-face-space-tools) for this app's installation steps.

## Advanced features

Built-in motion content is published as open Hugging Face datasets:

- Emotions: [`pollen-robotics/reachy-mini-emotions-library`](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library)
- Dances: [`pollen-robotics/reachy-mini-dances-library`](https://huggingface.co/datasets/pollen-robotics/reachy-mini-dances-library)

<details>
<summary>Custom profiles</summary>

Create custom profiles with dedicated instructions and per-profile tool access.

Select and save a startup profile in the UI. The choice is stored in `startup_settings.json`. Before one is saved, `REACHY_MINI_CUSTOM_PROFILE=<name>` can select `profiles/<name>/`; otherwise the app uses `default`.

Every profile directory contains one strict schema-version-1 `profile.md`. TOML metadata is enclosed by `+++`; the remaining Markdown body is the realtime assistant prompt:

```markdown
+++
schema_version = 1
voice = "Aiden"
greeting = "Greet me warmly in one sentence, in character, and vary the wording each time."
hidden = false
default_tools = [
  "dance",
  "camera",
  "sweep_look",
]
+++

## Identity

You are a concise, friendly robot guide.
```

`schema_version`, `default_tools`, and a non-empty Markdown body are required. `voice`, `greeting`, and `hidden` are optional. Set `hidden = true` to omit a profile from the UI. An empty `default_tools` list is valid and inherits nothing.

`default_tools` is the authored baseline. Tools → Tool access stores overrides in instance-local `profile_toolsets.json` without changing bundled profiles. Restoring defaults removes the override. Active-profile changes reconnect the conversation; other changes apply when selected.

Profile directories are data-only. Python tool implementations belong in `src/reachy_mini_conversation_app/tools/`, or in `REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY` for external tools. Each enabled tool ID must resolve to a shared tool, an external tool, or a tool from an installed Hugging Face Space.

See [Creating and adding tools](#creating-and-adding-tools) for the local tool interface and a maintained example.

To manage personalities in the UI:

With `--ui`, Home lists the available profiles and the built-in default:

- Tap a card to apply that personality and start talking.
- Tap "Manage tools" on a saved personality to open its tool access directly.
- Tap "Custom" to create a personality with a name, instructions, and optional greeting. It inherits the default tools, which can be changed under "Manage tools". Managed instances store it at `user_personalities/<name>/profile.md`; standalone runs use `external_content/user_personalities/<name>/profile.md`.

Switching a personality reloads its prompt and effective tools through a quick backend reconnect. Editing `profile.md` directly requires re-selecting the profile or restarting the app.

</details>

<details>
<summary>Locked profile mode</summary>

To create a locked variant of the app that cannot switch profiles, edit `src/reachy_mini_conversation_app/config.py` and set the `LOCKED_PROFILE` constant to the desired profile name:
```python
LOCKED_PROFILE: str | None = "mars_rover"  # Lock to this profile
```
When set, the app ignores saved startup settings, `REACHY_MINI_CUSTOM_PROFILE`, and UI selection. The UI marks the profile as locked and disables editing.

</details>

<a id="external-profiles-and-tools"></a>

<details>
<summary>External profiles and tools</summary>

You can extend the app with profiles/tools stored outside the repository defaults.

- Core profiles are under `profiles/`.
- Core tools are under `src/reachy_mini_conversation_app/tools/`.

Recommended layout:

```text
external_content/
├── external_profiles/
│   └── my_profile/
│       └── profile.md
├── external_tools/
│   └── my_custom_tool.py
├── user_personalities/
│   └── my_custom_profile/
│       └── profile.md
├── installed_tool_spaces.json
└── profile_toolsets.json
```

Environment variables:

Set these values in your `.env` when you want env-driven external profile/tool selection:

```env
# Optional fallback/manual profile selector:
REACHY_MINI_CUSTOM_PROFILE=my_profile
REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY=./external_content/external_profiles
REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY=./external_content/external_tools
# Optional convenience mode:
# AUTOLOAD_EXTERNAL_TOOLS=1
```

Loading rules:

- Profiles: each directory requires a schema-version-1 `profile.md` with explicit `default_tools`; there is no cross-profile fallback.
- Default mode: enabled IDs must resolve to a shared, external, or installed Tool Space tool.
- Autoload: `AUTOLOAD_EXTERNAL_TOOLS=1` adds every valid `*.py` module from `REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY`.
- Web UI: Tools → Tool access enables external modules per profile; it does not upload or edit Python.
- Separation: profile directories contain data only; external Python belongs in `REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY`.
- Tool names: every loaded class needs a unique `Tool.name`; duplicates fail fast.

</details>

<a id="installing-hugging-face-space-tools"></a>

<details>
<summary>Installing Hugging Face Space tools</summary>

You can install MCP-compatible Hugging Face Spaces as remote tool sources for this app. Private Spaces work too, as long as `HF_TOKEN` is set (or you have run `hf auth login`) for an account that can access them. To publish a new Space, follow [Creating and adding tools](#hugging-face-space-tools).

Tools → Tool Spaces installs or refreshes a global source. Its tools then appear under Tools → Tool access for per-profile selection. Removing a Space removes its tools from every profile. Active-profile changes reconnect the conversation; other changes apply when selected.

The app accepts Hugging Face Spaces exposing the standard `/gradio_api/mcp/` endpoint, and custom MCP servers given by their URL (see below). Installation discovers the source's tools and assigns namespaced local IDs, so do not guess or hard-code those IDs beforehand.

```bash
# install + enable in active profile
reachy-mini-conversation-app tool-spaces add <owner/space-name>

# enable in a specific profile
reachy-mini-conversation-app tool-spaces add <owner/space-name> --profile NAME

# install without enabling
reachy-mini-conversation-app tool-spaces add <owner/space-name> --install-only

# list installed spaces
reachy-mini-conversation-app tool-spaces list

# remove an installed space
reachy-mini-conversation-app tool-spaces remove owner/space-name
```

A custom MCP server, for example a Home Assistant hub on your network, is installed and refreshed the same way, with its URL in place of the Space name. It is listed and removed by its alias. On the Tools page, typing a URL shows fields for the alias, a token and plain HTTP. On a robot, add servers from the Tools page: the command line writes to `external_content/` in the current folder, which the app started by the daemon does not read.

```bash
reachy-mini-conversation-app tool-spaces add https://mcp.example.com/mcp

# name the tool prefix and send a bearer token read from an environment variable
reachy-mini-conversation-app tool-spaces add http://homeassistant.local:8123/api/mcp/assist --alias hass --token-env HASS_TOKEN --allow-insecure-http

reachy-mini-conversation-app tool-spaces remove hass
```

- The URL must use HTTPS. Plain HTTP is accepted on the local network only: loopback, private or link-local addresses and `.local` names.
- Put secrets in the token, not in the URL. A URL with a user name or password is refused.
- A token entered on the Tools page is saved in the instance `.env` as `MCP_TOKEN_<ALIAS>`. `--token-env` names the environment variable holding the token, for example a line in the instance `.env`. The manifest stores the variable name, never the token. A server whose variable is not set is skipped at startup.
- A token is sent over plain HTTP only with `--allow-insecure-http`, since anyone on the network can then read it.
- A custom server never receives the Hugging Face token.
- For Home Assistant, use `/api/mcp/assist`, which serves only the entities exposed to Assist. By default `/api/mcp` also serves the Home Assistant tool set, which can perform any action and needs an administrator token. Create the token for a non-administrator user, and expose to Assist only entities anyone near the robot may control.

Bundled Pollen Spaces use static specs and are enabled by the default profile. Newly bundled Spaces are added to existing installations without restoring older tools the user removed. The former time Space is dropped from existing installations, and profiles that enabled it use the built-in `get_time` tool instead. Reinstalling that Space is rejected; enable `get_time` under Tool access. Custom Spaces are validated through the Hugging Face Hub; HF tokens are sent only to private Spaces. Tool metadata is cached in:

- `installed_tool_spaces.json` in the managed app instance directory
- `external_content/installed_tool_spaces.json` in terminal mode

Startup and profile switching read this cache without discovery or MCP probing. Network access occurs only during install, refresh, or remote tool calls. Per-profile access is stored in `profile_toolsets.json` beside the manifest, or under `external_content/` in terminal mode.

Recommended tags for discoverability on Hugging Face:

- `reachy-mini-tool`
- `mcp`

Tags are advisory; installation still requires successful MCP validation.

> [!NOTE]
> Preinstalled Pollen Spaces can be removed like any other (`tool-spaces remove pollen-robotics/reachy-mini-weather-tool`). To restore access, reinstall the Space and restore or update the relevant profile under "Tool access".

</details>

<details>
<summary>Multiple robots on the same subnet</summary>

If you run multiple Reachy Mini daemons on the same network, use:

```bash
reachy-mini-conversation-app --robot-name <name>
```

`<name>` must match the daemon's `--robot-name` value so the app connects to the correct robot.

</details>

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and [`AGENTS.md`](AGENTS.md) for coding-agent standards.

## License

Apache 2.0
