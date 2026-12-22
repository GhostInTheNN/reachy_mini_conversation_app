# About this fork

This is a fork of Pollen Robotics'
[Reachy Mini conversation app](https://github.com/pollen-robotics/reachy_mini_conversation_app).
It installs as its own Reachy Mini app, `reachy_mini_local`, next to the
upstream one, and carries a few small, opt-in changes on top of upstream
releases.

## Branch model

- `base` = an upstream release tag plus our commits on top. Each change is
  its own small commit, so a rebase conflicts only where we touch upstream code.
- `dev/*` branches carry work in progress and merge into `base`.
- The source tree keeps upstream naming (`reachy_mini_conversation_app`). The
  rename happens only at build time (see below), so it never appears in the
  rebase diff.

To move to a new upstream release:

```bash
git fetch upstream --tags
git rebase --onto <newtag> <oldtag> base
```

## Building

`scripts/build_local_app.py` copies the tree to a build directory, renames it
there and builds a wheel. It needs the `reachy-mini` SDK importable (it reuses
the SDK's own fork helpers) and `uv` or `build`:

```bash
python scripts/build_local_app.py                # tree in build/reachy_mini_local, wheel in dist/
python scripts/build_local_app.py --no-wheel     # renamed tree only
```

In the copy it:

- renames the package to `reachy_mini_local` (imports in `src/` and `tests/`,
  app class `ReachyMiniLocal`);
- sets the project name, the `reachy-mini-local` console script and the
  `reachy_mini_apps` entry point;
- renames the profile data package to `reachy_mini_local_data`, so the two
  apps' wheels don't own the same top-level package;
- moves the instance directory from `conversation_app` to `local`
  (`~/.config/reachy_mini/local` on Linux), so the app has its own `.env`,
  settings, memory and personalities;
- sets the README front-matter title.

Install the wheel into the Python environment the Reachy Mini daemon launches
apps from, for example:

```bash
uv pip install --python <apps-venv>/bin/python dist/reachy_mini_local-*.whl
```

The daemon lists every installed package that declares a `reachy_mini_apps`
entry point.

The upstream test suite runs on the renamed tree too:

```bash
python scripts/build_local_app.py --no-wheel
cd build/reachy_mini_local && python -m pytest tests
```

## Settings added by this fork

| Variable | Description |
|----------|-------------|
| `REALTIME_API_KEY` | Bearer token for a self-hosted realtime server (`HF_REALTIME_CONNECTION_MODE=local`), sent as `Authorization: Bearer <key>` on the websocket handshake. When unset, the app falls back to `HF_TOKEN` as upstream does. Ignored in deployed mode. Never logged. |

Put it in the instance `.env` (`~/.config/reachy_mini/local/.env` for the
renamed app) or the process environment.
