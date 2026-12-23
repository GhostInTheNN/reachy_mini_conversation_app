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
the SDK's own fork helpers) and `uv` or `build`. Use `reachy-mini` 1.15.0 or
later: older releases rewrite `pyproject.toml` through `toml`, which still
builds but drops its comments and layout (the script warns).

```bash
python scripts/build_local_app.py                # tree in build/reachy_mini_local, wheel in dist/
python scripts/build_local_app.py --no-wheel     # renamed tree only
python scripts/build_local_app.py --allow-dirty  # include uncommitted changes
```

Every build is traceable: the script refuses a working tree with uncommitted
changes unless `--allow-dirty` is passed, and stamps the built `pyproject.toml`
(only the copy) with a PEP 440 local version, `<upstream version>+local.g<short sha>`,
plus `.dirty` for a dirty build. The `g` (as setuptools-scm uses) keeps a
digits-only sha from being read as a number.

The build directory is rebuilt on every run, so the script guards it: it only
deletes a directory holding the `.local-app-build` marker it wrote itself, and
otherwise requires the directory to be missing or empty. These are always
refused, compared as files rather than spelled-out paths (so `SRC/` is `src/`
on a case-insensitive filesystem):

- the repository and its parents;
- the home directory and its parents;
- anything under `src/`;
- a directory inside the repository that git does not ignore (it would be
  copied into its own build and make every later run dirty), or that holds
  files git tracks. Directories under `build/` are ignored, so they are fine.

A build directory left by an older version of the script has no marker:
delete it by hand once.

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
apps from. Use the exact path the build prints after `Wheel:`, for example:

```bash
uv pip install --python <apps-venv>/bin/python dist/reachy_mini_local-1.3.1+local.g<sha>-py3-none-any.whl
```

Each wheel build removes older `reachy_mini_local-*.whl` files from the dist
directory (and nothing else), so it never holds two builds that an installer
would see as conflicting.

The daemon lists every installed package that declares a `reachy_mini_apps`
entry point.

### Sharing the apps environment with the upstream app

Both apps install into the same environment, so installing or upgrading one
can swap a dependency the other pins (for example `openai`). After every
install or upgrade, check the environment is still consistent:

```bash
uv pip check --python <apps-venv>/bin/python
```

After rebasing onto a new upstream tag, rebuild and reinstall this app, so
its pins match the upstream release installed next to it.

### Side effects of the rename

- The gesture model is cached under the app's own name, so the first start
  downloads it once more instead of reusing the upstream app's copy.
- `REACHY_MINI_INSTANCE_PATH`, when set, overrides the instance directory for
  both apps alike, so they share one `.env`, settings and memory. Leave it
  unset to keep them apart.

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

In local mode the app logs which setting supplied the bearer
(`REALTIME_API_KEY`, `HF_TOKEN` or none) each time it connects, never the value.

## Security notes

- The upstream settings UI (port 7860) has no authentication. Anyone who can
  reach it on the network can change `HF_REALTIME_WS_URL` and so send the
  bearer to a host they control. Only run the app on a network you trust, or
  firewall the port.
- With a `ws://` URL the key crosses the network in clear text. Prefer
  `wss://`, or reach the realtime server through a tunnel.
