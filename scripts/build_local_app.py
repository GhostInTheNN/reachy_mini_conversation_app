"""Build this fork as its own app, ``reachy_mini_local``, next to the upstream conversation app.

The source tree keeps upstream naming so rebases onto new upstream tags stay
clean. This script is the only place the rename lives: it copies the tree to a
build directory, renames the package there and builds a wheel from the copy.

The rename reuses the Reachy Mini SDK's own fork tooling
(``reachy_mini.apps.fork_conversation``), so the ``reachy-mini`` package must be
importable from the Python running this script. Use ``reachy-mini`` 1.15.0 or
later: older releases rewrite pyproject.toml through ``toml``, which still
builds but drops its comments and layout (the script warns).

The build refuses a dirty working tree unless ``--allow-dirty`` is passed, and
stamps the built pyproject with ``<upstream version>+local.g<short sha>``
(``.dirty`` appended for a dirty build), so every wheel names its commit.

The build directory is only ever deleted when it holds the marker file a
previous run wrote (``.local-app-build``); otherwise it must be missing or
empty. Always refused: the repository and its parents, the home directory and
its parents, anything under ``src/``, and a directory inside the repository
that git does not ignore or that holds tracked files.

Each wheel build removes older ``reachy_mini_local-*.whl`` files from the dist
directory, so it only ever holds the wheel printed after ``Wheel:``.

Usage::

    python scripts/build_local_app.py                 # build tree + wheel
    python scripts/build_local_app.py --no-wheel      # build tree only (e.g. to run the tests on it)
    python scripts/build_local_app.py --build-dir /tmp/local-app --dist-dir /tmp/wheels
    python scripts/build_local_app.py --allow-dirty   # build uncommitted changes (version gets .dirty)
"""

import os
import re
import sys
import shutil
import tomllib
import argparse
import tempfile
import subprocess
import importlib.util
import importlib.metadata
from pathlib import Path


APP_NAME = "reachy_mini_local"
DATA_PACKAGE = "reachy_mini_local_data"
INSTANCE_DIRNAME = "local"
DISPLAY_TITLE = "Reachy Mini Local"

UPSTREAM_PACKAGE = "reachy_mini_conversation_app"
UPSTREAM_DATA_PACKAGE = "reachy_talk_data"
UPSTREAM_INSTANCE_DIRNAME = "conversation_app"

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_MARKER = ".local-app-build"
# The first SDK release whose _update_pyproject edits the text in place instead of re-serialising it.
MIN_SDK_VERSION = (1, 15, 0)


class BuildError(RuntimeError):
    """The build cannot go on: the upstream tree moved, a tool is missing or a check failed."""


def _run(command: list[str], cwd: Path, capture: bool = False) -> str:
    """Run a command, turning a missing tool or a failure into a BuildError."""
    try:
        result = subprocess.run(command, cwd=cwd, check=True, capture_output=capture)
    except FileNotFoundError as exc:
        raise BuildError(f"{command[0]} not found; install it or put it on PATH") from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode("utf-8", "replace").strip() if capture and exc.stderr else ""
        raise BuildError(
            f"{' '.join(command[:3])} failed (exit {exc.returncode}){': ' + detail if detail else ''}"
        ) from exc
    return result.stdout.decode("utf-8") if capture else ""


def _git(repo: Path, *args: str) -> str:
    """Return the output of a git command run in ``repo``."""
    return _run(["git", *args], cwd=repo, capture=True)


def _same_path(first: Path, second: Path) -> bool:
    """Tell whether two resolved paths name the same file, also on case-insensitive filesystems."""
    if first.exists() and second.exists():
        return os.path.samefile(first, second)
    return os.path.normcase(first) == os.path.normcase(second)


def _relative_within(path: Path, ancestor: Path) -> Path | None:
    """Return ``path`` relative to ``ancestor`` when it is ``ancestor`` or inside it, else None."""
    for candidate in (path, *path.parents):
        if _same_path(candidate, ancestor):
            return path.relative_to(candidate)
    return None


def _git_ignores(repo: Path, relative_dir: Path) -> bool:
    """Tell whether git ignores the directory ``relative_dir`` of ``repo`` (it need not exist yet)."""
    command = ["git", "check-ignore", "-q", "--", f"{relative_dir.as_posix()}/"]
    try:
        result = subprocess.run(command, cwd=repo, capture_output=True)
    except FileNotFoundError as exc:
        raise BuildError("git not found; install it or put it on PATH") from exc
    if result.returncode not in (0, 1):
        raise BuildError(f"git check-ignore failed (exit {result.returncode}): {result.stderr.decode().strip()}")
    return result.returncode == 0


def check_build_dir(target: Path, repo_root: Path = REPO_ROOT, home: Path | None = None) -> bool:
    """Refuse a build directory this script must not delete; return True when it holds an earlier build.

    Always refused: the repository and its parents, the home directory and its parents, anything under
    ``src/``, and a directory inside the repository that git does not ignore or that holds tracked files
    (its files would be copied into the build and make the tree dirty). An existing directory must be
    empty or carry the marker a previous run wrote, so a mistyped ``--build-dir`` never wipes unrelated
    files. Paths are compared as files, not text, so case-insensitive filesystems are covered too.
    """
    target = target.resolve()
    repo_root = repo_root.resolve()
    home = (home if home is not None else Path.home()).resolve()
    if _relative_within(repo_root, target) is not None:
        raise BuildError(f"--build-dir {target} is the repository or one of its parents")
    if _relative_within(home, target) is not None:
        raise BuildError(f"--build-dir {target} is the home directory or one of its parents")
    if _relative_within(target, repo_root / "src") is not None:
        raise BuildError("--build-dir must not be inside src/")
    inside_repo = _relative_within(target, repo_root)
    if inside_repo is not None:
        if _git(repo_root, "ls-files", "--", inside_repo.as_posix()).strip():
            raise BuildError(f"--build-dir {target} holds files tracked by git")
        if not _git_ignores(repo_root, inside_repo):
            raise BuildError(
                f"--build-dir {target} is inside the repository but not ignored by git; "
                "use a directory under build/ or outside the repository"
            )
    if not target.exists():
        return False
    if not target.is_dir():
        raise BuildError(f"--build-dir {target} exists and is not a directory")
    if (target / BUILD_MARKER).is_file():
        return True
    if any(target.iterdir()):
        raise BuildError(
            f"--build-dir {target} is not empty and holds no {BUILD_MARKER} marker; pick another directory"
        )
    return False


def prepare_build_dir(target: Path) -> None:
    """Empty ``target`` (only after check_build_dir allowed it) and mark it as this script's."""
    if check_build_dir(target):
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    (target / BUILD_MARKER).write_text(
        "Written by scripts/build_local_app.py; this directory is rebuilt on every run.\n"
    )


def source_version_suffix(repo: Path, allow_dirty: bool) -> str:
    """Return the PEP 440 local version label for the source tree: ``local.g<short sha>`` plus ``.dirty``.

    The ``g`` prefix (as setuptools-scm uses) keeps a digits-only sha from being normalised as a number.
    """
    toplevel = Path(_git(repo, "rev-parse", "--show-toplevel").strip()).resolve()
    if not _same_path(toplevel, repo.resolve()):
        raise BuildError(f"{repo} is not the top of its git checkout ({toplevel} is)")
    sha = _git(repo, "rev-parse", "--short", "HEAD").strip()
    dirty = bool(_git(repo, "status", "--porcelain", "--untracked-files=normal").strip())
    if dirty and not allow_dirty:
        raise BuildError("the working tree has uncommitted changes; commit them or pass --allow-dirty")
    return f"local.g{sha}" + (".dirty" if dirty else "")


def stamp_version(tree: Path, local_label: str) -> str:
    """Append the local version label to the built tree's project version and return the new version."""
    pyproject = tree / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {})
    upstream_version = project.get("version")
    if "version" in project.get("dynamic", []) or not isinstance(upstream_version, str):
        raise BuildError("pyproject.toml: no static [project] version to stamp")
    if "+" in upstream_version:
        raise BuildError(f"pyproject.toml: version {upstream_version!r} already has a local label")
    version = f"{upstream_version}+{local_label}"
    content = pyproject.read_text(encoding="utf-8")
    new_content, count = re.subn(
        rf'^(version\s*=\s*)(["\']){re.escape(upstream_version)}\2[ \t]*$',
        lambda m: f"{m[1]}{m[2]}{version}{m[2]}",
        content,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise BuildError(f"pyproject.toml: expected 1 version line, found {count}")
    pyproject.write_text(new_content, encoding="utf-8")
    return version


def check_build_tools(no_wheel: bool) -> None:
    """Fail before any work when the wheel cannot be built."""
    if no_wheel or shutil.which("uv") or importlib.util.find_spec("build"):
        return
    raise BuildError("building the wheel needs uv on PATH or the 'build' package; install one or pass --no-wheel")


def _older_than(version: str, minimum: tuple[int, ...]) -> bool:
    """Tell whether ``version`` sorts before the ``minimum`` final release.

    A pre-release or dev release of the minimum itself (``1.15.0rc1``, ``1.15.0.dev0``) is older; a post
    release or local version of it is not. A version this cannot parse counts as older.
    """
    match = re.match(r"(\d+(?:\.\d+)*)(.*)", version.strip())
    if not match:
        return True
    release = [int(part) for part in match[1].split(".")]
    floor = list(minimum)
    width = max(len(release), len(floor))
    release += [0] * (width - len(release))
    floor += [0] * (width - len(floor))
    if release != floor:
        return release < floor
    return re.match(r"[-_.]?(a|b|c|rc|alpha|beta|pre|preview|dev)", match[2], re.IGNORECASE) is not None


def warn_old_sdk() -> None:
    """Warn when the SDK's _update_pyproject would re-serialise pyproject.toml and drop its comments."""
    try:
        sdk_version = importlib.metadata.version("reachy-mini")
    except importlib.metadata.PackageNotFoundError:
        return  # rename_package reports the missing SDK
    if _older_than(sdk_version, MIN_SDK_VERSION):
        minimum = ".".join(map(str, MIN_SDK_VERSION))
        print(
            f"build_local_app: warning: reachy-mini {sdk_version} is older than {minimum}; "
            "the built pyproject.toml loses its comments and layout",
            file=sys.stderr,
        )


def _replace_once(path: Path, old: str, new: str) -> None:
    """Replace exactly one occurrence of ``old``, or fail loudly when upstream has moved it."""
    content = path.read_text(encoding="utf-8")
    count = content.count(old)
    if count != 1:
        raise BuildError(f"{path.name}: expected 1 occurrence of {old!r}, found {count}")
    path.write_text(content.replace(old, new), encoding="utf-8")


def copy_tree(source: Path, target: Path) -> None:
    """Copy the files git knows about (tracked or untracked but not ignored) into ``target``.

    Using git's view keeps local .env files, venvs and build output out of the copy.
    """
    listing = _git(source, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for relative in filter(None, listing.split("\0")):
        source_file = source / relative
        if not source_file.is_file():  # deleted in the working tree but still in the index
            continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, destination)


def rename_package(tree: Path) -> None:
    """Rename the Python package, its entry points and the console script with the SDK's fork helpers."""
    try:
        from rich.console import Console

        from reachy_mini.apps.fork_conversation import _rename_package, _update_pyproject
    except ImportError as exc:
        raise BuildError(f"the reachy-mini SDK is needed to rename the package ({exc})") from exc

    console = Console(stderr=True)
    try:
        # Renames src/<pkg>, rewrites imports in src and tests, and the app class to ReachyMiniLocal.
        _rename_package(console, tree, APP_NAME)
        # Project name, console script reachy-mini-local and the reachy_mini_apps entry point.
        _update_pyproject(console, tree, APP_NAME)
    except SystemExit as exc:  # the SDK helpers exit() on an unexpected tree
        raise BuildError("the SDK's fork helpers rejected the tree (see the message above)") from exc


def rename_data_package(tree: Path) -> None:
    """Give the profiles data package its own name: two wheels must not own the same top-level package."""
    (tree / "src" / UPSTREAM_DATA_PACKAGE).rename(tree / "src" / DATA_PACKAGE)
    _replace_once(
        tree / "setup.py", f'TARGET_PACKAGE = "{UPSTREAM_DATA_PACKAGE}"', f'TARGET_PACKAGE = "{DATA_PACKAGE}"'
    )
    _replace_once(tree / "pyproject.toml", f"\n{UPSTREAM_DATA_PACKAGE} = [", f"\n{DATA_PACKAGE} = [")
    _replace_once(
        tree / "src" / APP_NAME / "config.py", f'files("{UPSTREAM_DATA_PACKAGE}")', f'files("{DATA_PACKAGE}")'
    )


def rename_instance_dir(tree: Path) -> None:
    """Give the app its own instance directory, so its .env, settings, memory and profiles are separate."""
    _replace_once(
        tree / "src" / APP_NAME / "config.py",
        f'Path(user_config_dir("reachy_mini")) / "{UPSTREAM_INSTANCE_DIRNAME}"',
        f'Path(user_config_dir("reachy_mini")) / "{INSTANCE_DIRNAME}"',
    )
    # Upstream's test of the default location follows the rename.
    _replace_once(
        tree / "tests" / "test_instance_path.py",
        f'/ "reachy_mini" / "{UPSTREAM_INSTANCE_DIRNAME}"',
        f'/ "reachy_mini" / "{INSTANCE_DIRNAME}"',
    )
    _replace_once(
        tree / ".env.example",
        f"Defaults to a {UPSTREAM_INSTANCE_DIRNAME} folder",
        f"Defaults to a {INSTANCE_DIRNAME} folder",
    )


def retitle_readme(tree: Path) -> None:
    """Rename the app in the README front matter, which also becomes the wheel's long description."""
    readme = tree / "README.md"
    content = readme.read_text(encoding="utf-8")
    new_content, count = re.subn(r"\A(---\n(?:.*\n)*?)title: .*\n", rf"\1title: {DISPLAY_TITLE}\n", content)
    if count != 1:
        raise BuildError("README.md: no 'title:' in the front matter")
    readme.write_text(new_content, encoding="utf-8")


def check_no_upstream_names(tree: Path) -> None:
    """Fail when an import of the upstream package survived the rename."""
    leftovers = [
        str(path.relative_to(tree))
        for directory in (tree / "src", tree / "tests")
        for path in directory.rglob("*.py")
        if re.search(rf"\b{UPSTREAM_PACKAGE}\b|\b{UPSTREAM_DATA_PACKAGE}\b", path.read_text(encoding="utf-8"))
    ]
    if leftovers:
        raise BuildError(f"upstream package names left in: {', '.join(sorted(leftovers))}")


def index_tree(tree: Path) -> None:
    """Make the renamed tree a git repository with every file staged; upstream's packaging tests list files with git."""
    _git(tree, "init", "-q")
    # Keep this script's marker out of the index (and so out of upstream's packaging tests).
    exclude = tree / ".git" / "info" / "exclude"
    exclude.parent.mkdir(exist_ok=True)
    with exclude.open("a", encoding="utf-8") as stream:
        stream.write(f"/{BUILD_MARKER}\n")
    _git(tree, "add", "-A")


def build_wheel(tree: Path, dist_dir: Path) -> Path:
    """Build a wheel from the renamed tree with uv when available, else with ``python -m build``.

    The wheel is built into an empty scratch directory and then moved into ``dist_dir``, so the path
    returned is exactly the wheel this run built. Older ``reachy_mini_local-*.whl`` files in ``dist_dir``
    are removed first (nothing else there is touched), so a glob over it can only match this wheel.
    """
    dist_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dist_dir, prefix=".build-") as scratch:
        uv = shutil.which("uv")
        if uv:
            command = [uv, "build", "--wheel", "--out-dir", scratch, str(tree)]
        else:
            command = [sys.executable, "-m", "build", "--wheel", "--outdir", scratch, str(tree)]
        _run(command, cwd=tree)
        built = list(Path(scratch).glob(f"{APP_NAME}-*.whl"))
        if len(built) != 1:
            raise BuildError(f"expected 1 {APP_NAME} wheel from the build, found {len(built)}")
        for old_wheel in dist_dir.glob(f"{APP_NAME}-*.whl"):
            old_wheel.unlink()
            print(f"Removed older wheel: {old_wheel}")
        wheel = dist_dir / built[0].name
        os.replace(built[0], wheel)
    return wheel


def main(argv: list[str] | None = None) -> int:
    """Build the renamed tree and, unless asked not to, a wheel."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build" / APP_NAME, help="renamed tree")
    parser.add_argument("--dist-dir", type=Path, default=REPO_ROOT / "dist", help="where the wheel goes")
    parser.add_argument("--no-wheel", action="store_true", help="only produce the renamed tree")
    parser.add_argument(
        "--allow-dirty", action="store_true", help="build uncommitted changes; the version gets a .dirty label"
    )
    args = parser.parse_args(argv)

    tree = args.build_dir.resolve()
    try:
        check_build_dir(tree)
        check_build_tools(args.no_wheel)
        local_label = source_version_suffix(REPO_ROOT, args.allow_dirty)
        warn_old_sdk()
        prepare_build_dir(tree)
        copy_tree(REPO_ROOT, tree)
        rename_package(tree)
        rename_data_package(tree)
        rename_instance_dir(tree)
        retitle_readme(tree)
        check_no_upstream_names(tree)
        version = stamp_version(tree, local_label)
        index_tree(tree)
        print(f"Renamed tree: {tree} (version {version})")
        if not args.no_wheel:
            print(f"Wheel: {build_wheel(tree, args.dist_dir.resolve())}")
    except BuildError as exc:
        print(f"build_local_app: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
