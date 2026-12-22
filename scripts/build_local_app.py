"""Build this fork as its own app, ``reachy_mini_local``, next to the upstream conversation app.

The source tree keeps upstream naming so rebases onto new upstream tags stay
clean. This script is the only place the rename lives: it copies the tree to a
build directory, renames the package there and builds a wheel from the copy.

The rename reuses the Reachy Mini SDK's own fork tooling
(``reachy_mini.apps.fork_conversation``), so the ``reachy-mini`` package must be
importable from the Python running this script.

Usage::

    python scripts/build_local_app.py                 # build tree + wheel
    python scripts/build_local_app.py --no-wheel      # build tree only (e.g. to run the tests on it)
    python scripts/build_local_app.py --build-dir /tmp/local-app --dist-dir /tmp/wheels
"""

import re
import sys
import shutil
import argparse
import subprocess
from pathlib import Path


APP_NAME = "reachy_mini_local"
DATA_PACKAGE = "reachy_mini_local_data"
INSTANCE_DIRNAME = "local"
DISPLAY_TITLE = "Reachy Mini Local"

UPSTREAM_PACKAGE = "reachy_mini_conversation_app"
UPSTREAM_DATA_PACKAGE = "reachy_talk_data"
UPSTREAM_INSTANCE_DIRNAME = "conversation_app"

REPO_ROOT = Path(__file__).resolve().parents[1]


class BuildError(RuntimeError):
    """The upstream tree no longer looks the way this script expects."""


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
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=source,
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8")
    if target.exists():
        shutil.rmtree(target)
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
    env_example = tree / ".env.example"
    content = env_example.read_text(encoding="utf-8")
    env_example.write_text(
        content.replace(
            f"Defaults to a {UPSTREAM_INSTANCE_DIRNAME} folder", f"Defaults to a {INSTANCE_DIRNAME} folder"
        ),
        encoding="utf-8",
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
    subprocess.run(["git", "init", "-q"], cwd=tree, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tree, check=True)


def build_wheel(tree: Path, dist_dir: Path) -> Path:
    """Build a wheel from the renamed tree with uv when available, else with ``python -m build``."""
    dist_dir.mkdir(parents=True, exist_ok=True)
    before = set(dist_dir.glob(f"{APP_NAME}-*.whl"))
    uv = shutil.which("uv")
    if uv:
        command = [uv, "build", "--wheel", "--out-dir", str(dist_dir), str(tree)]
    else:
        command = [sys.executable, "-m", "build", "--wheel", "--outdir", str(dist_dir), str(tree)]
    subprocess.run(command, check=True)
    built = sorted(set(dist_dir.glob(f"{APP_NAME}-*.whl")) - before) or sorted(dist_dir.glob(f"{APP_NAME}-*.whl"))
    if not built:
        raise BuildError(f"no {APP_NAME} wheel found in {dist_dir}")
    return built[-1]


def main(argv: list[str] | None = None) -> int:
    """Build the renamed tree and, unless asked not to, a wheel."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build" / APP_NAME, help="renamed tree")
    parser.add_argument("--dist-dir", type=Path, default=REPO_ROOT / "dist", help="where the wheel goes")
    parser.add_argument("--no-wheel", action="store_true", help="only produce the renamed tree")
    args = parser.parse_args(argv)

    tree = args.build_dir.resolve()
    try:
        tree.relative_to(REPO_ROOT / "src")
    except ValueError:
        pass
    else:
        parser.error("--build-dir must not be inside src/")

    try:
        copy_tree(REPO_ROOT, tree)
        rename_package(tree)
        rename_data_package(tree)
        rename_instance_dir(tree)
        retitle_readme(tree)
        check_no_upstream_names(tree)
        index_tree(tree)
        print(f"Renamed tree: {tree}")
        if not args.no_wheel:
            print(f"Wheel: {build_wheel(tree, args.dist_dir.resolve())}")
    except BuildError as exc:
        print(f"build_local_app: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
