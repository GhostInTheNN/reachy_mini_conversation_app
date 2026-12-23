"""Tests for scripts/build_local_app.py, the fork's build script (imported by path: scripts/ is not a package)."""

import os
import sys
import subprocess
import importlib.util
from types import ModuleType
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_local_app.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_local_app", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


build = _load_script()


@pytest.fixture
def layout(tmp_path: Path) -> tuple[Path, Path]:
    """Make a fake git repository (ignoring build/) and a fake home directory side by side; neither is real."""
    repo = tmp_path / "work" / "repo"
    home = tmp_path / "users" / "me"
    (repo / "src").mkdir(parents=True)
    home.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / ".gitignore").write_text("build/\n")
    return repo, home


@pytest.mark.parametrize("pick", ["repo", "repo-parent", "home", "home-parent", "filesystem-root"])
def test_check_build_dir_refuses_the_repo_home_and_their_parents(layout: tuple[Path, Path], pick: str) -> None:
    """The repository, the home directory and their ancestors are refused even when they hold the marker."""
    repo, home = layout
    target = {
        "repo": repo,
        "repo-parent": repo.parent,
        "home": home,
        "home-parent": home.parent,
        "filesystem-root": Path(home.anchor),
    }[pick]
    if pick != "filesystem-root":
        (target / build.BUILD_MARKER).write_text("")

    with pytest.raises(build.BuildError, match="parents"):
        build.check_build_dir(target, repo_root=repo, home=home)


def test_check_build_dir_refuses_a_relative_path_that_resolves_to_the_repo(
    layout: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--build-dir .`` run from the repository is the repository."""
    repo, home = layout
    monkeypatch.chdir(repo)

    with pytest.raises(build.BuildError, match="repository"):
        build.check_build_dir(Path("."), repo_root=repo, home=home)


def test_check_build_dir_refuses_src(layout: tuple[Path, Path]) -> None:
    """A build directory inside src/ would end up in the package."""
    repo, home = layout

    with pytest.raises(build.BuildError, match="src/"):
        build.check_build_dir(repo / "src" / "out", repo_root=repo, home=home)


def test_check_build_dir_compares_paths_as_the_filesystem_does(
    layout: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a case-insensitive filesystem SRC/ is src/: the guard must not compare spelled-out text."""
    repo, home = layout
    monkeypatch.setattr(build.os.path, "normcase", lambda path: os.fspath(path).lower())

    with pytest.raises(build.BuildError, match="src/"):
        build.check_build_dir(repo / "SRC" / "out", repo_root=repo, home=home)


def test_check_build_dir_refuses_an_in_repo_directory_git_does_not_ignore(layout: tuple[Path, Path]) -> None:
    """``--build-dir out`` would copy its own files into the build and make every later run dirty."""
    repo, home = layout

    with pytest.raises(build.BuildError, match="not ignored by git"):
        build.check_build_dir(repo / "out", repo_root=repo, home=home)


def test_check_build_dir_refuses_an_in_repo_directory_holding_tracked_files(layout: tuple[Path, Path]) -> None:
    """Even an ignored directory is refused when git tracks files in it (force-added)."""
    repo, home = layout
    kept = repo / "build" / "kept"
    kept.mkdir(parents=True)
    (kept / build.BUILD_MARKER).write_text("")
    (kept / "file.txt").write_text("")
    subprocess.run(["git", "add", "-f", "build/kept/file.txt"], cwd=repo, check=True)

    with pytest.raises(build.BuildError, match="tracked"):
        build.check_build_dir(kept, repo_root=repo, home=home)


def test_check_build_dir_refuses_an_unmarked_non_empty_directory(layout: tuple[Path, Path]) -> None:
    """A directory with files the script did not write is never deleted."""
    repo, home = layout
    target = home / "elsewhere"
    target.mkdir()
    (target / "notes.txt").write_text("keep me")

    with pytest.raises(build.BuildError, match="not empty"):
        build.check_build_dir(target, repo_root=repo, home=home)
    assert (target / "notes.txt").read_text() == "keep me"


def test_check_build_dir_refuses_a_file(layout: tuple[Path, Path]) -> None:
    """A path that is a file is not a build directory."""
    repo, home = layout
    target = home / "a-file"
    target.write_text("")

    with pytest.raises(build.BuildError, match="not a directory"):
        build.check_build_dir(target, repo_root=repo, home=home)


@pytest.mark.parametrize(
    ("state", "expected"),
    [("missing", False), ("empty", False), ("marked", True)],
)
def test_check_build_dir_accepts_missing_empty_and_marked_directories(
    layout: tuple[Path, Path], state: str, expected: bool
) -> None:
    """Only a directory holding the marker reports an earlier build to delete."""
    repo, home = layout
    target = repo / "build" / "out"
    if state != "missing":
        target.mkdir(parents=True)
    if state == "marked":
        (target / build.BUILD_MARKER).write_text("")
        (target / "old.txt").write_text("")

    assert build.check_build_dir(target, repo_root=repo, home=home) is expected


def test_prepare_build_dir_wipes_a_marked_directory_and_marks_the_new_one(tmp_path: Path) -> None:
    """A previous build is replaced by an empty directory holding only the marker."""
    target = tmp_path / "out"
    target.mkdir()
    (target / build.BUILD_MARKER).write_text("")
    (target / "stale.txt").write_text("")

    build.prepare_build_dir(target)

    assert sorted(path.name for path in target.iterdir()) == [build.BUILD_MARKER]


def test_main_refuses_the_repository_before_touching_anything(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--build-dir .`` from the repository fails on the guard and deletes nothing, even in a dirty tree."""
    monkeypatch.chdir(build.REPO_ROOT)

    def must_not_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("nothing may be deleted or copied")

    # Get past the dirty-tree check, so only the build-directory guard can stop the run.
    monkeypatch.setattr(build, "source_version_suffix", lambda _repo, _allow_dirty: "local.gabc1234")
    monkeypatch.setattr(build.shutil, "rmtree", must_not_run)
    monkeypatch.setattr(build, "copy_tree", must_not_run)

    assert build.main(["--build-dir", ".", "--no-wheel"]) == 1
    assert "is the repository or one of its parents" in capsys.readouterr().err
    assert (build.REPO_ROOT / "pyproject.toml").is_file()


def _fake_git(monkeypatch: pytest.MonkeyPatch, status: str, toplevel: Path) -> None:
    def git(_repo: Path, *args: str) -> str:
        if args == ("rev-parse", "--show-toplevel"):
            return f"{toplevel}\n"
        if args == ("rev-parse", "--short", "HEAD"):
            return "0123456\n"
        assert args == ("status", "--porcelain", "--untracked-files=normal")
        return status

    monkeypatch.setattr(build, "_git", git)


def test_source_version_suffix_names_the_commit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A clean tree gives ``local.g<short sha>``; the g keeps a digits-only sha from being read as a number."""
    _fake_git(monkeypatch, "", toplevel=tmp_path)

    assert build.source_version_suffix(tmp_path, allow_dirty=False) == "local.g0123456"


def test_source_version_suffix_refuses_a_repo_that_is_not_the_checkout_top(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A script copied into another checkout must not stamp that checkout's commit."""
    (tmp_path / "inner").mkdir()
    _fake_git(monkeypatch, "", toplevel=tmp_path)

    with pytest.raises(build.BuildError, match="not the top"):
        build.source_version_suffix(tmp_path / "inner", allow_dirty=False)


def test_source_version_suffix_refuses_a_dirty_tree(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Uncommitted changes stop the build unless --allow-dirty is passed."""
    _fake_git(monkeypatch, " M scripts/build_local_app.py\n", toplevel=tmp_path)

    with pytest.raises(build.BuildError, match="--allow-dirty"):
        build.source_version_suffix(tmp_path, allow_dirty=False)


def test_source_version_suffix_labels_an_allowed_dirty_tree(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An allowed dirty build says so in its version."""
    _fake_git(monkeypatch, "?? new_file.py\n", toplevel=tmp_path)

    assert build.source_version_suffix(tmp_path, allow_dirty=True) == "local.g0123456.dirty"


def test_git_failure_is_a_build_error(tmp_path: Path) -> None:
    """A git command failing (here: not a repository) is reported as a BuildError, not a traceback."""
    with pytest.raises(build.BuildError, match="git rev-parse"):
        build._git(tmp_path, "rev-parse", "--short", "HEAD")


def test_missing_tool_is_a_build_error(tmp_path: Path) -> None:
    """A command that is not installed is reported as a BuildError."""
    with pytest.raises(build.BuildError, match="not found"):
        build._run(["definitely-not-an-installed-tool"], cwd=tmp_path)


def test_check_build_tools_without_uv_or_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without uv or build the wheel cannot be built: fail up front, but --no-wheel still works."""
    monkeypatch.setattr(build.shutil, "which", lambda _name: None)
    monkeypatch.setattr(build.importlib.util, "find_spec", lambda _name: None)

    with pytest.raises(build.BuildError, match="uv"):
        build.check_build_tools(no_wheel=False)
    build.check_build_tools(no_wheel=True)


PYPROJECT = """[project]
name = "app"
# the release
version = "1.3.1"
description = ""

[tool.uv]
required-version = ">=0.13.4"
"""


def test_stamp_version_appends_the_local_label(tmp_path: Path) -> None:
    """Only the project version changes; comments and other version-like keys stay."""
    (tmp_path / "pyproject.toml").write_text(PYPROJECT)

    assert build.stamp_version(tmp_path, "local.gabc1234") == "1.3.1+local.gabc1234"
    assert (tmp_path / "pyproject.toml").read_text() == PYPROJECT.replace('"1.3.1"', '"1.3.1+local.gabc1234"')


def test_stamp_version_refuses_a_version_with_a_local_label(tmp_path: Path) -> None:
    """Stamping twice would make an invalid version."""
    (tmp_path / "pyproject.toml").write_text(PYPROJECT.replace('"1.3.1"', '"1.3.1+x"'))

    with pytest.raises(build.BuildError, match="local label"):
        build.stamp_version(tmp_path, "local.gabc1234")


@pytest.mark.parametrize(
    "project",
    ['[project]\nname = "app"\n', '[project]\nname = "app"\ndynamic = ["version"]\n', '[tool.x]\nversion = "1"\n'],
)
def test_stamp_version_refuses_a_missing_or_dynamic_version(tmp_path: Path, project: str) -> None:
    """Without a static [project] version there is nothing to stamp: a BuildError, not a KeyError."""
    (tmp_path / "pyproject.toml").write_text(project)

    with pytest.raises(build.BuildError, match="static"):
        build.stamp_version(tmp_path, "local.gabc1234")


def test_replace_once_fails_when_the_text_moved(tmp_path: Path) -> None:
    """A rename target that upstream removed or duplicated stops the build."""
    path = tmp_path / ".env.example"
    path.write_text("# Defaults to a somewhere-else folder\n")

    with pytest.raises(build.BuildError, match="found 0"):
        build._replace_once(path, "Defaults to a conversation_app folder", "Defaults to a local folder")


def _fake_build(monkeypatch: pytest.MonkeyPatch, wheel_name: str, contents: bytes) -> None:
    def run(command: list[str], cwd: Path, capture: bool = False) -> str:
        out_dir = Path(command[command.index("--out-dir") + 1])
        (out_dir / wheel_name).write_bytes(contents)
        return ""

    monkeypatch.setattr(build.shutil, "which", lambda _name: "/usr/bin/uv")
    monkeypatch.setattr(build, "_run", run)


def test_build_wheel_reports_the_wheel_it_built(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The wheel reported is this run's; older wheels of this app go, so a dist/ glob matches only it."""
    dist = tmp_path / "dist"
    dist.mkdir()
    name = f"{build.APP_NAME}-1.3.1+local.gabc1234-py3-none-any.whl"
    (dist / name).write_bytes(b"old")
    (dist / f"{build.APP_NAME}-9.9.9-py3-none-any.whl").write_bytes(b"other build")
    unrelated = [f"{build.DATA_PACKAGE}-1.0-py3-none-any.whl", "another_app-1.0-py3-none-any.whl", "notes.txt"]
    for other in unrelated:
        (dist / other).write_bytes(b"keep")
    _fake_build(monkeypatch, name, b"new")

    wheel = build.build_wheel(tmp_path / "tree", dist)

    assert wheel == dist / name
    assert wheel.read_bytes() == b"new"
    assert sorted(path.name for path in dist.iterdir()) == sorted([name, *unrelated])


@pytest.mark.parametrize(
    ("sdk_version", "warns"),
    [
        ("1.12.0", True),
        ("1.14.9", True),
        ("1.15.0rc1", True),
        ("1.15.0.dev0", True),
        ("1.15", False),
        ("1.15.0", False),
        ("1.15.0.post1", False),
        ("1.16.0.dev0", False),
        ("2.0", False),
        ("unknown", True),
    ],
)
def test_warn_old_sdk(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sdk_version: str, warns: bool
) -> None:
    """SDKs older than the minimum re-serialise pyproject.toml: the build warns but goes on."""
    monkeypatch.setattr(build.importlib.metadata, "version", lambda _name: sdk_version)

    build.warn_old_sdk()

    assert ("older than 1.15.0" in capsys.readouterr().err) is warns
