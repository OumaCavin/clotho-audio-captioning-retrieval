"""Tests for what the repository actually contains.

The cluster does not run this working tree. It runs a fresh ``git clone``,
and the two can differ in a way that no unit test notices, because the
working tree holds files that the repository does not.

That is not a hypothetical. ``.gitignore`` carried a bare ``data/`` pattern.
A pattern without a separator matches at any depth, so it excluded
``src/clotho_retrieval/data/`` along with the scratch data directory at the
top of the repository. The whole subpackage was missing from every clone, and
the setup run on the cluster died at the first import with::

    ModuleNotFoundError: No module named 'clotho_retrieval.data'

The working tree imported fine throughout, so the test suite was green and
the repository was broken at the same time. The checks below close that gap.

They come in three layers. The first asks git which files it tracks. The
second asks git which files it would refuse to add. The third exports the
committed tree and imports the package out of it, which is the closest thing
to the cluster that can run on a laptop.
"""

from __future__ import annotations

import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PACKAGE = SRC / "clotho_retrieval"
GITIGNORE = ROOT / ".gitignore"

# The source trees whose contents must all reach the repository. The scratch
# directories at the top of the repository are deliberately excluded: they hold
# generated artefacts, not source.
SOURCE_TREES = ("src", "tests", "scripts", "configs", "docs")

# Directory patterns that are allowed to match at any depth. These are the
# ones where "anywhere" is the correct behaviour: a byte-compiled file or a
# linter cache is a nuisance wherever it appears, whereas a directory named
# "data" is only a nuisance when it is a source directory.
DEPTH_INDEPENDENT_PATTERNS = frozenset(
    {
        "__pycache__/",
        "htmlcov/",
        ".tox/",
        ".nox/",
        ".hypothesis/",
        ".pytest_cache/",
        ".mypy_cache/",
        ".ruff_cache/",
        ".pyre/",
        ".pytype/",
        "*.egg-info/",
        "__pypackages__/",
        "profile_default/",
        ".idea/",
        ".vscode/",
    }
)


def _git(*args: str, stdin: str | None = None, check: bool = True) -> str:
    """Run a git command in the repository and return its output."""
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=check,
        capture_output=True,
        text=True,
        input=stdin,
    )
    return result.stdout


def _tracked_files() -> set[str]:
    """The paths git tracks, relative to the repository root."""
    return set(_git("ls-files").splitlines())


def _ignored_paths(paths: list[Path]) -> list[str]:
    """The subset of ``paths`` that git refuses to add, relative to the root.

    ``git check-ignore`` is asked about specific files rather than the whole
    ignore list, so the deliberate exclusions such as ``__pycache__`` do not
    have to be filtered out here.
    """
    if not paths:
        return []
    relative = [str(path.relative_to(ROOT)) for path in paths]
    # check-ignore exits 1 when nothing is ignored, which is the good case.
    output = _git("check-ignore", "--stdin", stdin="\n".join(relative), check=False)
    return [line for line in output.splitlines() if line]


def _source_files(tree: str) -> list[Path]:
    """Every Python file under one source tree."""
    base = ROOT / tree
    if not base.is_dir():
        return []
    return sorted(base.rglob("*.py"))


pytestmark = pytest.mark.skipif(
    not (ROOT / ".git").exists(),
    reason="not a git checkout, so there is no repository to check",
)


def test_every_module_of_the_package_is_tracked() -> None:
    """No module of the shipped package may be missing from the repository.

    This is the check that would have caught the missing data subpackage. It
    compares the working tree against git's own index, so it fails the moment
    a file is written into a directory that a loose ignore pattern covers.
    """
    tracked = _tracked_files()
    missing = [
        str(path.relative_to(ROOT))
        for path in _source_files("src")
        if str(path.relative_to(ROOT)) not in tracked
    ]
    assert not missing, (
        "these source files exist in the working tree but are not tracked by "
        f"git, so a fresh clone would not have them: {missing}"
    )


def test_every_subpackage_is_tracked() -> None:
    """Every importable subpackage must exist in a fresh clone.

    A subpackage that is only half tracked is worse than one that is absent:
    the import fails on a module that the parent promises to re-export.
    """
    tracked = _tracked_files()
    incomplete: list[str] = []
    for init in sorted(PACKAGE.rglob("__init__.py")):
        package = init.parent
        for module in sorted(package.glob("*.py")):
            module_relative = str(module.relative_to(ROOT))
            if module_relative not in tracked:
                incomplete.append(module_relative)
    assert not incomplete, (
        f"these modules of the package are not tracked by git: {incomplete}"
    )


def test_no_source_file_is_ignored() -> None:
    """Nothing under the source trees may be covered by an ignore rule."""
    offenders: list[str] = []
    for tree in SOURCE_TREES:
        for path in _source_files(tree):
            relative = str(path.relative_to(ROOT))
            if "__pycache__" in relative:
                continue
            offenders.extend(_ignored_paths([path]))
    assert not offenders, (
        "these source files are excluded by .gitignore, so they would never "
        f"reach a clone: {sorted(offenders)}"
    )


def test_directory_patterns_in_gitignore_are_anchored() -> None:
    """A directory pattern must be anchored to the top of the repository.

    This is the root cause, checked directly. ``data/`` matches a ``data``
    directory anywhere in the tree; ``/data/`` matches only the one at the
    top. A pattern that means "the scratch directory at the top" has to say
    so, or it silently starts covering source directories as well.
    """
    offenders: list[str] = []
    for number, raw in enumerate(GITIGNORE.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if not line.endswith("/"):
            # A file pattern, not a directory pattern.
            continue
        if line.startswith("/"):
            continue
        if line in DEPTH_INDEPENDENT_PATTERNS:
            continue
        offenders.append(f"line {number}: {line}")
    assert not offenders, (
        "these directory patterns in .gitignore are not anchored with a "
        "leading slash, so they match at any depth and can swallow a source "
        f"directory: {offenders}"
    )


def test_the_committed_tree_imports(tmp_path: Path) -> None:
    """The committed tree must contain an importable package.

    This is the closest reproduction of the cluster that can run here. The
    export contains only what a clone would contain, so a module that was
    never committed is missing from it, and the import fails with the same
    error the cluster produced.
    """
    archive = tmp_path / "tree.tar"
    archive.write_bytes(
        subprocess.run(
            ["git", "archive", "--format=tar", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
    )
    exported = tmp_path / "tree"
    exported.mkdir()
    with tarfile.open(archive) as handle:
        # The data filter arrived in Python 3.11.4 and the project supports
        # 3.10, so it is applied only where the interpreter has it.
        if hasattr(tarfile, "data_filter"):
            handle.extractall(exported, filter="data")
        else:
            handle.extractall(exported)

    package = exported / "src" / "clotho_retrieval"
    assert (package / "__init__.py").is_file(), "the package root is not in the commit"
    for init in sorted(package.rglob("__init__.py")):
        for module in sorted(init.parent.glob("*.py")):
            assert module.is_file(), f"{module} is missing from the commit"

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import clotho_retrieval.data.audio as m; print(m.__file__)",
        ],
        cwd=exported,
        env={
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": str(exported / "src"),
            "HOME": str(tmp_path),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "the package does not import out of the committed tree, which means a "
        f"fresh clone is broken:\n{result.stdout}\n{result.stderr}"
    )
