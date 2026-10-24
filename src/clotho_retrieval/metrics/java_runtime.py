"""Decide which Java runtime the captioning metrics can be run on.

METEOR and SPICE are Java programs, and so is the Stanford PTB tokeniser that
the published Clotho captioning numbers were produced with. Without a usable
JVM the captioning stage still runs, but it scores on whitespace tokenisation,
which is not the convention the literature used, and METEOR and SPICE are
recorded as skipped with the reason.

What counts as a usable runtime is the metric library's question to answer.
``aac-metrics`` refuses a JVM whose major version is outside 8 to 13, because
the Stanford Scene Graph Parser that SPICE uses fails on a newer one, and it
knows the two version schemes, the ``1.8`` one of Java 8 and the ``11`` one
of every release after it. So this module asks the library, through the
library's own check, rather than parsing a version string here. One
definition of a usable runtime is easier to trust than two, and the setup
script and the metric stage both come through here.

The candidates are tried in this order:

1. the executable named by ``AAC_METRICS_JAVA_PATH``, so an operator who has
   loaded a Java module keeps it;
2. ``java`` on ``PATH``;
3. ``bin/java`` in the conda environment the setup script created.

Author: Cavin Otieno <cavin.otieno012@gmail.com>
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

#: The exit status that says the metric library could not be imported, so no
#: candidate could be checked and no answer could be given.
UNDECIDABLE = 2


class Undecidable(RuntimeError):
    """Raised when no candidate can be judged because the library is missing."""


def _load_the_checks_module() -> ModuleType:
    """The library's checks module, loaded from the installed file.

    The package's ``__init__`` imports every metric implementation, and each of
    those imports torch, transformers, sentence_transformers and msclap. A
    failure in any of them is a problem for the captioning scores, but it is
    not a problem for the question of which Java runtime is usable, and the
    module that holds the answer imports nothing but pythonwrench. So the
    module is loaded from the installed file when the package import fails.

    The answer is the same either way, because it is the same code: the file
    that is loaded here is the file the package would have imported.
    """
    spec = importlib.util.find_spec("aac_metrics")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("the aac-metrics package is not installed")
    package = Path(next(iter(spec.submodule_search_locations)))
    path = package / "utils" / "checks.py"
    if not path.is_file():
        raise ImportError(f"{path} is not there")
    module_spec = importlib.util.spec_from_file_location("aac_metrics_checks", path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"{path} could not be loaded")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def the_library_check() -> Callable[[str], bool]:
    """The metric library's own check for a usable Java runtime.

    Raises:
        Undecidable: when the library cannot be reached at all, so no
            candidate can be judged and no answer can be given.
    """
    try:
        from aac_metrics.utils.checks import check_java_path
    except Exception as exc:  # pragma: no cover - depends on the install
        first = exc
        try:
            module = _load_the_checks_module()
        except Exception as second:
            raise Undecidable(f"the metric suite could not be imported: {second}") from first
        return module.check_java_path
    return check_java_path


def the_metric_suite_accepts(java_path: str) -> bool:
    """Whether the metric suite will run on this java executable.

    The library keeps the acceptable range in one place and knows both
    version schemes, so its check is used here. A candidate it rejects is
    rejected, rather than being accepted on the strength of a version string
    parsed a second time somewhere else.

    Anything the library prints while it checks is sent to the error stream,
    because the standard output of the resolver is the answer the setup
    script reads and a log line there would be read as part of a path.
    """
    check = the_library_check()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            return bool(check(java_path))
    except Exception:
        # A path that is not a java executable, or a runtime that will not
        # report its version, is simply not a candidate.
        return False


def java_home(java_path: str) -> str:
    """The JDK home the executable belongs to, or an empty string.

    The executable is resolved through any symbolic link first. The
    conda-forge package puts a link in the environment's ``bin`` directory
    that points into the JDK it installed, and the directory the link sits in
    is not a JDK home.
    """
    resolved = os.path.realpath(java_path)
    parent = Path(resolved).parent
    if parent.name != "bin":
        return ""
    return str(parent.parent)


def candidates(env_path: str | None) -> list[str]:
    """The java executables to try, in the order they are tried."""
    found: list[str] = []

    def add(candidate: str | None) -> None:
        if candidate and candidate not in found:
            found.append(candidate)

    add(os.environ.get("AAC_METRICS_JAVA_PATH"))
    add(shutil.which("java"))
    if env_path:
        add(str(Path(env_path) / "bin" / "java"))
    return found


def is_executable(path: str) -> bool:
    """Whether the path names a file that can be run."""
    return Path(path).is_file() and os.access(path, os.X_OK)


def resolve(env_path: str | None) -> tuple[str, str] | None:
    """The first acceptable runtime, or None when there is none.

    The result is the path of the executable and the JDK home it belongs to.
    """
    for candidate in candidates(env_path):
        if not is_executable(candidate):
            continue
        if not the_metric_suite_accepts(candidate):
            continue
        return candidate, java_home(candidate)
    return None
