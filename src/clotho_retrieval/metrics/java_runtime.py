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
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

#: The exit status that says the metric library could not be imported, so no
#: candidate could be checked and no answer could be given.
UNDECIDABLE = 2

#: The packages of the standard library that the SPICE parser needs opened.
#:
#: SPICE 1.0 dates from 2016. Its serialisation library reads and writes
#: objects of the standard library without calling their constructors, which
#: it does by reflecting into their private fields. Java 9 made that illegal
#: unless the package is opened to the program explicitly, and so the parser
#: stops with an InaccessibleObjectException on any runtime from Java 9
#: onwards. Java 8 has no module system and does not recognise the flags, so
#: they are given only to a runtime that needs them.
#:
#: The list is the set of packages the parser's serialisation library reflects
#: into, found by reading the failures it reports one at a time. Each one
#: stops the run, so the list has to be complete before the parser runs at
#: all, and it is checked by running the parser rather than trusted.
MODULE_OPEN_PACKAGES = (
    "java.lang",
    "java.math",
    "java.util",
    "java.util.concurrent",
    "java.util.regex",
    "java.io",
    "java.net",
    "java.text",
    "java.time",
    "java.nio",
)

#: The name of the launcher script that is written for the metrics to use.
LAUNCHER_NAME = "java-for-the-metrics"

#: The first Java release with a module system, and so the first one that
#: needs the packages above opened.
FIRST_MODULAR_JAVA = 9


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


def version_major(java_path: str) -> int | None:
    """The major version of a Java runtime, or None when it cannot be read.

    Java 8 and earlier number themselves ``1.MAJOR.MINOR`` and every release
    after that numbers itself ``MAJOR.MINOR.MICRO``, and the two schemes are
    told apart here rather than in two places.
    """
    try:
        completed = subprocess.run(
            [java_path, "-version"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = f"{completed.stdout}\n{completed.stderr}"
    match = re.search(r'version "([^"]+)"', output)
    if match is None:
        return None
    parts = match.group(1).split(".")
    if parts[0] == "1":
        parts = parts[1:]
    if not parts or not parts[0].isdigit():
        return None
    return int(parts[0])


def module_open_flags(java_path: str) -> list[str]:
    """The flags the SPICE parser needs from this runtime.

    The list is empty for a runtime that has no module system, because Java 8
    rejects a flag it does not know rather than ignoring it.
    """
    major = version_major(java_path)
    if major is None or major < FIRST_MODULAR_JAVA:
        return []
    return [f"--add-opens=java.base/{package}=ALL-UNNAMED" for package in MODULE_OPEN_PACKAGES]


def write_launcher(java_path: str, destination: Path, flags: list[str]) -> Path:
    """Write a launcher that runs the runtime with the given flags.

    The metric library builds its own java command line and offers no way to
    add flags to it, so the flags are added by the program it is pointed at
    instead. The launcher forwards every argument it is given, so the
    library's own check of the runtime, which asks the launcher for its
    version, sees the version of the runtime that will do the work.
    """
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / LAUNCHER_NAME
    command = " ".join(shlex.quote(part) for part in [java_path, *flags])
    script = f"""#!/bin/sh
# The Java launcher the caption metrics use.
#
# SPICE's parser was written for Java 8 and reflects into the private fields
# of the classes of the standard library. Java 9 made that illegal unless the
# packages are opened to the program explicitly, so this launcher opens them.
# The metric library builds its own java command line and cannot be given
# extra flags, so the flags live here instead.
#
# Every argument is forwarded, so asking this launcher for its version gives
# the version of the runtime that will do the work.
exec {command} "$@"
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def launcher_for(java_path: str, destination: Path) -> Path:
    """The program the metrics should be pointed at.

    It is the runtime itself when the runtime needs no flags, and a launcher
    that adds them when it does, so no launcher is written for a runtime that
    would only refuse it.
    """
    flags = module_open_flags(java_path)
    if not flags:
        return Path(java_path)
    return write_launcher(java_path, destination, flags)


def choose_working_java(
    java_path: str,
    destination: Path,
    probe: Callable[[str], tuple[bool, str]],
) -> tuple[str, str, bool]:
    """The program that the probe accepts, and what happened.

    The runtime itself is tried first, and it is the answer when it works, so
    a runtime that needs nothing extra is never given anything extra.

    When the runtime itself fails and it has a module system, a launcher that
    opens the packages the SPICE parser needs is tried as well. The launcher is
    written only after the runtime has failed, so it is a remedy rather than a
    precaution, and it is used only where it has been shown to help.

    Args:
        java_path: The runtime to try first.
        destination: Where a launcher is written, if one is needed.
        probe: Called with a program to run, and told whether that program
            works and what happened when it did not.

    Returns:
        The program to use, what happened, and whether anything worked.
    """
    worked, message = probe(java_path)
    if worked:
        return java_path, message, True

    flags = module_open_flags(java_path)
    if not flags:
        return java_path, message, False

    launcher = write_launcher(java_path, destination, flags)
    worked, second = probe(str(launcher))
    if worked:
        return (
            str(launcher),
            f"the runtime could not score a caption, but the launcher could: {second}",
            True,
        )
    return (
        java_path,
        f"neither the runtime nor the launcher could score a caption: {message}; {second}",
        False,
    )

