#!/usr/bin/env python
"""Check that the installed environment works, rather than that it looks right.

``pip check`` compares the requirement metadata of the installed distributions
against each other. It is a statement about declarations, and this project has
three declarations that cannot all be true at the same time, so ``pip check``
always reports them and a reader learns to ignore whatever it says.

The three are deliberate:

* ``msclap`` declares ``transformers<5.0.0`` and Gemma 4 needs
  ``transformers>=5.5.2``. The metric packages are installed with
  ``--no-deps`` and ``transformers`` is left where the modelling stack needs
  it. ``msclap`` itself only uses ``AutoModel``, ``AutoTokenizer`` and
  ``GPT2LMHeadModel``, and all three are still exported by transformers 5.
* ``msclap`` declares ``librosa<0.11.0``. The declaration is stale: msclap
  1.3.4 never imports ``librosa``. Its audio path uses ``torchlibrosa``.
* ``aac-metrics`` declares ``pythonwrench>=0.3.0,<0.4.0``, and every release
  in that range has been yanked from PyPI, so the range now selects nothing.

Metadata cannot show that any of the three is harmless. Only an import can.
So this script does both. It classifies every line ``pip check`` prints and
fails on any conflict that is not on the list above, and then it imports the
metric stack and the project package and checks the exact names each of them
uses at run time.

The pair of numpy and pyarrow is a fourth thing, and it is not a conflict
between declarations at all. pyarrow 26.0.0 refuses to import under numpy
1.x, and the refusal is written into the compiled module rather than into
the package metadata, so pip installs the pair without complaint, pip check
reports nothing about it, and the failure appears only when something
imports pyarrow. This script names the pair, so the reader is told which
constraint has to move instead of being handed an ImportError from the
middle of a metric run.

That is the answer to the question of whether the awkward libraries can be
left unpinned and left to pip. The ranges that matter are already verified
here, and the ones that are deliberately broken are checked by name rather
than by version, so a future release of either package cannot change the
result quietly.

Usage::

    python scripts/verify_environment.py
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

#: The distributions whose installed versions are worth reporting.
REPORTED_DISTRIBUTIONS = (
    "numpy",
    "pyarrow",
    "aac-metrics",
    "msclap",
    "pythonwrench",
    "torch",
    "torchaudio",
    "torchvision",
    "torchlibrosa",
    "torchmetrics",
    "transformers",
    "librosa",
    "sentence-transformers",
)

#: The modules the captioning stage imports at module level.
CAPTIONING_MODULES = ("torchvision",)

#: The modules the metric stage imports at module level.
METRIC_MODULES = (
    "aac_metrics",
    "msclap",
    "pythonwrench",
    "sentence_transformers",
    "torch",
    "torchaudio",
    "torchlibrosa",
    "torchmetrics",
    "transformers",
)

#: The modules the project itself has to be able to import.
PROJECT_MODULES = ("clotho_retrieval", "clotho_retrieval.data.audio")

#: The transformers module that builds the Gemma 4 processor.
#:
#: It imports torchvision at module level, so the processor cannot be built
#: without it. transformers reports the failure as a failure to import the
#: processor, one level above the package that is actually missing, and the
#: captioning stage is the first thing in the pipeline that builds a
#: processor, so the failure lands inside a job whose preflight has already
#: passed.
GEMMA4_PROCESSING = "transformers.models.gemma4.processing_gemma4"

#: The names aac-metrics 0.6.0 uses from pythonwrench.
PYTHONWRENCH_NAMES = (
    "flat_list_of_list",
    "isinstance_generic",
    "setup_logging_verbose",
    "str_to_bool",
    "str_to_optional_str",
    "unflat_list_of_list",
    "warn_once",
)

#: The names msclap 1.3.4 uses from transformers.
TRANSFORMERS_NAMES = ("AutoModel", "AutoTokenizer", "GPT2LMHeadModel")

#: The name msclap exposes and aac-metrics imports.
MSCLAP_NAMES = ("CLAP",)

#: The first numpy release that pyarrow 26.0.0 accepts.
NUMPY_2_LINE = (2, 0, 0)

#: The first pyarrow release that refuses to import under numpy 1.x.
#:
#: The check lives in pyarrow/lib.pyx and is not in the package metadata, so
#: neither pip nor pip check reports it. pyarrow 25.0.1 is the newest release
#: that imports under numpy 1.x, and it is the newest one the install allows.
PYARROW_NUMPY_2_FLOOR = (26, 0, 0)


@dataclass(frozen=True)
class KnownConflict:
    """A conflict between two declared requirements that this project accepts."""

    package: str
    dependency: str
    reason: str


#: Every conflict ``pip check`` is allowed to report.
#:
#: The list is closed on purpose. A conflict that is not on it is reported to
#: the reader and fails the check, because a new line here means a new
#: release changed a declaration and nobody has looked at the consequence.
KNOWN_CONFLICTS: tuple[KnownConflict, ...] = (
    KnownConflict(
        package="msclap",
        dependency="transformers",
        reason=(
            "deliberate: Gemma 4 needs transformers 5.x and msclap declares "
            "transformers<5.0.0, so the metric packages are installed with "
            "--no-deps and transformers is left where the modelling stack needs "
            "it. msclap only uses AutoModel, AutoTokenizer and GPT2LMHeadModel, "
            "and the import check below proves all three are present."
        ),
    ),
    KnownConflict(
        package="msclap",
        dependency="librosa",
        reason=(
            "stale declaration: msclap 1.3.4 never imports librosa. Its audio "
            "path uses torchlibrosa, so the requirement is never exercised."
        ),
    ),
    KnownConflict(
        package="aac-metrics",
        dependency="pythonwrench",
        reason=(
            "the declared range is entirely yanked from PyPI, so it selects "
            "nothing and pip cannot install it. The install pins "
            "pythonwrench>=0.4.3,<0.5.0 instead, and the import check below "
            "proves the API aac-metrics uses is present."
        ),
    ),
)


def _normalise(name: str) -> str:
    """The canonical form of a distribution name, as PEP 503 defines it.

    A name is compared without regard to case, and with a run of ``-``, ``_``
    or ``.`` treated as a single ``-``. ``aac-metrics`` and ``aac_metrics``
    are the same distribution, and pip is free to print either.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


_KNOWN_BY_KEY = {
    (_normalise(conflict.package), _normalise(conflict.dependency)): conflict
    for conflict in KNOWN_CONFLICTS
}

# The line pip check prints for a conflict. The dependency carries a
# specifier, and a specifier can hold more than one part, e.g.
# "librosa<0.11.0,>=0.10.1", so the name is captured on its own and
# everything up to the comma before "but you have" is discarded: what
# decides whether a conflict is expected is which distribution wants which
# dependency, not the range.
_CONFLICT_LINE = re.compile(
    r"^(?P<package>[A-Za-z0-9._-]+)\s+\S+\s+has\s+requirement\s+"
    r"(?P<dependency>[A-Za-z0-9._-]+).*?,\s*but\s+you\s+have\s+"
)


@dataclass(frozen=True)
class ReportedConflict:
    """One line of ``pip check`` output, with the known conflict it matches."""

    line: str
    package: str
    dependency: str
    known: KnownConflict | None

    @property
    def tolerated(self) -> bool:
        """Whether this conflict is one the project accepts."""
        return self.known is not None


def parse_pip_check(output: str) -> list[ReportedConflict]:
    """Every conflict line in the output of ``pip check``.

    A line that does not parse is still reported, and it is not tolerated:
    ``pip check`` only prints sentences of the form matched here, so a line
    that does not match is something this script does not understand, and an
    unrecognised report is not a report that can be waved through.
    """
    reported: list[ReportedConflict] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = _CONFLICT_LINE.match(line)
        if match is None:
            reported.append(ReportedConflict(line, "", "", None))
            continue
        package = match.group("package")
        dependency = match.group("dependency")
        known = _KNOWN_BY_KEY.get((_normalise(package), _normalise(dependency)))
        reported.append(ReportedConflict(line, package, dependency, known))
    return reported


def run_pip_check() -> str:
    """The output of ``pip check`` in the active environment.

    ``pip check`` exits non-zero when it finds a conflict, which is the case
    this project is in, so the exit status is deliberately not examined.
    """
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True,
        text=True,
    )
    return result.stdout + result.stderr


def pip_check_failed(output: str) -> bool:
    """Whether the output shows that ``pip check`` itself did not run.

    ``pip check`` prints one sentence per conflict and nothing at all when
    the environment is clean. Any other output is the tool complaining, and
    reading that as a conflict would report a broken pip as a dependency
    problem, which sends the reader to the wrong file.
    """
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return False
    return not all(_CONFLICT_LINE.match(line) for line in lines)


def installed_versions(names: Iterable[str]) -> list[tuple[str, str]]:
    """The installed version of each named distribution."""
    found: list[tuple[str, str]] = []
    for name in names:
        try:
            found.append((name, importlib.metadata.version(name)))
        except importlib.metadata.PackageNotFoundError:
            found.append((name, "not installed"))
    return found


def version_tuple(text: str) -> tuple[int, ...]:
    """The numeric leading components of a version string.

    A version can carry a suffix, "2.0.0rc1" or "1.26.4.post1", and only the
    numbers in front of it are compared here.
    """
    parts: list[int] = []
    for piece in text.split("."):
        if not piece.isdigit():
            break
        parts.append(int(piece))
    return tuple(parts)


def installed_version(name: str) -> tuple[int, ...] | None:
    """The installed version of a distribution as numbers, or None if absent."""
    try:
        text = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    return version_tuple(text)


def version_text(parts: tuple[int, ...]) -> str:
    """A version written the way it is written everywhere else, "1.26.4"."""
    return ".".join(str(part) for part in parts)


def check_numpy_pyarrow_pairing() -> tuple[list[str], str]:
    """Whether numpy and pyarrow can be used together as they are installed.

    pyarrow 26.0.0 refuses to import under numpy 1.x. The refusal is written
    into the compiled module rather than into the package metadata, so pip
    installs the pair without complaint, pip check reports nothing about it,
    and the failure appears only when something imports pyarrow. Naming the
    pair here turns a late ImportError into a message that says what has to
    change.

    The list of problems is empty when the pair is usable.
    """
    numpy_version = installed_version("numpy")
    pyarrow_version = installed_version("pyarrow")
    if numpy_version is None or pyarrow_version is None:
        missing = "numpy" if numpy_version is None else "pyarrow"
        return [], f"{missing} is not installed, so the pair was not checked"
    if numpy_version < NUMPY_2_LINE and pyarrow_version >= PYARROW_NUMPY_2_FLOOR:
        return (
            [
                f"pyarrow {version_text(pyarrow_version)} requires NumPy 2.0 or newer, "
                f"and numpy {version_text(numpy_version)} is installed. pyarrow 26.0.0 "
                "added this check in pyarrow/lib.pyx, so it is not in the package "
                "metadata and pip check does not report it. The install has to cap "
                "pyarrow below 26.0.0 while numpy stays on the 1.x line."
            ],
            "the installed pair cannot be used together",
        )
    return [], "the installed pair imports together"


def _import(module_name: str) -> tuple[object | None, str | None]:
    """Import a module, returning it or a description of the failure.

    The exception is caught broadly on purpose. A package that raises
    ``AttributeError`` or ``RuntimeError`` at import time is just as broken as
    one that raises ``ImportError``, and the reader needs to see which one it
    was.
    """
    try:
        return importlib.import_module(module_name), None
    except Exception as error:  # noqa: BLE001 - the point is to report it
        return None, f"{type(error).__name__}: {error}"


def _missing_names(
    module_name: str, loaded: dict[str, object], names: Sequence[str]
) -> list[str]:
    """The names a module should have and does not.

    A module that failed to import produces no complaint here, because the
    import failure has already been reported and saying the same thing twice
    makes the report longer without making it clearer.
    """
    module = loaded.get(module_name)
    if module is None:
        return []
    return [
        f"{module_name}.{name} is missing, and the metric stage needs it"
        for name in names
        if not hasattr(module, name)
    ]


def check_imports() -> list[str]:
    """Import everything the captioning stage, the metric stage and the project need.

    The list of problems is empty when the environment is sound.
    """
    problems: list[str] = []
    loaded: dict[str, object] = {}
    for module_name in (*METRIC_MODULES, *CAPTIONING_MODULES, *PROJECT_MODULES):
        module, error = _import(module_name)
        if error is not None:
            problems.append(f"importing {module_name} failed: {error}")
        else:
            loaded[module_name] = module

    problems.extend(_missing_names("pythonwrench", loaded, PYTHONWRENCH_NAMES))
    problems.extend(_missing_names("transformers", loaded, TRANSFORMERS_NAMES))
    problems.extend(_missing_names("msclap", loaded, MSCLAP_NAMES))

    # The Gemma 4 processor is imported by name because it is the one import
    # that fails on a package nothing else mentions. The processor pulls in
    # torchvision at module level, so a missing torchvision surfaces here as
    # a failure to import the processor rather than as the missing package,
    # which is the name the reader needs.
    _, error = _import(GEMMA4_PROCESSING)
    if error is not None:
        problems.append(
            f"importing {GEMMA4_PROCESSING} failed: {error}. The Gemma 4 "
            "processor imports torchvision at module level, so this is usually "
            "a missing torchvision rather than a broken transformers."
        )

    # pythonwrench.semver is a submodule, so importing pythonwrench does not
    # necessarily import it. aac-metrics imports Version from it directly.
    semver, error = _import("pythonwrench.semver")
    if error is not None:
        problems.append(f"importing pythonwrench.semver failed: {error}")
    elif semver is not None and not hasattr(semver, "Version"):
        problems.append("pythonwrench.semver has no Version, and aac-metrics imports it")
    return problems


def report_conflicts(output: str) -> list[str]:
    """Print the conflicts pip check found, and return the unexpected ones."""
    unexpected: list[str] = []
    print("-- conflicts reported by pip check")
    conflicts = parse_pip_check(output)
    if not conflicts:
        print("   none")
    for conflict in conflicts:
        if conflict.known is None:
            unexpected.append(conflict.line)
            print(f"   XX {conflict.line}")
            print("      this conflict is not one the project accepts, so it needs a look")
        else:
            print(f"   -- {conflict.line}")
            print(f"      accepted: {conflict.known.reason}")
    return unexpected


def main(argv: Sequence[str] | None = None) -> int:
    """Run the checks and report whether the environment is sound."""
    parser = argparse.ArgumentParser(
        description="Check that the installed environment works, not just that it is declared."
    )
    parser.add_argument(
        "--skip-imports",
        action="store_true",
        help="only classify the pip check output, do not import anything",
    )
    args = parser.parse_args(argv)

    output = run_pip_check()
    failures = 0
    if pip_check_failed(output):
        failures += 1
        print("-- conflicts reported by pip check")
        print("   XX pip check did not run, so the dependencies were not checked:")
        for line in output.splitlines():
            if line.strip():
                print(f"      {line.strip()}")
    else:
        unexpected = report_conflicts(output)
        failures += len(unexpected)

    print("-- installed versions")
    for name, version in installed_versions(REPORTED_DISTRIBUTIONS):
        print(f"   {name} {version}")

    pairing, pairing_note = check_numpy_pyarrow_pairing()
    print("-- numpy and pyarrow")
    for problem in pairing:
        print(f"   XX {problem}")
    if not pairing:
        print(f"   {pairing_note}")

    problems: list[str] = []
    if args.skip_imports:
        print("-- import checks skipped")
    else:
        print("-- import checks")
        problems = check_imports()
        if problems:
            for problem in problems:
                print(f"   XX {problem}")
        else:
            print("   every module and every name the captioning and metric stages use is present")

    failures += len(pairing) + len(problems)
    if failures:
        print("")
        print(f"XX {failures} problem(s) found, see above")
        return 1
    print("")
    print("OK the environment is sound")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
