"""Tests for the install instructions given to the reader.

The dependency stack of this project has one conflict, and it is a conflict
that the package manager resolves silently. ``aac-metrics`` depends on
``msclap``, ``msclap`` declares ``transformers<5.0.0``, and Gemma 4 needs
``transformers>=5.5.2``. A single ``pip install`` that names both is either
rejected outright or, worse, accepted with ``transformers`` downgraded, and
the model then fails to load in a place that has nothing to do with the
install.

So the metric packages are installed with ``--no-deps`` and their genuine
runtime dependencies are named by hand. Every document and every user-facing
error message has to say the same thing, because the reader follows whichever
one they find first.

These checks are about the instructions, not about the resolver. They cannot
prove that a pip invocation succeeds on a machine that does not exist yet,
but they do catch the one mistake that is invisible: a document that names
the ``metrics`` extra and therefore asks for the downgrade.

There is a second, louder conflict in the same chain. ``aac-metrics`` 0.6.0
declares ``pythonwrench>=0.3.0,<0.4.0``, and PyPI has since withdrawn every
release in that range, so the declared range selects nothing and the install
dies with ``No matching distribution found``. That one raises an error, but
the error names a version range rather than the cause, and the recovery
advice printed on failure is about the disk quota. The checks at the end of
this file therefore encode the invariant that the ``pythonwrench`` range
still contains a release pip is willing to install.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
SETUP_DOC = ROOT / "docs" / "setup.md"
NOTEBOOK = ROOT / "notebooks" / "clotho_audio_captioning_retrieval.ipynb"
SETUP_SCRIPT = ROOT / "setup_chui.sh"
METRICS_MODULE = ROOT / "src" / "clotho_retrieval" / "metrics" / "caption_metrics.py"

# The extra that must never appear in an install command.
FORBIDDEN_EXTRA = "metrics"

# An editable install names its extras between square brackets, comma
# separated: -e ".[gpu,retrieval,metrics,dev]".
_EXTRAS_PATTERN = re.compile(r"\[([A-Za-z0-9_,.\-]+)\]")


def _extras(command: str) -> set[str]:
    """The extras an install command asks for.

    The names are split on the comma, because the extra under test is
    usually not the first one in the list, and a substring check against
    the whole bracket group would miss it.
    """
    names: set[str] = set()
    for group in _EXTRAS_PATTERN.findall(command):
        for item in group.split(","):
            name = item.strip()
            if name:
                names.add(name)
    return names


def _document_texts() -> list[tuple[Path, str]]:
    """Every document that tells the reader how to install the project."""
    return [
        (README, README.read_text(encoding="utf-8")),
        (SETUP_DOC, SETUP_DOC.read_text(encoding="utf-8")),
    ]


def _document_params() -> list[pytest.ParameterSet]:
    """The same documents, with an id that names the file.

    Without this, pytest builds the id from the whole document and a failing
    assertion is a wall of text before the actual message.
    """
    return [
        pytest.param(path, text, id=path.name)
        for path, text in _document_texts()
    ]


def _notebook_install_cells() -> list[str]:
    """The source of every notebook cell that runs a pip install."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if "pip install" in source:
            sources.append(source)
    return sources


def _install_commands(text: str) -> list[str]:
    """Every pip install command in a block of text.

    Backslash continuations are joined first, because a command written over
    four lines is still one command, and it is the whole command that has to
    be free of the forbidden extra.

    The cluster script wraps pip in a function so that a failure can be
    reported, so ``pip_install install`` is a command here too. Only
    commands are collected: prose that quotes a version range explains the
    pin rather than setting it, and reading the two the same way would make
    a document fail for describing the range it is trying to move away from.
    """
    joined = re.sub(r"\\\s*\n\s*", " ", text)
    commands: list[str] = []
    for line in joined.splitlines():
        stripped = line.strip()
        if (
            stripped.startswith("pip install")
            or stripped.startswith("!pip install")
            or stripped.startswith("pip_install install")
        ):
            commands.append(stripped)
    return commands


def test_the_readme_and_the_setup_guide_are_found() -> None:
    """The documents under test exist, so the checks below are not vacuous."""
    assert README.is_file()
    assert SETUP_DOC.is_file()


@pytest.mark.parametrize("path,text", _document_params())
def test_no_document_installs_the_metrics_extra(path: Path, text: str) -> None:
    """No install command may name the `metrics` extra.

    The extra pulls in `msclap`, and `msclap` pins `transformers` below the
    version Gemma 4 needs. An instruction that names the extra is an
    instruction that breaks the model.
    """
    for command in _install_commands(text):
        assert FORBIDDEN_EXTRA not in _extras(command), (
            f"{path.name} tells the reader to run a command that installs the "
            f"{FORBIDDEN_EXTRA} extra, which downgrades transformers: {command}"
        )


@pytest.mark.parametrize("path,text", _document_params())
def test_every_document_installs_the_metric_packages_without_their_pins(
    path: Path, text: str
) -> None:
    """A command that names `aac-metrics` has to carry `--no-deps`.

    Without the flag, pip resolves the dependency list of `aac-metrics`,
    which carries the `msclap` pin, and downgrades `transformers` below the
    floor that Gemma 4 needs.
    """
    for command in _install_commands(text):
        if "aac-metrics" not in command:
            continue
        assert "--no-deps" in command, (
            f"{path.name} installs aac-metrics without --no-deps, so pip "
            f"resolves the msclap pin and downgrades transformers: {command}"
        )


@pytest.mark.parametrize("path,text", _document_params())
def test_every_document_shows_the_no_deps_install(path: Path, text: str) -> None:
    """Each document shows the metric packages installed without their pins."""
    assert "--no-deps" in text, (
        f"{path.name} does not show how aac-metrics and msclap are installed, "
        "so the reader has no working alternative to the metrics extra"
    )
    assert "aac-metrics" in text, f"{path.name} never mentions aac-metrics"
    assert "msclap" in text, f"{path.name} never mentions msclap"


def test_the_notebook_does_not_install_the_metrics_extra() -> None:
    """The Colab notebook must not ask for the downgrade in one command.

    The notebook is the entry point most readers use, and it has the same
    conflict as everything else: `transformers>=5.5.2` and `msclap`'s
    `transformers<5.0.0` cannot both be satisfied.

    A command that names `aac-metrics` is fine on its own, as long as it
    carries `--no-deps`, because then pip is not asked to resolve the
    dependency list that carries the pin. The rule is therefore about the
    flag, not about the package name.
    """
    for source in _notebook_install_cells():
        for command in _install_commands(source):
            if "aac-metrics" not in command:
                continue
            assert "--no-deps" in command, (
                "the notebook installs aac-metrics without --no-deps, so pip "
                f"resolves the msclap pin and downgrades transformers: {command}"
            )


def test_the_notebook_installs_the_metric_packages_separately() -> None:
    """The notebook installs the metric packages with `--no-deps`."""
    sources = _notebook_install_cells()
    joined = "\n".join(sources)
    assert "--no-deps" in joined, (
        "the notebook does not install aac-metrics and msclap with --no-deps, "
        "so the msclap pin will downgrade transformers"
    )
    assert "aac-metrics" in joined, "the notebook never installs aac-metrics"
    assert "msclap" in joined, "the notebook never installs msclap"


def test_the_notebook_installs_the_runtime_dependencies_by_hand() -> None:
    """The packages `msclap` and `aac-metrics` import are named explicitly.

    `--no-deps` skips the dependency list of both, so the packages they
    actually import at runtime have to be installed by name.
    """
    joined = "\n".join(_notebook_install_cells())
    for package in ("torchmetrics", "torchlibrosa", "pythonwrench"):
        assert package in joined, (
            f"the notebook installs the metric packages with --no-deps but never "
            f"installs {package}, which they import at runtime"
        )


def test_the_setup_script_and_the_documents_agree_on_the_install() -> None:
    """The cluster script installs the same packages the documents name.

    The documents are the manual version of `setup_chui.sh`. If the two
    diverge, one of them is wrong, and the reader has no way to tell which.
    """
    setup = (ROOT / "setup_chui.sh").read_text(encoding="utf-8")
    for package in ("aac-metrics", "msclap", "torchmetrics", "torchlibrosa", "pythonwrench"):
        assert package in setup, f"setup_chui.sh does not install {package}"


def test_the_metrics_extra_is_still_declared_in_the_project() -> None:
    """The extra is still declared, so the conflict stays visible.

    Removing it would hide the problem rather than solve it, and a reader
    who reaches for the extra should find a package that states the pin
    they are about to hit.
    """
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "aac-metrics" in pyproject, (
        "the metrics extra no longer declares aac-metrics, so the extra and "
        "the documented install have drifted apart"
    )


def test_the_error_messages_name_a_working_install() -> None:
    """The skip messages tell the reader what to install, and it is correct.

    These messages are the first thing a user sees when a metric is
    skipped, which is exactly when they are most likely to paste the command
    without checking it.
    """
    source = METRICS_MODULE.read_text(encoding="utf-8")
    for command in _install_commands(source):
        assert FORBIDDEN_EXTRA not in _extras(command), (
            f"an error message tells the user to run a command that installs "
            f"the {FORBIDDEN_EXTRA} extra: {command}"
        )
    assert "--no-deps" in source, (
        "the error messages do not show the no-deps install of aac-metrics"
    )
    assert "clotho-retrieval[metrics]" not in source, (
        "an error message still points at the metrics extra"
    )


# ---------------------------------------------------------------------------
# The pythonwrench range
# ---------------------------------------------------------------------------

# pythonwrench releases that PyPI has withdrawn. Read from
# https://pypi.org/pypi/pythonwrench/json on 2026-10-22; each carries the
# yank reason "Python max version was not specified". This list is the
# recorded fact that a version range can become unsatisfiable without anyone
# editing this repository, so it is kept here rather than fetched, because the
# suite has to run with no network.
YANKED_PYTHONWRENCH = ("0.1.0", "0.2.0", "0.3.0", "0.4.0", "0.4.1", "0.4.2")

# pythonwrench releases PyPI still offers. Also recorded rather than fetched.
INSTALLABLE_PYTHONWRENCH = (
    "0.4.3",
    "0.4.4",
    "0.4.5",
    "0.4.6",
    "0.4.7",
    "0.4.8",
    "0.4.9",
    "0.4.10",
    "0.5.0",
    "0.5.2",
    "0.6.0",
    "0.6.7",
)

# The specifier as it appears in an install command, e.g. >=0.4.3,<0.5.0. The
# character class stops at a quote, a space or a backslash, but deliberately
# not at a comma, because a two-part specifier is one token.
_PYTHONWRENCH_PATTERN = re.compile(r"pythonwrench(?P<spec>[<>=!~][^'\"\s\\]+)")

# Every place the reader can be told to install pythonwrench.
_PINNED_SURFACES = {
    "README.md": README,
    "docs/setup.md": SETUP_DOC,
    "setup_chui.sh": SETUP_SCRIPT,
}


def _release_tuple(release: str) -> tuple[int, ...]:
    """A release as a comparable tuple, so 0.4.10 sorts above 0.4.9.

    A plain string compare gets this wrong, which matters here because the
    floor has to be compared against a list that skips 0.4.10.
    """
    return tuple(int(part) for part in release.split("."))


def _satisfies(release: str, spec: str) -> bool:
    """Whether a release matches a comma-separated specifier.

    Only the operators this project actually pins are handled: ``>=``, ``>``,
    ``<=``, ``<`` and ``==``. Anything else raises, so an unpinned package
    cannot quietly pass as "matches everything".
    """
    parts = [part for part in spec.split(",") if part]
    if not parts:
        raise AssertionError(f"empty specifier: {spec!r}")
    candidate = _release_tuple(release)
    for part in parts:
        for operator in (">=", "<=", "==", ">", "<"):
            if part.startswith(operator):
                break
        else:
            raise AssertionError(f"unsupported operator in {part!r}")
        bound = _release_tuple(part[len(operator):])
        if operator == ">=" and not candidate >= bound:
            return False
        if operator == ">" and not candidate > bound:
            return False
        if operator == "<=" and not candidate <= bound:
            return False
        if operator == "<" and not candidate < bound:
            return False
        if operator == "==" and not candidate == bound:
            return False
    return True


def _pythonwrench_specs(commands: list[str]) -> list[str]:
    """Every pythonwrench specifier in a list of install commands."""
    return [
        match.group("spec")
        for command in commands
        for match in _PYTHONWRENCH_PATTERN.finditer(command)
    ]


def _pin_surfaces() -> list[tuple[str, list[str]]]:
    """The name and install commands of every surface that pins pythonwrench."""
    surfaces = [
        (name, _install_commands(path.read_text(encoding="utf-8")))
        for name, path in _PINNED_SURFACES.items()
    ]
    notebook = _notebook_install_cells()
    surfaces.append((NOTEBOOK.name, _install_commands("\n".join(notebook))))
    return surfaces


def test_every_install_surface_pins_pythonwrench() -> None:
    """Each place that installs the metric dependencies names pythonwrench.

    A surface that installs aac-metrics with --no-deps and then forgets
    pythonwrench produces an environment where the metric stage is skipped
    for a reason that has nothing to do with the metric.
    """
    for name, commands in _pin_surfaces():
        assert _pythonwrench_specs(commands), f"{name} does not pin pythonwrench"


def test_all_surfaces_agree_on_the_pythonwrench_pin() -> None:
    """Every surface names the same range, so no reader gets a broken one."""
    seen: dict[str, set[str]] = {}
    for name, commands in _pin_surfaces():
        specs = set(_pythonwrench_specs(commands))
        assert len(specs) == 1, f"{name} pins pythonwrench more than once: {sorted(specs)}"
        seen[name] = specs
    distinct = {next(iter(specs)) for specs in seen.values()}
    assert len(distinct) == 1, (
        "the surfaces disagree on the pythonwrench range, so a reader who "
        f"follows one of them gets a different environment: {seen}"
    )


def test_the_pythonwrench_range_still_contains_an_installable_release() -> None:
    """The range selects a release pip is willing to install.

    This is the check that the yank would have failed. A range whose every
    member has been withdrawn resolves to nothing, and pip reports
    ``No matching distribution found`` without saying that a yank is why.
    """
    for name, commands in _pin_surfaces():
        for spec in _pythonwrench_specs(commands):
            usable = [
                release
                for release in INSTALLABLE_PYTHONWRENCH
                if _satisfies(release, spec)
            ]
            assert usable, (
                f"{name} pins pythonwrench{spec}, and every release it selects "
                f"has been yanked from PyPI: {YANKED_PYTHONWRENCH}. Move the "
                f"floor above {max(YANKED_PYTHONWRENCH, key=_release_tuple)}"
            )


def test_the_pythonwrench_range_is_not_the_range_aac_metrics_declares() -> None:
    """The pinned range is not a verbatim copy of the unsatisfiable one.

    Copying aac-metrics' own requirement is what put the yanked range into
    four documents at once. This asserts the copy was undone rather than
    trusting the range to look plausible.
    """
    aac_metrics_range = ">=0.3.0,<0.4.0"
    for name, commands in _pin_surfaces():
        for spec in _pythonwrench_specs(commands):
            assert spec != aac_metrics_range, (
                f"{name} pins pythonwrench{spec}, which is the range aac-metrics "
                f"declares. Every release in it has been yanked."
            )


def test_the_yanked_record_and_the_installable_record_do_not_overlap() -> None:
    """The two recorded lists are disjoint, so the checks above mean something."""
    overlap = set(YANKED_PYTHONWRENCH) & set(INSTALLABLE_PYTHONWRENCH)
    assert not overlap, f"a release cannot be both yanked and installable: {overlap}"


def test_the_yanked_record_covers_the_range_aac_metrics_declared() -> None:
    """The yank record explains the failure it was taken from.

    Every release that aac-metrics' declared range selects has to be in the
    yanked record, otherwise the record does not account for the failure and
    the check above is testing the wrong thing.
    """
    aac_metrics_range = ">=0.3.0,<0.4.0"
    selected = [
        release
        for release in YANKED_PYTHONWRENCH + INSTALLABLE_PYTHONWRENCH
        if _satisfies(release, aac_metrics_range)
    ]
    assert selected, f"no known release satisfies {aac_metrics_range}"
    assert all(release in YANKED_PYTHONWRENCH for release in selected), (
        f"{aac_metrics_range} selects releases that are still installable "
        f"({selected}), so the recorded yank does not explain the failure"
    )


def test_the_setup_script_explains_the_yanked_failure() -> None:
    """setup_chui.sh tells the reader what a yank looks like and how to check.

    The failure handler used to describe only the disk quota, so a reader
    whose install died on a yanked version was sent to df -h.
    """
    source = SETUP_SCRIPT.read_text(encoding="utf-8")
    assert "yanked versions" in source, (
        "setup_chui.sh does not mention a yanked version, so the message it "
        "prints on failure cannot identify the failure it is most likely to hit"
    )
    assert "No matching" in source, (
        "setup_chui.sh does not quote the pip message that a yanked range produces"
    )
    assert "Disk quota exceeded" in source, (
        "setup_chui.sh stopped describing the quota failure it is most likely to hit"
    )
