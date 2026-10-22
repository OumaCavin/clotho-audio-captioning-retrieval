"""Tests for the environment verification.

The dependency stack of this project cannot satisfy every declaration it
carries. ``msclap`` wants ``transformers<5.0.0`` and Gemma 4 wants
``transformers>=5.5.2``; ``msclap`` also wants ``librosa<0.11.0`` and never
imports ``librosa``; and ``aac-metrics`` wants a ``pythonwrench`` range that
PyPI has emptied. So ``pip check`` always reports something, and the only
useful question is whether it reports the same three things it reported
yesterday.

The check that used to answer that question in ``setup_chui.sh`` looked for
the word ``msclap`` anywhere in the output. It found the three conflicts on
the cluster, printed them, and then announced that the only reported conflict
was the deliberate one. The reader was shown two contradictions and told
there were none.

These tests pin the behaviour that replaces it: every line is classified, the
three known conflicts are accepted with a reason, anything else is reported,
and the code is then imported, because a declaration that cannot be satisfied
says nothing about whether the package works.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SETUP_SCRIPT = ROOT / "setup_chui.sh"


def _load_script(name: str):
    """Import a script by path, since scripts/ is not a package."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def verifier():
    return _load_script("verify_environment")


# The output of ``pip check`` on the CHUI cluster, copied from the setup run
# of 2026-10-22. This is the exact text the old check saw and then described
# incorrectly, so it is the fixture the classification has to handle.
CLUSTER_PIP_CHECK = """\
msclap 1.3.4 has requirement librosa<0.11.0,>=0.10.1, but you have librosa 0.11.0.
msclap 1.3.4 has requirement transformers<5.0.0,>=4.34.0, but you have transformers 5.20.2.
aac-metrics 0.6.0 has requirement pythonwrench<0.4.0,>=0.3.0, but you have pythonwrench 0.4.10.
"""


# The names aac-metrics 0.6.0 uses from pythonwrench. Recorded from the
# source of the package, where they appear as "pw.<name>" in
# functional/bert_score_mrefs.py, functional/evaluate.py, utils/checks.py and
# utils/tokenization.py. The suite runs with no network and without
# aac-metrics installed, so the fact is kept here rather than fetched.
AAC_METRICS_PYTHONWRENCH_NAMES = (
    "flat_list_of_list",
    "isinstance_generic",
    "setup_logging_verbose",
    "str_to_bool",
    "str_to_optional_str",
    "unflat_list_of_list",
    "warn_once",
)

# The names msclap 1.3.4 uses from transformers: GPT2LMHeadModel in
# models/mapper.py, AutoModel in models/clap.py, and AutoTokenizer in
# CLAPWrapper.py. Recorded for the same reason as the list above.
MSCLAP_TRANSFORMERS_NAMES = ("AutoModel", "AutoTokenizer", "GPT2LMHeadModel")


# -- the classification ----------------------------------------------------


def test_every_conflict_the_cluster_reported_is_known(verifier) -> None:
    """The three lines the cluster printed are all on the accepted list.

    If one of them is not, the install fails on a conflict that has been
    understood and accepted for months, and the reader is sent to look at a
    deliberate decision as if it were new.
    """
    conflicts = verifier.parse_pip_check(CLUSTER_PIP_CHECK)
    assert len(conflicts) == 3, f"the fixture should hold three conflicts: {conflicts}"
    unexpected = [conflict.line for conflict in conflicts if not conflict.tolerated]
    assert not unexpected, f"the cluster conflicts are not on the accepted list: {unexpected}"


def test_the_three_accepted_conflicts_are_the_three_that_are_expected(verifier) -> None:
    """The accepted list is exactly the three conflicts, not a superset.

    A superset would let a new conflict through, and a new conflict is the
    one case where the reader has to look.
    """
    accepted = {(conflict.package, conflict.dependency) for conflict in verifier.KNOWN_CONFLICTS}
    assert accepted == {
        ("msclap", "transformers"),
        ("msclap", "librosa"),
        ("aac-metrics", "pythonwrench"),
    }


def test_every_accepted_conflict_carries_a_reason(verifier) -> None:
    """An accepted conflict has to say why it is harmless.

    A list of names without reasons is a list of things to ignore, and the
    next person to see the conflict has to work out for themselves whether it
    is safe.
    """
    for conflict in verifier.KNOWN_CONFLICTS:
        assert conflict.reason.strip(), f"{conflict.package} has no reason given"
        assert len(conflict.reason) > 40, (
            f"the reason for {conflict.package}/{conflict.dependency} is too short to "
            f"explain anything: {conflict.reason!r}"
        )


def test_an_unexpected_conflict_is_not_tolerated(verifier) -> None:
    """A conflict that is not on the list is reported rather than accepted."""
    output = (
        "msclap 1.3.4 has requirement librosa<0.11.0,>=0.10.1, but you have librosa 0.11.0.\n"
        "torch 2.7.0 has requirement sympy!=1.13.0,>=1.13.1, but you have sympy 1.13.0.\n"
    )
    conflicts = verifier.parse_pip_check(output)
    unexpected = [conflict.line for conflict in conflicts if not conflict.tolerated]
    assert len(unexpected) == 1
    assert "sympy" in unexpected[0]


def test_a_line_that_is_not_a_conflict_is_not_tolerated(verifier) -> None:
    """Output this script does not understand is not waved through.

    pip check only prints sentences of one shape, so a line of another shape
    is either a new pip message or a tool that did not run. Either way it
    cannot be classified, and an unclassified report is not a report that can
    be accepted.
    """
    conflicts = verifier.parse_pip_check("WARNING: something unexpected happened\n")
    assert len(conflicts) == 1
    assert not conflicts[0].tolerated


def test_the_distribution_name_is_matched_regardless_of_spelling(verifier) -> None:
    """``aac-metrics`` and ``aac_metrics`` are the same distribution.

    pip is free to print either, and the separators are not the only thing
    that varies: the name is compared without regard to case as well.
    """
    output = (
        "aac_metrics 0.6.0 has requirement pythonwrench<0.4.0,>=0.3.0, "
        "but you have pythonwrench 0.4.10.\n"
    )
    conflicts = verifier.parse_pip_check(output)
    assert len(conflicts) == 1
    assert conflicts[0].tolerated


# -- pip check itself ------------------------------------------------------


def test_a_clean_environment_reports_no_conflicts(verifier) -> None:
    """No output means no conflicts."""
    assert verifier.parse_pip_check("") == []
    assert not verifier.pip_check_failed("")


def test_a_failing_pip_is_not_read_as_a_conflict(verifier) -> None:
    """A pip that could not run is reported as a broken pip.

    The distinction matters: "No module named pip" is a broken tool, and
    reading it as a dependency conflict sends the reader to the wrong file.
    """
    assert verifier.pip_check_failed("/usr/bin/python: No module named pip\n")
    assert not verifier.pip_check_failed(CLUSTER_PIP_CHECK)


# -- the import checks -----------------------------------------------------


def test_the_script_checks_the_names_aac_metrics_uses(verifier) -> None:
    """Every pythonwrench name aac-metrics uses is checked.

    A check that names the wrong symbols is worse than no check, because it
    passes on a pythonwrench release that removed one of them.
    """
    assert set(verifier.PYTHONWRENCH_NAMES) == set(AAC_METRICS_PYTHONWRENCH_NAMES)


def test_the_script_checks_the_names_msclap_uses(verifier) -> None:
    """Every transformers name msclap uses is checked.

    This is the check that carries the whole argument for the deliberate
    conflict: msclap declares transformers<5.0.0, and the claim that the
    declaration is stale rests on these three names being present in
    transformers 5.
    """
    assert set(verifier.TRANSFORMERS_NAMES) == set(MSCLAP_TRANSFORMERS_NAMES)


def test_the_script_checks_the_module_the_cluster_was_missing(verifier) -> None:
    """``clotho_retrieval.data.audio`` is imported, not just the package root.

    The cluster died because the package root imported and the subpackage
    did not exist in the clone. Checking only the root would have passed.
    """
    assert "clotho_retrieval.data.audio" in verifier.PROJECT_MODULES
    assert "clotho_retrieval" in verifier.PROJECT_MODULES


def test_a_missing_name_is_reported(verifier) -> None:
    """A name that is not there is named in the report."""
    class Stub:
        pass

    problems = verifier._missing_names("stub", {"stub": Stub()}, ("wanted",))
    assert len(problems) == 1
    assert "wanted" in problems[0]


def test_a_module_that_failed_to_import_is_not_reported_twice(verifier) -> None:
    """A module that did not import produces no name complaints.

    The import failure has already been reported, and repeating it once per
    name makes the report longer without making it clearer.
    """
    problems = verifier._missing_names("absent", {}, ("wanted", "also_wanted"))
    assert problems == []


def test_the_script_reports_the_versions_it_resolved(verifier) -> None:
    """The report names the installed version of every package that matters.

    The point of the check is that the reader can see which versions pip
    actually chose, rather than having to ask.
    """
    reported = dict(verifier.installed_versions(verifier.REPORTED_DISTRIBUTIONS))
    for name in ("aac-metrics", "msclap", "pythonwrench", "transformers"):
        assert name in reported
        assert reported[name]


# -- the numpy and pyarrow pair ---------------------------------------------


def test_the_version_parser_ignores_a_suffix(verifier) -> None:
    """A version is read as the numbers in front of it.

    "2.0.0rc1" and "1.26.4.post1" are versions pip installs, and a parser
    that refused them would report the pair as unchecked.
    """
    assert verifier.version_tuple("1.26.4") == (1, 26, 4)
    assert verifier.version_tuple("2.0.0rc1") == (2, 0)
    assert verifier.version_tuple("1.26.4.post1") == (1, 26, 4)


def test_a_version_is_written_the_way_a_reader_expects(verifier) -> None:
    """A version in the report is dotted, not a tuple.

    The message has to be readable on its own: "pyarrow 26.0.0 requires NumPy
    2.0 or newer" says what to do, and "pyarrow (26, 0, 0)" does not.
    """
    assert verifier.version_text((1, 26, 4)) == "1.26.4"
    assert verifier.version_text((26, 0, 0)) == "26.0.0"


def test_a_pyarrow_that_refuses_numpy_1_is_named(verifier, monkeypatch) -> None:
    """The pair that cannot be imported together is reported as such.

    The failure this catches announces itself in the wrong place. pyarrow
    26.0.0 raises "pyarrow requires NumPy 2.0 or newer" from inside an
    import, long after the install that caused it, and the message names
    neither the constraint that has to move nor the version that has to.
    """
    versions = {"numpy": (1, 26, 4), "pyarrow": (26, 0, 0)}
    monkeypatch.setattr(verifier, "installed_version", lambda name: versions[name])
    problems, note = verifier.check_numpy_pyarrow_pairing()
    assert len(problems) == 1
    assert "26.0.0" in problems[0]
    assert "1.26.4" in problems[0]
    assert "cannot be used together" in note


def test_a_pair_that_imports_together_is_not_reported(verifier, monkeypatch) -> None:
    """The pair the install resolves to is accepted.

    This is the pair the constraints file asks for: numpy on the 1.x line
    and pyarrow below the release that refuses it.
    """
    versions = {"numpy": (1, 26, 4), "pyarrow": (25, 0, 1)}
    monkeypatch.setattr(verifier, "installed_version", lambda name: versions[name])
    problems, note = verifier.check_numpy_pyarrow_pairing()
    assert problems == []
    assert "imports together" in note


def test_numpy_2_with_the_newest_pyarrow_is_not_reported(verifier, monkeypatch) -> None:
    """numpy 2 with pyarrow 26 is a pair that works.

    The check is about the combination, not about either version on its own.
    """
    versions = {"numpy": (2, 4, 6), "pyarrow": (26, 0, 0)}
    monkeypatch.setattr(verifier, "installed_version", lambda name: versions[name])
    problems, _ = verifier.check_numpy_pyarrow_pairing()
    assert problems == []


def test_a_pair_that_is_not_fully_installed_is_not_reported(verifier, monkeypatch) -> None:
    """A package that is not installed is not reported as a bad pair.

    The import check is what reports a package that is missing, and a
    version check that invented a second complaint about it would send the
    reader to the wrong place.
    """
    monkeypatch.setattr(
        verifier,
        "installed_version",
        lambda name: None if name == "pyarrow" else (1, 26, 4),
    )
    problems, note = verifier.check_numpy_pyarrow_pairing()
    assert problems == []
    assert "not checked" in note


def test_the_script_reports_the_numpy_and_pyarrow_versions(verifier) -> None:
    """The pair that has to agree is in the list of reported versions.

    A reader who is told the pair is wrong needs to see both numbers, and
    the report is where they are printed.
    """
    reported = dict(verifier.installed_versions(verifier.REPORTED_DISTRIBUTIONS))
    assert "numpy" in reported
    assert "pyarrow" in reported


# -- the setup script ------------------------------------------------------


def test_the_setup_script_runs_the_verifier() -> None:
    """setup_chui.sh checks the environment with the script, not by hand.

    A check that lives in two places is a check that will be updated in one
    of them, and the cluster runs the one in the script.
    """
    source = SETUP_SCRIPT.read_text(encoding="utf-8")
    assert "scripts/verify_environment.py" in source, (
        "setup_chui.sh does not run scripts/verify_environment.py"
    )


def test_the_setup_script_fails_when_the_verifier_fails() -> None:
    """A failing verification stops the install.

    A check that only prints is not a check. The old one printed its result
    and carried on.
    """
    source = SETUP_SCRIPT.read_text(encoding="utf-8")
    assert "did not pass scripts/verify_environment.py" in source, (
        "setup_chui.sh does not stop the install when the environment check fails"
    )


def test_the_setup_script_no_longer_claims_a_single_conflict() -> None:
    """The claim that there is only one conflict is gone.

    The cluster printed three and the script said there was one, so the
    sentence is the thing that was wrong and it must not come back.
    """
    source = SETUP_SCRIPT.read_text(encoding="utf-8")
    assert "The only reported conflict" not in source, (
        "setup_chui.sh still claims there is only one reported conflict, which is "
        "what it said while the cluster was printing three of them"
    )
    assert 'grep -q "msclap"' not in source, (
        "setup_chui.sh still classifies conflicts by looking for the word msclap, "
        "which accepts every conflict in the same family"
    )


def test_the_verifier_the_setup_script_names_exists() -> None:
    """The script the setup script runs is in the repository.

    The two sides name the same path, so a rename on one side is caught
    rather than leaving the setup script pointing at a file that is not there.
    """
    source = SETUP_SCRIPT.read_text(encoding="utf-8")
    assert "scripts/verify_environment.py" in source
    assert (SCRIPTS / "verify_environment.py").is_file()


def test_the_setup_script_caps_pyarrow_below_the_release_that_refuses_numpy_1() -> None:
    """pyarrow is capped in the constraints the install writes.

    pyarrow 26.0.0 cannot be imported under numpy 1.x, and the requirement
    is not in its metadata, so nothing but an explicit cap stops it from
    being installed.
    """
    source = SETUP_SCRIPT.read_text(encoding="utf-8")
    assert "pyarrow>=21.0.0,<26.0.0" in source, (
        "setup_chui.sh does not cap pyarrow below 26.0.0, and pyarrow 26 refuses "
        "to import under the numpy this project pins"
    )


def test_the_setup_script_keeps_numpy_on_the_1_line() -> None:
    """numpy stays on the 1.x line.

    Every package in the stack declares support for it, msclap declares
    numpy<2.0.0 outright, and the whole scientific stack the scores come
    from was measured on it. Moving to numpy 2 would be a far larger change
    than the one pyarrow needs.
    """
    source = SETUP_SCRIPT.read_text(encoding="utf-8")
    assert "numpy>=1.26.4,<2.0.0" in source, "setup_chui.sh no longer keeps numpy on the 1.x line"
