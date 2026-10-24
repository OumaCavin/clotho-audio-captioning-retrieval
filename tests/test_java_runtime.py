"""Tests for the Java runtime resolver.

METEOR and SPICE are Java programs, and so is the Stanford PTB tokeniser that
the published Clotho captioning numbers were produced with. The metric
library accepts a JVM whose major version is between 8 and 13 and refuses a
newer one, so the resolver asks the library rather than parsing a version
string of its own.

The library is not installed on a development machine, so it is stood in for
here. What is worth testing is the part that is ours: the order the
candidates are tried in, the home a symbolic link resolves to, and the
promise that the answer is the only thing on the standard output, because the
setup script reads that output and a log line in it would be read as part of
a path.

The stand-in is written to disk rather than only into ``sys.modules``,
because the resolver has a second way of reaching the library: the package
itself imports torch, transformers, sentence_transformers and msclap, and one
of those failing is a problem for the captioning scores but not for the
question of which Java runtime is usable. The module that holds the answer
imports nothing but pythonwrench, so it is loaded from the installed file when
the package import fails.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load_script(name: str):
    """Import a script by path, since scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def resolver():
    return _load_script("resolve_java")


def _a_fake_metric_suite(monkeypatch, accepts, chatter: str = "") -> None:
    """A stand-in for the part of aac-metrics the resolver asks.

    The real library decides whether a JVM is usable. The resolver's job is
    to decide which executable to offer it, so the stand-in can answer for
    any path the test chooses, and can print the sort of thing a library
    prints while it works.
    """
    checks = types.ModuleType("aac_metrics.utils.checks")

    def check_java_path(java_path: str) -> bool:
        if chatter:
            print(chatter)
        return bool(accepts(java_path))

    checks.check_java_path = check_java_path
    utils = types.ModuleType("aac_metrics.utils")
    utils.checks = checks
    package = types.ModuleType("aac_metrics")
    package.utils = utils
    monkeypatch.setitem(sys.modules, "aac_metrics", package)
    monkeypatch.setitem(sys.modules, "aac_metrics.utils", utils)
    monkeypatch.setitem(sys.modules, "aac_metrics.utils.checks", checks)


def _a_fake_java(root: Path, name: str = "java") -> Path:
    """An executable that stands in for a java runtime."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


# -- the order the candidates are tried in ---------------------------------


def test_the_runtime_the_operator_named_is_tried_first(resolver, tmp_path, monkeypatch) -> None:
    """A Java module the operator loaded has to win.

    The setup script runs on a login node and the batch job runs on a
    compute node. If the operator has loaded a Java module, that is the
    runtime they meant, so it is offered to the library before anything
    else is looked for.
    """
    named = _a_fake_java(tmp_path / "named")
    on_path = _a_fake_java(tmp_path / "on_path")
    monkeypatch.setenv("AAC_METRICS_JAVA_PATH", str(named))
    monkeypatch.setenv("PATH", str(tmp_path / "on_path"))

    found = resolver.candidates(str(tmp_path / "env"))

    assert found[0] == str(named)
    assert found[1] == str(on_path)


def test_the_environment_is_the_last_candidate(resolver, tmp_path, monkeypatch) -> None:
    """A Java installed into the conda environment is found last.

    The environment is the fallback because a runtime on PATH is the one the
    node's administrator installed, and that one is preferred over one this
    script put there.
    """
    monkeypatch.delenv("AAC_METRICS_JAVA_PATH", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    (tmp_path / "empty").mkdir()
    env_java = _a_fake_java(tmp_path / "env" / "bin")

    found = resolver.candidates(str(tmp_path / "env"))

    assert found == [str(env_java)]


def test_a_candidate_is_not_offered_twice(resolver, tmp_path, monkeypatch) -> None:
    """The same executable twice is one candidate, not two.

    The operator's runtime and the one on PATH are often the same file, and
    checking it twice would print the library's complaint about it twice.
    """
    java = _a_fake_java(tmp_path / "bin")
    monkeypatch.setenv("AAC_METRICS_JAVA_PATH", str(java))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))

    found = resolver.candidates(str(tmp_path / "env"))

    assert found.count(str(java)) == 1


# -- the home a runtime belongs to ------------------------------------------


def test_the_home_is_found_through_a_symbolic_link(resolver, tmp_path) -> None:
    """The link in the environment is not the JDK it points at.

    The conda-forge package puts a link in the environment's bin directory
    that points into the JDK it installed, so the home of the link is the
    bin directory and the home of the JDK is two levels up from the real
    file.
    """
    jdk = tmp_path / "lib" / "jvm" / "java-11-openjdk"
    real = _a_fake_java(jdk / "bin")
    prefix = tmp_path / "env"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "java").symlink_to(real)

    assert resolver.java_home(str(prefix / "bin" / "java")) == str(jdk)


def test_a_runtime_outside_a_bin_directory_has_no_home(resolver, tmp_path) -> None:
    """There is no JDK home to report for an executable in the open.

    The home is derived from the layout a JDK is installed in, so a file
    that is not in one has no home, and an empty one is better than a
    guess.
    """
    lonely = _a_fake_java(tmp_path / "elsewhere")

    assert resolver.java_home(str(lonely)) == ""


# -- which candidate is taken -----------------------------------------------


def test_the_first_acceptable_candidate_is_taken(resolver, tmp_path, monkeypatch) -> None:
    """A candidate the library refuses is passed over.

    The library is the judge, so a runtime it will not run on is skipped in
    favour of one it will, rather than the first one on the list winning.
    """
    refused = _a_fake_java(tmp_path / "refused")
    accepted = _a_fake_java(tmp_path / "accepted")
    monkeypatch.setenv("AAC_METRICS_JAVA_PATH", str(refused))
    monkeypatch.setenv("PATH", str(tmp_path / "accepted"))
    _a_fake_metric_suite(monkeypatch, lambda path: path == str(accepted))

    found = resolver.resolve(str(tmp_path / "env"))

    assert found is not None
    assert found[0] == str(accepted)


def test_a_file_that_cannot_be_run_is_not_a_candidate(resolver, tmp_path, monkeypatch) -> None:
    """A file that is not executable is not offered to the library.

    The library would refuse it anyway, but the refusal is an error rather
    than a quiet no, and there is no reason to earn one.
    """
    broken = tmp_path / "broken" / "java"
    broken.parent.mkdir(parents=True)
    broken.write_text("#!/bin/sh\n", encoding="utf-8")
    broken.chmod(0o644)
    accepted = _a_fake_java(tmp_path / "accepted")
    monkeypatch.setenv("AAC_METRICS_JAVA_PATH", str(broken))
    monkeypatch.setenv("PATH", str(tmp_path / "accepted"))
    _a_fake_metric_suite(monkeypatch, lambda path: path == str(accepted))

    found = resolver.resolve(str(tmp_path / "env"))

    assert found is not None
    assert found[0] == str(accepted)


# -- the answer the setup script reads --------------------------------------


def _a_stub_metric_suite(root: Path, accepts: bool, chatter: str = "") -> Path:
    """A metric suite on disk, for the resolver to import in a subprocess."""
    package = root / "stub" / "aac_metrics" / "utils"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "checks.py").write_text(
        "def check_java_path(java_path):\n"
        f"    print({chatter!r})\n"
        f"    return {accepts}\n",
        encoding="utf-8",
    )
    return root / "stub"


def _a_stub_with_a_broken_package(root: Path, accepts: bool) -> Path:
    """A metric suite whose package import fails but whose check is on disk.

    This is what the library looks like when one of the metric
    implementations cannot be imported, which is a problem for the captioning
    scores and not for the question of which Java runtime is usable.
    """
    package = root / "stub" / "aac_metrics" / "utils"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text(
        "raise ImportError('No module named torch')\n", encoding="utf-8"
    )
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "checks.py").write_text(
        f"def check_java_path(java_path):\n    return {accepts}\n",
        encoding="utf-8",
    )
    return root / "stub"


def _a_stub_without_a_check(root: Path) -> Path:
    """A metric suite that is installed but holds no check at all."""
    package = root / "stub" / "aac_metrics" / "utils"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    return root / "stub"


def _run_the_resolver(root: Path, stub: Path | None, java: Path | None) -> subprocess.CompletedProcess:
    """Run the resolver the way the setup script runs it."""
    environment = {
        "PATH": f"{java.parent if java else root}:/usr/bin:/bin",
        "PYTHONPATH": str(stub) if stub else "",
    }
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "resolve_java.py")],
        capture_output=True,
        text=True,
        env=environment,
        cwd=root,
    )


def test_the_answer_is_the_only_thing_on_the_standard_output(tmp_path) -> None:
    """The setup script reads the standard output as a path.

    The metric library prints while it checks a runtime. If that reached the
    standard output, the setup script would read a log line as the path of
    a java executable, and the job would be pointed at nothing.
    """
    java = _a_fake_java(tmp_path / "jdk" / "bin")
    stub = _a_stub_metric_suite(tmp_path, accepts=True, chatter="the library is thinking")

    result = _run_the_resolver(tmp_path, stub, java)

    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{java}\n{tmp_path / 'jdk'}\n"


def test_a_runtime_nobody_accepts_is_reported_as_missing(tmp_path) -> None:
    """No runtime is a different outcome from an undecidable one.

    The setup script installs a Java when none was found and gives up when
    the library could not be asked, so the two have to be told apart.
    """
    java = _a_fake_java(tmp_path / "jdk" / "bin")
    stub = _a_stub_metric_suite(tmp_path, accepts=False)

    result = _run_the_resolver(tmp_path, stub, java)

    assert result.returncode == 1
    assert result.stdout == ""
    assert "no java runtime" in result.stderr


def test_a_missing_metric_suite_is_reported_as_undecidable(tmp_path) -> None:
    """Without the library there is no answer to give.

    Reporting this as "no runtime was found" would send the setup script
    off to install one, which would not help, because the library it needs
    to judge the runtime is the thing that is missing.
    """
    java = _a_fake_java(tmp_path / "jdk" / "bin")
    stub = _a_stub_without_a_check(tmp_path)

    result = _run_the_resolver(tmp_path, stub, java)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "could not be imported" in result.stderr


def test_a_broken_metric_package_does_not_hide_the_runtime(tmp_path) -> None:
    """A library that cannot be imported whole is still worth asking.

    The package init pulls in torch, transformers, sentence_transformers and
    msclap. One of those failing is a problem for the captioning scores, and
    it would be a second problem if it also stopped the setup script from
    finding a Java runtime. The check itself lives in a module that imports
    nothing but pythonwrench, so it is reached without the rest of the
    package.
    """
    java = _a_fake_java(tmp_path / "jdk" / "bin")
    stub = _a_stub_with_a_broken_package(tmp_path, accepts=True)

    result = _run_the_resolver(tmp_path, stub, java)

    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{java}\n{tmp_path / 'jdk'}\n"


# -- the metric stage asks the same question --------------------------------


def test_the_metric_stage_and_the_resolver_agree(tmp_path, monkeypatch) -> None:
    """There is one rule about what a usable runtime is.

    The setup script and the metric stage run on different machines, and the
    second one decides whether METEOR and SPICE are run at all. If they
    disagreed about which runtimes are usable, a runtime the setup script
    installed could be rejected by the metric stage.
    """
    from clotho_retrieval.metrics import caption_metrics, java_runtime

    java = _a_fake_java(tmp_path / "jdk" / "bin")
    monkeypatch.setenv("AAC_METRICS_JAVA_PATH", str(java))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    (tmp_path / "empty").mkdir()
    _a_fake_metric_suite(monkeypatch, lambda path: path == str(java))

    assert java_runtime.resolve(None) is not None
    ok, reason = caption_metrics.check_spice_prerequisites()

    assert ok
    assert str(java) in reason
