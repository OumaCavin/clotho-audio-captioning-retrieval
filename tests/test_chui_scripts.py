"""Tests for the KENET CHUI deployment scripts.

``setup_chui.sh`` and ``run_pipeline_chui.sh`` are the only parts of this
project that the test suite cannot exercise directly, because they need a
Slurm cluster. What can be checked here is everything that would make them
fail on the cluster for a reason that was visible from the repository all
along:

* a flag that the target script does not accept;
* an artefact path that the library does not actually write, so a stage
  re-runs forever and the job never finishes;
* a stage name in the run order with no function behind it;
* a cache that would land in the home directory, which the cluster asks for
  nothing large to be stored at.

The cost of such a mistake is not symmetric. A wrong flag in a batch script
is not a crash in the first second of a job. It is a job that queues,
allocates a GPU, downloads a model, captions a thousand clips, and then dies
in the last stage of a two-day run, because the failing stage is the one that
runs after everything else.

So the checks below are deliberately narrow: they assert the agreement
between the shell scripts and the Python code they call, rather than
re-implementing any of it.
"""

from __future__ import annotations

import ast
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "setup_chui.sh"
PIPELINE = ROOT / "run_pipeline_chui.sh"
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"


# ---------------------------------------------------------------------------
# Shell parsing helpers
# ---------------------------------------------------------------------------


def _logical_commands(path: Path) -> list[list[str]]:
    """Return the token list of every command in a shell script.

    Backslash continuations are joined first, because a command written over
    three lines is one command, and the flags it carries are what matter.
    Commands that cannot be tokenised are skipped rather than failing the
    test: a here-document body is not a command, and the goal here is to
    inspect the invocations, not to lint the whole file.
    """
    text = path.read_text(encoding="utf-8")
    joined = re.sub(r"\\\s*\n\s*", " ", text)
    commands: list[list[str]] = []
    for line in joined.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            tokens = shlex.split(stripped, comments=True)
        except ValueError:
            continue
        # A line may hold several commands joined by ; or &&.
        current: list[str] = []
        for token in tokens:
            if token in {"&&", "||", ";"}:
                if current:
                    commands.append(current)
                current = []
                continue
            current.append(token)
        if current:
            commands.append(current)
    return commands


def _python_invocations(path: Path) -> list[list[str]]:
    """Every ``python ...`` invocation in a script, as a token list."""
    invocations = []
    for tokens in _logical_commands(path):
        for index, token in enumerate(tokens):
            if token not in {"python", "python3"}:
                continue
            rest = tokens[index + 1 :]
            if not rest or rest[0].startswith("-"):
                # A here-document on standard input, not a script call.
                continue
            invocations.append(rest)
            break
    return invocations


# ---------------------------------------------------------------------------
# Argument parser introspection
# ---------------------------------------------------------------------------


def _declared_flags(path: Path) -> dict[str | None, set[str]]:
    """Map a parser name to the long flags it accepts.

    The parser name is the subcommand for a subparser and ``None`` for the
    top-level parser. Reading the source with ``ast`` keeps the test
    independent of the modelling stack: importing ``run_captioning.py``
    would pull in torch, and the test has to run on a machine with no GPU
    and no weights.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    flags: dict[str | None, set[str]] = {}
    current: str | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if not isinstance(function, ast.Attribute):
            continue
        if function.attr == "add_parser":
            if node.args and isinstance(node.args[0], ast.Constant):
                current = node.args[0].value
                flags.setdefault(current, set())
            continue
        if function.attr != "add_argument":
            continue
        for argument in node.args:
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                if argument.value.startswith("--"):
                    flags.setdefault(current, set()).add(argument.value)
    return flags


def _flags_used(tokens: list[str]) -> set[str]:
    """The long flags in a command, ignoring anything that follows a flag.

    Only the flag names are of interest: a mistyped flag is the failure
    that a batch script hides, and a value that happens to look like a flag
    does not occur in these scripts.
    """
    return {token for token in tokens if token.startswith("--")}


# ---------------------------------------------------------------------------
# The scripts themselves
# ---------------------------------------------------------------------------


def test_both_scripts_are_syntactically_valid_bash() -> None:
    """``bash -n`` catches the errors that would stop the script at once.

    A syntax error in the setup script is caught before the environment is
    built; a syntax error in the batch script is caught by Slurm instead,
    which reports it as a job failure with no output at all.
    """
    for script in (SETUP, PIPELINE):
        result = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, f"{script.name}: {result.stderr}"


def test_the_scripts_are_executable() -> None:
    """The README tells the user to run them, so the exec bit has to be set."""
    for script in (SETUP, PIPELINE):
        assert script.stat().st_mode & 0o111, f"{script.name} is not executable"


def test_the_scripts_contain_no_non_ascii_bytes() -> None:
    """The repository is English only, and a stray byte breaks a Slurm log."""
    for script in (SETUP, PIPELINE):
        script.read_bytes().decode("ascii")


def test_every_stage_in_the_run_order_has_a_function_behind_it() -> None:
    """A stage in the run order with no function is a job that does nothing.

    The stage list drives the loop, so a name that has no ``stage_`` function
    would be logged as started and then reported as failed, which reads like
    a broken pipeline rather than a typo in the script.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    match = re.search(r'ALL_STAGES="([^"]+)"', text)
    assert match, "the run order is not declared"
    stages = match.group(1).split()
    assert stages, "the run order is empty"
    for stage in stages:
        assert f"stage_{stage}()" in text, f"no function for the stage {stage}"


def test_the_stage_functions_match_the_documented_run_order() -> None:
    """The guide and the script must not drift apart.

    ``docs/chui.md`` lists the stages in a table. A stage added to the
    script but not to the guide is a stage the operator cannot find.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    match = re.search(r'ALL_STAGES="([^"]+)"', text)
    stages = match.group(1).split()
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    for stage in stages:
        assert f"`{stage}`" in guide, f"the guide does not mention the stage {stage}"


# ---------------------------------------------------------------------------
# The batch script against the Python it calls
# ---------------------------------------------------------------------------


def test_every_flag_in_the_batch_script_is_accepted_by_its_target() -> None:
    """The check that would otherwise cost two days of GPU time.

    Each invocation is checked against the flags its own target declares.
    A flag that no parser accepts makes argparse exit with status 2, which
    in a batch script is one line in a log that nobody reads until the job
    is already dead.
    """
    checked = 0
    for invocation in _python_invocations(PIPELINE):
        target = invocation[0]
        used = _flags_used(invocation)
        if target.startswith("-m"):
            # The CLI module. The subcommand is the first bare word, and the
            # flags are checked against the parser it selects.
            module = target.split()[1]
            assert module == "clotho_retrieval.cli", f"unexpected module {module}"
            rest = invocation[2:]
            subcommand = next(
                (token for token in rest if not token.startswith("-")), None
            )
            declared = _declared_flags(SRC / "clotho_retrieval" / "cli.py")
            allowed = set(declared.get(None, set()))
            allowed |= set(declared.get(subcommand, set()))
        else:
            script_path = ROOT / target
            assert script_path.exists(), f"the batch script calls a missing file {target}"
            allowed = set()
            for parser_flags in _declared_flags(script_path).values():
                allowed |= parser_flags
        unknown = used - allowed
        assert not unknown, f"{target} does not accept {sorted(unknown)}"
        checked += 1
    assert checked >= 10, f"only {checked} invocations were checked; the extraction broke"


def test_the_batch_script_passes_both_conditions_to_one_retrieval_run() -> None:
    """The paired bootstrap needs both caption sets in the same process.

    The zero-shot versus fine-tuned contrast is a paired bootstrap over
    clips. If the two conditions were evaluated in separate runs, the
    comparison would have no paired resampling, and the interval on the
    difference would be the much narrower one that ignores the correlation
    between a clip's five captions.

    The conditions reach the script as a shell array rather than as two
    words on the command line, so the assertion is about the array and the
    invocation together: the array has to hold both conditions when both
    caption files are there, and the single evaluation has to be handed the
    whole array. The caption files travel the same way, in an array that
    carries the flag itself.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    assert re.search(r"conditions=\(zero_shot\s+fine_tuned\)", text), (
        "the two conditions are never put in one array"
    )
    assert re.search(r"caption_args=\(--captions", text), (
        "the caption files are not passed with their flag"
    )

    invocations = [
        invocation
        for invocation in _python_invocations(PIPELINE)
        if invocation[0].endswith("run_retrieval_eval.py")
    ]
    assert len(invocations) == 1, (
        f"the retrieval is evaluated {len(invocations)} times; the two "
        "conditions have to go into one run"
    )
    invocation = invocations[0]
    assert "--conditions" in _flags_used(invocation)
    assert "${conditions[@]}" in invocation, (
        "the evaluation is not handed the whole conditions array"
    )
    assert "${caption_args[@]}" in invocation, (
        "the evaluation is not handed the whole caption files array"
    )


# ---------------------------------------------------------------------------
# The dedicated audio-text reference
# ---------------------------------------------------------------------------
#
# The report reserves a row for the dedicated audio-text model. Whether that
# row holds numbers is decided by the batch script, and it is decided by one
# environment variable. The two ways it can go wrong are the two that cost a
# two-day job: the variable is not passed on, so the row stays empty after a
# run that was supposed to fill it; or the variable is passed on and the
# stage then skips, because the evaluation on disk is newer than the captions
# but was written without the model in it.


def _bash_function(name: str) -> str:
    """The source of one bash function from the pipeline script.

    The script cannot be sourced, because sourcing it would run the job. The
    function is therefore cut out of the text and run on its own, which is
    enough for the helpers that do not depend on the rest of the script.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    match = re.search(
        rf"^{re.escape(name)}\(\) \{{\n.*?^\}}",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert match, f"the pipeline script has no function {name}"
    return match.group(0)


def _bash_environment(tmp_path: Path) -> dict[str, str]:
    """An environment in which ``python`` is the interpreter running the tests.

    The script calls ``python`` by name. Putting a shim of that name on the
    path is what lets the test exercise the real helper on a machine where
    the interpreter has a different name or a different path.
    """
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim = shim_dir / "python"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    shim.chmod(0o755)
    environment = dict(os.environ)
    environment["PATH"] = f"{shim_dir}{os.pathsep}{environment.get('PATH', '')}"
    environment["PYTHONPATH"] = str(ROOT / "src")
    return environment


def _run_bash(script: str, environment: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )


def test_the_audio_text_model_is_off_unless_it_is_asked_for() -> None:
    """The model costs a gallery encode and a GPU, so it is not the default.

    The default has to be off rather than on, because the weight of the
    reference row is not worth paying for a run that does not quote it. The
    way it is switched on has to be an environment variable the operator can
    see, and it has to survive the resubmission of a failed job.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    assert 'WITH_CLAP="${WITH_CLAP:-0}"' in text, (
        "the dedicated audio-text model has no default, so a run that does "
        "not mention it cannot be told apart from one that asked for it"
    )
    assert re.search(r'if \[ "\$\{WITH_CLAP\}" = "1" \]; then', text), (
        "the variable is never tested"
    )
    assert "clap_args=(--with-clap)" in text, (
        "the flag is never put in the array that carries it to the evaluation"
    )
    assert re.search(r'WITH_CLAP="\$\{WITH_CLAP\}"', text), (
        "a resubmitted job does not carry the request, so the reference row "
        "would be empty in the run that finally completes"
    )


def test_the_flag_the_batch_script_passes_is_accepted_by_the_evaluation() -> None:
    """A flag in an array is not seen by the check that reads the invocation.

    The flag reaches the evaluation through an array expansion rather than
    being written into the command line, so the existing check that compares
    every flag in an invocation against the flags its target declares does
    not see it. A typo there is invisible to every other check in this file,
    and it costs the whole reference row.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    assignments = re.findall(r"clap_args=\(([^)]*)\)", text)
    assert assignments, "the flags for the dedicated audio-text model are not in an array"
    used = {
        token
        for assignment in assignments
        for token in assignment.split()
        if token.startswith("--")
    }
    assert used, "the array for the dedicated audio-text model is empty"

    allowed: set[str] = set()
    for parser_flags in _declared_flags(SCRIPTS / "run_retrieval_eval.py").values():
        allowed |= parser_flags
    unknown = used - allowed
    assert not unknown, f"run_retrieval_eval.py does not accept {sorted(unknown)}"


def test_the_stage_runs_again_when_the_saved_evaluation_has_no_model() -> None:
    """A stage that skips cannot notice what its output is missing.

    The evaluation on disk can be newer than the captions it was computed
    from and still not hold the reference row, because it was written by a
    run that did not ask for the model. The stage that reuses such an
    evaluation rebuilds the summary from it and the row stays empty, so the
    check for the model has to be made before the skip is taken.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    assert "evaluation_has_clap" in text, (
        "the stage does not look for the dedicated audio-text model in the "
        "evaluation it is about to reuse"
    )
    assert re.search(
        r"evaluation_has_clap \"\$\{RETRIEVAL_ZERO\}\" \|\| current=0", text
    ), "the zero-shot evaluation is not checked"
    assert re.search(
        r"evaluation_has_clap \"\$\{RETRIEVAL_FT\}\" \|\| current=0", text
    ), "the fine-tuned evaluation is not checked"
    # The check has to come before the skip, not after it.
    assert text.index("evaluation_has_clap") < text.index(
        "rebuilding the summary from them"
    ), "the check happens after the stage has already decided to skip"


def test_the_script_reads_the_system_name_from_the_package(tmp_path) -> None:
    """The script and the report have to name the system the same way.

    The name is read from the package constant, so the two cannot drift
    apart the way the checkpoint identifier and the report's row did.
    """
    from clotho_retrieval.constants import CLAP_SYSTEM_NAME

    function = _bash_function("clap_system_name")
    result = _run_bash(
        f"{function}\nclap_system_name", _bash_environment(tmp_path)
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == CLAP_SYSTEM_NAME, result.stdout


def test_the_check_for_the_model_reads_the_saved_evaluation(tmp_path) -> None:
    """The check has to tell a run with the model from a run without it.

    The artefact is the only place the answer is recorded, so the check
    reads it and looks for the system by name. A check that always passed
    would leave the row empty after every run; one that always failed would
    make the stage re-run on every job.
    """
    environment = _bash_environment(tmp_path)
    # The check reads the name through the helper that asks the package for
    # it, so both functions have to be in the shell for it to run.
    function = "\n".join(
        [
            _bash_function("clap_system_name"),
            _bash_function("evaluation_has_clap"),
        ]
    )

    with_model = tmp_path / "with_model.json"
    with_model.write_text(
        '{"ranks": {"clap_dense": [1, 2, 3]}, "query_clip_ids": {}}',
        encoding="utf-8",
    )
    without_model = tmp_path / "without_model.json"
    without_model.write_text(
        '{"ranks": {"gemma4_e2b_zero_shot_dense": [1, 2, 3]}, '
        '"query_clip_ids": {}}',
        encoding="utf-8",
    )
    missing = tmp_path / "not_there.json"

    for artefact, expected in (
        (with_model, 0),
        (without_model, 1),
        (missing, 1),
    ):
        result = _run_bash(
            f"{function}\nevaluation_has_clap \"{artefact}\"", environment
        )
        assert result.returncode == expected, (
            f"{artefact.name}: the check returned {result.returncode}, "
            f"expected {expected}"
        )


def test_the_batch_script_skips_a_stage_when_its_output_is_present() -> None:
    """Resumability is the reason the job can be restarted after a timeout.

    A stage that always re-runs makes the two-day job unresumable, because
    the stage that never finishes is the one that keeps starting over.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    assert "should_skip" in text
    assert re.search(
        r"should_skip\s+\"?\$\{?(CAPTIONS_|SUMMARY|FINETUNE_MARKER)", text
    ), "the artefact constants are not used in the skip test"


# ---------------------------------------------------------------------------
# The stage runner
# ---------------------------------------------------------------------------
#
# The stage functions write their progress to stdout and their failures to
# stderr, and Slurm sends those to two different files. A summary log that
# is pasted on its own then says that a stage failed without saying why, and
# the reason has to be fetched from a second file before the failure can be
# acted on. Every failure of this project so far cost a round trip for
# exactly that reason.


def _run_a_stage(root: Path, *, stage_status: int) -> tuple[int, str, str]:
    """Run the pipeline's stage runner against a stage that behaves like one.

    The stage prints a progress line on stdout, prints a traceback on
    stderr and exits with a status, which is what a Python stage does when
    it raises.
    """
    harness = root / "stage_runner.sh"
    harness.write_text(
        "\n".join(
            [
                "set -uo pipefail",
                f'SCRATCH_ROOT="{root}"',
                f'REPO_DIR="{ROOT}"',
                'cd "${REPO_DIR}"',
                _shell_function(PIPELINE, "log"),
                _shell_function(PIPELINE, "run_stage"),
                "stage_demo() {",
                '  echo "captioning the split"',
                '  echo "Traceback (most recent call last):" >&2',
                '  echo "  ValueError: the waveform is 30.00s" >&2',
                f"  exit {stage_status}",
                "}",
                "run_stage demo",
                "status=$?",
                'echo "runner_status=${status}"',
                'exit "${status}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        ["bash", str(harness)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin", "HOME": str(root)},
    )
    return result.returncode, result.stdout, result.stderr


def test_the_output_of_a_failing_stage_reaches_the_summary_log() -> None:
    """One pasted file has to carry both what happened and why.

    The traceback of a Python stage is written to stderr, and Slurm puts
    stderr in a file of its own. The runner merges the two streams, so the
    summary log holds the traceback too.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _status, out, _err = _run_a_stage(root, stage_status=1)

    assert "captioning the split" in out, out
    assert "Traceback (most recent call last):" in out, out
    assert "ValueError: the waveform is 30.00s" in out, out


def test_a_failing_stage_is_reported_with_the_reason_it_failed() -> None:
    """The failure has to name the status and quote the tail of the log."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        status, _out, err = _run_a_stage(root, stage_status=1)

    assert status != 0, "the runner hid the failure"
    assert "stage demo exited with status 1" in err, err
    assert "the last lines of" in err, err
    assert "ValueError: the waveform is 30.00s" in err, err


def test_a_stage_that_succeeds_leaves_the_runner_succeeding() -> None:
    """A stage that works must not be reported as a failure."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        status, out, err = _run_a_stage(root, stage_status=0)

    assert status == 0, f"the runner failed a stage that worked:\n{out}\n{err}"
    assert "exited with status" not in err, err


def test_the_output_of_a_stage_is_kept_in_a_file_of_its_own() -> None:
    """The stage log is where the whole output of a stage is kept.

    It is the file to read when a stage printed something that scrolled past
    the end of the summary log.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _run_a_stage(root, stage_status=1)
        stage_log = root / "logs" / "stage_demo.log"

        assert stage_log.exists(), "the stage wrote no log of its own"
        text = stage_log.read_text(encoding="utf-8")

    assert "captioning the split" in text, text
    assert "Traceback (most recent call last):" in text, text


def test_the_stage_loop_runs_every_stage_through_the_runner() -> None:
    """A stage run outside the runner keeps its output in a file nobody reads.

    The runner is what puts the output of a stage into the summary log. A
    stage called directly leaves its traceback in the separate error file,
    and the summary log goes on saying only that the stage failed.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    loop = re.search(
        r"^for stage in \$\{ALL_STAGES\}.*?^done", text, re.MULTILINE | re.DOTALL
    )
    assert loop, "the stage loop was not found"
    assert 'run_stage "${stage}"' in loop.group(0), loop.group(0)
    assert '"stage_${stage}"' not in loop.group(0), loop.group(0)


def test_the_guide_documents_the_stage_logs() -> None:
    """The per-stage log has to be findable from the guide.

    The point of the stage log is that the reason a stage failed is in the
    file the operator is already looking at. A log that exists but is not
    written down is the same as no log at all.
    """
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    assert "The stage logs" in guide
    assert "stage_<name>.log" in guide
    # The command that shows the traceback of the job that failed.
    assert "pipeline_57927.err" in guide


def test_the_guide_documents_the_captioning_checkpoint() -> None:
    """A checkpoint that is not written down is a checkpoint nobody uses.

    The stage writes it on its own, so an operator does not have to know
    about it for it to work. They do have to know about it to delete it when
    the prompt or the model changes, because a checkpoint under different
    settings is ignored and the run starts again.
    """
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    assert "A captioning run resumes where it stopped" in guide
    assert "checkpoints/captions_zero_shot_evaluation.json" in guide
    assert "checkpoints/captions_fine_tuned_evaluation.json" in guide


def test_the_guide_documents_the_duration_tolerance() -> None:
    """The tolerance is a silent change to what the loader accepts.

    A clip that is a fraction over the ceiling is now cut rather than
    rejected, and the log line that says so is the only evidence that it
    happened. The guide has to explain why the ceiling is not simply the
    ceiling.
    """
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    assert "The other edge of the same resampling" in guide
    assert "AUDIO_DURATION_TOLERANCE_S" in guide


# ---------------------------------------------------------------------------
# The artefact paths against the library that writes them
# ---------------------------------------------------------------------------


def _shell_constant(name: str) -> str:
    """Read a constant out of the batch script."""
    text = PIPELINE.read_text(encoding="utf-8")
    match = re.search(rf'^{name}="([^"]+)"', text, re.MULTILINE)
    assert match, f"the batch script does not define {name}"
    return match.group(1)


def test_the_caption_paths_match_the_configs_that_produce_them() -> None:
    """The two conditions write into different directories.

    The zero-shot captions land in the output directory of
    ``configs/zeroshot.yaml`` and the fine-tuned captions in the output
    directory of ``configs/finetune.yaml``. The batch script has to look in
    exactly those places, or the retrieval stage will not find the files it
    is meant to evaluate.
    """
    from clotho_retrieval.config import load_config

    zeroshot = load_config(ROOT / "configs" / "zeroshot.yaml")
    finetune = load_config(ROOT / "configs" / "finetune.yaml")
    split = zeroshot.retrieval.gallery_split

    expected_zero = str(zeroshot.output_dir / f"captions_zero_shot_{split}.json")
    expected_ft = str(finetune.output_dir / f"captions_fine_tuned_{split}.json")
    assert _shell_constant("CAPTIONS_ZERO") == expected_zero
    assert _shell_constant("CAPTIONS_FT") == expected_ft


def test_the_summary_and_failure_paths_match_the_library() -> None:
    """The summary and the failure reports are written into the default
    output directory, because the retrieval and failure stages run with
    ``configs/default.yaml``.
    """
    from clotho_retrieval.config import load_config

    default = load_config(ROOT / "configs" / "default.yaml")
    expected_summary = str(default.output_dir / "retrieval_summary.json")
    assert _shell_constant("SUMMARY") == expected_summary

    for condition in ("zero_shot", "fine_tuned"):
        expected = str(default.output_dir / f"failures_gemma4_e2b_{condition}_dense.json")
        name = "FAILURES_ZERO" if condition == "zero_shot" else "FAILURES_FT"
        assert _shell_constant(name) == expected


def test_the_adapter_marker_is_where_the_trainer_writes_the_adapter() -> None:
    """The trainer saves into the run directory itself.

    ``trainer.save_model(str(output_dir))`` writes the adapter files into
    the run directory, not into a subdirectory of it, so the marker the
    batch script looks for has to be that directory. A config that points
    one level deeper makes the fine-tuned captioning stage fail with a
    missing adapter, long after the training has finished.
    """
    from clotho_retrieval.config import load_config

    finetune = load_config(ROOT / "configs" / "finetune.yaml")
    expected = str(Path(finetune.train.output_dir) / "adapter_config.json")
    assert _shell_constant("ADAPTER_MARKER") == expected
    assert str(finetune.model.adapter_path) == str(finetune.train.output_dir), (
        "the fine-tuned config points at a different directory than the trainer writes"
    )


def test_the_finetune_marker_is_the_file_the_trainer_writes_last() -> None:
    """The stage is complete when the outcome is there, not when the adapter is.

    Job 57954 trained for two hours and fifty-four minutes, wrote the
    adapter, and then died on the last line of the stage while it was
    writing the record of what the run had cost. The adapter was on disk
    and the record was not, so a pipeline that skipped on the adapter would
    have skipped the stage for ever and the outcome would never have
    existed at all.
    """
    from clotho_retrieval.config import load_config

    finetune = load_config(ROOT / "configs" / "finetune.yaml")
    expected = str(Path(finetune.train.output_dir) / "training_outcome.json")
    assert _shell_constant("FINETUNE_MARKER") == expected


def test_the_finetune_stage_skips_on_the_outcome_and_not_on_the_adapter() -> None:
    """The skip condition of the fine-tune stage is the outcome file.

    The adapter is written first and the outcome last, so the outcome is
    the only marker that says the stage ran to its end.
    """
    function = _shell_function(PIPELINE, "stage_finetune")

    assert re.search(r"should_skip\s+\"?\$\{?FINETUNE_MARKER", function), (
        "the fine-tune stage does not skip on the outcome file"
    )
    assert "ADAPTER_MARKER" not in function, (
        "the fine-tune stage still skips on the adapter, which is written before the outcome"
    )


def test_the_trainer_writes_the_outcome_where_the_marker_expects_it() -> None:
    """The marker and the trainer have to name the same file.

    The batch script and the Python that it calls are edited separately, and
    a rename on one side alone would make the stage re-run on every
    submission, which costs three GPU hours each time.
    """
    source = (
        ROOT / "src" / "clotho_retrieval" / "finetune" / "train_lora.py"
    ).read_text(encoding="utf-8")

    assert 'outcome.save(output_dir / "training_outcome.json")' in source
    assert _shell_constant("FINETUNE_MARKER").endswith("/training_outcome.json")


def test_the_configs_the_batch_script_uses_all_exist() -> None:
    """A renamed config would otherwise fail in the stage that needs it."""
    referenced = set()
    for invocation in _python_invocations(PIPELINE):
        for token in invocation:
            if token.startswith("configs/") and token.endswith((".yaml", ".yml")):
                referenced.add(token)
    assert referenced, "no config was referenced"
    for config in referenced:
        assert (ROOT / config).exists(), f"the batch script references a missing {config}"


def _figures_the_script_writes() -> set[str]:
    """The names of the panels the pipeline can write.

    They are collected from the calls that write them, not from the list in
    the module docstring. The docstring is what a reader trusts; the calls are
    what runs, and a name that is in the docstring but in no call is a figure
    the report cannot show.

    The calls live in the package, where the drawing code belongs, and the
    two entry points reach them from there: the script that draws the figures
    on their own, and the one that draws them and fills the report's tables
    in a single command.
    """
    tree = ast.parse(
        (ROOT / "src" / "clotho_retrieval" / "analysis" / "figures.py").read_text(
            encoding="utf-8"
        )
    )
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if not isinstance(function, ast.Name) or function.id != "_write_figure":
            continue
        if not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            names.add(first.value)
    assert names, "no figure is written by the figure code"
    return names


def test_the_report_shows_only_figures_the_script_can_write() -> None:
    """A panel the script never draws is a broken link in the report.

    The report is the deliverable and the figures are its evidence, so every
    reference has to be to a figure the pipeline is able to produce from the
    artefacts. One figure is conditional — the training history needs an
    artefact the runs did not write — and the report does not reference it,
    which is correct: the reference list is checked against the drawings, not
    the other way round.
    """
    report = (ROOT / "reports" / "report.md").read_text(encoding="utf-8")
    references = re.findall(r"!\[[^\]]*\]\((figures/[^)]+)\)", report)

    assert references, "the report references no figures at all"

    writable = _figures_the_script_writes()
    for reference in references:
        assert Path(reference).name in writable, (
            f"the report references {reference}, which the figure code never writes"
        )


def test_the_report_and_the_batch_script_agree_on_the_figures_directory() -> None:
    """The panels resolve against the directory the pipeline writes them to.

    The report sits in ``reports/`` and names its panels as
    ``figures/<name>.png``, so it reads them from ``reports/figures/``. The
    batch script wrote them to the top-level ``figures/`` instead, which is
    scratch and is not committed, so a finished run left the report pointing
    at nothing. Neither side is wrong on its own; they have to agree.
    """
    figures_dir = Path(_shell_constant("FIGURES_DIR"))
    assert figures_dir == Path("reports/figures"), (
        "the batch script writes its figures somewhere the report does not read"
    )

    report = (ROOT / "reports" / "report.md").read_text(encoding="utf-8")
    references = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", report)
    assert references, "the report references no figures at all"

    for reference in references:
        resolved = (Path("reports") / reference).parent
        assert resolved == figures_dir, (
            f"the report resolves {reference} to {resolved}, "
            f"but the batch script writes its figures to {figures_dir}"
        )


# ---------------------------------------------------------------------------
# The environment activation
# ---------------------------------------------------------------------------


def _conda_activate_calls(path: Path) -> list[list[str]]:
    """Every place where ``conda activate`` is run as a command.

    The comments that mention the command are not commands, so the script is
    read through the same tokeniser the other checks use.
    """
    calls = []
    for tokens in _logical_commands(path):
        for index, token in enumerate(tokens):
            if token != "conda":
                continue
            if index + 1 < len(tokens) and tokens[index + 1] == "activate":
                calls.append(tokens[index:])
                break
    return calls


def _env_file_body() -> str:
    """The here-document that ``setup_chui.sh`` writes into the environment file."""
    text = SETUP.read_text(encoding="utf-8")
    body = text.split('cat > "${ENV_FILE}" <<EOF', 1)
    assert len(body) == 2, "the setup script does not write an environment file"
    return body[1].split("\nEOF", 1)[0]


def _rendered_env_file(
    scratch_root: Path,
    env_path: Path,
    repo_dir: Path,
    proxy_exports: str = "",
    java_exports: str = "",
) -> str:
    """The environment file with its paths filled in.

    The file is written from a here-document, so the paths are expanded when
    it is written and the ones that are meant to be read when it is sourced
    are escaped. This fills them in the way the shell would.
    """
    body = _env_file_body()
    body = body.replace("${SCRATCH_ROOT}", str(scratch_root))
    body = body.replace("${CONDA_ENV_NAME}", "clotho_retrieval")
    body = body.replace("${CONDA_ENV_PATH}", str(env_path))
    body = body.replace("${REPO_DIR}", str(repo_dir))
    # The proxy lines are written by the setup script from whatever the
    # login node had set. There are none by default, and the here-document
    # expands them away when there are none.
    body = body.replace("${PROXY_EXPORTS}", proxy_exports)
    # The Java lines are written the same way, from the runtime the setup
    # script found. There are none when no runtime was found, and an empty
    # export would be worse than none, because the library reads the
    # variable as a path.
    body = body.replace("${JAVA_EXPORTS}", java_exports)
    # The here-document is not quoted, so a backslash before a dollar sign
    # is dropped and the variable it names is left for the shell that
    # sources the file. That is what makes PATH expand at source time
    # rather than at write time, and the rendering has to keep it.
    body = body.replace("\\${", "${")
    return body


def _fake_environment(root: Path) -> tuple[Path, Path]:
    """A directory that looks like an installed conda environment.

    The ``python`` in it answers ``--version`` and fails on anything else,
    which is enough for the shell to choose it and for the preflight to
    report a missing torch rather than a missing interpreter.
    """
    env_path = root / "conda_local" / "envs" / "clotho_retrieval"
    bin_dir = env_path / "bin"
    bin_dir.mkdir(parents=True)
    python = bin_dir / "python"
    python.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  --version) echo "Python 3.12.15" ;;\n'
        "  *) exit 1 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    return env_path, python


def test_the_batch_script_does_not_activate_conda() -> None:
    """``conda activate`` needs the conda shell function, and a job has not
    loaded it.

    The first batch job died in its first second with "conda: command not
    found", and then with "python: command not found", because the
    environment's bin directory was never on PATH. The environment goes on
    PATH instead, which is the part of the activation a script needs.
    """
    assert not _conda_activate_calls(PIPELINE), (
        "the batch script calls conda activate, which does not work in a "
        "non-interactive shell"
    )


def test_the_environment_file_puts_the_environment_on_path() -> None:
    """The environment file is what the job sources, so it is what has to
    make the environment findable.

    The activation is the environment's bin directory at the front of PATH.
    Anything less and a shell that has not loaded conda cannot find the
    interpreter the whole pipeline runs on.
    """
    body = _env_file_body()
    assert 'export PATH="${CONDA_ENV_PATH}/bin:' in body, (
        "the environment file does not put the environment on PATH"
    )
    assert 'export CONDA_PREFIX="${CONDA_ENV_PATH}"' in body


def test_the_environment_file_finds_the_python_in_a_bare_shell() -> None:
    """The check that would have caught the failed job.

    A Slurm job runs a non-interactive shell with nothing on PATH but the
    system utilities. The environment file is sourced there, and the
    environment's own python has to be the one that is found afterwards.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env_path, python = _fake_environment(root)
        env_file = root / "chui_env.sh"
        env_file.write_text(
            _rendered_env_file(root, env_path, root), encoding="utf-8"
        )

        result = subprocess.run(
            [
                "bash",
                "--noprofile",
                "--norc",
                "-c",
                f". '{env_file}'\ncommand -v python",
            ],
            capture_output=True,
            text=True,
            check=False,
            env={"PATH": "/usr/bin:/bin", "HOME": str(root)},
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == str(python), (
            "the environment file did not put the environment's python on PATH"
        )


def test_the_batch_script_finds_its_python_in_a_bare_shell() -> None:
    """The job has to find the environment even without the environment file.

    A job submitted against an environment that an older version of the
    setup script built has an environment file without the PATH line in it.
    The batch script puts the environment on PATH itself, so the job works
    either way.

    The run stops at the preflight, because the fake environment has no
    torch, and that is the point: the complaint has to be about the missing
    torch and not about a missing interpreter.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env_path, python = _fake_environment(root)
        scratch = root / "scratch"
        scratch.mkdir()
        env_file = scratch / "chui_env.sh"
        env_file.write_text(
            _rendered_env_file(scratch, env_path, root), encoding="utf-8"
        )

        result = subprocess.run(
            ["bash", str(PIPELINE)],
            capture_output=True,
            text=True,
            check=False,
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(root),
                "SCRATCH_ROOT": str(scratch),
                "CONDA_ENV_PATH": str(env_path),
                "ENV_FILE": str(env_file),
                # No stage is named "none", and the script falls back to
                # every stage when this variable is empty.
                "STAGES": "none",
            },
        )
        output = result.stdout + result.stderr
        assert "command not found" not in output, (
            f"the job could not find its interpreter:\n{output}"
        )
        assert str(python) in output, (
            f"the job did not use the environment's python:\n{output}"
        )
        assert "torch is not installed" in output, (
            f"the preflight did not run:\n{output}"
        )


def test_the_setup_script_falls_back_to_path_when_conda_cannot_activate() -> None:
    """``conda activate`` fails when conda was found as a plain executable.

    The setup script looks for conda in three places, and the last of them
    is whatever is on PATH. That one has no shell function, and the call
    fails with "Run 'conda init' before 'conda activate'". Putting the
    environment on PATH is enough for everything the script does after
    that, so it is the fallback.
    """
    text = SETUP.read_text(encoding="utf-8")
    assert 'if ! conda activate "${CONDA_ENV_PATH}"' in text, (
        "the activation is not guarded"
    )
    assert 'export PATH="${CONDA_ENV_PATH}/bin:${PATH}"' in text, (
        "there is no fallback that puts the environment on PATH"
    )


# ---------------------------------------------------------------------------
# The setup script
# ---------------------------------------------------------------------------


def test_the_conda_environment_lives_in_scratch_and_not_in_home() -> None:
    """The cluster asks for nothing large to be stored in the home directory.

    A conda environment is a few gigabytes, so it has to be built under
    scratch. The default in the setup script is a path under the scratch
    root, and the environment is created with ``-p`` so that it is
    registered by path rather than by name.
    """
    text = SETUP.read_text(encoding="utf-8")
    assert 'CONDA_ENV_PATH="${CONDA_ENV_PATH:-${SCRATCH_ROOT}/conda_local/envs/' in text
    assert "conda create -y -p" in text, "the environment is not created by path"


def test_the_setup_script_redirects_every_cache_into_scratch() -> None:
    """Model weights and the CoreNLP jar are both multi-megabyte downloads.

    Left in the default location they land in the home directory, which is
    exactly what the cluster asks to keep free. The environment file is
    what the batch job sources, so the redirections have to be there.

    The pip and the conda caches are in the list as well, and they are the
    two that actually fill the home directory during an install: the CUDA
    stack is about three gigabytes of wheels, and both tools keep a copy
    of what they download.
    """
    text = SETUP.read_text(encoding="utf-8")
    for variable in (
        "HF_HOME",
        "TORCH_HOME",
        "XDG_CACHE_HOME",
        "MPLCONFIGDIR",
        "AAC_METRICS_CACHE_PATH",
        "NLTK_DATA",
        "PIP_CACHE_DIR",
        "CONDA_PKGS_DIRS",
        "TMPDIR",
    ):
        assert f"export {variable}=" in text, f"{variable} is not redirected"
        line = next(
            line for line in text.splitlines() if f"export {variable}=" in line
        )
        assert "${SCRATCH_ROOT}" in line, f"{variable} does not point into scratch"


def test_the_caches_are_redirected_before_the_first_download() -> None:
    """The ordering is the fix, not the redirections themselves.

    pip writes the wheels it downloads into its cache, and the cache is at
    home unless ``XDG_CACHE_HOME`` says otherwise. The home directory of a
    CHUI account has a quota of a few hundred megabytes and the CUDA stack
    is three gigabytes, so an install whose redirections come *after* the
    download dies part way through the last CUDA wheel with ``Errno 122
    Disk quota exceeded``, leaving the wheels it already fetched at home
    taking up the space that was left.

    The redirections therefore have to appear in the file before the first
    pip call, not merely somewhere in it. The exports in the here-document
    that writes ``chui_env.sh`` do not count: they are written to a file
    for the batch job to source, and the setup script never runs them.
    """
    lines = SETUP.read_text(encoding="utf-8").splitlines()

    installs = [
        index
        for index, line in enumerate(lines)
        if line.startswith("pip_install ")
    ]
    assert installs, "the setup script installs nothing"

    before = lines[: min(installs)]
    for variable in ("XDG_CACHE_HOME", "PIP_CACHE_DIR", "CONDA_PKGS_DIRS"):
        assert any(
            line.startswith(f"export {variable}=") for line in before
        ), f"{variable} is redirected after the first pip call, so the wheels go home"


def test_no_pip_call_keeps_a_second_copy_of_the_wheels() -> None:
    """The CUDA stack is about three gigabytes, and a cached copy of it is
    three gigabytes of scratch that buys nothing.

    The environment holds the packages once they are unpacked, so pip is
    told not to keep the wheels as well. The cost is that a repeated
    install downloads them again.
    """
    lines = SETUP.read_text(encoding="utf-8").splitlines()

    args_line = next(line for line in lines if line.startswith("PIP_ARGS="))
    assert "--no-cache-dir" in args_line, "the shared pip arguments keep the cache"

    for line in lines:
        if not line.startswith("pip_install "):
            continue
        if "${PIP_ARGS[@]}" in line:
            continue
        assert "--no-cache-dir" in line, f"a pip call keeps the cache: {line}"


def test_the_setup_script_clears_a_stale_cache_from_the_home_directory() -> None:
    """A failed install leaves the wheels it fetched at home.

    The next attempt then has less room than the first one, so it fails
    sooner. The cache is worth nothing, because the scratch filesystem
    holds the real one, and it can always be rebuilt.
    """
    text = SETUP.read_text(encoding="utf-8")
    assert "clean_home_caches" in text, "the home cache is never cleaned"
    for cache in ('"${HOME}/.cache/pip"', '"${HOME}/.conda/pkgs"'):
        assert cache in text, f"the stale cache {cache} is not removed"


def test_the_setup_script_reports_the_free_space_of_each_filesystem() -> None:
    """A quota failure is only diagnosable if the numbers were printed first.

    The script reports the free space of the home filesystem and of scratch
    before the install and again after it, so the log says which one ran
    out instead of leaving it to be guessed at.
    """
    text = SETUP.read_text(encoding="utf-8")
    assert "report_space" in text
    assert text.count("report_space ") >= 2, "the space is only reported once"
    assert "df -h" in text


def test_the_setup_script_and_the_environment_file_agree_on_the_caches() -> None:
    """The batch job sources ``chui_env.sh``; the setup script exports the
    same paths.

    If the two disagree, the install puts a cache on scratch and the job
    that follows the install puts it back at home.
    """
    text = SETUP.read_text(encoding="utf-8")
    env_block = text.split('cat > "${ENV_FILE}" <<EOF', 1)[1].split("\nEOF", 1)[0]

    for variable in (
        "XDG_CACHE_HOME",
        "PIP_CACHE_DIR",
        "CONDA_PKGS_DIRS",
        "TMPDIR",
        "HF_HOME",
        "TORCH_HOME",
    ):
        setup_line = next(
            line for line in text.splitlines() if line.startswith(f"export {variable}=")
        )
        match = re.search(r"\$\{SCRATCH_ROOT\}(/[^\"}$]*)", setup_line)
        assert match, f"{variable} does not point into scratch"
        suffix = match.group(1)
        assert f'export {variable}="${{SCRATCH_ROOT}}{suffix}"' in env_block, (
            f"the environment file puts {variable} somewhere else than the setup script"
        )


def test_the_setup_script_does_not_install_the_metrics_extra_normally() -> None:
    """The dependency conflict has to stay resolved, not reappear.

    ``aac-metrics`` depends on ``msclap``, and ``msclap`` pins
    ``transformers<5.0.0``, while this project needs ``transformers>=5.5.2``
    for Gemma 4. Installing the metrics extra the ordinary way resolves
    the conflict in favour of the older pin and produces an environment in
    which the model cannot be loaded at all. The setup script therefore
    installs those two packages with ``--no-deps`` and puts their real
    runtime requirements in by hand.
    """
    text = SETUP.read_text(encoding="utf-8")
    assert '-e ".[gpu,retrieval,dev]"' in text
    assert ".[gpu,retrieval,metrics,dev]" not in text, (
        "the metrics extra is installed normally, which downgrades transformers"
    )
    # Both packages go in on one --no-deps call, because that is the flag
    # that stops msclap dragging transformers back below 5.0.0.
    no_deps_lines = [line for line in text.splitlines() if "--no-deps" in line]
    assert no_deps_lines, "no package is installed with --no-deps"
    assert any("aac-metrics" in line for line in no_deps_lines)
    assert any("msclap" in line for line in no_deps_lines)
    # Their genuine runtime requirements are then installed by hand.
    for package in ("pythonwrench", "torchmetrics", "torchlibrosa", "scikit-learn"):
        assert package in text, f"{package} is not installed"


def test_the_setup_script_verifies_the_install_on_a_compute_node() -> None:
    """The login node has no GPU driver.

    A check that runs on the login node proves nothing about the GPU, and
    the failure it would miss is the one that matters: a torch build
    without the right CUDA support, which imports cleanly and then fails on
    the first tensor it moves to the device.
    """
    text = SETUP.read_text(encoding="utf-8")
    assert "srun" in text
    assert "nvidia-smi" in text
    assert "torch.cuda.is_available()" in text


def test_the_setup_script_offers_a_rehearsal_before_a_long_job() -> None:
    """The short run is the cheapest way to find a broken environment.

    A fifty-clip rehearsal exercises every code path in a few minutes, and
    it is what turns a two-day commitment into a test.
    """
    text = SETUP.read_text(encoding="utf-8")
    assert "--with-data" in text
    assert "--skip-gpu-check" in text
    assert "--recreate" in text

    pipeline_text = PIPELINE.read_text(encoding="utf-8")
    assert "LIMIT" in pipeline_text
    assert "--limit" in pipeline_text


@pytest.mark.parametrize("script", [SETUP, PIPELINE], ids=lambda path: path.name)
def test_the_scripts_leave_no_credential_in_the_source(script: Path) -> None:
    """Nothing that looks like a token may be committed to a public repository."""
    text = script.read_text(encoding="utf-8")
    assert not re.search(r"gh[pousr]_[A-Za-z0-9]{16,}", text)
    assert "GITHUB_TOKEN=" not in text


# ---------------------------------------------------------------------------
# The partition and the wall clock
# ---------------------------------------------------------------------------

# The wall clock each CHUI partition allows, in days, as reported by sinfo.
PARTITION_DAYS = {
    "test": 1 / 24,
    "debug": 0.5 / 24,
    "gpu1": 1.0,
    "normal": 1.0,
    "gpulong": 4.0,
    "cpulong": 8.0,
}


def _wall_clock_days(value: str) -> float:
    """The length of a Slurm wall clock, in days.

    Slurm writes it as ``D-HH:MM:SS`` when the length is a day or more and
    as ``HH:MM:SS`` when it is not.
    """
    if "-" in value:
        days, _, clock = value.partition("-")
        return float(days) + _wall_clock_days(clock)
    parts = [float(part) for part in value.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return (parts[0] * 3600 + parts[1] * 60 + parts[2]) / 86400


def test_the_batch_script_asks_for_a_partition_that_allows_the_wall_clock() -> None:
    """A job that asks for more time than its partition allows is not admitted.

    The fine-tune is the long stage, so the request is two days. ``gpu1``
    allows one and ``gpulong`` allows four, and the pipeline has to be on
    the second one. Asking ``gpu1`` for two days is either refused or
    admitted with a clamped limit, and a job that is killed at the limit
    leaves an incomplete run behind.
    """
    text = PIPELINE.read_text(encoding="utf-8")

    partition = re.search(r"^#SBATCH --partition=(\S+)", text, re.MULTILINE)
    assert partition, "the batch script does not request a partition"
    time_limit = re.search(r"^#SBATCH --time=(\S+)", text, re.MULTILINE)
    assert time_limit, "the batch script does not request a wall clock"

    name = partition.group(1)
    assert name in PARTITION_DAYS, f"the partition {name} is not a known one"
    requested = _wall_clock_days(time_limit.group(1))
    allowed = PARTITION_DAYS[name]
    assert requested <= allowed, (
        f"the job asks for {requested:.2f} days on {name}, which allows {allowed:.2f}"
    )


def test_the_batch_script_states_the_wall_clock_it_was_given() -> None:
    """A clamped request has to be visible in the log.

    The job prints the limit of its partition next to the limit it was
    given, so an operator can see straight away that the two differ. The
    limit the job was given is read from scontrol, because that is the
    limit Slurm enforces. The environment variable that was used for it
    does not exist, so the log said "unknown minutes" on every run and the
    comparison it was written for never happened.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    assert "MaxTime" in text
    assert "scontrol show job" in text
    assert "TimeLimit=" in text
    assert "SLURM_JOB_TIME_LIMIT" not in text


def _run_with_a_fake_scontrol(root: Path, max_time: str) -> str:
    """Run the batch script against a partition with a given wall clock.

    A fake ``scontrol`` answers the two questions the script asks: the limit
    of the job and the limit of the partition. The run stops at the
    preflight, because the fake environment has no torch, and the log up to
    that point is what the test looks at.
    """
    env_path, _ = _fake_environment(root)
    scratch = root / "scratch"
    scratch.mkdir(exist_ok=True)
    repo = root / "repo"
    repo.mkdir(exist_ok=True)
    env_file = scratch / "chui_env.sh"
    env_file.write_text(_rendered_env_file(scratch, env_path, repo), encoding="utf-8")

    fakebin = root / "fakebin"
    fakebin.mkdir(exist_ok=True)
    scontrol = fakebin / "scontrol"
    scontrol.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        '  "show job 57684")\n'
        '    echo "JobId=57684 Partition=gpulong TimeLimit=2-00:00:00" ;;\n'
        "  \"show partition gpulong\")\n"
        f'    echo "PartitionName=gpulong MaxTime={max_time}" ;;\n'
        "  *) exit 1 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    scontrol.chmod(0o755)

    result = subprocess.run(
        ["bash", str(PIPELINE)],
        capture_output=True,
        text=True,
        check=False,
        env={
            "PATH": f"{fakebin}:/usr/bin:/bin",
            "HOME": str(root),
            "SCRATCH_ROOT": str(scratch),
            "CONDA_ENV_PATH": str(env_path),
            "ENV_FILE": str(env_file),
            "CLOTHO_REPO_DIR": str(repo),
            "STAGES": "none",
            "SLURM_JOB_ID": "57684",
            "SLURM_JOB_PARTITION": "gpulong",
        },
    )
    return result.stdout + result.stderr


def test_the_batch_script_warns_when_the_request_exceeds_the_partition() -> None:
    """A request the partition cannot satisfy has to say so.

    The pipeline asks for two days. On a partition that allows one day,
    Slurm either refuses the request or clamps it, and a job that is killed
    at the limit leaves an incomplete run behind. The comparison has to be
    the right way round: a request that fits is not a warning, and a
    request that does not fit is.
    """
    with tempfile.TemporaryDirectory() as tmp:
        output = _run_with_a_fake_scontrol(Path(tmp), "1-00:00:00")
    assert "the job asked for 2-00:00:00 while the partition allows 1-00:00:00" in output, (
        f"the oversized request was not reported:\n{output}"
    )


def test_the_batch_script_does_not_warn_when_the_request_fits_the_partition() -> None:
    """The normal case has to stay quiet.

    The pipeline asks for two days and ``gpulong`` allows four, so the
    comparison finds nothing to complain about. A check that reported that
    as a problem would put a warning in every log of every good run.
    """
    with tempfile.TemporaryDirectory() as tmp:
        output = _run_with_a_fake_scontrol(Path(tmp), "4-00:01:00")
    assert "the job asked for" not in output, (
        f"a request that fits was reported:\n{output}"
    )
    assert "partition gpulong allows 4-00:01:00" in output


def test_the_batch_script_does_not_warn_when_the_partition_has_no_limit() -> None:
    """A partition with no limit of its own is not a number of minutes.

    Slurm writes such a partition as UNLIMITED, and converting that to
    minutes gives zero. A comparison against zero would find every request
    too large, so the check has to leave the limit alone.
    """
    with tempfile.TemporaryDirectory() as tmp:
        output = _run_with_a_fake_scontrol(Path(tmp), "UNLIMITED")
    assert "the job asked for" not in output, (
        f"a partition without a limit was reported:\n{output}"
    )


def _wall_clock_in_minutes(spec: str) -> int:
    """Run the batch script's own conversion on a wall clock."""
    text = PIPELINE.read_text(encoding="utf-8")
    match = re.search(
        r"^time_to_minutes\(\) \{.*?^\}\n", text, re.MULTILINE | re.DOTALL
    )
    assert match, "the batch script has no wall clock conversion"
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as handle:
        handle.write(match.group(0))
        path = handle.name
    try:
        result = subprocess.run(
            ["bash", "-c", f'. "{path}"\ntime_to_minutes "{spec}"'],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        os.unlink(path)
    assert result.returncode == 0, result.stderr
    return int(result.stdout.strip())


@pytest.mark.parametrize(
    ("spec", "minutes"),
    [
        ("4-00:01:00", 5761),
        ("2-00:00:00", 2880),
        ("1-00:00:00", 1440),
        ("0-01:00:00", 60),
        ("00:30:00", 30),
        ("30:00", 30),
    ],
)
def test_the_batch_script_converts_a_wall_clock_into_minutes(
    spec: str, minutes: int
) -> None:
    """The clamp check compares two wall clocks, so both become one number
    first.

    Slurm writes a wall clock as D-HH:MM:SS when it is a day or more, as
    HH:MM:SS when it is not and as MM:SS when it is under an hour. A
    comparison that only understood the first form would report a clamped
    job that was not clamped, or miss one that was.
    """
    assert _wall_clock_in_minutes(spec) == minutes


def test_the_batch_script_checks_the_environment_before_it_starts() -> None:
    """A half-finished install must fail in the first minute of the job.

    Without the check the job starts, allocates a GPU, downloads the
    dataset and the model weights, and only then discovers that torch is
    not there. The check has to run before the first stage, not after it.
    """
    text = PIPELINE.read_text(encoding="utf-8")

    body = text.split("preflight() {", 1)
    assert len(body) == 2, "the batch script has no preflight"
    preflight_body = body[1].split("\n}", 1)[0]
    assert "import torch" in preflight_body
    assert "import transformers" in preflight_body

    call = re.search(r"^preflight\s*$", text, re.MULTILINE)
    assert call, "the preflight is never called"
    loop = re.search(r"^for stage in", text, re.MULTILINE)
    assert loop, "the stage loop was not found"
    assert call.start() < loop.start(), "the preflight runs after the stages"


def test_the_guide_documents_the_quota_failure() -> None:
    """The failure that cost the first run is the one that has to be written down.

    It reads like a broken mirror and is not one, so a reader who meets it
    has to find the explanation and the recovery in the guide.
    """
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    assert "Disk quota exceeded" in guide
    assert "PIP_CACHE_DIR" in guide
    assert "CONDA_PKGS_DIRS" in guide
    assert "gpulong" in guide


# ---------------------------------------------------------------------------
# The dataset stage
# ---------------------------------------------------------------------------
#
# The second batch job died four seconds into the dataset stage, with a
# urllib3 traceback that named neither the host that failed nor the node
# that would have worked. The compute nodes of this cluster have no route
# out to the internet and the login node does, so the dataset has to be
# fetched on the login node.
#
# The tests below run the stage's own shell code against a fake interpreter,
# so what they check is the text that is in the repository rather than a
# restatement of it.


def _shell_function(path: Path, name: str) -> str:
    """One shell function, copied out of a script.

    The stage functions cannot be reached by running the batch script on a
    machine with no GPU, because the preflight stops the run before the
    first stage. Copying the function out and running it against a fake
    interpreter exercises the same text.
    """
    text = path.read_text(encoding="utf-8")
    match = re.search(
        rf"^{re.escape(name)}\(\)\s*\{{.*?^\}}", text, re.MULTILINE | re.DOTALL
    )
    assert match, f"{path.name} has no function called {name}"
    return match.group(0)


def _write_split(root: Path, name: str, count: int = 100) -> None:
    """A split directory holding WAV files."""
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (directory / f"{name}-{index:05d}.wav").write_bytes(b"")


def _fake_interpreter(root: Path, probe_status: int, cached_status: int | None = None) -> Path:
    """A ``python`` that records its arguments and answers the probe.

    The probe is the call that carries ``--check-only``; the exit status
    of that call is what the scripts branch on, so the fake honours it.
    The cache check carries ``--cached`` and has a status of its own, so a
    test can say what the cache holds without building a cache.
    """
    fakebin = root / "fakebin"
    fakebin.mkdir(exist_ok=True)
    calls = root / "calls.log"
    python = fakebin / "python"
    cached_case = (
        f"  *--cached*) exit {cached_status} ;;\n" if cached_status is not None else ""
    )
    python.write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> "{calls}"\n'
        'case "$*" in\n'
        f"  *--check-only*) exit {probe_status} ;;\n"
        f"{cached_case}"
        "esac\n"
        "exit 0\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    return fakebin


def _run_the_dataset_stage(
    root: Path, *, probe_status: int, splits: tuple[str, ...]
) -> tuple[int, str, str]:
    """Run the pipeline's own dataset stage against a fake interpreter.

    Returns the exit status of the stage, its standard output and its
    standard error.
    """
    clotho_root = root / "clotho"
    clotho_root.mkdir(parents=True, exist_ok=True)
    for split in splits:
        _write_split(clotho_root, split)

    fakebin = _fake_interpreter(root, probe_status)
    harness = root / "dataset_stage.sh"
    harness.write_text(
        "\n".join(
            [
                "set -uo pipefail",
                f'CLOTHO_ROOT="{clotho_root}"',
                f'SCRATCH_ROOT="{root}"',
                f'REPO_DIR="{ROOT}"',
                f'ENV_FILE="{root / "chui_env.sh"}"',
                'SLURM_NODELIST="hpc-icolo-12"',
                f'cd "{ROOT}"',
                _shell_function(PIPELINE, "log"),
                _shell_function(PIPELINE, "fail"),
                _shell_function(PIPELINE, "clotho_audio_is_present"),
                _shell_function(PIPELINE, "stage_dataset"),
                "stage_dataset",
                'status=$?',
                'echo "stage_status=${status}"',
                'exit "${status}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        ["bash", str(harness)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": f"{fakebin}:/usr/bin:/bin", "HOME": str(root)},
    )
    return result.returncode, result.stdout, result.stderr


def test_the_dataset_stage_names_the_login_node_when_zenodo_is_unreachable() -> None:
    """The traceback is replaced by the instruction that fixes it.

    The job has to say which node it was on, that the login node is the one
    with the route out, and which command to run there. An operator who
    only reads the last few lines of a Slurm log has to be able to act on
    them.
    """
    with tempfile.TemporaryDirectory() as tmp:
        status, out, err = _run_the_dataset_stage(
            Path(tmp), probe_status=3, splits=()
        )

    assert status == 1, f"the stage did not fail:\n{out}\n{err}"
    assert "hpc-icolo-12" in err, f"the failing node is not named:\n{err}"
    assert "the login node has the route out" in err, err
    assert "download_clotho.py" in err, err
    assert "resumes" in err, err


def test_the_dataset_stage_skips_the_download_when_all_three_splits_are_present() -> None:
    """A dataset that is already on disk must not be fetched again.

    The stage is the first one in every run, and the rest of the pipeline
    is resumable because the stages skip their own artefacts. A dataset
    stage that re-downloads seven gigabytes every time defeats that.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        status, out, err = _run_the_dataset_stage(
            root,
            probe_status=3,
            splits=("development", "validation", "evaluation"),
        )
        calls = root / "calls.log"
        recorded = calls.read_text(encoding="utf-8") if calls.exists() else ""

    assert status == 0, f"the stage did not succeed:\n{out}\n{err}"
    assert "already present, skipping" in out
    # The probe was never consulted, so the unreachable host did not matter.
    assert recorded == "", f"the downloader was called anyway:\n{recorded}"


def test_the_dataset_stage_does_not_skip_when_the_validation_audio_is_missing() -> None:
    """All three splits are needed, and the check has to look at all three.

    The fine-tune trains on the development split and evaluates on the
    validation split after every epoch, and the captioning stages use the
    evaluation split. A check that looked at two of the three would pass
    with the validation audio missing, and the fine-tune would then fail
    hours into the run.
    """
    with tempfile.TemporaryDirectory() as tmp:
        status, out, err = _run_the_dataset_stage(
            Path(tmp),
            probe_status=3,
            splits=("development", "evaluation"),
        )

    assert status == 1, f"the stage skipped a missing split:\n{out}\n{err}"
    assert "validation" in out, f"the missing split is not named:\n{out}"


def test_the_dataset_stage_does_not_skip_an_interrupted_extraction() -> None:
    """A half-extracted split is not a split.

    The threshold of a hundred files is not a claim about the size of a
    split, which is 1,045 or 3,839 clips. It tells a finished extraction
    from an interrupted one, and an interrupted one is the failure that
    actually happens when a transfer is killed.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clotho_root = root / "clotho"
        for split in ("development", "validation", "evaluation"):
            _write_split(clotho_root, split, count=100)
        # One split is replaced by a partial extraction.
        partial = clotho_root / "evaluation"
        for wav in partial.glob("*.wav"):
            wav.unlink()
        _write_split(clotho_root, "evaluation", count=3)

        status, out, err = _run_the_dataset_stage(
            root, probe_status=3, splits=()
        )

    assert status == 1, f"the stage accepted a partial extraction:\n{out}\n{err}"
    assert "evaluation has only 3 wav files" in out, out


# ---------------------------------------------------------------------------
# The dataset on the login node
# ---------------------------------------------------------------------------


def _setup_dataset_block() -> str:
    """The step of the setup script that fetches the dataset."""
    text = SETUP.read_text(encoding="utf-8")
    start = text.find("# Step 8: dataset")
    end = text.find("# Step 9:")
    assert start >= 0 and end > start, "the setup script has no dataset step"
    return text[start:end]


def _run_the_setup_dataset_step(
    root: Path, *, probe_status: int, with_audio: int = 1
) -> tuple[int, str, str]:
    """Run the setup script's dataset step against a fake interpreter."""
    fakebin = _fake_interpreter(root, probe_status)
    harness = root / "setup_dataset.sh"
    harness.write_text(
        "\n".join(
            [
                "set -uo pipefail",
                f'REPO_DIR="{ROOT}"',
                f'SCRATCH_ROOT="{root}"',
                f'ENV_FILE="{root / "chui_env.sh"}"',
                f'WITH_AUDIO="{with_audio}"',
                'print_header() { printf "%s\\n" "$*"; }',
                'print_step() { printf "%s\\n" "$*"; }',
                'print_success() { printf "%s\\n" "$*"; }',
                'print_warning() { printf "%s\\n" "$*"; }',
                'print_error() { printf "%s\\n" "$*" >&2; }',
                'die() { printf "DIE: %s\\n" "$*" >&2; exit 1; }',
                _setup_dataset_block(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        ["bash", str(harness)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": f"{fakebin}:/usr/bin:/bin", "HOME": str(root)},
    )
    return result.returncode, result.stdout, result.stderr


def test_the_setup_script_fetches_the_audio_where_it_runs() -> None:
    """The dataset is fetched on the node the setup script runs on.

    The setup script is run by hand on the login node, and the login node
    is the one with the route out. The batch job then finds the audio in
    place and skips the download.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        status, out, err = _run_the_setup_dataset_step(root, probe_status=0)
        calls = root / "calls.log"
        recorded = calls.read_text(encoding="utf-8") if calls.exists() else ""

    assert status == 0, f"the step did not succeed:\n{out}\n{err}"
    assert "Zenodo is reachable from this node" in out
    assert "--check-only" in recorded, recorded
    # The real transfer is asked for, and it is asked for without the
    # metadata-only flag, because the audio is what the job needs.
    assert "--metadata-only" not in recorded, recorded


def test_the_setup_script_stops_when_zenodo_is_unreachable() -> None:
    """An unreachable host must stop the script before the transfer.

    The script is the last thing that runs on the login node before the
    job is submitted, so it is the last chance to tell the operator that
    the dataset could not be fetched.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        status, out, err = _run_the_setup_dataset_step(root, probe_status=3)
        calls = root / "calls.log"
        recorded = calls.read_text(encoding="utf-8") if calls.exists() else ""

    assert status == 1, f"the step did not stop:\n{out}\n{err}"
    assert "the dataset has to be fetched on the login node" in err, err
    assert "download_clotho.py" in err, err
    # Only the probe ran. The transfer was never started.
    assert recorded.count("--check-only") == 1, recorded
    assert "--metadata-only" not in recorded, recorded


def test_the_setup_script_can_fetch_the_metadata_without_the_audio() -> None:
    """A rehearsal that skips the audio has to say what is missing.

    The option exists for a quick check of the environment, and a reader
    who used it has to be told that the job will try to download the audio
    and will fail on a compute node.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        status, out, err = _run_the_setup_dataset_step(
            root, probe_status=0, with_audio=0
        )
        calls = root / "calls.log"
        recorded = calls.read_text(encoding="utf-8") if calls.exists() else ""

    assert status == 0, f"the step did not succeed:\n{out}\n{err}"
    assert "--metadata-only" in recorded, recorded
    assert "will fail on a compute node" in out, out


# ---------------------------------------------------------------------------
# The proxy of the login node
# ---------------------------------------------------------------------------


def _proxy_capture_block() -> str:
    """The block of the setup script that captures the proxy settings."""
    text = SETUP.read_text(encoding="utf-8")
    start = text.find('PROXY_EXPORTS=""')
    assert start >= 0, "the setup script does not capture the proxy settings"
    end = text.find("\ndone\n", start)
    assert end > start, "the proxy capture has no loop"
    return text[start : end + len("\ndone\n")]


def test_the_setup_script_carries_the_proxy_of_the_login_node_into_the_job() -> None:
    """The job needs the same route the login node had.

    A compute node that cannot resolve a name can still reach the internet
    through the proxy the login node uses, and the only place that knows
    what the proxy is set to is the shell of the login node. The settings
    are therefore written into the environment file that the job sources.

    The lines are quoted on the way in, so the check sources them and reads
    the values back. A line that was quoted wrongly parses and sets the
    wrong value, which is worse than a line that was not written at all.
    """
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "capture.sh"
        script.write_text(
            _proxy_capture_block()
            + "\n".join(
                [
                    'printf "%s\\n" "${PROXY_EXPORTS}" > "$CAPTURED"',
                    '. "$CAPTURED"',
                    'printf "https_proxy=%s\\n" "${https_proxy:-}"',
                    'printf "no_proxy=%s\\n" "${no_proxy:-}"',
                    'printf "http_proxy=%s\\n" "${http_proxy:-}"',
                    'printf "HTTP_PROXY=%s\\n" "${HTTP_PROXY:-}"',
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        result = subprocess.run(
            ["bash", str(script)],
            capture_output=True,
            text=True,
            check=False,
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": tmp,
                "CAPTURED": str(Path(tmp) / "captured.sh"),
                "https_proxy": "http://proxy.example.ac.ke:3128",
                "no_proxy": "localhost,127.0.0.1",
            },
        )

    assert result.returncode == 0, result.stderr
    assert "https_proxy=http://proxy.example.ac.ke:3128" in result.stdout
    assert "no_proxy=localhost,127.0.0.1" in result.stdout
    # A variable that is not set is not written out. An empty proxy is
    # worse than no proxy line, because it reads as a configuration.
    assert "http_proxy=\n" in result.stdout
    assert "HTTP_PROXY=\n" in result.stdout


def test_the_environment_file_carries_the_proxy_settings() -> None:
    """The captured lines have to be in the file the job sources.

    The capture and the file are two separate steps, and a change to one
    that leaves the other alone loses the proxy silently.
    """
    body = _env_file_body()
    assert "${PROXY_EXPORTS}" in body, (
        "the environment file does not carry the proxy settings"
    )


def test_the_setup_script_offers_to_leave_the_audio_out() -> None:
    """The option has to be discoverable from the usage text."""
    text = SETUP.read_text(encoding="utf-8")
    assert "--no-audio" in text
    assert "--with-data" in text, "the old flag has to keep working"


# ---------------------------------------------------------------------------
# The model weights
# ---------------------------------------------------------------------------
#
# The pipeline loads four checkpoints from the Hugging Face Hub, and the
# compute nodes of this cluster have no route out to the internet. Job 57815
# died in the first stage that needed one, after four minutes of retries:
#
#     httpcore2.ConnectError: [Errno -2] Name or service not known
#     huggingface_hub.errors.LocalEntryNotFoundError: Cannot find the
#         requested files in the local cache
#
# So the weights are fetched on the login node, where the route out is, into
# the cache on scratch that the compute node reads. The tests below check
# that the setup script fetches them, and that the job refuses to start
# without them.


def _setup_weights_block() -> str:
    """The step of the setup script that fetches the model weights."""
    text = SETUP.read_text(encoding="utf-8")
    start = text.find("# Step 9: model weights")
    end = text.find("# Step 10:")
    assert start >= 0 and end > start, "the setup script has no weights step"
    return text[start:end]


def _run_the_setup_weights_step(
    root: Path, *, probe_status: int, with_weights: int = 1
) -> tuple[int, str, str]:
    """Run the setup script's weights step against a fake interpreter."""
    fakebin = _fake_interpreter(root, probe_status)
    harness = root / "setup_weights.sh"
    harness.write_text(
        "\n".join(
            [
                "set -uo pipefail",
                f'REPO_DIR="{ROOT}"',
                f'SCRATCH_ROOT="{root}"',
                f'ENV_FILE="{root / "chui_env.sh"}"',
                f'WITH_WEIGHTS="{with_weights}"',
                'print_header() { printf "%s\\n" "$*"; }',
                'print_step() { printf "%s\\n" "$*"; }',
                'print_success() { printf "%s\\n" "$*"; }',
                'print_warning() { printf "%s\\n" "$*"; }',
                'print_error() { printf "%s\\n" "$*" >&2; }',
                'die() { printf "DIE: %s\\n" "$*" >&2; exit 1; }',
                _setup_weights_block(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        ["bash", str(harness)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": f"{fakebin}:/usr/bin:/bin", "HOME": str(root)},
    )
    return result.returncode, result.stdout, result.stderr


def test_the_setup_script_fetches_the_weights_where_it_runs() -> None:
    """The weights are fetched on the node the setup script runs on.

    The setup script is run by hand on the login node, and the login node
    is the one with the route out. The cache is on scratch, so the weights
    fetched there are the weights the job reads.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        status, out, err = _run_the_setup_weights_step(root, probe_status=0)
        calls = root / "calls.log"
        recorded = calls.read_text(encoding="utf-8") if calls.exists() else ""

    assert status == 0, f"the step did not succeed:\n{out}\n{err}"
    assert "The Hugging Face Hub is reachable from this node" in out
    assert "--check-only" in recorded, recorded
    # Every configuration is given, because the stages do not all name the
    # same checkpoints and one fetch is enough for the whole job.
    assert "configs/default.yaml" in recorded, recorded
    assert "configs/zeroshot.yaml" in recorded, recorded
    assert "configs/finetune.yaml" in recorded, recorded


def test_the_setup_script_stops_when_the_hub_is_unreachable() -> None:
    """An unreachable Hub must stop the script before the transfer.

    The script is the last thing that runs on the login node before the job
    is submitted, so it is the last chance to tell the operator that the
    weights could not be fetched. The message has to name the login node,
    because the whole point is that this node is not the one with the route
    out.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        status, out, err = _run_the_setup_weights_step(root, probe_status=3)
        calls = root / "calls.log"
        recorded = calls.read_text(encoding="utf-8") if calls.exists() else ""

    assert status == 1, f"the step did not stop:\n{out}\n{err}"
    assert "the weights have to be fetched on the login node" in err, err
    assert "fetch_model.py" in err, err
    # The manual path is named as well, because the login node is not the
    # only machine that can hold the weights.
    assert "install_model_cache.py" in err, err
    # Only the probe ran. The transfer was never started.
    assert recorded.count("--check-only") == 1, recorded


def test_the_setup_script_can_leave_the_weights_out() -> None:
    """A rehearsal that skips the weights has to say what is missing.

    The option exists for a quick check of the environment, and a reader
    who used it has to be told that the job will fail as soon as it loads a
    model.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        status, out, err = _run_the_setup_weights_step(
            root, probe_status=0, with_weights=0
        )
        calls = root / "calls.log"
        recorded = calls.read_text(encoding="utf-8") if calls.exists() else ""

    assert status == 0, f"the step did not succeed:\n{out}\n{err}"
    assert "will fail as soon as it" in out, out
    assert "fetch_model.py" in out, out
    # The second way to get the weights is named too. The login node may not
    # be the only machine with a route out, and the weights can be uploaded
    # to the cluster from anywhere.
    assert "install_model_cache.py" in out, out
    # The probe ran, but no transfer was started.
    assert "--check-only" in recorded, recorded
    assert "configs/default.yaml" not in recorded, recorded


def test_the_setup_script_offers_to_leave_the_weights_out() -> None:
    """The option has to be discoverable from the usage text."""
    text = SETUP.read_text(encoding="utf-8")
    assert "--no-weights" in text
    assert "--with-weights" in text


def _run_the_cache_check(root: Path, *, cached_status: int) -> tuple[int, str, str]:
    """Run the batch script's cache check against a fake interpreter."""
    fakebin = _fake_interpreter(root, probe_status=0, cached_status=cached_status)
    harness = root / "cache_check.sh"
    harness.write_text(
        "\n".join(
            [
                "set -uo pipefail",
                f'REPO_DIR="{ROOT}"',
                f'ENV_FILE="{root / "chui_env.sh"}"',
                f'HUGGINGFACE_HUB_CACHE="{root / "hub"}"',
                'SLURM_NODELIST="hpc-icolo-12"',
                f'cd "{ROOT}"',
                _shell_function(PIPELINE, "log"),
                _shell_function(PIPELINE, "fail"),
                _shell_function(PIPELINE, "check_model_cache"),
                "check_model_cache",
                'status=$?',
                'echo "check_status=${status}"',
                'exit "${status}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        ["bash", str(harness)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": f"{fakebin}:/usr/bin:/bin", "HOME": str(root)},
    )
    return result.returncode, result.stdout, result.stderr


def test_the_batch_script_names_the_login_node_when_the_weights_are_missing() -> None:
    """The job must refuse to start, and say what to do about it.

    The check runs in the preflight, so it costs a second and saves a GPU
    allocation. The message names the node that would have worked, because
    the operator reading the log is on a compute node and cannot fetch
    anything there.
    """
    with tempfile.TemporaryDirectory() as tmp:
        status, out, err = _run_the_cache_check(Path(tmp), cached_status=4)

    assert status == 1, f"the check did not fail:\n{out}\n{err}"
    assert "the model weights are not in" in err, err
    assert "login node" in err, err
    assert "fetch_model.py" in err, err
    assert "resumes" in err, err


def test_the_batch_script_passes_the_cache_check_when_the_weights_are_there() -> None:
    """A cache that holds the weights must not stop the job."""
    with tempfile.TemporaryDirectory() as tmp:
        status, out, err = _run_the_cache_check(Path(tmp), cached_status=0)

    assert status == 0, f"the check did not pass:\n{out}\n{err}"
    assert "check_status=0" in out


def test_the_batch_script_runs_the_job_offline() -> None:
    """The job must not wait for a Hub it cannot reach.

    Offline mode turns four minutes of retries into an immediate error, and
    the error says the checkpoint is missing from the cache. The setting is
    left overridable so that the script can also be run by hand on the login
    node, where the download is possible.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    assert 'export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"' in text, (
        "the job does not run offline"
    )


def test_the_batch_script_checks_the_weights_before_the_first_stage() -> None:
    """The check has to be in the preflight, not in a stage.

    A check inside the captioning stage would still catch it, but only
    after the dataset stage has run and after the GPU has been allocated.
    The preflight is the one place that costs nothing.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    preflight = _shell_function(PIPELINE, "preflight")
    assert "check_model_cache" in preflight, preflight

    preflight_at = text.find(preflight)
    stages_at = text.find("for stage in ${ALL_STAGES}")
    assert 0 < preflight_at < stages_at, (
        "the weights are checked after the stages have started"
    )


def test_the_cache_check_asks_for_the_models_of_every_configuration() -> None:
    """One check has to cover every checkpoint the job will load.

    The stages do not all name the same models, so a check that read one
    configuration would let the job start and then fail in the score stage,
    hours later, with the same error the check was meant to prevent.
    """
    check = _shell_function(PIPELINE, "check_model_cache")
    assert "--cached" in check, check
    for name in ("default.yaml", "zeroshot.yaml", "finetune.yaml"):
        assert name in check, f"the check does not ask for {name}"


def test_the_guide_documents_the_model_weights() -> None:
    """The failure that cost the second run has to be written down.

    The traceback of job 57815 names neither the node that failed nor the
    node that would have worked, so the explanation and the recovery have to
    be in the guide, next to the ones for the dataset.
    """
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    assert "The model weights and the route out" in guide
    assert "scripts/fetch_model.py" in guide
    assert "HF_HUB_OFFLINE" in guide
    assert "google/gemma-4-E2B-it" in guide
    assert "laion/clap-htsat-unfused" in guide
    # The setup script grew a step, and the table of steps has to agree.
    assert "| 10 | Fetches the model weights" in guide
    assert "| 11 | Runs the test suite" in guide


def test_the_guide_documents_the_manual_weight_path() -> None:
    """Uploading the weights by hand is a documented route, not folklore.

    The Hub is reachable from a browser and the cluster is not, so the
    weights can be fetched anywhere and uploaded. The guide has to name the
    files, the destination and the two details that silently break a cache
    that looks right.
    """
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    assert "Bringing the weights in by hand" in guide
    assert "scripts/install_model_cache.py" in guide
    # The files of every checkpoint, and the commit each one is at.
    for model in (
        "google/gemma-4-E2B-it",
        "sentence-transformers/all-MiniLM-L6-v2",
        "laion/clap-htsat-unfused",
        "microsoft/deberta-xlarge-mnli",
    ):
        assert model in guide, f"the guide does not list {model}"
    assert "3e22461f65e89153144f8adb70e3b8c2cc9845a7" in guide
    # The two details that decide whether the load works.
    assert "chat_template.jinja" in guide
    assert "refs/main" in guide
    assert "trailing newline" in guide
    # The size of the whole set, not of one checkpoint.
    assert "about 14 GB" in guide


# ---------------------------------------------------------------------------
# The folder a hand-uploaded download is staged in
# ---------------------------------------------------------------------------


def _scratch_directories_block() -> str:
    """The setup script's directory creation, copied out.

    The list and the loop that walks it are taken together, so the test
    exercises the text the setup script runs rather than a restatement of
    it.
    """
    text = SETUP.read_text(encoding="utf-8")
    start = text.find("SCRATCH_DIRS=(")
    end = text.find('print_success "Ensured', start)
    assert start >= 0 and end > start, "the setup script has no scratch directory list"
    return text[start:end]


def _run_the_scratch_directories(root: Path) -> None:
    """Run the setup script's directory creation against a fake scratch root."""
    harness = root / "scratch_directories.sh"
    harness.write_text(
        "\n".join(
            [
                "set -uo pipefail",
                f'SCRATCH_ROOT="{root}"',
                _scratch_directories_block(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", str(harness)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin", "HOME": str(root)},
    )
    assert result.returncode == 0, result.stderr


def test_the_setup_script_creates_the_folder_for_a_hand_uploaded_download() -> None:
    """The guide names a scratch directory, so the setup script makes it.

    The weights can be fetched anywhere and uploaded, and the guide points
    at ``~/scratch/clotho_retrieval/models/gemma-4-E2B-it`` as the place to
    stage them. A directory the setup script never creates is one the reader
    has to get right by hand, and the upload then lands somewhere the
    installer is not pointed at.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _run_the_scratch_directories(root)
        assert (root / "models").is_dir(), (
            "the setup script does not create models/, so the path the guide "
            "names does not exist after ./setup_chui.sh"
        )


def test_every_scratch_path_the_guide_names_is_one_the_setup_script_creates() -> None:
    """The guide and the setup script have to agree about the layout.

    The guide tells the reader where to put an upload. If the directory it
    names is not one the setup script creates, the two documents contradict
    each other, and the reader finds out only when the installer is pointed
    at a folder that is not there.
    """
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    sources = set(
        re.findall(
            r"--source\s+(?:~|\$HOME)/scratch/clotho_retrieval/([^\s\\]+)", guide
        )
    )
    assert sources, "the guide names no folder to stage an upload in"

    created = set(
        re.findall(r"\$\{SCRATCH_ROOT\}/([A-Za-z0-9_]+)", _scratch_directories_block())
    )
    for source in sorted(sources):
        top = source.split("/")[0]
        assert top in created, (
            f"the guide stages an upload in {source}, and the setup script "
            f"does not create {top}/"
        )



# ---------------------------------------------------------------------------
# The order of the steps
# ---------------------------------------------------------------------------


def _guide_section(guide: str, heading: str) -> str:
    """The text of one section of the guide.

    A code block may hold a line that starts with a hash, so the section
    ends at the first heading that is not inside a fenced block.
    """
    start = guide.find(heading)
    assert start >= 0, f"the guide has no {heading!r} section"
    rest = guide[start + len(heading) :]
    in_code = False
    offset = 0
    for line in rest.splitlines(keepends=True):
        if line.startswith("```"):
            in_code = not in_code
        elif not in_code and line.startswith("#"):
            return rest[:offset]
        offset += len(line)
    return rest


def _code_blocks(text: str) -> list[str]:
    """The fenced code blocks of a piece of text."""
    blocks: list[str] = []
    current: list[str] = []
    inside = False
    for line in text.splitlines():
        if line.startswith("```"):
            if inside:
                blocks.append("\n".join(current))
                current = []
            inside = not inside
            continue
        if inside:
            current.append(line)
    return blocks


def _the_steps(text: str) -> tuple[int, int, int, int]:
    """Where the four commands are, in the order a reader would run them.

    The block that gives all four is the one the reader runs. A shorter
    block that shows a single command is a snippet, not an order, and the
    quickstart above them submits a job without any of the others, which is
    a different way into the cluster rather than another order of the same
    one.
    """
    wanted = (
        "python scripts/install_model_cache.py",
        "python scripts/fetch_model.py\n",
        "python scripts/fetch_model.py --cached",
        "sbatch run_pipeline_chui.sh",
    )
    complete = [block for block in _code_blocks(text) if all(c in block for c in wanted)]
    assert complete, "no code block gives all four commands"
    commands = "\n".join(complete)
    install = commands.find("python scripts/install_model_cache.py")
    fetch = commands.find("python scripts/fetch_model.py\n")
    check = commands.find("python scripts/fetch_model.py --cached")
    submit = commands.find("sbatch run_pipeline_chui.sh")
    return install, fetch, check, submit


def test_the_guide_states_the_order_of_the_steps() -> None:
    """The order of the steps is the thing a reader cannot work out.

    The weights can be fetched or uploaded, the fetch skips a model that is
    already in the cache, and the setup script downloads rather than
    installs. Put those three facts together and the order is forced, and
    the guide has to say it: install the upload first, fetch the rest
    second, check the cache third, submit last.
    """
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    section = _guide_section(guide, "### The order of the steps")
    install, fetch, check, submit = _the_steps(section)
    assert min(install, fetch, check, submit) >= 0, (
        "the section does not give all four steps: install, fetch, check, submit"
    )
    assert install < fetch, "the install has to come before the fetch"
    assert fetch < check, "the fetch has to come before the check"
    assert check < submit, "the check has to come before the job is submitted"


def test_the_readme_gives_the_same_order_as_the_guide() -> None:
    """Two documents, one order.

    The readme is where a reader starts and the guide is where the detail
    is. If the two give the steps in a different order, the reader follows
    the readme and transfers the same gigabytes twice.
    """
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for text, name in (
        (_guide_section(guide, "### The order of the steps"), "the guide"),
        (readme, "the readme"),
    ):
        install, fetch, check, submit = _the_steps(text)
        assert min(install, fetch, check, submit) >= 0, f"{name} is missing a step"
        assert install < fetch < check < submit, (
            f"{name} gives the steps in another order"
        )


def test_the_setup_script_downloads_the_weights_and_does_not_install_an_upload() -> None:
    """The guide claims the setup script does not install an upload.

    The claim is load-bearing. A reader who has uploaded the weights and
    then runs the setup script would otherwise expect the upload to be
    picked up, and would find the same gigabytes downloaded a second time.
    The claim has to be true of the script and not only of the prose.
    """
    setup = SETUP.read_text(encoding="utf-8")
    start = setup.find("# Step 9: model weights")
    assert start >= 0, "the setup script has no weights step"
    weights = setup[start:]

    def executed(command: str) -> list[str]:
        """The lines of the step that run a command.

        A line that only mentions the command in a comment, or prints it as
        advice, does not run it.
        """
        return [
            line.strip()
            for line in weights.splitlines()
            if command in line
            and not line.strip().startswith("#")
            and not re.match(r"^print_(error|warning|info|success)\b", line.strip())
        ]

    installed = executed("install_model_cache.py")
    assert not installed, f"the weights step runs the installer: {installed}"
    assert executed("python scripts/fetch_model.py"), (
        "the weights step does not fetch anything"
    )

    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    section = _guide_section(guide, "### The order of the steps")
    assert re.search(r"does \*\*not\*\*\s+install an upload", section), (
        "the guide does not say that the setup script does not install an upload"
    )


def test_the_guide_quotes_the_paths_of_the_account_the_job_uses() -> None:
    """The guide quotes job output, so the paths in it have to be real.

    The pipeline prints the paths it resolved, and the guide quotes that
    output. A quote left over from a layout that no longer exists sends the
    reader to a directory that is not there.
    """
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    pipeline = PIPELINE.read_text(encoding="utf-8")
    match = re.search(r"#SBATCH --output=(/home/[A-Za-z0-9._-]+)/scratch", pipeline)
    assert match, "the pipeline does not name the directory it writes its logs to"
    account = match.group(1)
    for path in sorted(set(re.findall(r"/home/[A-Za-z0-9._-]+/", guide))):
        assert path.startswith(f"{account}/"), (
            f"the guide quotes {path}, which belongs to another account; the "
            f"job writes its logs under {account}"
        )


def test_the_guide_uses_one_checkout_path() -> None:
    """One checkout, one path.

    The guide tells the reader where to run the commands from, in several
    places. Two spellings of the checkout are two chances to send the
    reader to a directory that is not there.
    """
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    checkouts = {
        path.split("/")[-1]
        for path in re.findall(
            r"cd\s+((?:~|/home/[A-Za-z0-9._-]+)/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?)",
            guide,
        )
    }
    assert checkouts, "the guide names no checkout"
    assert len(checkouts) == 1, f"the guide names more than one checkout: {checkouts}"


# ---------------------------------------------------------------------------
# The verdict at the end of the job
# ---------------------------------------------------------------------------
#
# The job that produced the first half of this report came back with an empty
# error file and a zero exit status. The captioning metrics had failed for
# both conditions, so half of the deliverable was missing, and neither the
# log nor the queue said so. The tests below run the script's own verdict
# against a set of artefacts, so what they check is the text that is in the
# repository rather than a restatement of it.

#: The artefacts the verdict looks for, and the constant that names each.
DELIVERABLE_ARTEFACTS = {
    "CAPTIONS_ZERO": "results/captions_zero_shot_evaluation.json",
    "CAPTIONS_FT": "results/finetuned/captions_fine_tuned_evaluation.json",
    "SUMMARY": "results/retrieval_summary.json",
    "CAPTION_METRICS_ZERO": "results/caption_metrics_zero_shot_evaluation.json",
    "CAPTION_METRICS_FT": "results/caption_metrics_fine_tuned_evaluation.json",
}


def _run_the_verdict(root: Path, present: set[str]) -> subprocess.CompletedProcess:
    """Run the script's own verdict against the artefacts that exist.

    The verdict is the block at the end of the batch script that decides
    whether the run produced the whole deliverable, and the exit status it
    leaves behind. It is copied out of the script and run here, so what is
    exercised is the text that is in the repository.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    block = text[text.index('MISSING_ARTEFACTS=""') :]
    lines = [
        "set -uo pipefail",
        f'cd "{root}"',
        "AUTO_RESUBMIT=0",
        "MAX_RESUBMITS=0",
        'FAILED_STAGES=""',
        'COMPLETED_STAGES="score figures"',
        f'SCRATCH_ROOT="{root}"',
        'STAGES=""',
        "LIMIT=0",
        "FORCE=0",
        'CONDA_ENV_PATH=""',
        f'SCRIPT_PATH="{PIPELINE}"',
    ]
    for name, relative in DELIVERABLE_ARTEFACTS.items():
        lines.append(f'{name}="{relative}"')
        if name in present:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
    lines.append(_shell_function(PIPELINE, "log"))
    lines.append(_shell_function(PIPELINE, "fail"))
    lines.append(block)
    harness = root / "verdict.sh"
    harness.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return subprocess.run(
        ["bash", str(harness)], capture_output=True, text=True, cwd=root
    )


# -- the failures stage -------------------------------------------------------
#: A fixed time, so the ages of the artefacts do not depend on when the test
#: runs. The three artefacts of a condition are laid out at three moments:
#: the captions, the retrieval evaluation derived from them, and the failure
#: report derived from the evaluation.
_BASE_TIME = 1_700_000_000.0


def _run_the_failures_stage(root: Path, *, stale: bool) -> tuple[int, str, str, str]:
    """Run the pipeline's own failures stage against a fake interpreter.

    The artefacts are laid out the way the pipeline lays them out. ``stale``
    makes the failure report older than the retrieval evaluation, so the
    report describes ranks that are no longer on disk.

    Returns the exit status of the stage, its standard output, its standard
    error, and what the fake interpreter was asked to do.
    """
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    captions_zero = results / "captions_zero_shot_evaluation.json"
    captions_ft = results / "captions_fine_tuned_evaluation.json"
    retrieval_zero = results / "retrieval_zero_shot_evaluation.json"
    retrieval_ft = results / "retrieval_fine_tuned_evaluation.json"
    failures_zero = results / "failures_gemma4_e2b_zero_shot_dense.json"
    failures_ft = results / "failures_gemma4_e2b_fine_tuned_dense.json"

    for path in (captions_zero, captions_ft, retrieval_zero, retrieval_ft):
        path.write_text("{}\n", encoding="utf-8")
    for path in (failures_zero, failures_ft):
        path.write_text("{}\n", encoding="utf-8")

    # The captions are the oldest, the evaluation comes after them, and the
    # report after that. A stale report is written before the evaluation.
    for path in (captions_zero, captions_ft):
        os.utime(path, (_BASE_TIME, _BASE_TIME))
    for path in (retrieval_zero, retrieval_ft):
        os.utime(path, (_BASE_TIME + 100, _BASE_TIME + 100))
    report_time = _BASE_TIME + 50 if stale else _BASE_TIME + 200
    for path in (failures_zero, failures_ft):
        os.utime(path, (report_time, report_time))

    fakebin = _fake_interpreter(root, probe_status=0)
    harness = root / "failures_stage.sh"
    harness.write_text(
        "\n".join(
            [
                "set -uo pipefail",
                f'REPO_DIR="{ROOT}"',
                f'cd "{ROOT}"',
                f'CAPTIONS_ZERO="{captions_zero}"',
                f'CAPTIONS_FT="{captions_ft}"',
                f'RETRIEVAL_ZERO="{retrieval_zero}"',
                f'RETRIEVAL_FT="{retrieval_ft}"',
                f'FAILURES_ZERO="{failures_zero}"',
                f'FAILURES_FT="{failures_ft}"',
                _shell_function(PIPELINE, "log"),
                _shell_function(PIPELINE, "fail"),
                _shell_function(PIPELINE, "failure_report_is_current"),
                _shell_function(PIPELINE, "stage_failures"),
                "stage_failures",
                'status=$?',
                'echo "stage_status=${status}"',
                "exit 0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["bash", str(harness)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": f"{fakebin}:/usr/bin:/bin", "HOME": str(root)},
    )
    calls = root / "calls.log"
    recorded = calls.read_text(encoding="utf-8") if calls.exists() else ""
    return result.returncode, result.stdout, result.stderr, recorded


def test_the_failures_stage_skips_a_report_that_still_describes_the_retrieval() -> None:
    """A report that is already there is the truth, and need not be redone.

    The failure analysis reads the captions and the retrieval evaluation and
    writes a report. Re-deriving a report that is already on disk and still
    describes the current retrieval costs the accelerator for nothing.
    """
    with tempfile.TemporaryDirectory() as tmp:
        status, out, err, calls = _run_the_failures_stage(Path(tmp), stale=False)

    assert status == 0, f"{out}\n{err}"
    assert "stage_status=0" in out
    assert "run_failure_analysis.py" not in calls, (
        f"the failure analysis was run again: {calls}"
    )
    assert "describes the current retrieval" in out


def test_the_failures_stage_runs_again_when_the_retrieval_has_been_redone() -> None:
    """A report older than the retrieval describes ranks that are gone.

    Leaving it in place would put a description of the wrong retrieval into
    the report, and the analysis of the failures is one of the things the
    report is for.
    """
    with tempfile.TemporaryDirectory() as tmp:
        status, out, err, calls = _run_the_failures_stage(Path(tmp), stale=True)

    assert status == 0, f"{out}\n{err}"
    assert "run_failure_analysis.py" in calls, (
        f"the stale failure report was left in place: {calls}"
    )
    assert "--condition zero_shot" in calls
    assert "--condition fine_tuned" in calls


def test_the_failures_stage_fails_when_there_are_no_captions_to_analyse() -> None:
    """Nothing to analyse is a failure, not a quiet success."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fakebin = _fake_interpreter(root, probe_status=0)
        harness = root / "failures_stage.sh"
        harness.write_text(
            "\n".join(
                [
                    "set -uo pipefail",
                    f'REPO_DIR="{ROOT}"',
                    f'cd "{ROOT}"',
                    'CAPTIONS_ZERO="/nonexistent/captions_zero.json"',
                    'CAPTIONS_FT="/nonexistent/captions_ft.json"',
                    'RETRIEVAL_ZERO="/nonexistent/retrieval_zero.json"',
                    'RETRIEVAL_FT="/nonexistent/retrieval_ft.json"',
                    'FAILURES_ZERO="/nonexistent/failures_zero.json"',
                    'FAILURES_FT="/nonexistent/failures_ft.json"',
                    _shell_function(PIPELINE, "log"),
                    _shell_function(PIPELINE, "fail"),
                    _shell_function(PIPELINE, "failure_report_is_current"),
                    _shell_function(PIPELINE, "stage_failures"),
                    "stage_failures",
                    'status=$?',
                    'echo "stage_status=${status}"',
                    "exit 0",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        result = subprocess.run(
            ["bash", str(harness)],
            capture_output=True,
            text=True,
            check=False,
            env={"PATH": f"{fakebin}:/usr/bin:/bin", "HOME": str(root)},
        )

    assert "stage_status=1" in result.stdout
    assert "there are no captions to analyse" in result.stderr


def test_the_failures_stage_checks_its_own_report_rather_than_being_told() -> None:
    """The skip belongs where the report is produced.

    The report is derived from the evaluation, so the check belongs in the
    stage that produces it, which is what lets the stage behave the same way
    as every other one in the pipeline.
    """
    function = _shell_function(PIPELINE, "stage_failures")
    assert "failure_report_is_current" in function, (
        "the failures stage does not check whether its report is current"
    )
    assert "run_failure_analysis.py" in function


def test_the_job_fails_when_the_captioning_scores_are_missing(tmp_path: Path) -> None:
    """A report without the captioning scores is half a report.

    The captioning table is one of the two halves of the deliverable. A run
    that scored the retrieval and never scored the captions has to be told
    that it did not finish, and the queue has to be told as well, because
    an exit status of zero says the opposite.
    """
    present = set(DELIVERABLE_ARTEFACTS) - {
        "CAPTION_METRICS_ZERO",
        "CAPTION_METRICS_FT",
    }
    result = _run_the_verdict(tmp_path, present)
    assert result.returncode == 1, result.stdout + result.stderr
    # The log names the file that is missing, so the reader of the log knows
    # which half of the report to go and look for.
    assert "caption_metrics_zero_shot_evaluation.json" in result.stdout
    assert "did not produce a complete deliverable" in result.stderr


def test_the_job_succeeds_when_the_whole_deliverable_is_on_disk(tmp_path: Path) -> None:
    """The verdict has to be able to pass, or it means nothing.

    A check that always fails is as useless as no check at all: the run that
    produced the whole report has to come back clean.
    """
    result = _run_the_verdict(tmp_path, set(DELIVERABLE_ARTEFACTS))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "both conditions are evaluated and scored" in result.stdout


def test_the_score_stage_fails_when_the_captioning_metrics_fail(tmp_path: Path) -> None:
    """The score stage used to report success after its metric had failed.

    It called ``fail`` and then returned 0, so the job carried on and
    finished with a zero exit status while the captioning scores were never
    written. The stage now returns the status of the scoring it did, and a
    failed metric costs one score rather than the whole run.
    """
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    calls = tmp_path / "calls.log"
    python = fakebin / "python"
    python.write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> "{calls}"\n'
        "exit 1\n",
        encoding="utf-8",
    )
    python.chmod(0o755)

    (tmp_path / "captions_zero.json").write_text("{}", encoding="utf-8")
    (tmp_path / "captions_ft.json").write_text("{}", encoding="utf-8")

    harness = tmp_path / "score_stage.sh"
    harness.write_text(
        "\n".join(
            [
                "set -uo pipefail",
                f'cd "{tmp_path}"',
                f'export PATH="{fakebin}:$PATH"',
                'CAPTIONS_ZERO="captions_zero.json"',
                'CAPTIONS_FT="captions_ft.json"',
                _shell_function(PIPELINE, "log"),
                _shell_function(PIPELINE, "fail"),
                _shell_function(PIPELINE, "stage_score"),
                "stage_score",
                "status=$?",
                'echo "stage_status=${status}"',
                'exit "${status}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["bash", str(harness)], capture_output=True, text=True, cwd=tmp_path
    )
    assert "stage_status=0" not in result.stdout, result.stdout
    assert result.returncode != 0, result.stdout + result.stderr
    # Both conditions were attempted, so the failure was in the metric and
    # not in the stage giving up after the first one.
    assert "score --condition zero_shot" in calls.read_text(encoding="utf-8")
    assert "score --condition fine_tuned" in calls.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# The Java runtime and the metric jars
# ---------------------------------------------------------------------------


def _the_java_block() -> str:
    """The part of the setup script that deals with Java and the jars."""
    text = SETUP.read_text(encoding="utf-8")
    start = text.index('print_step "Resolving a Java runtime')
    end = text.index('print_step "Verifying the environment"')
    return text[start:end]


def _the_java_branch() -> str:
    """The part of the setup script that resolves a runtime, or installs one.

    It is the block that decides between a runtime that was found, a runtime
    that could not be judged, and a runtime that has to be installed, and it
    is copied out here so that the decision can be exercised rather than
    only read.
    """
    text = SETUP.read_text(encoding="utf-8")
    start = text.index("JAVA_STATUS=0")
    end = text.index("\nfi\n", start) + len("\nfi\n")
    return text[start:end]


def test_the_setup_script_asks_the_library_which_runtime_is_usable() -> None:
    """The range of Java versions is the metric library's business.

    The library refuses a JVM whose major version is outside 8 to 13, and it
    knows the two version schemes, the ``1.8`` one of Java 8 and the ``11``
    one of every release after it. A second version parser in the setup
    script would be a second definition of the same thing, and the two would
    eventually disagree. The script asks the library instead.
    """
    setup = SETUP.read_text(encoding="utf-8")
    assert "scripts/resolve_java.py" in setup, (
        "the setup script does not ask which Java runtime is usable"
    )
    assert "java -version" not in setup, (
        "the setup script parses a Java version of its own"
    )


def test_the_setup_script_fetches_each_java_artefact_on_its_own() -> None:
    """One download that fails costs one metric and not the other two.

    The metric stage already asks for the metrics one at a time, so that a
    missing SPICE jar does not take the CIDEr-D score with it. The setup
    script fetches the jars the same way, for the same reason.

    SPICE is no longer fetched by the package's downloader, because that
    downloader wants the Stanford CoreNLP jars as well and only commits the
    install once both have arrived, which a cluster with no route to
    Stanford's server can never manage. It is fetched by a command of its
    own, which fails on its own and leaves the other two alone.
    """
    block = _the_java_block()
    calls = re.findall(r'fetch_a_metric\s+"([^"]+)"([^\n]*)', block)
    assert len(calls) == 2, f"the setup script fetches {len(calls)} jars, not two"
    flags = [" ".join(extra.split()) for _, extra in calls]
    assert "--ptb_tokenizer true --meteor false --spice false" in flags[0]
    assert "--ptb_tokenizer false --meteor true --spice false" in flags[1]
    # SPICE comes from its own script, and it is a command of its own rather
    # than one of the downloader's calls, so one failing does not take the
    # other down.
    spice_commands = [
        tokens
        for tokens in _logical_commands(SETUP)
        if any("install_spice.py" in token for token in tokens)
    ]
    assert spice_commands, "the SPICE parser is never installed"
    for tokens in spice_commands:
        assert not any("fetch_a_metric" in token for token in tokens), (
            "the SPICE install shares a command with a jar fetch"
        )


def test_the_setup_script_does_not_fetch_the_models_this_project_does_not_report() -> None:
    """The FENSE, BERTScore and CLAP models are not part of the report.

    They are gigabytes of weights for metrics this project does not report,
    and the compute nodes of this cluster have no route out to the internet
    to fetch them later. The downloader fetches them unless it is told not
    to, so the telling has to be in the script.
    """
    assert "--fense false --bert_score false --clap false" in _the_java_block(), (
        "the setup script does not turn the unused model downloads off"
    )


def test_the_setup_script_checks_the_jars_where_the_library_puts_them() -> None:
    """A check against a path of our own would not be worth making.

    The library reads the jars out of its own cache layout, so the setup
    script checks the three paths in that layout. A check against a path
    the library does not use would report a jar as missing while the metric
    runs on it perfectly well.
    """
    block = _the_java_block()
    assert (
        '"${AAC_METRICS_CACHE_PATH}/aac-metrics/stanford_nlp/stanford-corenlp-3.4.1.jar"'
        in block
    )
    assert '"${AAC_METRICS_CACHE_PATH}/aac-metrics/meteor/meteor-1.5.jar"' in block
    assert '"${AAC_METRICS_CACHE_PATH}/aac-metrics/spice/spice-1.0.jar"' in block


def test_the_environment_file_carries_the_java_runtime_into_the_job() -> None:
    """The metric stage runs on a compute node.

    The runtime the setup script checked is the one the job has to use. A
    job that found a different java, or none, would score the captions on a
    different tokenisation from the one the setup reported.
    """
    assert "${JAVA_EXPORTS}" in _env_file_body(), (
        "the environment file does not carry the runtime into the job"
    )
    setup = SETUP.read_text(encoding="utf-8")
    assert "export AAC_METRICS_JAVA_PATH=" in setup
    assert "export JAVA_HOME=" in setup


def test_the_rendered_environment_file_names_the_runtime(tmp_path: Path) -> None:
    """The variable reaches the job with the path in it.

    The here-document expands the variable when the file is written, so the
    rendered file has to carry the path and not the name of the variable.
    """
    exports = "export AAC_METRICS_JAVA_PATH=/env/bin/java\nexport JAVA_HOME=/env\n"
    rendered = _rendered_env_file(
        tmp_path / "scratch",
        tmp_path / "scratch" / "envs" / "clotho_retrieval",
        ROOT,
        java_exports=exports,
    )
    assert "export AAC_METRICS_JAVA_PATH=/env/bin/java" in rendered
    assert "export JAVA_HOME=/env" in rendered
    assert "${JAVA_EXPORTS}" not in rendered


def _run_the_java_reader(tmp_path: Path, status: int, output: str) -> subprocess.CompletedProcess:
    """Run the setup script's own Java reader against a fake interpreter.

    The reader has to survive a resolver that finds nothing and one that
    could not be asked at all, without the ``set -e`` of the setup script
    taking the setup down with it.
    """
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    python = fakebin / "python"
    python.write_text(
        "#!/bin/sh\n"
        "cat <<'ANSWER'\n" + output + "ANSWER\n"
        f"exit {status}\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    harness = tmp_path / "java_reader.sh"
    harness.write_text(
        "\n".join(
            [
                "set -euo pipefail",
                f'export PATH="{fakebin}:$PATH"',
                'REPO_DIR="/repo"',
                'CONDA_ENV_PATH="/env"',
                'RESOLVED_JAVA=""',
                'RESOLVED_JAVA_HOME=""',
                _shell_function(SETUP, "read_the_java_runtime"),
                "status=0",
                "read_the_java_runtime || status=$?",
                'echo "java_status=${status}"',
                'echo "java_path=${RESOLVED_JAVA}"',
                'echo "java_home=${RESOLVED_JAVA_HOME}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return subprocess.run(
        ["bash", str(harness)], capture_output=True, text=True, cwd=tmp_path
    )


def test_the_reader_reports_the_runtime_it_found(tmp_path: Path) -> None:
    """A runtime the resolver found is carried into the job."""
    result = _run_the_java_reader(tmp_path, 0, "/jdk/bin/java\n/jdk\n")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "java_status=0" in result.stdout
    assert "java_path=/jdk/bin/java" in result.stdout
    assert "java_home=/jdk" in result.stdout


def test_the_reader_says_so_when_there_is_no_runtime(tmp_path: Path) -> None:
    """No runtime is a different outcome from one that could not be judged.

    The setup script installs a Java when none was found and gives up when
    the library could not be asked, so the two have to be told apart.
    """
    result = _run_the_java_reader(tmp_path, 1, "")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "java_status=1" in result.stdout
    assert "java_path=\n" in result.stdout


def test_the_reader_tells_a_missing_library_from_a_missing_runtime(tmp_path: Path) -> None:
    """The two are told apart, because the script acts on them differently.

    Reporting a library that cannot be imported as "no runtime was found"
    would send the setup off to install a Java, which would not help,
    because the library it needs to judge the runtime is the thing that is
    missing.
    """
    result = _run_the_java_reader(tmp_path, 2, "")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "java_status=2" in result.stdout


def _run_the_java_branch(
    tmp_path: Path,
    resolver: str,
    conda_status: int = 0,
) -> tuple[subprocess.CompletedProcess, str]:
    """Run the setup script's own branch with a fake resolver and conda.

    The branch is the part that decides whether a runtime is used, whether
    one is installed, and what is said when neither is possible. Those
    three outcomes are the whole of the decision, and the branch is copied
    out of the script so that what is exercised is the text that is in the
    repository. The calls conda received are returned with it, because
    whether conda was called at all is one of the outcomes.
    """
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    python = fakebin / "python"
    python.write_text(resolver, encoding="utf-8")
    python.chmod(0o755)
    calls = tmp_path / "conda_calls.log"
    conda = fakebin / "conda"
    conda.write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> "{calls}"\n'
        f"exit {conda_status}\n",
        encoding="utf-8",
    )
    conda.chmod(0o755)
    harness = tmp_path / "java_branch.sh"
    harness.write_text(
        "\n".join(
            [
                "set -euo pipefail",
                f'export PATH="{fakebin}:$PATH"',
                'REPO_DIR="/repo"',
                'CONDA_ENV_PATH="/env"',
                'RESOLVED_JAVA=""',
                'RESOLVED_JAVA_HOME=""',
                'print_step() { echo "STEP: $*"; }',
                'print_success() { echo "OK: $*"; }',
                'print_warning() { echo "WARN: $*"; }',
                'print_info() { echo "INFO: $*"; }',
                _shell_function(SETUP, "read_the_java_runtime"),
                _the_java_branch(),
                'echo "java_path=${RESOLVED_JAVA}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["bash", str(harness)], capture_output=True, text=True, cwd=tmp_path
    )
    recorded = calls.read_text(encoding="utf-8") if calls.exists() else ""
    return result, recorded


def test_a_runtime_that_was_found_is_not_installed_over(tmp_path: Path) -> None:
    """The node may already have a Java the library is happy with.

    Installing another one would be slow, and it would risk replacing a
    working runtime with one the library refuses.
    """
    resolver = (
        "#!/bin/sh\n"
        "cat <<'ANSWER'\n"
        "/jdk/bin/java\n"
        "/jdk\n"
        "ANSWER\n"
        "exit 0\n"
    )
    result, conda_calls = _run_the_java_branch(tmp_path, resolver)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "conda" not in conda_calls, conda_calls
    assert "java_path=/jdk/bin/java" in result.stdout


def test_a_runtime_is_installed_when_the_node_has_none(tmp_path: Path) -> None:
    """The cluster node has no Java, and the metric needs one.

    The range that is asked for is the metric library's own, 8 to 13,
    because the Stanford Scene Graph Parser that SPICE uses fails on a
    newer runtime.
    """
    counter = tmp_path / "count"
    resolver = (
        "#!/bin/sh\n"
        f'count=$(cat "{counter}" 2>/dev/null || echo 0)\n'
        "count=$((count + 1))\n"
        f'echo "$count" > "{counter}"\n'
        'if [ "${count}" -eq 1 ]; then\n'
        "  exit 1\n"
        "fi\n"
        "cat <<'ANSWER'\n"
        "/env/bin/java\n"
        "/env\n"
        "ANSWER\n"
        "exit 0\n"
    )
    result, conda_calls = _run_the_java_branch(tmp_path, resolver)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "openjdk>=8,<14" in conda_calls, conda_calls
    # The runtime that was installed was looked for again, so the job uses
    # the one that is really there.
    assert "java_path=/env/bin/java" in result.stdout


def test_a_node_with_no_java_and_no_way_to_install_one_says_so(tmp_path: Path) -> None:
    """The setup carries on, and the reader of the log knows why.

    Without a runtime the captioning stage still runs, but it scores on
    whitespace tokenisation and records METEOR and SPICE as skipped. That
    is a degraded run and not a failed one, so the warning has to be there
    and the setup has to carry on.
    """
    resolver = "#!/bin/sh\nexit 1\n"
    result, _ = _run_the_java_branch(tmp_path, resolver, conda_status=1)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "conda could not install a Java runtime" in result.stdout
    assert "java_path=\n" in result.stdout


def _the_java_guide() -> str:
    """The guide's section on the Java runtime and the metric jars."""
    guide = (ROOT / "docs" / "chui.md").read_text(encoding="utf-8")
    heading = "## The Java runtime and the metric jars"
    start = guide.index(heading)
    end = guide.index("\n## ", start + 1)
    return guide[start:end]


def test_the_guide_documents_the_java_runtime_and_the_metric_jars() -> None:
    """The guide has to describe what the setup script now does.

    The section used to tell the operator to load a Java module by hand.
    That is still the way out when the automatic install fails, but it is
    no longer the only way in, and a reader who only reads the guide has
    to be able to tell which is which.
    """
    section = _the_java_guide()
    assert "scripts/resolve_java.py" in section
    assert "AAC_METRICS_JAVA_PATH" in section
    assert "openjdk>=8,<14" in section
    # The manual route is still documented, because the automatic install is
    # not always possible.
    assert "module load" in section


def test_the_guide_and_the_setup_script_agree_where_the_jars_live() -> None:
    """A guide that names a path the library does not use is worse than none.

    The reader who goes looking for a jar in the wrong place will conclude
    that the download failed, when it did not, and will fetch it a second
    time.
    """
    section = _the_java_guide()
    for relative in (
        "aac-metrics/stanford_nlp/stanford-corenlp-3.4.1.jar",
        "aac-metrics/meteor/meteor-1.5.jar",
        "aac-metrics/spice/spice-1.0.jar",
    ):
        assert relative in section, f"the guide does not name {relative}"
        assert relative in _the_java_block(), f"the setup script does not check {relative}"
