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
import re
import shlex
import subprocess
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
    """
    invocations = [
        invocation
        for invocation in _python_invocations(PIPELINE)
        if invocation[0].endswith("run_retrieval_eval.py")
    ]
    paired = [
        invocation
        for invocation in invocations
        if "zero_shot" in invocation and "fine_tuned" in invocation
    ]
    assert paired, "no retrieval invocation carries both conditions"
    for invocation in paired:
        used = _flags_used(invocation)
        assert "--conditions" in used
        assert "--captions" in used


def test_the_batch_script_skips_a_stage_when_its_output_is_present() -> None:
    """Resumability is the reason the job can be restarted after a timeout.

    A stage that always re-runs makes the two-day job unresumable, because
    the stage that never finishes is the one that keeps starting over.
    """
    text = PIPELINE.read_text(encoding="utf-8")
    assert "should_skip" in text
    assert re.search(r"should_skip\s+\"?\$\{?(CAPTIONS_|SUMMARY|ADAPTER_MARKER)", text), (
        "the artefact constants are not used in the skip test"
    )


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
    """
    text = SETUP.read_text(encoding="utf-8")
    for variable in (
        "HF_HOME",
        "TORCH_HOME",
        "XDG_CACHE_HOME",
        "MPLCONFIGDIR",
        "AAC_METRICS_CACHE_PATH",
        "NLTK_DATA",
        "TMPDIR",
    ):
        assert f"export {variable}=" in text, f"{variable} is not redirected"
        line = next(
            line for line in text.splitlines() if f"export {variable}=" in line
        )
        assert "${SCRATCH_ROOT}" in line, f"{variable} does not point into scratch"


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
