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


def _rendered_env_file(scratch_root: Path, env_path: Path, repo_dir: Path) -> str:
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
