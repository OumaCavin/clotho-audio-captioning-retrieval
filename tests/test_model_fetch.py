"""Tests for the model fetch and the Hub reachability probe.

The pipeline loads four checkpoints from the Hugging Face Hub, and the
compute nodes of the CHUI cluster have no route out to the internet. A job
that tried to load Gemma on such a node died four minutes into the
``caption_zero`` stage with::

    httpcore2.ConnectError: [Errno -2] Name or service not known
    huggingface_hub.errors.LocalEntryNotFoundError: Cannot find the requested
        files in the local cache and outgoing traffic has been disabled.

The four minutes are the worst part of it. ``transformers`` does not fail
fast: it retries five times for each of the six configuration files it looks
for, and only then raises an error whose message names neither the node that
failed nor the node that would have worked. The traceback is then the only
thing in the log, and the one line of it that matters is buried in the middle.

What is worth testing here is therefore the diagnosis, not the transfer:

* the probe tells a name that does not resolve from a connection that is
  refused, because the two have different causes;
* the cache check answers without touching the network, because that is the
  only question a compute node can ask;
* a failed load becomes an error that names the model, the reason and the
  command to run on the login node;
* a checkpoint that cannot be loaded is never recorded as a metric that was
  skipped, because that would quietly change the contents of the report.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import socket
import sys
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"


def _load_script(name: str):
    """Import a script by path, since scripts/ is not a package."""
    for path in (str(SCRIPTS), str(SRC)):
        if path not in sys.path:
            sys.path.insert(0, path)
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def hub_module():
    from clotho_retrieval import hub

    return hub


@pytest.fixture(scope="module")
def fetch_script():
    return _load_script("fetch_model")


# ---------------------------------------------------------------------------
# The probe
# ---------------------------------------------------------------------------


def test_the_probe_names_a_host_that_does_not_resolve(hub_module, monkeypatch):
    """A missing name and a refused connection are different problems.

    A compute node with no DNS cannot resolve anything. A node that resolves
    but has no route out is refused. Both look the same from the outside, and
    the difference decides whether the remedy is "use the login node" or
    "use the proxy the login node uses".
    """

    def no_dns(*args, **kwargs):
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr(hub_module.socket, "getaddrinfo", no_dns)

    reachable, reason = hub_module.check_hub_reachable()

    assert reachable is False
    assert "could not be resolved" in reason
    assert "huggingface.co" in reason


def test_the_probe_names_a_connection_that_is_refused(hub_module, monkeypatch):
    """The name resolves but the route does not."""

    def refuse(*args, **kwargs):
        raise requests.exceptions.ConnectionError("connection refused")

    monkeypatch.setattr(hub_module.socket, "getaddrinfo", lambda *a, **k: [])
    monkeypatch.setattr(hub_module.requests, "head", refuse)

    reachable, reason = hub_module.check_hub_reachable()

    assert reachable is False
    assert "could not be reached" in reason
    assert "huggingface.co" in reason


def test_the_probe_accepts_any_answer_below_five_hundred(hub_module, monkeypatch):
    """A server that dislikes the method has still answered.

    A 403 or a 405 means the network path works, which is the only thing the
    probe asks about. Treating it as a failure would tell the operator to
    move the download to another node for no reason.
    """
    monkeypatch.setattr(hub_module.socket, "getaddrinfo", lambda *a, **k: [])

    class _Response:
        status_code = 405

    monkeypatch.setattr(hub_module.requests, "head", lambda *a, **k: _Response())

    reachable, reason = hub_module.check_hub_reachable()

    assert reachable is True
    assert "huggingface.co" in reason


def test_the_probe_rejects_a_server_error(hub_module, monkeypatch):
    """A 500 is the Hub failing, not the network failing.

    The two have different remedies: a broken network is fixed on the login
    node, a broken Hub is waited out.
    """
    monkeypatch.setattr(hub_module.socket, "getaddrinfo", lambda *a, **k: [])

    class _Response:
        status_code = 503

    monkeypatch.setattr(hub_module.requests, "head", lambda *a, **k: _Response())

    reachable, reason = hub_module.check_hub_reachable()

    assert reachable is False
    assert "503" in reason


# ---------------------------------------------------------------------------
# The cache check
# ---------------------------------------------------------------------------


def _write_a_cached_model(cache_root: Path, model_id: str) -> Path:
    """Put a model into the cache the way the Hub does."""
    directory = cache_root / ("models--" + model_id.replace("/", "--"))
    snapshot = directory / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (directory / "refs").mkdir(parents=True, exist_ok=True)
    (directory / "refs" / "main").write_text("abc123", encoding="utf-8")
    return snapshot


def test_the_cache_root_follows_the_environment(hub_module, monkeypatch, tmp_path):
    """The cache has to be found where the cluster puts it.

    ``chui_env.sh`` points ``HUGGINGFACE_HUB_CACHE`` at scratch, and scratch
    is what the login node and the compute node share. A check that looked
    in the home directory instead would report every model as missing on
    the very node that has them.
    """
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hub"))
    assert hub_module.hub_cache_root() == tmp_path / "hub"

    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert hub_module.hub_cache_root() == tmp_path / "hf" / "hub"


def test_a_model_in_the_cache_is_found(hub_module, monkeypatch, tmp_path):
    """The check finds a model the fetch has already put there."""
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hub"))
    _write_a_cached_model(tmp_path / "hub", "google/gemma-4-E2B-it")

    assert hub_module.model_is_cached("google/gemma-4-E2B-it") is True


def test_a_model_that_is_not_in_the_cache_is_reported_as_missing(
    hub_module, monkeypatch, tmp_path
):
    """The compute node asks exactly this question, and it must be right."""
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hub"))

    assert hub_module.model_is_cached("google/gemma-4-E2B-it") is False


def test_a_cache_with_a_reference_but_no_snapshot_is_not_a_cache(
    hub_module, monkeypatch, tmp_path
):
    """A half-written cache is not a cache.

    The Hub writes the reference before the snapshot, so a transfer that was
    interrupted leaves exactly this state behind. Reporting it as present
    would send the job to a failure that happens four minutes later instead
    of one that happens immediately.
    """
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hub"))
    directory = tmp_path / "hub" / "models--google--gemma-4-E2B-it"
    (directory / "refs").mkdir(parents=True)
    (directory / "refs" / "main").write_text("abc123", encoding="utf-8")

    assert hub_module.model_is_cached("google/gemma-4-E2B-it") is False


def test_the_cache_check_touches_no_network(hub_module, monkeypatch, tmp_path):
    """A compute node cannot ask the Hub anything, and must not try.

    The check is the one piece of this code that has to run on a node with
    no route out, so a network call in it would be a hang rather than an
    answer.
    """
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hub"))
    _write_a_cached_model(tmp_path / "hub", "google/gemma-4-E2B-it")

    def explode(*args, **kwargs):
        raise AssertionError("the cache check must not touch the network")

    monkeypatch.setattr(hub_module.socket, "getaddrinfo", explode)
    monkeypatch.setattr(hub_module.requests, "head", explode)

    assert hub_module.model_is_cached("google/gemma-4-E2B-it") is True


# ---------------------------------------------------------------------------
# The failure
# ---------------------------------------------------------------------------


def test_a_failed_load_becomes_an_error_that_names_the_remedy(
    hub_module, monkeypatch, tmp_path
):
    """The traceback is replaced by a sentence that can be acted on.

    This is the failure of job 57815: the compute node could not reach the
    Hub and the weights were not in the cache. The raw error is a
    ``LocalEntryNotFoundError`` whose message names neither node.
    """
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(
        hub_module,
        "check_hub_reachable",
        lambda **kwargs: (
            False,
            "the name huggingface.co could not be resolved (Name or service not known)",
        ),
    )

    class LocalEntryNotFoundError(OSError):
        pass

    failure = hub_module.describe_hub_failure(
        LocalEntryNotFoundError(
            "Cannot find the requested files in the local cache and outgoing "
            "traffic has been disabled."
        ),
        model_id="google/gemma-4-E2B-it",
    )

    assert isinstance(failure, hub_module.ModelUnavailable)
    message = str(failure)
    assert "google/gemma-4-E2B-it" in message
    assert "could not be resolved" in message
    assert "route out to the internet" in message
    assert "login node" in message


def test_a_missing_cache_on_a_reachable_host_is_reported_as_a_missing_cache(
    hub_module, monkeypatch, tmp_path
):
    """The two failures have different causes and different remedies.

    A host that can reach the Hub but has no weights in the cache is not a
    network problem: the fetch simply was never run. Saying "this host has
    no route out" there would send the operator to the wrong node.
    """
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(
        hub_module, "check_hub_reachable", lambda **kwargs: (True, "reachable")
    )

    class LocalEntryNotFoundError(OSError):
        pass

    failure = hub_module.describe_hub_failure(
        LocalEntryNotFoundError("local entry not found"), model_id="laion/clap-htsat-unfused"
    )

    assert isinstance(failure, hub_module.ModelUnavailable)
    message = str(failure)
    assert "laion/clap-htsat-unfused" in message
    assert "not in the local Hugging Face cache" in message
    assert "no route out" not in message


def test_a_failure_that_is_not_about_the_hub_is_left_alone(hub_module, monkeypatch):
    """Not every load failure is a network failure.

    A repository that does not exist and a host that cannot reach the Hub
    produce different errors, and only the second one has the login node as
    its remedy. Masking the first behind the second would send the operator
    to the wrong node for a problem that fetching the weights cannot fix.
    """
    monkeypatch.setattr(
        hub_module,
        "check_hub_reachable",
        lambda **kwargs: (False, "the name huggingface.co could not be resolved"),
    )

    original = ValueError("the configuration is malformed")
    failure = hub_module.describe_hub_failure(original, model_id="google/gemma-4-E2B-it")

    assert failure is original


def test_the_remedy_names_the_command_to_run(hub_module):
    """The hint has to be runnable, not merely suggestive.

    The operator reading the log has to be able to copy one command out of
    it, and the transfer resumes, so a partial download is not lost.
    """
    hint = hub_module.MODEL_FETCH_HINT
    assert "python scripts/fetch_model.py" in hint
    assert "login node" in hint
    assert "resumes" in hint


def test_the_remedy_names_the_manual_path_too(hub_module):
    """There is a second way to get the weights, and it is a real one.

    The weights can be downloaded on a machine that has a route out and
    uploaded to the cluster, so the hint has to name that path as well. It
    is the path to take when the login node cannot reach the Hub either.
    """
    hint = hub_module.MODEL_FETCH_HINT
    assert "scripts/install_model_cache.py" in hint
    assert "--source" in hint


def test_a_load_that_fails_is_wrapped_by_the_loader(hub_module, monkeypatch, tmp_path):
    """Every model load in the project goes through the wrapper.

    Without it, only the first model to be loaded reports the problem; the
    other three die four minutes apart, in the middle of a two-day job.
    """
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(
        hub_module,
        "check_hub_reachable",
        lambda **kwargs: (False, "huggingface.co could not be reached"),
    )

    class LocalEntryNotFoundError(OSError):
        pass

    def load():
        raise LocalEntryNotFoundError("couldn't find them in the cached files")

    with pytest.raises(hub_module.ModelUnavailable) as error:
        hub_module.load_with_hub_guidance(load, model_id="google/gemma-4-E2B-it")

    assert "google/gemma-4-E2B-it" in str(error.value)


def test_a_load_that_works_is_returned_unchanged(hub_module):
    """The wrapper must not get in the way of a load that succeeds."""
    sentinel = object()

    result = hub_module.load_with_hub_guidance(lambda: sentinel, model_id="anything")

    assert result is sentinel


def test_an_unrelated_error_from_a_load_is_raised_unchanged(hub_module, monkeypatch):
    """A bug in the code is not a network problem.

    Turning every exception into a message about the login node would hide
    the actual failure behind a wrong diagnosis.
    """
    monkeypatch.setattr(
        hub_module,
        "check_hub_reachable",
        lambda **kwargs: (False, "huggingface.co could not be reached"),
    )

    def load():
        raise TypeError("unexpected keyword argument 'dtype'")

    with pytest.raises(TypeError):
        hub_module.load_with_hub_guidance(load, model_id="google/gemma-4-E2B-it")


# ---------------------------------------------------------------------------
# The offline mode
# ---------------------------------------------------------------------------


def test_the_offline_flag_is_read_from_the_environment(hub_module, monkeypatch):
    """The batch job sets it, and the login node must not."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert hub_module.offline_is_enabled() is False

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert hub_module.offline_is_enabled() is True


def test_the_offline_arguments_fit_the_loader(hub_module, monkeypatch):
    """The argument has to exist on the loader it is passed to.

    ``local_files_only`` reached ``SentenceTransformer`` in a later release
    than the floor this project supports, and older releases take it
    through ``model_kwargs`` instead. Passing an argument the loader does
    not accept is a ``TypeError`` at the moment of the load, which is the
    worst possible time to find out.
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def modern(model_name, device=None, local_files_only=False):
        return model_name

    def older(model_name, device=None, model_kwargs=None):
        return model_name

    def neither(model_name, device=None):
        return model_name

    assert hub_module.offline_only_kwargs(modern) == {"local_files_only": True}
    assert hub_module.offline_only_kwargs(older) == {
        "model_kwargs": {"local_files_only": True}
    }
    assert hub_module.offline_only_kwargs(neither) == {}


def test_nothing_is_forced_offline_when_the_mode_is_off(hub_module, monkeypatch):
    """On the login node the fetch has to be able to reach the Hub."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    def modern(model_name, device=None, local_files_only=False):
        return model_name

    assert hub_module.offline_only_kwargs(modern) == {}


# ---------------------------------------------------------------------------
# The list of models
# ---------------------------------------------------------------------------


def test_the_three_configs_need_the_same_four_models(hub_module):
    """The stages do not all name the same checkpoints, so the union matters.

    The pipeline runs one configuration per stage. Fetching only what the
    first stage names would leave the score and retrieve stages to die hours
    later, in a job that has already burned a day of GPU time.
    """
    from clotho_retrieval.config import load_config

    loaded = [
        load_config(ROOT / "configs" / name)
        for name in ("default.yaml", "zeroshot.yaml", "finetune.yaml")
    ]
    models = hub_module.models_for_configs(loaded)

    ids = [model_id for model_id, _role in models]
    assert "google/gemma-4-E2B-it" in ids
    assert "sentence-transformers/all-MiniLM-L6-v2" in ids
    assert "laion/clap-htsat-unfused" in ids
    assert "microsoft/deberta-xlarge-mnli" in ids
    # No duplicates: the three configurations name the same four models.
    assert len(ids) == len(set(ids))


def test_the_model_ids_come_from_the_constants(hub_module):
    """The literals live in one place, so the two lists cannot drift."""
    from clotho_retrieval import constants

    ids = {model_id for model_id, _role in hub_module.PIPELINE_MODELS}
    assert constants.GEMMA_MODEL_ID in ids
    assert constants.RETRIEVAL_TEXT_ENCODER in ids
    assert constants.RETRIEVAL_AUDIO_TEXT_MODEL in ids
    assert constants.BERTSCORE_MODEL in ids


# ---------------------------------------------------------------------------
# The command-line tool
# ---------------------------------------------------------------------------


def test_the_check_only_mode_reports_the_remedy_and_exits_with_its_own_status(
    fetch_script, monkeypatch, capsys
):
    """A shell script has to be able to tell this failure from another one.

    The status is 3 rather than 1, so that a wrapper can tell "the network
    is the problem" from "the download ran and something else went wrong".
    """
    monkeypatch.setattr(sys, "argv", ["fetch_model.py", "--check-only"])
    monkeypatch.setattr(
        fetch_script,
        "check_hub_reachable",
        lambda **kwargs: (False, "the name huggingface.co could not be resolved"),
    )

    status = fetch_script.main()
    captured = capsys.readouterr()

    assert status == fetch_script.EXIT_UNREACHABLE
    assert status != 1
    assert "could not be resolved" in captured.out
    assert "login node" in captured.err


def test_the_check_only_mode_downloads_nothing(fetch_script, monkeypatch, capsys):
    """The probe must not fetch a byte.

    It runs before a multi-gigabyte transfer, and it is also used by the
    setup script to find out whether this node has a route out at all.
    """
    calls: list[str] = []

    def record(*args, **kwargs):
        calls.append("fetch")
        raise AssertionError("the probe must not download anything")

    monkeypatch.setattr(sys, "argv", ["fetch_model.py", "--check-only"])
    monkeypatch.setattr(
        fetch_script, "check_hub_reachable", lambda **kwargs: (True, "huggingface.co is reachable")
    )
    monkeypatch.setattr(fetch_script, "fetch_model", record)

    status = fetch_script.main()
    captured = capsys.readouterr()

    assert status == 0
    assert calls == []
    assert "reachable" in captured.out


def test_the_cache_report_names_the_models_that_are_missing(
    fetch_script, monkeypatch, capsys
):
    """The compute node asks this, and the answer has to be specific.

    "Something is missing" is not actionable. The name of the checkpoint and
    the place it should be is.
    """
    monkeypatch.setattr(
        sys, "argv", ["fetch_model.py", "--cached", "--model-id", "google/gemma-4-E2B-it"]
    )
    monkeypatch.setattr(
        fetch_script, "verify_model_cache", lambda model_id, **kwargs: (False, ["model.safetensors"])
    )

    status = fetch_script.main()
    captured = capsys.readouterr()

    assert status == fetch_script.EXIT_NOT_CACHED
    assert status not in (0, 1)
    assert "MISSING" in captured.out
    assert "google/gemma-4-E2B-it" in captured.out
    assert "model.safetensors" in captured.err
    assert "login node" in captured.err


def test_the_cache_report_is_quiet_when_everything_is_there(
    fetch_script, monkeypatch, capsys
):
    """A passing check says so and exits with a status a script can read."""
    monkeypatch.setattr(
        sys, "argv", ["fetch_model.py", "--cached", "--model-id", "google/gemma-4-E2B-it"]
    )
    monkeypatch.setattr(
        fetch_script, "verify_model_cache", lambda model_id, **kwargs: (True, [])
    )

    status = fetch_script.main()
    captured = capsys.readouterr()

    assert status == 0
    assert "cached" in captured.out
    assert "MISSING" not in captured.out


def test_the_fetch_skips_the_models_that_are_already_there(
    fetch_script, monkeypatch, capsys
):
    """Re-downloading what is already cached wastes hours of transfer."""
    fetched: list[str] = []

    monkeypatch.setattr(
        sys, "argv", ["fetch_model.py", "--model-id", "google/gemma-4-E2B-it"]
    )
    monkeypatch.setattr(fetch_script, "model_is_cached", lambda model_id: True)
    monkeypatch.setattr(
        fetch_script, "fetch_model", lambda model_id, **kwargs: fetched.append(model_id)
    )

    status = fetch_script.main()

    assert status == 0
    assert fetched == []


def test_a_fetch_that_cannot_reach_the_hub_exits_with_the_unreachable_status(
    fetch_script, monkeypatch, capsys
):
    """The wrapper has to be able to tell the network from a bad download."""
    monkeypatch.setattr(
        sys, "argv", ["fetch_model.py", "--model-id", "google/gemma-4-E2B-it"]
    )
    monkeypatch.setattr(fetch_script, "model_is_cached", lambda model_id: False)

    def refuse(model_id, **kwargs):
        raise fetch_script.ModelUnavailable(
            "the model could not be loaded: huggingface.co could not be reached"
        )

    monkeypatch.setattr(fetch_script, "fetch_model", refuse)

    status = fetch_script.main()
    captured = capsys.readouterr()

    assert status == fetch_script.EXIT_UNREACHABLE
    assert "ERROR" in captured.err


def test_a_model_named_on_the_command_line_wins_over_the_configuration(
    fetch_script, monkeypatch
):
    """One checkpoint can be fetched without fetching the rest."""
    monkeypatch.setattr(
        sys, "argv", ["fetch_model.py", "--model-id", "laion/clap-htsat-unfused"]
    )

    models = fetch_script._models_to_handle(_parsed())

    assert models == (("laion/clap-htsat-unfused", "named on the command line"),)


def _parsed():
    """Parse the argv a test has just set, the way the tool does."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, action="append", default=None)
    parser.add_argument("--model-id", action="append", default=None)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(sys.argv[1:])


# ---------------------------------------------------------------------------
# The metric that must not be silently skipped
# ---------------------------------------------------------------------------


def test_a_missing_bertscore_checkpoint_is_not_recorded_as_a_skipped_metric(
    monkeypatch,
):
    """A checkpoint that cannot be loaded is not a metric that is unavailable.

    The blanket ``except Exception`` in the BERTScore path would turn a
    missing checkpoint into a "skipped" entry. The report would then show
    BERTScore as not computed for a reason that has nothing to do with the
    metric, and the run would look complete.
    """
    from clotho_retrieval.hub import ModelUnavailable
    from clotho_retrieval.metrics import caption_metrics

    class _FakeBertScore:
        @staticmethod
        def score(*args, **kwargs):
            raise ModelUnavailable("the checkpoint is not in the local cache")

    monkeypatch.setitem(sys.modules, "bert_score", _FakeBertScore)
    # The metric records the version of the package it used, and the
    # package is not installed in the test environment.
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.3.13")

    result = caption_metrics.CaptionMetrics(
        condition="zero-shot", split="evaluation", n_clips=1
    )

    with pytest.raises(ModelUnavailable):
        caption_metrics._add_bertscore(
            result,
            {"a": "a caption"},
            {"a": ["a reference"]},
            model="microsoft/deberta-xlarge-mnli",
            rescale=True,
            batch_size=4,
        )

    assert "BERTScore_F1" not in result.metrics
    assert "BERTScore_F1" not in result.skipped


# ---------------------------------------------------------------------------
# Installing a model by hand
# ---------------------------------------------------------------------------
#
# The weights can be brought to the cluster by hand, because the Hub is
# reachable from a browser and the cluster is not. That is the path taken when
# the transfer through the login node is not wanted, or when the weights have
# already been downloaded somewhere else.
#
# The arrangement it needs is not obvious. The cache is not a folder of model
# files: it is a directory per repository, a reference file naming the
# revision, and a snapshot directory whose name has to match that reference
# exactly. A folder that looks right can still be refused, and the refusal
# comes back as the same error as an empty cache, four minutes into a job.
#
# The traps these tests cover were found by asking the library rather than by
# reading about it: a reference file written with a trailing newline names a
# directory that does not exist, and a snapshot directory whose name differs
# from the reference is not found at all.

GEMMA_ID = "google/gemma-4-E2B-it"

#: The files the Gemma checkpoint is read from. The chat template is in the
#: list because the captioning code applies it; a cache without it loads the
#: model and then fails at the first generated caption.
GEMMA_FILES = (
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
)


def _downloaded_model(folder: Path, files=GEMMA_FILES) -> Path:
    """A folder holding a downloaded model, as a browser download leaves it."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in files:
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"the contents of {name}\n", encoding="utf-8")
    return folder


def _install_script():
    return _load_script("install_model_cache")


def test_the_installer_builds_the_layout_the_loader_expects(hub_module, tmp_path):
    """The three parts have to be there and they have to agree.

    The directory per repository, the reference file, and the snapshot
    directory named after the reference. The name of the snapshot directory is
    the commit the files came from, and it has to be the same string as the
    one in the reference file.
    """
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"

    snapshot = hub_module.install_model_cache(
        GEMMA_ID, source, revision="3e22461f", cache_dir=cache
    )

    root = cache / "models--google--gemma-4-E2B-it"
    assert (root / "refs" / "main").read_text(encoding="utf-8") == "3e22461f"
    assert snapshot == root / "snapshots" / "3e22461f"
    for name in GEMMA_FILES:
        assert (snapshot / name).read_text(encoding="utf-8") == (
            f"the contents of {name}\n"
        )


def test_the_reference_file_is_written_without_a_trailing_newline(
    hub_module, tmp_path
):
    """The one detail that silently breaks an otherwise correct cache.

    The Hub client reads the reference file verbatim, so the newline is part
    of the revision name, and the directory it names does not exist. The load
    then fails with the same error as an empty cache, which points at the
    network and not at the newline.
    """
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"

    hub_module.install_model_cache(
        GEMMA_ID, source, revision="3e22461f", cache_dir=cache
    )

    reference = cache / "models--google--gemma-4-E2B-it" / "refs" / "main"
    assert not reference.read_bytes().endswith(b"\n")


def test_a_reference_file_written_with_a_newline_is_not_a_cache(
    hub_module, monkeypatch, tmp_path
):
    """A cache made by hand with ``echo`` is the empty cache it looks like.

    This is what the check has to catch, because the person who wrote the
    file did everything right and still gets a load failure that names the
    network.
    """
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hub"))
    root = tmp_path / "hub" / "models--google--gemma-4-E2B-it"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("3e22461f\n", encoding="utf-8")
    snapshot = root / "snapshots" / "3e22461f"
    snapshot.mkdir(parents=True)
    for name in GEMMA_FILES:
        (snapshot / name).write_text("{}", encoding="utf-8")

    assert hub_module.model_is_cached(GEMMA_ID) is False
    complete, missing = hub_module.verify_model_cache(GEMMA_ID)
    assert complete is False
    assert missing


def test_the_snapshot_directory_has_to_be_named_after_the_reference(
    hub_module, monkeypatch, tmp_path
):
    """The reference and the directory name are the same string.

    A short commit and a long one are different strings, so a cache whose
    reference holds the long commit and whose directory holds the short one
    is not found.
    """
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "hub"))
    root = tmp_path / "hub" / "models--google--gemma-4-E2B-it"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("3e22461f65e89153", encoding="utf-8")
    snapshot = root / "snapshots" / "3e22461f"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")

    assert hub_module.model_is_cached(GEMMA_ID) is False


def test_the_files_in_subdirectories_keep_their_path(hub_module, tmp_path):
    """A model is not only a flat list of files.

    The sentence encoder keeps its pooling configuration in a directory, and
    the file has to arrive at the same relative path, because that is where
    the loader looks for it.
    """
    source = _downloaded_model(tmp_path / "downloaded")
    (source / "1_Pooling").mkdir()
    (source / "1_Pooling" / "config.json").write_text("{}", encoding="utf-8")
    cache = tmp_path / "hub"

    snapshot = hub_module.install_model_cache(
        "sentence-transformers/all-MiniLM-L6-v2",
        source,
        revision="abc123",
        cache_dir=cache,
    )

    assert (snapshot / "1_Pooling" / "config.json").is_file()


def test_the_revision_comes_from_the_command_line(hub_module, tmp_path):
    """The commit the files came from is the name of the snapshot directory."""
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"

    snapshot = hub_module.install_model_cache(
        GEMMA_ID, source, revision="3e22461f", cache_dir=cache
    )

    assert snapshot.name == "3e22461f"


def test_the_revision_comes_from_a_marker_in_the_folder(hub_module, tmp_path):
    """A downloaded folder can say which commit it holds.

    The marker is read before the Hub is asked, so a folder that was
    downloaded by hand and carries the commit installs under that commit
    even when the Hub is not reachable from the machine doing the install.
    """
    source = _downloaded_model(tmp_path / "downloaded")
    (source / "revision.txt").write_text("3e22461f\n", encoding="utf-8")
    cache = tmp_path / "hub"

    snapshot = hub_module.install_model_cache(GEMMA_ID, source, cache_dir=cache)

    assert snapshot.name == "3e22461f"


def test_the_revision_comes_from_the_hub_when_nothing_else_says(
    hub_module, monkeypatch, tmp_path
):
    """Without a marker, the Hub says which commit it is serving."""
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"
    monkeypatch.setattr(
        hub_module, "hub_main_sha", lambda model_id, **kwargs: "3e22461f"
    )

    snapshot = hub_module.install_model_cache(GEMMA_ID, source, cache_dir=cache)

    assert snapshot.name == "3e22461f"


def test_a_local_name_is_used_when_the_hub_cannot_be_reached(
    hub_module, monkeypatch, tmp_path
):
    """The install must work on a machine with no route out.

    The name does not have to be a commit, because nothing looks it up: it
    only has to be the same string in the reference file and in the name of
    the snapshot directory.
    """
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"
    monkeypatch.setattr(hub_module, "hub_main_sha", lambda model_id, **kwargs: None)

    snapshot = hub_module.install_model_cache(GEMMA_ID, source, cache_dir=cache)

    reference = cache / "models--google--gemma-4-E2B-it" / "refs" / "main"
    assert reference.read_text(encoding="utf-8") == snapshot.name


def test_the_weights_are_linked_rather_than_copied(hub_module, tmp_path):
    """Ten gigabytes of weights are not copied into the cache.

    The upload lands on scratch and the cache is on scratch, so a hard link
    makes one copy of the bytes instead of two.
    """
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"

    snapshot = hub_module.install_model_cache(
        GEMMA_ID, source, revision="abc123", cache_dir=cache
    )

    assert (snapshot / "model.safetensors").stat().st_ino == (
        source / "model.safetensors"
    ).stat().st_ino


def test_a_link_that_cannot_cross_a_filesystem_falls_back_to_a_copy(
    hub_module, monkeypatch, tmp_path
):
    """An upload may land on a different filesystem from the cache.

    A hard link cannot cross one, and failing the install over it would
    leave the person who uploaded the weights with no way forward.
    """
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"

    def refuse(*args, **kwargs):
        raise OSError("Invalid cross-device link")

    monkeypatch.setattr(hub_module.os, "link", refuse)

    snapshot = hub_module.install_model_cache(
        GEMMA_ID, source, revision="abc123", cache_dir=cache
    )

    assert (snapshot / "model.safetensors").read_text(encoding="utf-8") == (
        "the contents of model.safetensors\n"
    )
    assert (snapshot / "model.safetensors").stat().st_ino != (
        source / "model.safetensors"
    ).stat().st_ino


def test_a_folder_that_does_not_exist_is_refused(hub_module, tmp_path):
    """The install says what is wrong rather than creating an empty cache."""
    with pytest.raises(FileNotFoundError):
        hub_module.install_model_cache(
            GEMMA_ID, tmp_path / "nowhere", revision="abc123", cache_dir=tmp_path / "hub"
        )


def test_an_empty_folder_is_refused(hub_module, tmp_path):
    """An empty folder would install a cache that loads nothing."""
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(FileNotFoundError):
        hub_module.install_model_cache(
            GEMMA_ID, empty, revision="abc123", cache_dir=tmp_path / "hub"
        )


def test_the_revision_marker_is_not_installed_as_a_model_file(hub_module, tmp_path):
    """The marker is bookkeeping, not part of the model."""
    source = _downloaded_model(tmp_path / "downloaded")
    (source / "revision.txt").write_text("3e22461f\n", encoding="utf-8")
    cache = tmp_path / "hub"

    snapshot = hub_module.install_model_cache(
        GEMMA_ID, source, revision="3e22461f", cache_dir=cache
    )

    assert not (snapshot / "revision.txt").exists()


def test_the_verification_names_the_files_that_are_absent(hub_module, tmp_path):
    """A missing file has to be named, not counted."""
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"
    (source / "chat_template.jinja").unlink()
    hub_module.install_model_cache(GEMMA_ID, source, revision="abc123", cache_dir=cache)

    complete, missing = hub_module.verify_model_cache(GEMMA_ID, cache_root=cache)

    assert complete is False
    assert missing == ["chat_template.jinja"]


def test_a_cache_without_the_chat_template_is_not_accepted(hub_module, tmp_path):
    """A cache that holds the weights but not the template is not a cache.

    The model loads, and the failure comes at the first generated caption,
    which in a two-day job is hours after the point where it could have been
    caught.
    """
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"
    (source / "chat_template.jinja").unlink()
    hub_module.install_model_cache(GEMMA_ID, source, revision="abc123", cache_dir=cache)

    complete, missing = hub_module.verify_model_cache(GEMMA_ID, cache_root=cache)

    assert complete is False
    assert "chat_template.jinja" in missing
    assert "model.safetensors" not in missing


def test_the_command_line_tool_refuses_a_partial_cache(monkeypatch, tmp_path, capsys):
    """The tool has to say that the install is incomplete and say why.

    The status is its own so that a wrapper can tell an incomplete install
    from a failure of some other kind.
    """
    source = _downloaded_model(tmp_path / "downloaded")
    (source / "chat_template.jinja").unlink()
    cache = tmp_path / "hub"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "install_model_cache.py",
            "--model-id",
            GEMMA_ID,
            "--source",
            str(source),
            "--revision",
            "abc123",
            "--cache-dir",
            str(cache),
            "--strict",
        ],
    )

    status = _install_script().main()
    captured = capsys.readouterr()

    assert status == 5
    assert "chat_template.jinja" in captured.err


def test_the_command_line_tool_reports_a_complete_install(monkeypatch, tmp_path, capsys):
    """A good install says so, and says where the weights are."""
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "install_model_cache.py",
            "--model-id",
            GEMMA_ID,
            "--source",
            str(source),
            "--revision",
            "abc123",
            "--cache-dir",
            str(cache),
        ],
    )

    status = _install_script().main()
    captured = capsys.readouterr()

    assert status == 0
    assert "verified" in captured.out
    assert str(cache) in captured.out


def test_an_installed_cache_passes_the_check_the_compute_node_runs(
    fetch_script, monkeypatch, tmp_path, capsys
):
    """The manual path has to satisfy the same check as the fetched path.

    The compute node asks one question: are the weights in the cache. A
    cache installed by hand that the check does not accept is not a
    solution, and the whole point of the installer is that it is.
    """
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(cache))
    from clotho_retrieval.hub import install_model_cache

    install_model_cache(GEMMA_ID, source, revision="abc123", cache_dir=cache)

    monkeypatch.setattr(
        sys, "argv", ["fetch_model.py", "--cached", "--model-id", GEMMA_ID]
    )

    status = fetch_script.main()
    captured = capsys.readouterr()

    assert status == 0
    assert "MISSING" not in captured.out
    assert "cached" in captured.out


def test_the_real_hub_client_can_load_an_installed_cache(hub_module, tmp_path):
    """The decisive check: the library itself has to accept the result.

    Everything above is this project's idea of the layout. The library is
    what the job will ask, so the library is what the answer has to come
    from. The test is skipped when the library is not installed, because it
    is not a dependency of the test environment, and the cluster has it.
    """
    hub = pytest.importorskip("huggingface_hub")
    source = _downloaded_model(tmp_path / "downloaded")
    cache = tmp_path / "hub"

    hub_module.install_model_cache(GEMMA_ID, source, revision="abc123", cache_dir=cache)

    for name in GEMMA_FILES:
        found = hub.hf_hub_download(
            GEMMA_ID, name, cache_dir=str(cache), local_files_only=True
        )
        assert Path(found).read_text(encoding="utf-8") == (
            f"the contents of {name}\n"
        )


# ---------------------------------------------------------------------------
# Uploading the weights onto the cache root
# ---------------------------------------------------------------------------
#
# The cache root is where a copy of the weights lands when they are uploaded
# straight onto the cluster, and it is not a folder the loader reads from. The
# loader looks for a model under models--<repository>/, so a file sitting loose
# in the cache root is not found at all.
#
# The installer therefore has to treat the cache root as a source folder that
# is also the destination, which brings up three things that have to be true:
# the models already installed there are not read back in as if they were the
# download; only the files this model reads are taken, because the file names
# are not unique across models; and the files are moved rather than linked, so
# that one name does not end up standing for two things.


def test_the_files_uploaded_onto_the_cache_root_are_installed(hub_module, tmp_path):
    """The upload lands on the cache root, and the loader has to find it.

    This is the case that matters when the weights are copied onto the cluster
    rather than fetched on the login node. The files arrive loose in the cache
    root, where nothing reads them, and the installer has to put them where
    the loader looks.
    """
    cache = tmp_path / "hub"
    _downloaded_model(cache)

    hub_module.install_model_cache(GEMMA_ID, cache, revision="abc123", cache_dir=cache)

    snapshot = cache / "models--google--gemma-4-E2B-it" / "snapshots" / "abc123"
    for name in GEMMA_FILES:
        assert (snapshot / name).read_text(encoding="utf-8") == (
            f"the contents of {name}\n"
        )


def test_the_real_hub_client_finds_the_weights_uploaded_onto_the_cache_root(
    hub_module, tmp_path
):
    """The library decides, again, whether the upload is usable.

    The arrangement is this project's idea of the layout. The library is what
    the job asks, so the library is what has to agree.
    """
    hub = pytest.importorskip("huggingface_hub")
    cache = tmp_path / "hub"
    _downloaded_model(cache)

    hub_module.install_model_cache(GEMMA_ID, cache, revision="abc123", cache_dir=cache)

    for name in GEMMA_FILES:
        found = hub.hf_hub_download(
            GEMMA_ID, name, cache_dir=str(cache), local_files_only=True
        )
        assert Path(found).read_text(encoding="utf-8") == (
            f"the contents of {name}\n"
        )


def test_the_files_uploaded_onto_the_cache_root_are_moved_not_copied(
    hub_module, tmp_path
):
    """One name for the bytes, not two.

    A link would leave the uploaded file and the installed one pointing at the
    same bytes, and an upload that overwrote the first would rewrite the
    second with it. The file is moved, so the cache root holds no loose copy
    of the weights after the install.
    """
    cache = tmp_path / "hub"
    _downloaded_model(cache)

    hub_module.install_model_cache(GEMMA_ID, cache, revision="abc123", cache_dir=cache)

    for name in GEMMA_FILES:
        assert not (cache / name).exists(), f"{name} was left loose in the cache root"


def test_the_files_of_another_model_are_not_installed(hub_module, tmp_path):
    """The file names are not unique across models, so only this model's go.

    Four of the checkpoints here have a config.json. A cache root that holds
    the files of two models cannot say which is which, so only the files this
    model reads are taken and the rest are left alone.
    """
    cache = tmp_path / "hub"
    _downloaded_model(cache)
    (cache / "vocab.json").write_text("the vocabulary of another model\n", "utf-8")

    hub_module.install_model_cache(GEMMA_ID, cache, revision="abc123", cache_dir=cache)

    snapshot = cache / "models--google--gemma-4-E2B-it" / "snapshots" / "abc123"
    assert not (snapshot / "vocab.json").exists()
    assert (cache / "vocab.json").exists()


def test_the_models_already_in_the_cache_are_not_read_back_in(hub_module, tmp_path):
    """The cache is the output of an install, not the input of the next one.

    Reading the installed models back in would copy the cache into itself, and
    a second run would copy the copy.
    """
    cache = tmp_path / "hub"
    _downloaded_model(cache)
    hub_module.install_model_cache(GEMMA_ID, cache, revision="abc123", cache_dir=cache)

    snapshot = cache / "models--google--gemma-4-E2B-it" / "snapshots" / "abc123"
    installed = sorted(path.name for path in snapshot.iterdir())
    assert installed == sorted(GEMMA_FILES)


def test_installing_twice_does_not_nest_the_snapshot_in_itself(hub_module, tmp_path):
    """A second run has to leave the cache as the first run left it.

    This is the failure that grows: the second run reads the first run's
    output, writes it back, and the next run reads that.
    """
    cache = tmp_path / "hub"
    _downloaded_model(cache)

    hub_module.install_model_cache(GEMMA_ID, cache, revision="abc123", cache_dir=cache)
    hub_module.install_model_cache(GEMMA_ID, cache, revision="abc123", cache_dir=cache)

    snapshot = cache / "models--google--gemma-4-E2B-it" / "snapshots" / "abc123"
    assert sorted(path.name for path in snapshot.iterdir()) == sorted(GEMMA_FILES)
    assert not (snapshot / "models--google--gemma-4-E2B-it").exists()


def test_a_second_model_can_be_installed_into_the_same_cache(hub_module, tmp_path):
    """The cache root holds every model, so the second install must not
    disturb the first one.
    """
    cache = tmp_path / "hub"
    _downloaded_model(cache)
    hub_module.install_model_cache(GEMMA_ID, cache, revision="abc123", cache_dir=cache)

    encoder_id = "sentence-transformers/all-MiniLM-L6-v2"
    encoder_files = ("config.json", "tokenizer.json", "model.safetensors")
    encoder = tmp_path / "encoder"
    _downloaded_model(encoder, encoder_files)
    hub_module.install_model_cache(
        encoder_id, encoder, revision="def456", cache_dir=cache
    )

    gemma = cache / "models--google--gemma-4-E2B-it" / "snapshots" / "abc123"
    assert sorted(path.name for path in gemma.iterdir()) == sorted(GEMMA_FILES)
    encoder_snapshot = (
        cache / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots" / "def456"
    )
    assert (encoder_snapshot / "model.safetensors").is_file()


def test_installing_from_the_snapshot_itself_changes_nothing(hub_module, tmp_path):
    """The source folder may be the snapshot, and then there is nothing to do.

    The file is already where it belongs. Unlinking it and then linking it
    back would leave nothing behind.
    """
    cache = tmp_path / "hub"
    source = _downloaded_model(tmp_path / "downloaded")
    snapshot = hub_module.install_model_cache(
        GEMMA_ID, source, revision="abc123", cache_dir=cache
    )

    hub_module.install_model_cache(GEMMA_ID, snapshot, revision="abc123", cache_dir=cache)

    for name in GEMMA_FILES:
        assert (snapshot / name).read_text(encoding="utf-8") == (
            f"the contents of {name}\n"
        )


def test_the_report_names_the_files_that_belong_to_another_model(
    monkeypatch, tmp_path, capsys
):
    """The tool has to say that the extra files were left alone.

    Otherwise a file left in the cache root looks like a file that was
    installed, and the next model to be installed finds it and installs it as
    its own.
    """
    cache = tmp_path / "hub"
    _downloaded_model(cache)
    (cache / "vocab.json").write_text("the vocabulary of another model\n", "utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "install_model_cache.py",
            "--model-id",
            GEMMA_ID,
            "--source",
            str(cache),
            "--revision",
            "abc123",
            "--cache-dir",
            str(cache),
        ],
    )

    status = _install_script().main()
    captured = capsys.readouterr()

    assert status == 0
    assert "vocab.json" in captured.err
    assert "folder of its own" in captured.err


def test_the_tool_says_that_the_uploaded_files_were_moved(
    monkeypatch, tmp_path, capsys
):
    """The tool has to say what it did with the loose files.

    A file left in the cache root is not found by the loader, and the reader
    of the log has to be able to tell that the files were placed.
    """
    cache = tmp_path / "hub"
    _downloaded_model(cache)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "install_model_cache.py",
            "--model-id",
            GEMMA_ID,
            "--source",
            str(cache),
            "--revision",
            "abc123",
            "--cache-dir",
            str(cache),
        ],
    )

    status = _install_script().main()
    captured = capsys.readouterr()

    assert status == 0
    assert "moved" in captured.out
    assert "the cache root" in captured.out


def test_the_cache_root_is_recognised_as_inside_the_cache(hub_module, tmp_path):
    """The test of the case, so the behaviour it guards is anchored."""
    cache = tmp_path / "hub"
    outside = tmp_path / "downloaded"

    assert hub_module.source_is_inside_cache(cache, cache_dir=cache)
    assert not hub_module.source_is_inside_cache(outside, cache_dir=cache)


def test_running_the_tool_twice_on_the_cache_root_succeeds(monkeypatch, tmp_path, capsys):
    """The second run has to be a success, not an error.

    After the first run there is nothing left in the cache root to install,
    and the cache is complete. The tool has to say so and exit cleanly,
    because a reader of the log who sees a failure has to look for one.
    """
    cache = tmp_path / "hub"
    _downloaded_model(cache)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "install_model_cache.py",
            "--model-id",
            GEMMA_ID,
            "--source",
            str(cache),
            "--revision",
            "abc123",
            "--cache-dir",
            str(cache),
        ],
    )

    first = _install_script().main()
    capsys.readouterr()
    second = _install_script().main()
    captured = capsys.readouterr()

    assert first == 0
    assert second == 0
    assert "already in place" in captured.out
    assert "MISSING" not in captured.out


def test_a_folder_holding_a_cache_directory_installs_only_the_model_files(
    hub_module, tmp_path
):
    """A cache directory in the download folder is not part of the download.

    The folder may be a copy of the cache, or a folder that already holds one
    model while another is being installed. Reading it back in would install
    one model inside the snapshot of another.
    """
    source = _downloaded_model(tmp_path / "downloaded")
    nested = source / "models--someone--else" / "snapshots" / "deadbeef"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text("another model's config\n", encoding="utf-8")

    snapshot = hub_module.install_model_cache(
        GEMMA_ID, source, revision="abc123", cache_dir=tmp_path / "hub"
    )

    assert not (snapshot / "models--someone--else").exists()
    assert sorted(path.name for path in snapshot.iterdir()) == sorted(GEMMA_FILES)


def test_the_revision_the_cache_already_records_is_kept(hub_module, tmp_path, monkeypatch):
    """A second run must not point the cache at a revision it does not have.

    The revision comes from the reference file the first run wrote. Without
    it, a run that cannot reach the Hub writes a local name, and the loader
    then looks for a directory that does not exist. The failure is the same
    as an empty cache, which is the mistake this whole path exists to avoid.
    """
    cache = tmp_path / "hub"
    _downloaded_model(cache)
    hub_module.install_model_cache(GEMMA_ID, cache, revision="abc123", cache_dir=cache)

    # The Hub cannot be reached, so the revision can only come from the cache.
    monkeypatch.setattr(hub_module, "hub_main_sha", lambda *args, **kwargs: None)

    hub_module.install_model_cache(GEMMA_ID, cache, cache_dir=cache)

    reference = cache / "models--google--gemma-4-E2B-it" / "refs" / "main"
    assert reference.read_text(encoding="utf-8") == "abc123"
    assert (cache / "models--google--gemma-4-E2B-it" / "snapshots" / "abc123").is_dir()
