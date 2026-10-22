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
    monkeypatch.setattr(fetch_script, "model_is_cached", lambda model_id: False)

    status = fetch_script.main()
    captured = capsys.readouterr()

    assert status == fetch_script.EXIT_NOT_CACHED
    assert status not in (0, 1)
    assert "MISSING" in captured.out
    assert "google/gemma-4-E2B-it" in captured.out
    assert "login node" in captured.err


def test_the_cache_report_is_quiet_when_everything_is_there(
    fetch_script, monkeypatch, capsys
):
    """A passing check says so and exits with a status a script can read."""
    monkeypatch.setattr(
        sys, "argv", ["fetch_model.py", "--cached", "--model-id", "google/gemma-4-E2B-it"]
    )
    monkeypatch.setattr(fetch_script, "model_is_cached", lambda model_id: True)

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
