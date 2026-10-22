"""Fetch model weights from the Hugging Face Hub, on a node that can reach it.

The compute nodes of the KENET CHUI cluster have no route out to the
internet; the login node does. Every model this pipeline loads is therefore
fetched on the login node, into the Hugging Face cache that both nodes share
through scratch, and the job loads the weights from that cache.

The failure this module exists to prevent is the one a batch job produces
when the weights are not in the cache. ``transformers`` does not fail fast:
it retries five times for each of the six configuration files it looks for,
which takes about four minutes, and then raises ``LocalEntryNotFoundError``,
whose message names neither the node that failed nor the node that would
have worked. The traceback is then the only thing in the log, and the one
part of it that matters is buried in the middle of it.

So the same three pieces the dataset side has are here:

* a probe that says whether the Hub can be reached from this host, and why
  not when it cannot;
* a check of the local cache that touches no network at all, which is what
  the compute node asks;
* a fetch that turns an unreachable host into an error naming the remedy.
"""

from __future__ import annotations

import inspect
import logging
import os
import socket
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import requests

from .constants import (
    BERTSCORE_MODEL,
    GEMMA_MODEL_ID,
    RETRIEVAL_AUDIO_TEXT_MODEL,
    RETRIEVAL_TEXT_ENCODER,
)

logger = logging.getLogger(__name__)

#: The host that serves the model weights.
HUB_HOST = "huggingface.co"

#: What to do when the weights cannot be obtained on this host.
#:
#: A compute node on a cluster often has no route out to the internet even
#: when the login node has one, so the weights have to be fetched on the
#: login node before the job is submitted. The transfer resumes, so an
#: interrupted download is not lost, and the job finds the weights in the
#: cache once they are there.
MODEL_FETCH_HINT = """\
Fetch the model weights on the login node, which has the route out, and submit
the pipeline again:

  cd <repository>
  source <the scratch environment file>
  python scripts/fetch_model.py

The transfer resumes, so an interrupted download is not lost, and the job
finds the weights in the cache once they are there.
"""

#: The models the pipeline loads, and what each one is for.
#:
#: The order is the order the stages need them in, so a reader of the fetch
#: log sees the weights arrive in the order they are used. The list is the
#: default; a configuration names its own, and
#: :func:`models_for_config` reads them from there.
PIPELINE_MODELS: tuple[tuple[str, str], ...] = (
    (GEMMA_MODEL_ID, "the captioning and fine-tuning model"),
    (RETRIEVAL_TEXT_ENCODER, "the retrieval text encoder"),
    (RETRIEVAL_AUDIO_TEXT_MODEL, "the audio-text reference encoder"),
    (BERTSCORE_MODEL, "the BERTScore checkpoint"),
)

#: Weight files that the Hub keeps alongside the ones that are read. The
#: safetensors files are what ``from_pretrained`` reads, and the others are
#: the TensorFlow, Flax and ONNX copies of the same tensors, which are
#: several gigabytes each for a model this size.
WEIGHT_IGNORE_PATTERNS: tuple[str, ...] = (
    "*.h5",
    "*.msgpack",
    "*.tflite",
    "*.onnx",
    "*.ot",
)

#: The error names that mean "the weights are not in the local cache".
#:
#: The class is matched by name rather than by import, because
#: ``huggingface_hub`` is not a dependency of the core package: it arrives
#: with ``transformers``, which is an optional extra.
_CACHE_MISS_ERROR_NAMES = frozenset(
    {"LocalEntryNotFoundError", "OfflineModeIsEnabled", "EntryNotFoundError"}
)

#: The phrases that mean the same thing, for the errors that are not raised
#: by ``huggingface_hub`` itself. The last one is the sentence the Hub
#: client raises when it cannot reach the network and finds nothing in the
#: cache either.
_CACHE_MISS_MARKERS = (
    "local entry",
    "offline mode",
    "couldn't find them in the cached files",
    "cannot find the requested files in the local cache",
)

#: The error names that mean "the network is the problem".
#:
#: The classes are matched by name for the same reason as the cache-miss
#: ones: ``huggingface_hub`` is not a dependency of the core package, and
#: the same failure reaches the caller under several names depending on
#: which layer of the stack saw it first.
_NETWORK_ERROR_NAMES = frozenset(
    {
        "ConnectionError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "Timeout",
        "ProxyError",
        "SSLError",
        "HTTPError",
        "RemoteProtocolError",
    }
)

#: The phrases that mean the same thing, for the errors that carry their
#: cause in the message rather than in the class.
_NETWORK_MARKERS = (
    "couldn't connect",
    "connection refused",
    "connection error",
    "name or service not known",
    "failed to resolve",
    "max retries exceeded",
    "connection reset",
    "timed out",
)


class ModelUnavailable(RuntimeError):
    """The weights of a model could not be obtained on this host.

    The raw failure is a ``LocalEntryNotFoundError`` or an ``OSError`` that
    names neither the node that failed nor the node that would have worked.
    Both look the same from the outside and both have the same remedy, so
    the message names the host, the reason and the command instead.
    """


def check_hub_reachable(*, timeout: float = 10.0) -> tuple[bool, str]:
    """Whether the Hub can be reached from this host, and why not when it cannot.

    The name is resolved separately from the connection, so the answer tells
    the two failures apart: a host whose name does not resolve has no DNS,
    while a host that resolves but refuses the connection has no route out.
    Both are common on a cluster, where the compute nodes are firewalled and
    the login node is not, and both are worth knowing about before a
    multi-gigabyte transfer is started rather than after it has failed.

    Returns:
        A ``(reachable, reason)`` pair. The reason names the host and the
        cause, so it can be printed as it is.
    """
    try:
        socket.getaddrinfo(HUB_HOST, 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as error:
        return False, f"the name {HUB_HOST} could not be resolved ({error})"

    try:
        response = requests.head(
            f"https://{HUB_HOST}/api/models/{GEMMA_MODEL_ID}",
            timeout=timeout,
            allow_redirects=True,
        )
    except requests.RequestException as error:
        return False, f"{HUB_HOST} could not be reached ({error})"

    # Any answer below 500 means the network path works. A method that the
    # server dislikes is still a server that answered.
    if response.status_code >= 500:
        return False, f"{HUB_HOST} answered with {response.status_code}"
    return True, f"{HUB_HOST} is reachable"


def hub_cache_root() -> Path:
    """Where the Hub cache lives.

    ``HUGGINGFACE_HUB_CACHE`` wins, then ``HF_HOME``, and the default is
    the one ``huggingface_hub`` itself uses. The setup script sets the
    first two, so the cache lands on scratch rather than in the home
    directory the cluster asks to keep free.
    """
    explicit = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if explicit:
        return Path(explicit)
    home = os.environ.get("HF_HOME")
    base = Path(home) if home else Path.home() / ".cache" / "huggingface"
    return base / "hub"


def model_cache_dir(model_id: str) -> Path:
    """The cache directory the Hub uses for one model.

    The Hub replaces the slash in a repository name with a double dash, so
    ``google/gemma-4-E2B-it`` lives in ``models--google--gemma-4-E2B-it``.
    """
    return hub_cache_root() / ("models--" + model_id.replace("/", "--"))


def model_is_cached(model_id: str) -> bool:
    """Whether the weights of a model are in the local Hub cache.

    This touches no network. It is what the compute node asks, because the
    compute node cannot ask the Hub anything.

    The check looks at the snapshot directory that the recorded revision
    points at, because that is what ``from_pretrained`` reads. A cache that
    holds only a lock file, or a revision that points at a directory that
    was never written, is not a cache.
    """
    root = model_cache_dir(model_id)
    reference = root / "refs" / "main"
    if not reference.is_file():
        return False
    try:
        revision = reference.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    if not revision:
        return False
    snapshot = root / "snapshots" / revision
    if not snapshot.is_dir():
        return False
    try:
        return any(snapshot.iterdir())
    except OSError:
        return False


def offline_is_enabled() -> bool:
    """Whether the Hub is being used in offline mode.

    The batch job sets ``HF_HUB_OFFLINE=1`` because a compute node that
    cannot reach the Hub should fail in a second rather than retry five
    times for each of the six configuration files, which takes about four
    minutes. The flag makes the loader read the cache and nothing else.
    """
    value = os.environ.get("HF_HUB_OFFLINE", "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def offline_only_kwargs(loader: Any) -> dict[str, Any]:
    """The keyword arguments that keep a loader off the network.

    ``local_files_only`` is a long-standing argument of the
    ``from_pretrained`` family, but it reached ``SentenceTransformer`` in a
    later release than the floor this project supports, and older releases
    take it through the model keyword arguments instead. The signature is
    inspected rather than the version, so a loader is only ever given an
    argument it accepts.

    The result is empty when the environment is not in offline mode. The
    offline mode itself is what makes the load instant on a compute node;
    this only makes the intent explicit where the API allows it.
    """
    if not offline_is_enabled():
        return {}
    try:
        parameters = inspect.signature(loader).parameters
    except (TypeError, ValueError):
        return {}
    if "local_files_only" in parameters:
        return {"local_files_only": True}
    if "model_kwargs" in parameters:
        return {"model_kwargs": {"local_files_only": True}}
    return {}


def models_for_config(config: Any) -> tuple[tuple[str, str], ...]:
    """The models a configuration needs, read from the configuration itself.

    The pipeline reads the model ids out of the config, so the list of what
    has to be fetched has to come from the same place, or a config that
    names a different checkpoint is fetched and the one that is needed is
    not.
    """
    return (
        (config.model.model_id, "the captioning and fine-tuning model"),
        (config.retrieval.text_encoder, "the retrieval text encoder"),
        (config.retrieval.audio_text_model, "the audio-text reference encoder"),
        (config.metrics.bertscore_model, "the BERTScore checkpoint"),
    )


def models_for_configs(configs: Sequence[Any]) -> tuple[tuple[str, str], ...]:
    """The models a set of configurations needs, without duplicates.

    The pipeline runs one configuration per stage, and the stages do not all
    name the same checkpoints. Fetching the union is what makes one fetch
    enough for the whole job, and the order follows the order the models
    are needed in, so a reader of the fetch log sees them arrive in the
    order they are used.
    """
    found: dict[str, str] = {}
    for config in configs:
        for model_id, role in models_for_config(config):
            found.setdefault(model_id, role)
    return tuple(found.items())


def _looks_like_a_missing_cache(error: BaseException) -> bool:
    """Whether a Hub failure means "the weights are not in the cache"."""
    if type(error).__name__ in _CACHE_MISS_ERROR_NAMES:
        return True
    text = str(error).lower()
    return any(marker in text for marker in _CACHE_MISS_MARKERS)


def _looks_like_a_network_failure(error: BaseException) -> bool:
    """Whether a failure is the kind a missing route out produces.

    The classes are matched by name rather than by import, because
    ``huggingface_hub`` is not a dependency of the core package, and the
    same exception is raised under several names depending on which layer
    of the stack saw it first.
    """
    if type(error).__name__ in _NETWORK_ERROR_NAMES:
        return True
    text = str(error).lower()
    return any(marker in text for marker in _NETWORK_MARKERS)


def describe_hub_failure(error: BaseException, *, model_id: str) -> BaseException:
    """Turn a Hub failure into an error that names the remedy.

    Four failures look the same from the outside and three of them have the
    same remedy, but not the same diagnosis:

    * the name of the Hub does not resolve, so the host has no DNS;
    * the name resolves and the connection is refused, so the host has no
      route out;
    * the host is fine and the weights are simply not in the cache.

    The third one is what an offline mode raises, and it is the one that
    happens when the fetch was never run. The probe tells the first two
    apart, and the message carries whichever of the three it found.

    A failure that is none of the three is returned unchanged: a repository
    that does not exist and a host that cannot reach the Hub produce
    different errors, and only the second one has the login node as its
    remedy. Masking the first behind the second would send the operator to
    the wrong node for a problem that fetching the weights cannot fix.
    """
    if isinstance(error, ModelUnavailable):
        return error

    reachable, reason = check_hub_reachable()
    if reachable:
        if not _looks_like_a_missing_cache(error):
            return error
        if offline_is_enabled():
            return ModelUnavailable(
                f"the model {model_id} is not in the local Hugging Face cache, and "
                f"the Hub is in offline mode, so it cannot be downloaded.\n\n"
                f"{MODEL_FETCH_HINT}"
            )
        return ModelUnavailable(
            f"the model {model_id} is not in the local Hugging Face cache, "
            f"although {HUB_HOST} is reachable from this host.\n\n{MODEL_FETCH_HINT}"
        )

    if not (_looks_like_a_missing_cache(error) or _looks_like_a_network_failure(error)):
        return error

    if model_is_cached(model_id):
        detail = (
            "the weights are in the local cache, but the Hub could not be reached "
            "to complete the load"
        )
    else:
        detail = (
            "the weights are not in the local cache, and this host has no route "
            "out to the internet"
        )
    return ModelUnavailable(
        f"the model {model_id} could not be loaded: {reason}. {detail}.\n\n"
        f"{MODEL_FETCH_HINT}"
    )


def load_with_hub_guidance(loader: Callable[[], Any], *, model_id: str) -> Any:
    """Call a ``from_pretrained`` loader and translate a Hub failure.

    The wrapper exists so that every model load in the project reports a
    missing cache the same way, rather than only the one that happens to
    be first in the run. On the cluster that is the difference between a
    log that says what to do and a log that says ``LocalEntryNotFoundError``
    four minutes into a two-day job.
    """
    try:
        return loader()
    except ModelUnavailable:
        raise
    except Exception as error:
        failure = describe_hub_failure(error, model_id=model_id)
        if failure is error:
            raise
        raise failure from error


def fetch_model(
    model_id: str, *, ignore_patterns: Sequence[str] | None = None
) -> Path:
    """Download a model into the Hub cache and return the snapshot path.

    The cache is shared with the compute nodes through scratch, and the
    transfer resumes, so an interrupted fetch is not lost and the job finds
    the weights in place once they are there.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "huggingface_hub is not installed. It comes with transformers, so "
            "install the modelling extra: pip install -e '.[gpu]'"
        ) from error

    patterns = (
        list(ignore_patterns)
        if ignore_patterns is not None
        else list(WEIGHT_IGNORE_PATTERNS)
    )
    logger.info("Fetching %s", model_id)
    try:
        path = snapshot_download(repo_id=model_id, ignore_patterns=patterns)
    except Exception as error:
        failure = describe_hub_failure(error, model_id=model_id)
        if failure is error:
            raise
        raise failure from error
    logger.info("Fetched %s into %s", model_id, path)
    return Path(path)
