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
import shutil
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

The weights can also be uploaded to the cluster by hand, when they have been
downloaded somewhere else:

  python scripts/install_model_cache.py --model-id <repository> \
      --source <the folder holding the downloaded files>

The files to upload, and the layout they have to end up in, are listed in
docs/chui.md under "Bringing the weights in by hand".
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
#: the TensorFlow, Flax, ONNX and OpenVINO copies of the same tensors, which
#: are several gigabytes each for a model this size.
#:
#: The patterns are matched with ``fnmatch``, where ``*`` crosses a directory
#: separator, so ``*.onnx`` covers ``onnx/model.onnx`` as well. The OpenVINO
#: copies of the sentence encoder are a directory of their own and have to be
#: named as one.
WEIGHT_IGNORE_PATTERNS: tuple[str, ...] = (
    "*.h5",
    "*.msgpack",
    "*.tflite",
    "*.onnx",
    "*.ot",
    "openvino/*",
)

#: The files each model needs before it can be loaded.
#:
#: These are the files the loaders read, not every file the repository
#: holds. The difference matters: the sentence encoder ships seven copies of
#: the same tensors for seven runtimes, and the BERTScore checkpoint ships a
#: three-gigabyte TensorFlow copy of the weights, and none of them are read.
#:
#: The list is what makes an installed cache checkable. A cache that holds
#: the weights but not the chat template loads the model and then fails at
#: the first generated caption, hours into a job, so a check that only asks
#: whether the snapshot directory is non-empty is not good enough.
REQUIRED_FILES: dict[str, tuple[str, ...]] = {
    GEMMA_MODEL_ID: (
        "config.json",
        "generation_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ),
    RETRIEVAL_TEXT_ENCODER: (
        "config.json",
        "config_sentence_transformers.json",
        "modules.json",
        "sentence_bert_config.json",
        "special_tokens_map.json",
        "1_Pooling/config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "model.safetensors",
    ),
    RETRIEVAL_AUDIO_TEXT_MODEL: (
        "config.json",
        "preprocessor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "pytorch_model.bin",
    ),
    BERTSCORE_MODEL: (
        "config.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "bpe_encoder.bin",
        "pytorch_model.bin",
    ),
}

#: The revision name used when the Hub cannot be asked which commit the
#: files came from. It is a name and not a commit hash, and it says so, so a
#: reader of the cache can tell that the files were installed by hand.
LOCAL_REVISION = "main-local"

#: The files that may hold the revision of a hand-installed model.
#:
#: A folder downloaded from the Hub's file browser carries no record of which
#: commit it came from, so one can be dropped into it to say.
_REVISION_MARKERS: tuple[str, ...] = ("revision.txt", ".revision")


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

    The revision is read the way the Hub client reads it, which is verbatim.
    A reference file written with a trailing newline names a directory that
    does not exist, so a cache that the loader would refuse is not reported
    as cached here either.
    """
    root = model_cache_dir(model_id)
    reference = root / "refs" / "main"
    if not reference.is_file():
        return False
    try:
        revision = reference.read_text(encoding="utf-8")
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


def hub_main_sha(model_id: str, *, timeout: float = 10.0) -> str | None:
    """The commit the Hub currently serves for a repository, or ``None``.

    This is how a hand-installed model records which commit its files came
    from. The answer is only a cache key: the loader reads the files whatever
    the name of the revision is. It still matters, because a cache that
    claims a revision it does not hold is a cache that the Hub client will
    later refuse to refresh.
    """
    try:
        response = requests.get(
            f"https://{HUB_HOST}/api/models/{model_id}",
            timeout=timeout,
        )
    except requests.RequestException:
        return None
    if response.status_code != 200:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    sha = payload.get("sha")
    return sha if isinstance(sha, str) and sha else None


def resolve_install_revision(
    model_id: str, source: Path, *, revision: str | None = None
) -> tuple[str, str]:
    """Which revision name a hand-installed model should record, and why.

    The name is taken from the first of these that is available:

    * the revision given on the command line;
    * a ``revision.txt`` or ``.revision`` file in the downloaded folder, which
      is how the commit is recorded when the folder was downloaded by hand;
    * the commit the Hub currently serves, which is what a folder downloaded
      from the repository's file browser holds;
    * a local name, when the Hub cannot be asked.

    The first two are the ones to use when the files came from somewhere
    other than the current head of the branch.
    """
    if revision:
        given = revision.strip()
        if given:
            return given, "the command line"

    for marker in _REVISION_MARKERS:
        path = source / marker
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8").strip()
            except OSError:
                text = ""
            if text:
                return text, marker

    sha = hub_main_sha(model_id)
    if sha:
        return sha, "the Hub"

    return LOCAL_REVISION, "a local name, because the Hub could not be reached"


def _absolute(path: Path) -> Path:
    """The path written out, without resolving the symbolic links in it.

    Resolving the links would move a linked file out of the directory that
    holds it, and the exclusions below are about directories, so the links are
    deliberately left alone.
    """
    return Path(os.path.normpath(os.path.abspath(str(path))))


def _is_inside(path: Path, root: Path) -> bool:
    """Whether a path lies inside a directory. A directory is inside itself."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def cache_model_dirs(source: Path) -> list[Path]:
    """The cache directories that sit inside a folder.

    A cache root holds one directory per model, and those directories are the
    OUTPUT of an installation rather than its input. Collecting them as input
    would copy the cache into itself, and a second run would copy the copy.
    """
    return [path for path in sorted(source.glob("models--*")) if path.is_dir()]


def cache_exclusions(
    source: Path, model_id: str, *, cache_dir: Path | None = None
) -> list[Path]:
    """The directories in a folder that hold cache entries rather than files.

    This is what keeps an installation run against the cache root itself from
    reading the models that are already installed back in as if they were the
    download.
    """
    excluded = cache_model_dirs(source)
    root = (Path(cache_dir) if cache_dir else hub_cache_root()) / (
        "models--" + model_id.replace("/", "--")
    )
    if not any(_absolute(item) == _absolute(root) for item in excluded):
        excluded.append(root)
    return excluded


def source_is_inside_cache(source: Path, *, cache_dir: Path | None = None) -> bool:
    """Whether a folder sits inside the cache it would be installed into.

    This is the case where an upload was copied straight onto the cache root
    instead of into a folder of its own, and it has to be handled differently
    from a download that is waiting somewhere else.
    """
    root = Path(cache_dir) if cache_dir else hub_cache_root()
    return _is_inside(_absolute(Path(source)), _absolute(root))


def collect_model_files(
    source: Path, *, exclude: Sequence[Path] = ()
) -> dict[str, Path]:
    """The files in a downloaded folder, keyed by their path inside it.

    The revision markers are left out: they say which commit the files came
    from and are not part of the model. The excluded directories are left out
    for a different reason: they are cache entries, not model files.
    """
    excluded = [_absolute(item) for item in exclude]
    found: dict[str, Path] = {}
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source).as_posix()
        if relative in _REVISION_MARKERS:
            continue
        resolved = _absolute(path)
        if any(_is_inside(resolved, item) for item in excluded):
            continue
        found[relative] = path
    return found


def _place_file(source_file: Path, target: Path, *, link_mode: str) -> None:
    """Put one file into the snapshot.

    The weights are ten gigabytes, so they are linked rather than copied
    whenever the filesystem allows it. A hard link cannot cross a filesystem,
    and an upload may well have landed on a different one from the cache, so
    a failed link falls back to a copy rather than failing the install.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if _absolute(target) == _absolute(source_file):
            return
        target.unlink()

    if link_mode == "move":
        shutil.move(str(source_file), str(target))
        return
    if link_mode == "symlink":
        os.symlink(source_file.resolve(), target)
        return
    if link_mode == "copy":
        shutil.copy2(source_file, target)
        return
    try:
        os.link(source_file, target)
    except OSError:
        shutil.copy2(source_file, target)


def _existing_revision(root: Path) -> str | None:
    """The revision a cache already records, if it records one."""
    reference = root / "refs" / "main"
    if not reference.is_file():
        return None
    try:
        text = reference.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


def install_model_cache(
    model_id: str,
    source: Path,
    *,
    revision: str | None = None,
    cache_dir: Path | None = None,
    link_mode: str = "hardlink",
) -> Path:
    """Install a folder of downloaded model files into the Hub cache.

    The Hub cache is not a folder of model files: it is a directory per
    repository, a ``refs`` file naming the revision, and a snapshot
    directory named after that revision. The reader resolves ``main`` through
    the reference file and then looks in the snapshot directory whose name
    matches it exactly, so the two names have to agree or the load fails
    with the same error as an empty cache.

    The reference file is written without a trailing newline, because its
    content is read verbatim. A newline becomes part of the revision name,
    and the directory it names does not exist.

    A folder that is itself inside the cache is handled specially, because
    that is where an upload lands when the weights are copied straight onto
    the cache root. The installed models in it are not read back in as if
    they were the download, the files are moved rather than linked so that
    one name does not stand for two things, and only the files this model
    reads are taken.

    Returns:
        The path of the snapshot directory the files were installed into.
    """
    source = Path(source)
    if not source.is_dir():
        raise FileNotFoundError(f"{source} is not a directory")

    cache_root = Path(cache_dir) if cache_dir else hub_cache_root()
    root = cache_root / ("models--" + model_id.replace("/", "--"))

    excluded = cache_exclusions(source, model_id, cache_dir=cache_root)
    files = collect_model_files(source, exclude=excluded)

    inside_cache = source_is_inside_cache(source, cache_dir=cache_root)
    required = set(cached_file_names(model_id))
    if inside_cache and required:
        # The cache root is shared by every model, and the file names are not:
        # four of them have a config.json. Taking only the files this model
        # reads keeps one model's files from being installed as another's.
        kept = {name: path for name, path in files.items() if name in required}
        files = kept

    if inside_cache and revision is None:
        # The files that are already in the cache carry their revision in the
        # reference file, so that is where the revision comes from. Reading it
        # also repairs a reference file that was written with a newline.
        revision = _existing_revision(root)

    chosen, origin = resolve_install_revision(model_id, source, revision=revision)
    logger.info("Installing %s as revision %s (from %s)", model_id, chosen, origin)

    snapshot = root / "snapshots" / chosen
    if not files:
        # Nothing to install. That is the state a cache is in after its own
        # installation, and the answer then is the cache that is already
        # there rather than an error.
        if snapshot.is_dir() and any(snapshot.iterdir()):
            logger.info("%s already holds revision %s", model_id, chosen)
            return snapshot
        raise FileNotFoundError(f"{source} holds no files to install")

    if inside_cache and link_mode == "hardlink":
        # The files are being relocated into the cache, not copied beside it.
        # A link would leave a second name for the same bytes in the cache
        # root, and an upload that overwrote that name would rewrite the
        # installed model along with it.
        link_mode = "move"

    snapshot.mkdir(parents=True, exist_ok=True)

    for relative, path in files.items():
        _place_file(path, snapshot / relative, link_mode=link_mode)

    reference = root / "refs" / "main"
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text(chosen, encoding="utf-8")
    return snapshot


def cached_file_names(model_id: str) -> tuple[str, ...]:
    """The files a model needs before it can be loaded.

    An unknown model has no list, because nothing is known about what it
    needs; the check then falls back to asking whether the snapshot is
    non-empty.
    """
    return REQUIRED_FILES.get(model_id, ())


def _cached_file_on_disk(model_id: str, name: str, *, cache_root: Path | None = None) -> bool:
    """Whether one file is in the cache, read the way the loader reads it.

    The reference file is read verbatim, because the Hub client reads it that
    way. A trailing newline becomes part of the revision name, and the
    directory it names does not exist, so a cache written with ``echo`` is
    reported here as the empty cache it is.
    """
    root = (Path(cache_root) if cache_root else hub_cache_root()) / (
        "models--" + model_id.replace("/", "--")
    )
    reference = root / "refs" / "main"
    if not reference.is_file():
        return False
    try:
        revision = reference.read_text(encoding="utf-8")
    except OSError:
        return False
    if not revision:
        return False
    return (root / "snapshots" / revision / name).is_file()


def cached_file_exists(
    model_id: str, name: str, *, cache_root: Path | None = None
) -> bool:
    """Whether the loader would find one file in the cache.

    The Hub client is asked when it is installed, because its answer is the
    one that matters, and the filesystem is consulted when it is not. The two
    disagree in one case that has bitten people before: the client reads the
    reference file verbatim, so a trailing newline in it names a revision
    directory that does not exist.
    """
    root = Path(cache_root) if cache_root else hub_cache_root()
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return _cached_file_on_disk(model_id, name, cache_root=root)

    try:
        found = try_to_load_from_cache(
            repo_id=model_id,
            filename=name,
            cache_dir=str(root),
        )
    except Exception:  # noqa: BLE001 - a broken cache is simply not a cache
        return False
    return isinstance(found, str)


def verify_model_cache(
    model_id: str,
    *,
    files: Sequence[str] | None = None,
    cache_root: Path | None = None,
) -> tuple[bool, list[str]]:
    """Whether the cache holds the files the model needs, and what is missing.

    The check is the answer to a question the cache check cannot answer: a
    snapshot directory that is not empty may still be missing the chat
    template or the tokenizer, and the job would then fail at the first
    generated caption rather than at the load.
    """
    required = tuple(files) if files is not None else cached_file_names(model_id)
    if not required:
        return model_is_cached(model_id), []

    missing = [
        name
        for name in required
        if not cached_file_exists(model_id, name, cache_root=cache_root)
    ]
    return (not missing), missing

