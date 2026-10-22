#!/usr/bin/env python3
"""Fetch the model weights the pipeline needs into the Hugging Face cache.

The compute nodes of this cluster have no route out to the internet, so the
weights are fetched on the login node, into the cache that both nodes share
through scratch, and the job loads them from there.

The list of models comes from the configuration, so a config that names a
different checkpoint is fetched and not the one that happens to be the
default.

Examples:
    python scripts/fetch_model.py                     # everything the config names
    python scripts/fetch_model.py --model-id google/gemma-4-E2B-it
    python scripts/fetch_model.py --check-only         # can this host reach the Hub?
    python scripts/fetch_model.py --cached             # what is already in the cache?
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.config import load_config  # noqa: E402
from clotho_retrieval.hub import (  # noqa: E402
    MODEL_FETCH_HINT,
    PIPELINE_MODELS,
    ModelUnavailable,
    check_hub_reachable,
    fetch_model,
    hub_cache_root,
    model_is_cached,
    models_for_configs,
    verify_model_cache,
)

logger = logging.getLogger("fetch_model")

#: Exit status used when the host cannot reach the Hub. It is distinct from
#: 1 so that a shell script can tell "the network is the problem" from "the
#: fetch ran and something else went wrong", and it is the same status the
#: dataset fetcher uses, so one wrapper can handle both.
EXIT_UNREACHABLE = 3

#: Exit status used when a model is not in the local cache. The host may
#: well be able to reach the Hub; the weights simply are not here yet.
EXIT_NOT_CACHED = 4

#: The configuration used when none is named. The pipeline runs one
#: configuration per stage, and they agree on the models, so this one
#: describes the whole job.
DEFAULT_CONFIG = Path("configs/default.yaml")


def _models_to_handle(args: argparse.Namespace) -> tuple[tuple[str, str], ...]:
    """The models this invocation is about.

    A model named on the command line wins over the configuration, so one
    checkpoint can be fetched without fetching the rest.

    Several configurations may be given, because the pipeline runs one per
    stage and the stages do not all name the same checkpoints. The union is
    fetched, because the job needs all of them and one fetch is enough.
    """
    if args.model_id:
        return tuple((model_id, "named on the command line") for model_id in args.model_id)

    configs = []
    for config_path in args.config or [DEFAULT_CONFIG]:
        path = Path(config_path)
        if not path.is_file():
            print(
                f"WARNING: {path} does not exist; using the built-in model list",
                file=sys.stderr,
            )
            return PIPELINE_MODELS
        configs.append(load_config(path))
    return models_for_configs(configs)


def _report_cache(models: tuple[tuple[str, str], ...]) -> int:
    """Report what is in the local cache, and touch no network at all.

    This is the check a compute node makes, because a compute node cannot
    ask the Hub anything.

    The check is per file rather than per model. A snapshot directory that
    is not empty can still be missing the chat template or the tokenizer, and
    the job would then load the model and fail at the first generated
    caption, which is a much worse place to find out.
    """
    missing = []
    for model_id, role in models:
        complete, absent = verify_model_cache(model_id)
        if complete:
            print(f"  cached    {model_id}  ({role})")
        else:
            print(f"  MISSING   {model_id}  ({role})")
            print(f"            absent: {', '.join(absent)}", file=sys.stderr)
            missing.append(model_id)

    if missing:
        print(
            f"{len(missing)} of {len(models)} models are not in {hub_cache_root()}",
            file=sys.stderr,
        )
        print(MODEL_FETCH_HINT, file=sys.stderr)
        return EXIT_NOT_CACHED
    print(f"all {len(models)} models are in {hub_cache_root()}")
    return 0


def _fetch(models: tuple[tuple[str, str], ...]) -> int:
    """Fetch every model that is not in the cache yet."""
    for model_id, role in models:
        if model_is_cached(model_id):
            print(f"  cached    {model_id}  ({role})")
            continue
        try:
            path = fetch_model(model_id)
        except ModelUnavailable as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return EXIT_UNREACHABLE
        except Exception as error:  # noqa: BLE001 - the reason is printed
            print(f"ERROR: the download of {model_id} failed: {error}", file=sys.stderr)
            return 1
        print(f"  fetched   {model_id}  ({role}) -> {path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        action="append",
        default=None,
        help=(
            "The configuration whose model ids are fetched. May be given more "
            "than once, in which case the union of the model lists is fetched."
        ),
    )
    parser.add_argument(
        "--model-id",
        action="append",
        default=None,
        help=(
            "Fetch this model instead of the ones the configuration names. "
            "May be given more than once."
        ),
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "Only report whether the Hub can be reached from this host. "
            "Nothing is downloaded."
        ),
    )
    parser.add_argument(
        "--cached",
        action="store_true",
        help=(
            "Only report which models are in the local cache. "
            "No network access at all."
        ),
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.check_only:
        reachable, reason = check_hub_reachable()
        print(reason)
        if not reachable:
            print(MODEL_FETCH_HINT, file=sys.stderr)
            return EXIT_UNREACHABLE
        return 0

    models = _models_to_handle(args)

    if args.cached:
        return _report_cache(models)

    status = _fetch(models)
    if status == 0:
        print(f"the weights are in {hub_cache_root()}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
