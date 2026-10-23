#!/usr/bin/env python3
"""Install a folder of downloaded model files into the Hugging Face cache.

The Hub cache is not a folder of model files. It is a directory per
repository, a ``refs`` file naming the revision, and a snapshot directory
named after that revision, and the loader finds a file by resolving ``main``
through the reference file and then looking in the snapshot directory whose
name matches it exactly. The two names have to agree, and the reference file
must not end in a newline, or the load fails with the same error as an empty
cache.

This script does that arrangement, so the files can be moved onto the
cluster by any means at all and then placed where the job will find them.

Give each model a folder of its own. The file names are not unique across
models: four of the checkpoints here have a config.json, and a folder that
holds two of them cannot say which is which.

The folder may also be the cache root itself, which is where a copy onto the
cache lands. In that case the files are moved into the snapshot rather than
linked, only the files this model reads are taken, and the models already in
the cache are not read back in as if they were the download.

Examples:
    python scripts/install_model_cache.py \\
        --model-id google/gemma-4-E2B-it \\
        --source ~/scratch/models/gemma-4-E2B-it

    python scripts/install_model_cache.py \\
        --model-id google/gemma-4-E2B-it \\
        --source ~/scratch/models/gemma-4-E2B-it \\
        --revision 3e22461f65e89153144f8adb70e3b8c2cc9845a7
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.hub import (  # noqa: E402
    cache_exclusions,
    cached_file_names,
    collect_model_files,
    hub_cache_root,
    install_model_cache,
    resolve_install_revision,
    source_is_inside_cache,
    verify_model_cache,
)

logger = logging.getLogger("install_model_cache")

#: Exit status used when the installation did not produce a usable cache.
EXIT_INCOMPLETE = 5

#: How many unexpected file names to name before summarising the rest.
_MAX_NAMES = 12


def _report_source(
    source: Path, model_id: str, *, cache_dir: Path | None = None
) -> tuple[list[str], list[str]]:
    """List what the folder holds, what the model needs, and what it does not.

    The cache directories inside the folder are left out of the count, because
    they are the output of an earlier installation rather than the download,
    and a file inside one of them is not a file that is waiting to be
    installed.

    A file that is already installed counts as present, even when the folder
    no longer holds it. The installer moves the files out of the folder when
    the folder is the cache, so a second run finds nothing to install and
    the cache is complete.
    """
    required = cached_file_names(model_id)
    if not required:
        print(f"no list of required files is known for {model_id}")
        return [], []

    excluded = cache_exclusions(source, model_id, cache_dir=cache_dir)
    in_source = set(collect_model_files(source, exclude=excluded))
    _, absent = verify_model_cache(model_id, cache_root=cache_dir)
    in_cache = set(required) - set(absent)

    present = in_source | in_cache
    missing = [name for name in required if name not in present]
    extra = sorted(in_source - set(required))

    print(f"the files {model_id} needs, against {source}:")
    for name in required:
        mark = "ok     " if name in present else "MISSING"
        print(f"  {mark} {name}")
    return missing, extra


def _name_files(names: list[str]) -> str:
    """A readable list of file names."""
    if len(names) <= _MAX_NAMES:
        return ", ".join(names)
    shown = ", ".join(names[:_MAX_NAMES])
    return f"{shown}, and {len(names) - _MAX_NAMES} more"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-id",
        required=True,
        help="The repository the files came from, for example google/gemma-4-E2B-it.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help=(
            "The folder holding the downloaded files. Give each model a folder "
            "of its own, because the file names are not unique across models. "
            "The cache root itself is accepted too: the files are then moved "
            "into the snapshot, and only the files this model reads are taken."
        ),
    )
    parser.add_argument(
        "--revision",
        default=None,
        help=(
            "The commit the files came from. It is the name of the snapshot "
            "directory, so the one in refs/main and the one on disk have to "
            "be the same. When it is not given, the commit is taken from a "
            "revision.txt in the folder, or from the Hub."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=(
            "The cache to install into. The default is the one the job reads, "
            "which is HUGGINGFACE_HUB_CACHE on the cluster."
        ),
    )
    parser.add_argument(
        "--link-mode",
        choices=("hardlink", "copy", "symlink", "move"),
        default="hardlink",
        help=(
            "How the files are placed. The default links them, so ten "
            "gigabytes of weights are not copied; a link that cannot cross a "
            "filesystem falls back to a copy."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Refuse to finish when a file the model needs is missing.",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.source.is_dir():
        print(f"ERROR: {args.source} is not a directory", file=sys.stderr)
        return 1

    cache_root = args.cache_dir if args.cache_dir else hub_cache_root()
    inside_cache = source_is_inside_cache(args.source, cache_dir=cache_root)

    missing_before, extra = _report_source(
        args.source, args.model_id, cache_dir=cache_root
    )
    if missing_before:
        print(
            f"WARNING: {len(missing_before)} of the files this model needs are "
            f"not in {args.source}: {', '.join(missing_before)}",
            file=sys.stderr,
        )
        if args.strict:
            print("ERROR: the installation is not complete", file=sys.stderr)
            return EXIT_INCOMPLETE

    if extra:
        if inside_cache:
            print(
                f"NOTE: {_name_files(extra)} sit in the cache root and are not "
                f"files this model reads, so they were left where they are. If "
                f"they belong to another model, give that model a folder of its "
                f"own: the file names are not unique across models, and "
                f"config.json is one of the four.",
                file=sys.stderr,
            )
        else:
            print(
                f"NOTE: {_name_files(extra)} are not files this model reads. They "
                f"were installed anyway, because the folder is a download of this "
                f"model.",
                file=sys.stderr,
            )

    chosen, origin = resolve_install_revision(
        args.model_id, args.source, revision=args.revision
    )
    excluded = cache_exclusions(args.source, args.model_id, cache_dir=cache_root)
    before = set(collect_model_files(args.source, exclude=excluded))
    try:
        snapshot = install_model_cache(
            args.model_id,
            args.source,
            revision=chosen,
            cache_dir=args.cache_dir,
            link_mode=args.link_mode,
        )
    except Exception as error:  # noqa: BLE001 - the reason is printed
        print(f"ERROR: the installation failed: {error}", file=sys.stderr)
        return 1

    print(f"installed {args.model_id} as revision {chosen} (from {origin})")
    print(f"  snapshot: {snapshot}")
    if inside_cache:
        after = set(collect_model_files(args.source, exclude=excluded))
        required = set(cached_file_names(args.model_id))
        if (before & required) and not (after & required):
            print(
                f"  the files were moved out of {args.source}, because that folder "
                f"is the cache root. A file sitting loose in the cache root is not "
                f"found by the loader; only the snapshot directory is."
            )
        else:
            print(
                f"  the files were already in place, in {snapshot}. A file sitting "
                f"loose in the cache root is not found by the loader; only the "
                f"snapshot directory is."
            )

    complete, missing = verify_model_cache(args.model_id, cache_root=cache_root)
    if not complete:
        print(
            f"ERROR: the cache is still missing: {', '.join(missing)}",
            file=sys.stderr,
        )
        return EXIT_INCOMPLETE

    print(f"  verified: {len(cached_file_names(args.model_id))} required files are present")
    print(f"the weights are in {cache_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
