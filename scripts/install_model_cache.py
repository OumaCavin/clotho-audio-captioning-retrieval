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
    cached_file_names,
    hub_cache_root,
    install_model_cache,
    resolve_install_revision,
    verify_model_cache,
)

logger = logging.getLogger("install_model_cache")

#: Exit status used when the installation did not produce a usable cache.
EXIT_INCOMPLETE = 5


def _report_source(source: Path, model_id: str) -> list[str]:
    """List what the folder holds and what the model still needs."""
    required = cached_file_names(model_id)
    if not required:
        print(f"no list of required files is known for {model_id}")
        return []

    present = {
        path.relative_to(source).as_posix() for path in source.rglob("*") if path.is_file()
    }
    missing = [name for name in required if name not in present]
    print(f"the files {model_id} needs, against {source}:")
    for name in required:
        mark = "ok     " if name in present else "MISSING"
        print(f"  {mark} {name}")
    return missing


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
        help="The folder holding the downloaded files.",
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

    missing_before = _report_source(args.source, args.model_id)
    if missing_before:
        print(
            f"WARNING: {len(missing_before)} of the files this model needs are "
            f"not in {args.source}: {', '.join(missing_before)}",
            file=sys.stderr,
        )
        if args.strict:
            print("ERROR: the installation is not complete", file=sys.stderr)
            return EXIT_INCOMPLETE

    chosen, origin = resolve_install_revision(
        args.model_id, args.source, revision=args.revision
    )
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

    cache_root = args.cache_dir if args.cache_dir else hub_cache_root()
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
