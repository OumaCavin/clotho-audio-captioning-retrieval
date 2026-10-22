#!/usr/bin/env python3
"""Fetch Clotho v2.1 from Zenodo and verify every archive.

Clotho is open access: there is no account, licence click-through or embargo,
and Zenodo honours HTTP Range requests, so an interrupted 7 GiB transfer
resumes instead of restarting.

Examples:
    python scripts/download_clotho.py                      # everything
    python scripts/download_clotho.py --splits evaluation   # one split
    python scripts/download_clotho.py --metadata-only      # just the CSVs
    python scripts/download_clotho.py --check-only         # can this host reach Zenodo?
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.constants import CLOTHO_SPLITS  # noqa: E402
from clotho_retrieval.data.clotho import dataset_statistics  # noqa: E402
from clotho_retrieval.data.download import (  # noqa: E402
    DATASET_FETCH_HINT,
    DatasetUnreachable,
    check_zenodo_reachable,
    download_clotho,
)

logger = logging.getLogger("download_clotho")

#: Exit status used when the host cannot reach Zenodo. It is distinct from 1
#: so that a shell script can tell "the network is the problem" from "the
#: download ran and something else went wrong".
EXIT_UNREACHABLE = 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/clotho"))
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(CLOTHO_SPLITS),
        choices=list(CLOTHO_SPLITS),
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Fetch only the caption and metadata CSVs (a few megabytes).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "Only report whether Zenodo can be reached from this host. "
            "Nothing is downloaded."
        ),
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Keep the 7z archives without unpacking the WAV files.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip the MD5 check. Not recommended.",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.check_only:
        reachable, reason = check_zenodo_reachable()
        print(reason)
        if not reachable:
            print(DATASET_FETCH_HINT, file=sys.stderr)
            return EXIT_UNREACHABLE
        return 0

    try:
        report = download_clotho(
            args.root,
            splits=tuple(args.splits),
            include_audio=not args.metadata_only,
            include_metadata=True,
            extract_audio=not args.no_extract,
            verify=not args.no_verify,
        )
    except DatasetUnreachable as error:
        # The traceback underneath this one is a urllib3 DNS failure that
        # names neither the host nor the remedy. The message says both.
        print(f"ERROR: {error}", file=sys.stderr)
        print(DATASET_FETCH_HINT, file=sys.stderr)
        return EXIT_UNREACHABLE
    print(report.summary())

    # A split whose captions do not parse is unusable, and finding that out
    # here is far cheaper than finding it out three stages later.
    #
    # dataset_statistics takes the data ROOT and the splits to describe, and
    # returns the per-split detail nested under "splits". It is called once for
    # every split rather than once per split, so each CSV is read exactly once.
    if not args.metadata_only:
        stats = dataset_statistics(args.root, tuple(args.splits))
        for split in args.splits:
            detail = stats["splits"][split]
            mean = detail["duration_mean_s"]
            mean_text = f"{mean:.1f} s" if mean is not None else "unknown"
            clips = f"{detail['n_files']:5d} clips"
            if not detail["size_matches_release"]:
                clips += f" (the release has {detail['expected_n_files']})"
            print(
                f"{split:12s} {clips}, "
                f"{detail['n_captions']:6d} captions, "
                f"mean {mean_text}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
