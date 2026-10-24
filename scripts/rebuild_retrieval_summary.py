#!/usr/bin/env python3
"""Rebuild the retrieval summary from the saved per-condition evaluations.

The summary is derived data. What the retrieval evaluation produces is the
per-query rank of every query under every system, and those ranks are saved
next to the systems they belong to. Everything else in the summary -- the
intervals, the replicate histograms, the paired zero-shot versus fine-tuned
contrast -- is a function of those ranks and the clip each query came from.

So the summary can be rebuilt without repeating the retrieval. That needs no
encoder, no audio and no GPU, only the saved artefacts and the same bootstrap
settings. It matters because the retrieval is the expensive part and the
summary is what the figures and the report read, and a summary written by an
older version of the code stays wrong until something rewrites it.

Examples:
    python scripts/rebuild_retrieval_summary.py
    python scripts/rebuild_retrieval_summary.py --conditions zero_shot
    python scripts/rebuild_retrieval_summary.py --system bm25
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.analysis.summary import (  # noqa: E402
    ConditionArtefacts,
    comparison_rows,
    load_artefact,
    rebuild_summary,
    summary_rows,
)
from clotho_retrieval.config import load_config  # noqa: E402

logger = logging.getLogger("rebuild_retrieval_summary")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["zero_shot", "fine_tuned"],
        choices=["zero_shot", "fine_tuned"],
        help=(
            "Conditions to rebuild. Passing both also rebuilds the paired "
            "zero-shot versus fine-tuned comparison."
        ),
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results"),
        help="The directory holding the per-condition retrieval evaluations.",
    )
    parser.add_argument(
        "--split",
        default=None,
        help=(
            "The split the evaluations were run on. Defaults to the gallery "
            "split in the config."
        ),
    )
    parser.add_argument(
        "--system",
        default="dense",
        choices=["dense", "bm25"],
        help="Which retrieval system to bootstrap and compare.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Where to write the summary. Defaults to the results directory.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    config = load_config(args.config)
    stats = config.stats
    split = args.split or config.retrieval.gallery_split
    out = args.out or (args.results / "retrieval_summary.json")

    # The caption file each condition was evaluated with is not in the
    # artefact, so it is carried over from the summary that is being replaced.
    # Carrying it over keeps the record of what was evaluated, which is worth
    # more than a blank field.
    caption_files: dict[str, str | None] = {}
    if out.exists():
        try:
            previous = json.loads(out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("%s is not readable JSON, so it is replaced.", out)
            previous = {}
        for condition, block in (previous.get("conditions") or {}).items():
            caption_files[condition] = block.get("caption_file")

    artefacts: list[ConditionArtefacts] = []
    for condition in args.conditions:
        path = args.results / f"retrieval_{condition}_{split}.json"
        if not path.exists():
            logger.error("No retrieval evaluation at %s.", path)
            return 1
        artefact = load_artefact(path, condition)
        artefact.caption_file = caption_files.get(condition)
        artefacts.append(artefact)

    summary = rebuild_summary(
        artefacts,
        system=args.system,
        recall_at=config.retrieval.recall_at,
        map_at=config.retrieval.map_at,
        n_resamples=stats.bootstrap_samples,
        confidence_level=stats.confidence_level,
        seed=stats.seed,
        unit=stats.unit_of_resampling,
        protocol=split,
        split=split,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nRetrieval summary rebuilt at {out}")
    level = stats.confidence_level
    print(f"\n### Retrieval scores with {level:.0%} confidence intervals")
    for line in summary_rows(summary):
        print(line)

    if "comparison" in summary:
        label_a, label_b = args.conditions
        print(f"\n### Paired difference ({label_a} minus {label_b})")
        for line in comparison_rows(summary):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
