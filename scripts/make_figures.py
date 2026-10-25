#!/usr/bin/env python3
"""Render the report figures from the JSON artefacts the pipeline writes.

Every figure is built from a file on disk, never from an in-memory run, so
the figures can be regenerated without repeating any GPU work and a reviewer
can check each panel against the JSON it came from. Missing inputs are
skipped with a warning rather than raising, because the captions, retrieval
and failure artefacts are produced by separate stages and a partial run is
normal while iterating.

Two things are written for every figure:

* the picture, as ``<figure>.png``;
* the numbers it was drawn from, as ``data/<figure>.json``.

The second is the point. A figure that cannot be checked against its own
numbers is a claim rather than a result, and the reader of a report should
not have to re-run the pipeline to find out what a panel means.

A third file, ``eda_report.json``, is the manifest: which figures exist,
which dataset backs each one, which artefacts were found, and which of the
candidate figures were considered and not produced, with the reason.

Figures produced:
    retrieval_comparison.png    Recall at k, every system, with published refs
    condition_gap.png           Zero-shot versus fine-tuned, with paired intervals
    failure_modes.png           Failure categories as a share of all failures
    score_distribution.png      How far the top-scoring clip beat the correct one
    caption_examples.png        Caption length and specificity, per condition
    caption_metrics.png         Captioning scores, zero-shot against fine-tuned
    training_history.png        Training loss, evaluation loss, learning rate
    rank_distribution.png       Where the ranks sit, and recall against k
    bootstrap_distributions.png The replicates behind the confidence intervals
    caption_quality_vs_rank.png Caption quality against the rank it earns
    failure_rank_matrix.png     Which failure mode sits at which depth
    compute_cost.png            Time and memory per stage

Examples:
    python scripts/make_figures.py --results results/zeroshot
    python scripts/make_figures.py --results results --out figures
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.analysis.artefacts import (  # noqa: E402
    KNOWN_SPLITS,
    Artefacts,
    collect_artefacts,
    condition_of,
    condition_of_system,
    per_clip_caption_metrics,
    per_clip_ranks,
    ranks_by_condition,
    ranks_by_system,
    read_json,
)
from clotho_retrieval.analysis.figures import (  # noqa: E402
    build_figures,
    build_manifest,
)

logger = logging.getLogger("make_figures")

#: The names this script has always exposed. The artefact search now lives in
#: the package, so that the report and the figures read the same files, and
#: these keep the surface the figures and their tests have always used. A
#: name that is not listed here is an implementation detail of this script.
__all__ = [
    "Artefacts",
    "KNOWN_SPLITS",
    "build_figures",
    "build_manifest",
    "collect_artefacts",
    "condition_of",
    "condition_of_system",
    "main",
    "per_clip_caption_metrics",
    "per_clip_ranks",
    "ranks_by_condition",
    "ranks_by_system",
    "read_json",
]

#: Where the training artefacts land, relative to the repository root.
DEFAULT_TRAINING_DIRS = ("runs/gemma4-e2b-lora",)

#: The names the figure code has always used. The artefact search now lives in
#: the package, so that the report and the figures read the same files, and
#: these two keep the names the figures and their tests have always used.
_load = read_json
_condition_of = condition_of


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        nargs="+",
        default=[Path("results")],
        help="Result directories to search for artefacts.",
    )
    parser.add_argument(
        "--training",
        type=Path,
        nargs="*",
        default=[Path(directory) for directory in DEFAULT_TRAINING_DIRS],
        help="Directories holding the training artefacts.",
    )
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    artefacts = collect_artefacts(args.results, args.training)
    logger.info(
        "Found summary=%s captions=%d caption metrics=%d failures=%d "
        "retrieval runs=%d cost reports=%d training=%s",
        artefacts.summary is not None,
        len(artefacts.caption_payloads),
        len(artefacts.caption_metrics),
        len(artefacts.failure_reports),
        len(artefacts.retrieval_runs),
        len(artefacts.cost_reports),
        artefacts.training_history is not None,
    )

    written = build_figures(artefacts, args.out)
    manifest = build_manifest(artefacts, written)
    (args.out / "eda_report.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    if not written:
        print(
            "\nNo figures written. Expected at least one of:\n"
            "  <results>/retrieval_summary.json\n"
            "  <results>/failures_*.json\n"
            "  <results>/captions_*.json\n"
            "  <results>/caption_metrics_*.json\n"
            "  <results>/compute_cost*.json\n"
            "  <training>/training_history.json\n"
            "  <training>/training_outcome.json"
        )
        return 1
    print(f"\nWrote {len(written)} figure(s) to {args.out}:")
    for name in written:
        print(f"  {args.out / name}")
    print(f"  {args.out / 'eda_report.json'} (manifest)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
