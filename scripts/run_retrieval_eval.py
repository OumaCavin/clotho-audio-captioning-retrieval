#!/usr/bin/env python3
"""Evaluate caption sets against the Clotho gallery, with confidence intervals.

This is the stage that produces the numbers the report quotes. For every
condition it evaluates four systems: the human-caption oracle (the ceiling),
dense retrieval over generated captions, BM25 over the same captions, and
optionally a dedicated audio-text model. Each metric gets a percentile
bootstrap interval, and when two conditions are present their difference gets a
*paired* bootstrap interval over clips.

The pairing matters and is easy to get wrong. Clotho gives five captions per
clip, so the 5,225 queries of a 1,045-clip split are not independent draws. The
bootstrap therefore resamples whole clips and moves all five of a clip's
queries together; resampling queries individually produces intervals roughly
twice as narrow as the data supports. For the same reason the zero-shot versus
fine-tuned comparison is paired on clips rather than reported as two
independent intervals.

Examples:
    python scripts/run_retrieval_eval.py --conditions zero_shot
    python scripts/run_retrieval_eval.py --conditions zero_shot fine_tuned
    python scripts/run_retrieval_eval.py --conditions fine_tuned --with-clap
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.analysis.summary import (  # noqa: E402
    ConditionArtefacts,
    comparison_rows,
    rebuild_summary,
    summary_rows,
)
from clotho_retrieval.config import load_config  # noqa: E402
from clotho_retrieval.pipeline import ExperimentPipeline  # noqa: E402

logger = logging.getLogger("run_retrieval_eval")


def _payload(evaluations: dict[str, Any]) -> dict[str, Any]:
    """The saved-artefact shape, built from evaluations still in memory.

    The summary is built from the same payload the artefact file holds, so
    the summary the evaluation writes and the summary rebuilt from the file
    on disk are the same summary rather than two that look alike.
    """
    return {
        "rows": [e.metrics.summary_row() for e in evaluations.values()],
        "ranks": {
            e.system: [int(r) for r in np.asarray(e.ranks).tolist()]
            for e in evaluations.values()
            if np.asarray(e.ranks).size
        },
        "query_clip_ids": {
            e.system: list(e.query_clip_ids)
            for e in evaluations.values()
            if e.query_clip_ids
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["zero_shot"],
        choices=["zero_shot", "fine_tuned"],
        help=(
            "Conditions to evaluate. Passing both also produces the paired "
            "zero-shot versus fine-tuned comparison."
        ),
    )
    parser.add_argument(
        "--captions",
        type=Path,
        nargs="*",
        default=[],
        help=(
            "Caption files to use instead of the ones in the config output "
            "directory, in the same order as --conditions."
        ),
    )
    parser.add_argument(
        "--system",
        default="dense",
        choices=["dense", "bm25"],
        help="Which caption-based system to bootstrap and compare.",
    )
    parser.add_argument(
        "--no-oracle",
        action="store_true",
        help="Skip the human-caption ceiling.",
    )
    parser.add_argument(
        "--with-clap",
        action="store_true",
        help="Also evaluate a dedicated audio-text model as a reference point.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Where to write the JSON summary. Defaults to the output directory.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    config = load_config(args.config)
    pipeline = ExperimentPipeline(config)
    stats = config.stats

    caption_files: list[Path] = []
    for index, condition in enumerate(args.conditions):
        if index < len(args.captions):
            caption_files.append(args.captions[index])
        else:
            caption_files.append(pipeline.caption_path(condition))
    missing = [p for p in caption_files if not p.exists()]
    if missing:
        raise SystemExit(
            "Missing caption files:\n  "
            + "\n  ".join(str(p) for p in missing)
            + "\nRun scripts/run_captioning.py for each condition first."
        )

    artefacts: list[ConditionArtefacts] = []
    for index, (condition, caption_file) in enumerate(
        zip(args.conditions, caption_files, strict=False)
    ):
        logger.info("Evaluating condition %s from %s", condition, caption_file)

        # The dedicated audio-text reference does not depend on the condition:
        # it reads the waveform and never sees a caption, so the same number
        # would come out of every arm. It is measured once, on the first
        # condition, and the cost is paid once. Measuring it per condition
        # would encode the whole gallery once per arm and bill the stage
        # once per arm for the same result.
        include_clap = args.with_clap and index == 0
        if args.with_clap and not include_clap:
            logger.info(
                "Skipping the dedicated audio-text model for %s: it does not "
                "depend on the condition and was measured once already",
                condition,
            )

        path, evaluations = pipeline.retrieve(
            caption_file,
            condition=condition,
            include_oracle=not args.no_oracle,
            include_bm25=True,
            include_clap=include_clap,
        )
        logger.info("Retrieval results written to %s", path)

        system_name = f"gemma4_e2b_{condition}_{args.system}"
        if system_name not in evaluations:
            raise SystemExit(
                f"Condition {condition} produced systems "
                f"{sorted(evaluations)}; expected {system_name!r}."
            )

        artefacts.append(
            ConditionArtefacts(
                condition=condition,
                retrieval_file=path,
                payload=_payload(evaluations),
                caption_file=str(caption_file),
            )
        )

    summary = rebuild_summary(
        artefacts,
        system=args.system,
        recall_at=config.retrieval.recall_at,
        map_at=config.retrieval.map_at,
        n_resamples=stats.bootstrap_samples,
        confidence_level=stats.confidence_level,
        seed=stats.seed,
        unit=stats.unit_of_resampling,
        protocol=config.retrieval.gallery_split,
        split=config.retrieval.gallery_split,
    )

    out = args.out or (pipeline.output_dir / "retrieval_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nRetrieval summary written to {out}")
    level = stats.confidence_level
    print(f"\n### Retrieval scores with {level:.0%} confidence intervals")
    for line in summary_rows(summary):
        print(line)

    if "comparison" in summary:
        label_a, label_b = args.conditions
        print(f"\n### Paired difference ({label_a} minus {label_b})")
        for line in comparison_rows(summary):
            print(line)

    cost_path = pipeline.write_cost_report(extra={"retrieval_summary": str(out)})
    print(f"\nCost report written to {cost_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
