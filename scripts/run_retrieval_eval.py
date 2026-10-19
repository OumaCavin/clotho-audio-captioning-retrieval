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
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.config import load_config  # noqa: E402
from clotho_retrieval.metrics.stats import (  # noqa: E402
    bootstrap_ci,
    cohen_dz,
    compare_metric_table,
    significance_of_difference,
)
from clotho_retrieval.pipeline import ExperimentPipeline  # noqa: E402

logger = logging.getLogger("run_retrieval_eval")

#: Metrics bootstrapped per condition, in report order. The names match the
#: column headers used in the results table.
METRIC_NAMES = ("R@1", "R@5", "R@10", "mAP@10", "MRR")


def per_query_scores(
    ranks: np.ndarray, recall_at: Sequence[int], map_at: Sequence[int]
) -> dict[str, np.ndarray]:
    """Expand 1-based ranks into one score vector per reported metric.

    Each metric has to be bootstrapped from the same per-query quantity that
    produced the point estimate, otherwise the interval describes a different
    statistic than the headline number. With one relevant item per query,
    mAP@10 is ``1/rank`` where the rank is within 10 and 0 elsewhere, which is
    why mAP@10 and R@10 are not interchangeable.
    """
    ranks = np.asarray(ranks, dtype=float)
    scores: dict[str, np.ndarray] = {}
    for k in sorted(set(recall_at) | set(map_at)):
        if k in recall_at:
            scores[f"R@{k}"] = (ranks <= k).astype(float)
        if k in map_at:
            scores[f"mAP@{k}"] = np.where(ranks <= k, 1.0 / ranks, 0.0)
    scores["MRR"] = 1.0 / ranks
    return scores


def bootstrap_all(
    scores: dict[str, np.ndarray],
    groups: Sequence[str],
    *,
    n_resamples: int,
    confidence_level: float,
    seed: int,
    label: str,
) -> dict[str, dict[str, Any]]:
    """Bootstrap every metric for one system, keyed by metric then condition."""
    out: dict[str, dict[str, Any]] = {}
    for metric, values in scores.items():
        result = bootstrap_ci(
            values,
            name=f"{label}:{metric}",
            groups=groups,
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            seed=seed,
        )
        out[metric] = {label: result.to_dict()}
    return out


def compare_pair(
    scores_a: dict[str, np.ndarray],
    scores_b: dict[str, np.ndarray],
    groups: Sequence[str],
    *,
    label_a: str,
    label_b: str,
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, Any]:
    """Paired comparison of two conditions across every shared metric."""
    table = compare_metric_table(
        scores_a,
        scores_b,
        groups,
        label_a=label_a,
        label_b=label_b,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )
    payload: dict[str, Any] = {}
    for metric, results in table.items():
        delta_key = f"delta_{label_a}_minus_{label_b}"
        delta = results[delta_key]
        payload[metric] = {
            "per_condition": {k: v.to_dict() for k, v in results.items()},
            "cohen_dz": cohen_dz(scores_a[metric], scores_b[metric]),
            "verdict": significance_of_difference(delta),
        }
    return payload


def format_ci(result: dict[str, Any]) -> str:
    """One cell of the results table: estimate with a bracketed interval."""
    return (
        f"{result['estimate']:.4f} "
        f"[{result['ci_low']:.4f}, {result['ci_high']:.4f}]"
    )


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

    summary: dict[str, Any] = {
        "protocol": config.retrieval.gallery_split,
        "split": config.retrieval.gallery_split,
        "recall_at": list(config.retrieval.recall_at),
        "map_at": list(config.retrieval.map_at),
        "bootstrap": {
            "n_resamples": stats.bootstrap_samples,
            "confidence_level": stats.confidence_level,
            "unit_of_resampling": stats.unit_of_resampling,
            "seed": stats.seed,
        },
        "conditions": {},
    }

    per_condition_scores: dict[str, dict[str, np.ndarray]] = {}
    query_groups: dict[str, list[str]] = {}

    for condition, caption_file in zip(args.conditions, caption_files, strict=False):
        logger.info("Evaluating condition %s from %s", condition, caption_file)
        path, evaluations = pipeline.retrieve(
            caption_file,
            condition=condition,
            include_oracle=not args.no_oracle,
            include_bm25=True,
            include_clap=args.with_clap,
        )
        logger.info("Retrieval results written to %s", path)

        system_name = f"gemma4_e2b_{condition}_{args.system}"
        if system_name not in evaluations:
            raise SystemExit(
                f"Condition {condition} produced systems "
                f"{sorted(evaluations)}; expected {system_name!r}."
            )
        evaluation = evaluations[system_name]

        scores = per_query_scores(
            evaluation.ranks, config.retrieval.recall_at, config.retrieval.map_at
        )
        per_condition_scores[condition] = scores
        query_groups[condition] = list(evaluation.query_clip_ids)

        summary["conditions"][condition] = {
            "caption_file": str(caption_file),
            "retrieval_file": str(path),
            "systems": [e.metrics.summary_row() for e in evaluations.values()],
            "intervals": bootstrap_all(
                scores,
                evaluation.query_clip_ids,
                n_resamples=stats.bootstrap_samples,
                confidence_level=stats.confidence_level,
                seed=stats.seed,
                label=condition,
            ),
        }

    # Only a comparison between two conditions is meaningful, so the paired
    # block is emitted exactly when the caller asked for both arms.
    if len(args.conditions) == 2:
        label_a, label_b = args.conditions
        logger.info("Paired bootstrap: %s minus %s", label_a, label_b)
        summary["comparison"] = {
            "system": args.system,
            "design": "paired percentile bootstrap over clips",
            "metrics": compare_pair(
                per_condition_scores[label_a],
                per_condition_scores[label_b],
                query_groups[label_a],
                label_a=label_a,
                label_b=label_b,
                n_resamples=stats.bootstrap_samples,
                confidence_level=stats.confidence_level,
                seed=stats.seed,
            ),
        }

    out = args.out or (pipeline.output_dir / "retrieval_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nRetrieval summary written to {out}")
    level = stats.confidence_level
    print(f"\n### Retrieval scores with {level:.0%} confidence intervals")
    print("| Condition | Metric | Score [CI] |")
    print("|---|---|---:|")
    for condition, block in summary["conditions"].items():
        for metric, per_label in block["intervals"].items():
            if metric in METRIC_NAMES:
                print(f"| {condition} | {metric} | {format_ci(per_label[condition])} |")

    if "comparison" in summary:
        label_a, label_b = args.conditions
        delta_key = f"delta_{label_a}_minus_{label_b}"
        print(f"\n### Paired difference ({label_a} minus {label_b})")
        print("| Metric | Difference [95% CI] | Cohen's dz | Verdict |")
        print("|---|---:|---:|---|")
        for metric, entry in summary["comparison"]["metrics"].items():
            if metric not in METRIC_NAMES:
                continue
            delta = entry["per_condition"][delta_key]
            print(
                f"| {metric} | {format_ci(delta)} | {entry['cohen_dz']:.3f} | "
                f"{entry['verdict']} |"
            )

    cost_path = pipeline.write_cost_report(extra={"retrieval_summary": str(out)})
    print(f"\nCost report written to {cost_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
