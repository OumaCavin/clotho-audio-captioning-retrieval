#!/usr/bin/env python3
"""Categorise the retrieval failures of one caption set.

A recall number says how well the system did. It does not say why, and the
remedies differ per cause: a too-generic caption needs a better captioner, a
lexical mismatch needs a re-ranker, and a gallery-confusion failure needs
acoustic detail no caption can supply. This script assigns every query outside
the top K to one named category and writes worked examples so each claim in the
report can be checked against a concrete query.

The categories are computed from measurable signals (term overlap, caption
specificity, score margins, the BM25 rank) rather than by reading captions by
hand, so the whole analysis is reproducible.

Examples:
    python scripts/run_failure_analysis.py --condition zero_shot
    python scripts/run_failure_analysis.py --condition fine_tuned --threshold 5
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.analysis.failures import FailureCategory  # noqa: E402
from clotho_retrieval.captioning.generate import CaptionRun  # noqa: E402
from clotho_retrieval.config import load_config  # noqa: E402
from clotho_retrieval.pipeline import ExperimentPipeline  # noqa: E402

logger = logging.getLogger("run_failure_analysis")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--condition",
        default="zero_shot",
        choices=["zero_shot", "fine_tuned"],
    )
    parser.add_argument(
        "--captions",
        type=Path,
        default=None,
        help="Caption file to analyse. Defaults to the configured one.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=10,
        help="Rank above which a query counts as a failure.",
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=3,
        help="Worked examples printed per category.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    config = load_config(args.config)
    pipeline = ExperimentPipeline(config)

    caption_file = args.captions or pipeline.caption_path(args.condition)
    if not caption_file.exists():
        raise SystemExit(
            f"No caption file at {caption_file}. Run scripts/run_captioning.py "
            f"--condition {args.condition} first."
        )

    logger.info("Running retrieval for %s from %s", args.condition, caption_file)
    _, evaluations = pipeline.retrieve(caption_file, condition=args.condition)

    captions = {
        record.file_name: record.caption for record in CaptionRun.load(caption_file).captions
    }
    logger.info("Categorising failures beyond rank %d", args.threshold)
    report_path = pipeline.analyse_failures(
        evaluations,
        captions,
        system=f"gemma4_e2b_{args.condition}_dense",
        failure_threshold=args.threshold,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    n_queries = report["n_queries"]
    n_failures = report["n_failures"]

    print(f"\nFailure report written to {report_path}")
    print(
        f"\n### Retrieval failures beyond rank {report['failure_threshold']} "
        f"({args.condition})"
    )
    print(
        f"\n{n_failures:,} of {n_queries:,} queries "
        f"({n_failures / max(n_queries, 1):.1%}) fall outside the top "
        f"{report['failure_threshold']}."
    )
    print("\n| Category | Count | Share of failures | Mean rank |")
    print("|---|---:|---:|---:|")
    for category, count in sorted(
        report["category_counts"].items(), key=lambda kv: -kv[1]
    ):
        share = report["category_shares"].get(category, 0.0)
        mean_rank = report["mean_rank_by_category"].get(category, float("nan"))
        print(f"| `{category}` | {count:,} | {share:.1%} | {mean_rank:.1f} |")

    print(f"\nMean score margin, failures:   {report['mean_margin_failures']:+.4f}")
    print(f"Mean score margin, successes: {report['mean_margin_successes']:+.4f}")
    print(
        "Failures a lexical baseline would have fixed: "
        f"{report['lexical_rescue_rate']:.1%}"
    )

    # Each category carries its own remedy, so the remedy is printed next to
    # the count: the point of the analysis is to say what to change, not only
    # what broke.
    print("\n### What to change, per category")
    for category, count in sorted(
        report["category_counts"].items(), key=lambda kv: -kv[1]
    ):
        member = FailureCategory(category)
        print(f"\n**`{category}`** ({count:,} failures)")
        print(f"  {member.description}")
        print(f"  Remedy: {member.remedy}")

        shown = [e for e in report["examples"] if e["category"] == category]
        for example in shown[: args.examples]:
            print(f"  - query ({example['query_clip']}): {example['query_text']}")
            print(f"    generated caption: {example['target_caption']}")
            print(
                f"    returned instead: {example['top_predicted_clip']} "
                f"- {example['top_predicted_caption']}"
            )
            if example["shared_terms"]:
                print(f"    shared terms: {', '.join(example['shared_terms'])}")
            if example["missing_terms"]:
                print(f"    missing terms: {', '.join(example['missing_terms'])}")

    # This script re-runs retrieval to recover the query embeddings the failure
    # categories are computed from, and that retrieval is a separate bill from
    # the one run_retrieval_eval.py measured. Naming the file keeps the two
    # reports side by side instead of one silently replacing the other.
    cost_path = pipeline.write_cost_report(
        extra={"failure_report": str(report_path)},
        name="compute_cost_failure_analysis.json",
    )
    print(f"\nCost report written to {cost_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
