#!/usr/bin/env python3
"""Render the report figures from the JSON artefacts the pipeline writes.

Every figure is built from a file on disk, never from an in-memory run, so the
figures can be regenerated without repeating any GPU work and a reviewer can
check each panel against the JSON it came from. Missing inputs are skipped with
a warning rather than raising, because the captions, retrieval and failure
artefacts are produced by separate stages and a partial run is normal while
iterating.

Figures produced:
    retrieval_comparison.png    Recall at k, every system, with published refs
    condition_gap.png           Zero-shot versus fine-tuned, with paired intervals
    failure_modes.png           Failure categories as a share of all failures
    caption_examples.png        Caption length and specificity, per condition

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
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.constants import (  # noqa: E402
    PUBLISHED_REFERENCE_R_AT_1,
    PUBLISHED_REFERENCE_R_AT_5,
    PUBLISHED_REFERENCE_R_AT_10,
)

logger = logging.getLogger("make_figures")

#: Colour-blind-safe categorical palette (Okabe-Ito), used for every series so
#: the figures stay readable in greyscale and under red-green colour deficiency.
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")

#: Metrics shown in the condition comparison, in report order.
REPORT_METRICS = ("R@1", "R@5", "R@10", "mAP@10")


def setup_plotting():
    """Configure matplotlib for headless rendering and return ``pyplot``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
        }
    )
    return plt


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        logger.warning("Not found, skipping: %s", path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _systems_with_recall(payload: dict[str, Any], ks: tuple[int, ...]) -> list[dict]:
    """Systems carrying a recall value for every requested k."""
    systems = payload.get("systems") or payload.get("rows") or []
    return [s for s in systems if all(s.get(f"R@{k}") is not None for k in ks)]


def figure_retrieval_comparison(payload: dict[str, Any], out: Path) -> bool:
    """Recall at k for every evaluated system, against the published reference.

    The published CLAP+HTS-AT numbers are drawn as a dashed reference rather
    than as a series, because they come from the literature under Protocol B
    and are there to orient the reader, not to be reproduced by this pipeline.
    """
    plt = setup_plotting()
    ks = (1, 5, 10)
    systems = _systems_with_recall(payload, ks)
    if not systems:
        logger.warning("No systems with recall values in the retrieval payload.")
        return False

    reference = [
        PUBLISHED_REFERENCE_R_AT_1,
        PUBLISHED_REFERENCE_R_AT_5,
        PUBLISHED_REFERENCE_R_AT_10,
    ]

    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    positions = list(range(len(ks)))
    width = 0.8 / len(systems)

    for index, system in enumerate(systems):
        colour = PALETTE[index % len(PALETTE)]
        values = [system[f"R@{k}"] for k in ks]
        axes[0].plot(ks, values, marker="o", color=colour, label=system["system"])
        axes[1].bar(
            [p + (index - (len(systems) - 1) / 2) * width for p in positions],
            values,
            width=width * 0.92,
            color=colour,
            label=system["system"],
        )

    axes[0].plot(
        ks, reference, marker="s", linestyle="--", color="black", linewidth=1.2,
        label="published CLAP+HTS-AT (Protocol B)",
    )
    axes[0].set_xticks(ks)
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Recall")
    axes[0].set_title("Recall at k")
    axes[0].legend(fontsize=6.5, frameon=False)

    axes[1].set_xticks(positions)
    axes[1].set_xticklabels([f"R@{k}" for k in ks])
    axes[1].set_ylabel("Recall")
    axes[1].set_title("Recall by system")
    axes[1].legend(fontsize=6.5, frameon=False)

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return True


def figure_condition_gap(payload: dict[str, Any], out: Path) -> bool:
    """Paired zero-shot versus fine-tuned differences with bootstrap intervals."""
    plt = setup_plotting()
    comparison = payload.get("comparison")
    if not comparison:
        logger.warning("No paired comparison in the retrieval summary.")
        return False

    available = comparison["metrics"]
    # The delta key is built from the caller's two labels, so recover them
    # from the payload rather than assuming an order.
    sample = available[next(iter(available))]["per_condition"]
    labels = [key for key in sample if key.startswith("delta_")]
    if not labels:
        logger.warning("Paired comparison has no delta entry.")
        return False
    delta_key = labels[0]
    label_a, label_b = delta_key[len("delta_") :].split("_minus_", 1)

    names, estimates, lows, highs = [], [], [], []
    for metric in REPORT_METRICS:
        entry = available.get(metric, {}).get("per_condition", {})
        result = entry.get(delta_key)
        if not result:
            continue
        names.append(metric)
        estimates.append(result["estimate"])
        lows.append(result["estimate"] - result["ci_low"])
        highs.append(result["ci_high"] - result["estimate"])

    if not names:
        logger.warning("Paired comparison has none of the expected metrics.")
        return False

    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    positions = list(range(len(names)))

    # Blue where the interval straddles zero, green above, orange below. The
    # colour therefore answers "is this distinguishable?" without the reader
    # having to inspect the error bar.
    colours = [
        PALETTE[0] if lo <= 0.0 <= hi else (PALETTE[2] if hi > 0 else PALETTE[1])
        for lo, hi in zip(lows, highs, strict=False)
    ]
    axes[0].bar(positions, estimates, color=colours, alpha=0.85)
    axes[0].errorbar(
        positions,
        estimates,
        yerr=[np.asarray(lows), np.asarray(highs)],
        fmt="none",
        ecolor="black",
        elinewidth=1.1,
        capsize=4,
    )
    axes[0].axhline(0.0, color="black", linewidth=1.0)
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(names)
    axes[0].set_title(f"{label_a.replace('_', ' ')} minus {label_b.replace('_', ' ')}")
    axes[0].set_ylabel("Difference in score")

    # Absolute levels beside the gap, so the difference can be read against the
    # scale of the metric rather than on its own near zero.
    half = 0.2
    for index, label in enumerate((label_a, label_b)):
        levels = [
            available[metric]["per_condition"].get(label, {}).get("estimate", np.nan)
            for metric in names
        ]
        axes[1].bar(
            [p + (index - 0.5) * half * 2 for p in positions],
            levels,
            width=half * 1.6,
            color=PALETTE[index],
            alpha=0.85,
            label=label.replace("_", " "),
        )
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Absolute levels")
    axes[1].legend(frameon=False, fontsize=8)

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return True


def figure_failure_modes(report: dict[str, Any], out: Path) -> bool:
    """Failure categories, both as counts and as a share of all failures."""
    plt = setup_plotting()
    counts = report.get("category_counts") or {}
    if not counts:
        logger.warning("Failure report has no categories.")
        return False

    ordered = sorted(counts.items(), key=lambda kv: -kv[1])
    names = [name.replace("_", "\n") for name, _ in ordered]
    values = [count for _, count in ordered]
    total = sum(values)
    positions = list(range(len(names)))

    figure, axes = plt.subplots(
        1, 2, figsize=(10.0, 0.5 * len(names) + 2.0), sharey=True
    )

    axes[0].barh(positions, values, color=PALETTE[0], alpha=0.85)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(names, fontsize=7.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Queries")
    axes[0].set_title(f"Failure modes (n = {total:,})")

    shares = [v / total for v in values]
    axes[1].barh(positions, shares, color=PALETTE[1], alpha=0.85)
    for position, share in zip(positions, shares, strict=False):
        axes[1].text(share, position, f" {share:.1%}", va="center", fontsize=7.5)
    axes[1].set_xlabel("Share of failures")
    axes[1].set_title("Where the failures go")

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return True


def figure_caption_examples(payloads: dict[str, dict[str, Any]], out: Path) -> bool:
    """Caption length and vocabulary specificity for each condition."""
    from clotho_retrieval.analysis.failures import caption_specificity

    plt = setup_plotting()
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))

    drawn = False
    for index, (condition, payload) in enumerate(payloads.items()):
        records = payload.get("captions") or []
        if not records:
            continue
        lengths = [len(str(r["caption"]).split()) for r in records]
        specificity = [caption_specificity(str(r["caption"])) for r in records]
        colour = PALETTE[index % len(PALETTE)]
        axes[0].hist(lengths, bins=30, alpha=0.55, color=colour, label=condition)
        axes[1].hist(specificity, bins=30, alpha=0.55, color=colour, label=condition)
        drawn = True

    if not drawn:
        logger.warning("No caption payloads with caption text.")
        plt.close(figure)
        return False

    axes[0].set_xlabel("Caption length (words)")
    axes[0].set_ylabel("Clips")
    axes[0].set_title("How much did the captioner say?")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].set_xlabel("Caption specificity")
    axes[1].set_ylabel("Clips")
    axes[1].set_title("How much of it was discriminative?")
    axes[1].legend(frameon=False, fontsize=8)

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return True


def collect_artefacts(directories: list[Path]) -> tuple[Any, dict, Any]:
    """Gather the artefacts from one or more result directories."""
    summary = None
    caption_payloads: dict[str, dict[str, Any]] = {}
    failure_report = None
    for directory in directories:
        if summary is None:
            summary = _load(directory / "retrieval_summary.json")
        for path in sorted(directory.glob("captions_*.json")):
            # captions_<condition>_<split>.json, so drop the split suffix too.
            condition = path.stem.replace("captions_", "").rsplit("_", 1)[0]
            caption_payloads.setdefault(
                condition, json.loads(path.read_text(encoding="utf-8"))
            )
        if failure_report is None:
            matches = sorted(directory.glob("failures_*.json"))
            if matches:
                failure_report = _load(matches[0])
    return summary, caption_payloads, failure_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        nargs="+",
        default=[Path("results")],
        help="Result directories to search for artefacts.",
    )
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    summary, caption_payloads, failure_report = collect_artefacts(args.results)
    logger.info(
        "Found summary=%s captions=%d failures=%s",
        summary is not None,
        len(caption_payloads),
        failure_report is not None,
    )

    written: list[str] = []
    if summary and figure_retrieval_comparison(summary, args.out / "retrieval_comparison.png"):
        written.append("retrieval_comparison.png")
    if summary and figure_condition_gap(summary, args.out / "condition_gap.png"):
        written.append("condition_gap.png")
    if failure_report and figure_failure_modes(failure_report, args.out / "failure_modes.png"):
        written.append("failure_modes.png")
    if caption_payloads and figure_caption_examples(caption_payloads, args.out / "caption_examples.png"):
        written.append("caption_examples.png")

    if not written:
        print(
            "\nNo figures written. Expected at least one of:\n"
            "  <results>/retrieval_summary.json\n"
            "  <results>/failures_*.json\n"
            "  <results>/captions_*.json"
        )
        return 1

    print(f"\nWrote {len(written)} figure(s) to {args.out}:")
    for name in written:
        print(f"  {args.out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
