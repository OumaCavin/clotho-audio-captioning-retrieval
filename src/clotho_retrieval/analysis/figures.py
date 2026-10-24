"""The report figures, and the data behind them.

Every figure here is built from JSON artefacts on disk and returns the exact
dataset it plotted. The driver writes that dataset next to the figure, so a
reader can check a panel against its numbers without re-running the pipeline
and without trusting the plotting code.

Two conventions hold throughout:

* A figure is never a source of truth. Every number on a panel also exists in
  a JSON file, and the figure says which file.
* A missing input is a skipped figure with a warning, not a crash. The
  artefacts are produced by separate stages and a partial run is normal while
  iterating.

The candidate figures that were considered and rejected are recorded in
:data:`REJECTED_FIGURES` with the reason, so the decision is on the record
rather than in the head of whoever ran the script.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: Colour-blind-safe categorical palette (Okabe-Ito), used for every series so
#: the figures stay readable in greyscale and under red-green colour deficiency.
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")

#: Metrics shown in the condition comparison, in report order.
REPORT_METRICS = ("R@1", "R@5", "R@10", "mAP@10")

#: The figures that were considered and not produced, with the reason.
#:
#: These are not omissions. Each one is a standard diagnostic for a problem
#: this project does not have, and a figure that cannot be filled with real
#: numbers is worse than no figure: it invites the reader to draw a
#: conclusion from an axis that carries no information.
REJECTED_FIGURES: dict[str, str] = {
    "roc_curve.png": (
        "The task is ranking with exactly one relevant clip per query, so the "
        "1,044 negatives per query dominate any area-under-the-curve number "
        "and it says nothing about the top of the ranking, which is the only "
        "part the report cares about. recall_at_k_curve.png answers the "
        "question this would answer, without the misleading area."
    ),
    "precision_recall_curve.png": (
        "Precision is 1/1 at the first relevant item and undefined "
        "afterwards, because there is one relevant item per query, so the "
        "curve carries no information beyond recall at k. The rank-recall "
        "curve is the honest form of this figure."
    ),
    "calibration_comparison.png": (
        "Calibration asks whether a stated probability matches a frequency. "
        "Nothing here predicts a probability: the retrieval system returns a "
        "rank and a similarity score, and a similarity score is not a "
        "probability of being correct."
    ),
    "reliability_diagram_calibrated.png": (
        "Same reason as calibration_comparison.png. There is no calibrated "
        "probability to plot against a frequency."
    ),
    "reliability_diagram_uncalibrated.png": (
        "Same reason as calibration_comparison.png. Plotting an uncalibrated "
        "score against a frequency would imply the score has a frequency to "
        "be compared with, and it does not."
    ),
    "fairness_analysis.png": (
        "Clotho carries no demographic annotation for the clips or the "
        "annotators, so there are no groups to compare. Any fairness figure "
        "here would be drawn against invented groups."
    ),
    "localizers_analysis.png": (
        "Localisers analysis is a text-grounding technique that locates the "
        "image region a phrase refers to. This project produces audio "
        "captions and ranks audio; it has no image regions and no phrase "
        "grounding to localise."
    ),
    "confusion_matrix.png": (
        "A confusion matrix needs two independent labelings of the same "
        "items. The failure analysis assigns exactly one category to each "
        "failed query, and the tests are ordered so that a query explained by "
        "a lexical mismatch is not also counted as a generic caption, so the "
        "matrix would be diagonal by construction and would say nothing the "
        "category counts do not already say. failure_modes.png carries the "
        "same tally in a form that can be read."
    ),
    "correlation_matrix.png": (
        "A correlation matrix needs enough variables for the pairwise "
        "structure to mean something. There are three retrieval systems and "
        "four headline metrics, so the matrix would be a dozen cells over "
        "quantities that are fixed relations of one another: recall at 10 is "
        "recall at 5 plus the queries ranked between them. The question the "
        "reader actually has, whether the two conditions fail on the same "
        "clips, is answered by the paired per-clip comparison in "
        "condition_gap.png and by the category breakdown in failure_modes.png."
    ),
}


# --------------------------------------------------------------------------
# Plotting setup
# --------------------------------------------------------------------------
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


def write_dataset(dataset: Mapping[str, Any], path: Path) -> Path:
    """Write the numbers a figure was drawn from, next to the figure.

    The file is written with sorted keys and an indent so that two runs that
    produced the same numbers produce the same bytes, which makes the artefact
    diffable.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataset, indent=2, sort_keys=True), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Payload normalisation
# --------------------------------------------------------------------------
def normalise_system_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten one system row so that the recall keys are always at the top level.

    Two shapes reach the figures. The summary rows the results table is built
    from carry ``R@1`` directly, while the per-system metrics carry the same
    values nested under ``recall_at_k``. A figure that reads only one of the
    two silently loses half its systems, which is what happened to
    ``retrieval_comparison.png``: it looked for the nested shape in a payload
    that held the flat one and reported no systems at all.
    """
    out: dict[str, Any] = dict(row)
    for source, prefix in (
        ("recall_at_k", "R"),
        ("map_at_k", "mAP"),
        ("file_level_recall_at_k", "file-R"),
    ):
        nested = out.get(source)
        if isinstance(nested, Mapping):
            for key, value in nested.items():
                out[f"{prefix}@{key}"] = value
    return out


def collect_system_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every system row in the payload, whichever shape the payload has.

    The retrieval summary nests the rows under ``conditions``, one block per
    condition. The per-system artefact holds them at the top level under both
    ``systems`` and ``rows``. Rows are de-duplicated by system name, keeping
    the first, because the per-system artefact holds the same systems twice.
    """
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(container: Any) -> None:
        if not isinstance(container, list):
            return
        for raw in container:
            if not isinstance(raw, Mapping):
                continue
            row = normalise_system_row(raw)
            name = str(row.get("system", ""))
            if name in seen:
                continue
            seen.add(name)
            rows.append(row)

    add(payload.get("systems"))
    add(payload.get("rows"))
    conditions = payload.get("conditions")
    if isinstance(conditions, Mapping):
        for block in conditions.values():
            if isinstance(block, Mapping):
                add(block.get("systems"))
    return rows


def _systems_with_recall(payload: Mapping[str, Any], ks: Sequence[int]) -> list[dict[str, Any]]:
    """Systems carrying a recall value for every requested k."""
    return [
        row
        for row in collect_system_rows(payload)
        if all(row.get(f"R@{k}") is not None for k in ks)
    ]


# --------------------------------------------------------------------------
# The figures
# --------------------------------------------------------------------------
def render_retrieval_comparison(payload: Mapping[str, Any], out: Path) -> dict[str, Any] | None:
    """Recall at k for every evaluated system, against the published reference.

    The published CLAP+HTS-AT numbers are drawn as a dashed reference rather
    than as a series, because they come from the literature under Protocol B
    and are there to orient the reader, not to be reproduced by this pipeline.
    """
    from ..constants import (
        PUBLISHED_REFERENCE_R_AT_1,
        PUBLISHED_REFERENCE_R_AT_5,
        PUBLISHED_REFERENCE_R_AT_10,
    )

    plt = setup_plotting()
    ks = (1, 5, 10)
    systems = _systems_with_recall(payload, ks)
    if not systems:
        logger.warning("No systems with recall values in the retrieval payload.")
        return None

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
    return {
        "figure": out.name,
        "k_values": list(ks),
        "systems": [
            {
                "system": system["system"],
                "recall": {f"R@{k}": system[f"R@{k}"] for k in ks},
                "mean_rank": system.get("mean_rank"),
                "median_rank": system.get("median_rank"),
                "mrr": system.get("mrr"),
                "n_queries": system.get("n_queries"),
                "gallery_size": system.get("gallery_size"),
            }
            for system in systems
        ],
        "published_reference": {
            "R@1": PUBLISHED_REFERENCE_R_AT_1,
            "R@5": PUBLISHED_REFERENCE_R_AT_5,
            "R@10": PUBLISHED_REFERENCE_R_AT_10,
            "note": "CLAP+HTS-AT, Protocol B, from the literature; a reference, not a reproduction.",
        },
    }


def render_condition_gap(payload: Mapping[str, Any], out: Path) -> dict[str, Any] | None:
    """Paired zero-shot versus fine-tuned differences with bootstrap intervals."""
    plt = setup_plotting()
    comparison = payload.get("comparison")
    if not comparison:
        logger.warning("No paired comparison in the retrieval summary.")
        return None

    available = comparison["metrics"]
    # The delta key is built from the caller's two labels, so recover them
    # from the payload rather than assuming an order.
    sample = available[next(iter(available))]["per_condition"]
    labels = [key for key in sample if key.startswith("delta_")]
    if not labels:
        logger.warning("Paired comparison has no delta entry.")
        return None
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
        return None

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
    return {
        "figure": out.name,
        "design": comparison.get("design"),
        "system": comparison.get("system"),
        "delta_key": delta_key,
        "conditions": [label_a, label_b],
        "metrics": {
            metric: {
                "difference": available[metric]["per_condition"][delta_key]["estimate"],
                "ci_low": available[metric]["per_condition"][delta_key]["ci_low"],
                "ci_high": available[metric]["per_condition"][delta_key]["ci_high"],
                "cohen_dz": available[metric].get("cohen_dz"),
                "verdict": available[metric].get("verdict"),
                "absolute": {
                    label: available[metric]["per_condition"][label]["estimate"]
                    for label in (label_a, label_b)
                    if label in available[metric]["per_condition"]
                },
            }
            for metric in names
        },
    }


def render_failure_modes(report: Mapping[str, Any], out: Path) -> dict[str, Any] | None:
    """Failure categories, both as counts and as a share of all failures."""
    plt = setup_plotting()
    counts = report.get("category_counts") or {}
    if not counts:
        logger.warning("Failure report has no categories.")
        return None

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
    return {
        "figure": out.name,
        "system": report.get("system"),
        "n_queries": report.get("n_queries"),
        "n_failures": report.get("n_failures"),
        "categories": [
            {
                "category": name,
                "count": count,
                "share": count / total,
                "mean_rank": (report.get("mean_rank_by_category") or {}).get(name),
            }
            for name, count in ordered
        ],
        "mean_margin_failures": report.get("mean_margin_failures"),
        "mean_margin_successes": report.get("mean_margin_successes"),
    }


def render_caption_examples(
    payloads: Mapping[str, Mapping[str, Any]], out: Path
) -> dict[str, Any] | None:
    """Caption length and vocabulary specificity for each condition."""
    from .failures import caption_specificity

    plt = setup_plotting()
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))

    drawn = False
    per_condition: dict[str, Any] = {}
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
        per_condition[condition] = {
            "n_clips": len(records),
            "mean_length": float(np.mean(lengths)),
            "median_length": float(np.median(lengths)),
            "mean_specificity": float(np.mean(specificity)),
            "median_specificity": float(np.median(specificity)),
            "length_histogram": _histogram(lengths, bins=30),
            "specificity_histogram": _histogram(specificity, bins=30),
        }

    if not drawn:
        logger.warning("No caption payloads with caption text.")
        plt.close(figure)
        return None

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
    return {
        "figure": out.name,
        "conditions": per_condition,
        "note": (
            "Specificity is the share of content words that are not generic "
            "scene terms; see analysis.failures.caption_specificity."
        ),
    }


def render_caption_metrics(
    metrics_by_condition: Mapping[str, Mapping[str, Any]], out: Path
) -> dict[str, Any] | None:
    """Captioning scores, zero-shot against fine-tuned.

    These are the captioning half of the deliverable, and they are the numbers
    the report's captioning table quotes. A figure of them beside the
    retrieval figure is what lets the reader see that the retrieval gain came
    from better captions rather than from a better ranking.
    """
    plt = setup_plotting()

    names: list[str] = []
    for payload in metrics_by_condition.values():
        for metric in payload.get("metrics", {}):
            if metric not in names:
                names.append(metric)
    if not names:
        logger.warning("No caption metrics to compare.")
        return None

    conditions = list(metrics_by_condition)
    positions = list(range(len(names)))
    width = 0.8 / max(len(conditions), 1)

    figure, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    plotted: dict[str, Any] = {}

    for index, condition in enumerate(conditions):
        payload = metrics_by_condition[condition]
        values = payload.get("metrics", {})
        heights = [values.get(name, np.nan) for name in names]
        colour = PALETTE[index % len(PALETTE)]
        axes[0].bar(
            [p + (index - (len(conditions) - 1) / 2) * width for p in positions],
            heights,
            width=width * 0.92,
            color=colour,
            label=condition.replace("_", " "),
            alpha=0.85,
        )
        plotted[condition] = {name: values.get(name) for name in names}

    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(names, rotation=30, ha="right")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Captioning scores")
    axes[0].legend(frameon=False, fontsize=8)

    # The same numbers as a paired bar, because a corpus score hides the
    # per-clip spread that decides whether a retrieval failure was the
    # caption's fault.
    for index, condition in enumerate(conditions):
        payload = metrics_by_condition[condition]
        per_clip = payload.get("per_clip") or {}
        lengths = [row.get("caption_words") for row in per_clip.values() if row.get("caption_words")]
        if not lengths:
            continue
        axes[1].hist(
            lengths, bins=30, alpha=0.55, color=PALETTE[index % len(PALETTE)],
            label=condition.replace("_", " "),
        )
        plotted.setdefault(condition, {})["_caption_length"] = {
            "mean": float(np.mean(lengths)),
            "median": float(np.median(lengths)),
            "n_clips": len(lengths),
        }
    axes[1].set_xlabel("Caption length (words)")
    axes[1].set_ylabel("Clips")
    axes[1].set_title("Caption length per clip")
    axes[1].legend(frameon=False, fontsize=8)

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return {
        "figure": out.name,
        "metrics": names,
        "conditions": plotted,
        "skipped": {
            condition: payload.get("skipped", {})
            for condition, payload in metrics_by_condition.items()
        },
        "implementations": {
            condition: payload.get("implementations", {})
            for condition, payload in metrics_by_condition.items()
        },
    }


def render_training_history(history: Mapping[str, Any], out: Path) -> dict[str, Any] | None:
    """The training loss, the evaluation loss and the learning rate over time.

    This is the figure that says whether the fine-tune converged, and it is
    drawn from the trainer's own log rather than from the summary of it, so
    the shape of the curve is the evidence rather than the final number.
    """
    plt = setup_plotting()
    records = history.get("records") or []
    if not records:
        logger.warning("The training history has no records.")
        return None

    train = [r for r in records if r.get("loss") is not None]
    evaluation = [r for r in records if r.get("eval_loss") is not None]
    if not train and not evaluation:
        logger.warning("The training history has neither a training nor an evaluation loss.")
        return None

    figure, axes = plt.subplots(1, 3, figsize=(12.0, 3.4))

    if train:
        steps = [r.get("step", 0) for r in train]
        losses = [float(r["loss"]) for r in train]
        axes[0].plot(steps, losses, color=PALETTE[0], linewidth=1.0, alpha=0.85)
        smoothed = _running_mean(losses, window=max(1, len(losses) // 40))
        axes[0].plot(steps, smoothed, color=PALETTE[1], linewidth=1.6, label="smoothed")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("Training loss")
        axes[0].set_title("Training loss")
        axes[0].legend(frameon=False, fontsize=8)

    if evaluation:
        epochs = [r.get("epoch", 0) for r in evaluation]
        values = [float(r["eval_loss"]) for r in evaluation]
        axes[1].plot(epochs, values, marker="o", color=PALETTE[2], linewidth=1.2)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Evaluation loss")
        axes[1].set_title("Evaluation loss")
    else:
        axes[1].text(
            0.5, 0.5, "no evaluation loss was recorded",
            ha="center", va="center", transform=axes[1].transAxes, fontsize=8,
        )
        axes[1].set_xticks([])
        axes[1].set_yticks([])

    rates = [r for r in records if r.get("learning_rate") is not None]
    if rates:
        steps = [r.get("step", 0) for r in rates]
        axes[2].plot(steps, [float(r["learning_rate"]) for r in rates], color=PALETTE[3], linewidth=1.2)
        axes[2].set_xlabel("Step")
        axes[2].set_ylabel("Learning rate")
        axes[2].set_title("Learning rate")
    else:
        axes[2].text(
            0.5, 0.5, "no learning rate was recorded",
            ha="center", va="center", transform=axes[2].transAxes, fontsize=8,
        )
        axes[2].set_xticks([])
        axes[2].set_yticks([])

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return {
        "figure": out.name,
        "run_name": history.get("run_name"),
        "n_records": len(records),
        "records": records,
        "final": history.get("final", {}),
    }


def render_rank_distribution(
    ranks_by_system: Mapping[str, Sequence[int]], out: Path
) -> dict[str, Any] | None:
    """Where the ranks sit, per system.

    Recall at 1 and recall at 10 are two points on a distribution the reader
    cannot see. This shows the shape: whether the misses are near misses just
    outside the cut, or whether the system is nowhere near the answer.
    """
    plt = setup_plotting()
    if not ranks_by_system:
        logger.warning("No ranks to plot.")
        return None

    buckets = RANK_BUCKETS
    systems = list(ranks_by_system)
    # The x axis is the rank bucket, and the systems are the bars within each
    # bucket. One position per bucket, not per system: the height of a bar is
    # a share of that system's queries, so the two axes have to agree.
    positions = list(range(len(buckets)))

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    summary: dict[str, Any] = {}

    for index, system in enumerate(systems):
        ranks = np.asarray(list(ranks_by_system[system]), dtype=int)
        if ranks.size == 0:
            continue
        counts = _bucket_counts(ranks, buckets)
        share = counts / max(int(ranks.size), 1)
        colour = PALETTE[index % len(PALETTE)]
        axes[0].bar(
            [p + (index - (len(systems) - 1) / 2) * (0.8 / len(systems)) for p in positions],
            share,
            width=(0.8 / len(systems)) * 0.92,
            color=colour,
            label=system.replace("gemma4_e2b_", ""),
            alpha=0.85,
        )
        summary[system] = {
            "n_queries": int(ranks.size),
            "buckets": dict(zip([b[0] for b in buckets], counts.tolist(), strict=False)),
            "shares": dict(zip([b[0] for b in buckets], share.tolist(), strict=False)),
            "median_rank": float(np.median(ranks)),
            "mean_rank": float(np.mean(ranks)),
            "top1_share": float(np.mean(ranks <= 1)),
            "top10_share": float(np.mean(ranks <= 10)),
        }

    axes[0].set_xticks(positions)
    axes[0].set_xticklabels([b[0] for b in buckets], fontsize=8)
    axes[0].set_xlabel("Rank of the target")
    axes[0].set_ylabel("Share of queries")
    axes[0].set_title("Where the target landed")
    axes[0].legend(frameon=False, fontsize=7)

    # The cumulative curve reaches the oracle's curve at the far right only if
    # the system ever retrieves the target at all, which is the question the
    # histogram answers only at one point.
    for index, system in enumerate(systems):
        ranks = np.asarray(list(ranks_by_system[system]), dtype=int)
        if ranks.size == 0:
            continue
        ks = np.array(RECALL_CURVE_KS)
        recalls = [float(np.mean(ranks <= k)) for k in ks]
        axes[1].plot(ks, recalls, color=PALETTE[index % len(PALETTE)], label=system.replace("gemma4_e2b_", ""))
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Recall")
    axes[1].set_title("Recall against k")
    axes[1].legend(fontsize=7, frameon=False)

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return {
        "figure": out.name,
        "buckets": [b[0] for b in buckets],
        "bucket_edges": [list(b[1]) for b in buckets],
        "systems": summary,
        "recall_curve": {
            system: {
                "k": list(RECALL_CURVE_KS),
                "recall": [
                    float(np.mean(np.asarray(list(ranks_by_system[system]), dtype=int) <= k))
                    for k in RECALL_CURVE_KS
                ],
            }
            for system in systems
            if len(list(ranks_by_system[system]))
        },
    }


def render_score_distribution(
    reports: Mapping[str, Mapping[str, Any]], out: Path
) -> dict[str, Any] | None:
    """How far the top-scoring clip beat the correct clip, per system.

    The rank says where the answer landed. The margin says by how much it
    missed. A query whose wrong answer barely outscored the right one is a
    near miss that a re-ranker could plausibly recover, and a query that lost
    by a wide margin is a confusion that no amount of re-ranking would fix.
    The two populations are the same size in a recall number and very
    different in this one, which is what makes the failure analysis
    actionable rather than a tally.

    The zero line is where the correct clip and the best competing clip score
    the same. To the left the correct clip won outright, which is exactly
    recall at 1 as the metrics compute it, because a rank of one requires the
    correct clip to beat every competitor outright. To the right some other
    clip scored higher.
    """
    plt = setup_plotting()
    drawn: list[tuple[str, dict[str, Any]]] = []
    for key, report in reports.items():
        margin = report.get("score_margin") or {}
        if not margin.get("edges"):
            continue
        system = str(report.get("system") or key)
        drawn.append((system, margin))

    if not drawn:
        logger.warning("No score-margin distribution to plot.")
        return None

    panels = len(drawn)
    figure, axes = plt.subplots(1, panels, figsize=(4.4 * panels, 3.8), squeeze=False)
    summary: dict[str, Any] = {}

    for index, (system, margin) in enumerate(drawn):
        axis = axes[0][index]
        edges = [float(edge) for edge in margin["edges"]]
        counts = [float(count) for count in margin["counts"]]
        colour = PALETTE[index % len(PALETTE)]
        axis.stairs(counts, edges, fill=True, alpha=0.55, color=colour)
        axis.axvline(0.0, color=PALETTE[1], linewidth=1.2, linestyle="--")
        axis.set_xlabel("Best competing clip score minus correct clip score")
        axis.set_title(system.replace("gemma4_e2b_", ""))
        if index == 0:
            axis.set_ylabel("Queries")
        beaten = float(margin.get("share_distractor_won") or 0.0)
        axis.text(
            0.02,
            0.96,
            f"{beaten:.1%} of queries beaten by a distractor",
            transform=axis.transAxes,
            va="top",
            fontsize=8,
        )
        summary[system] = {
            "n_queries": margin.get("n_queries"),
            "edges": edges,
            "counts": counts,
            "share_correct_clip_won_outright": margin.get("share_correct_clip_won_outright"),
            "share_correct_clip_tied_at_top": margin.get("share_correct_clip_tied_at_top"),
            "share_distractor_won": margin.get("share_distractor_won"),
            "median": margin.get("median"),
            "mean": margin.get("mean"),
            "min": margin.get("min"),
            "max": margin.get("max"),
        }

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return {
        "figure": out.name,
        "definition": (
            "score of the best competing clip minus the score of the correct "
            "clip, for every query; positive means another clip won"
        ),
        "note": (
            "The share to the left of zero is the correct clip beating every "
            "competitor outright, which is recall at 1 as the metrics "
            "compute it. A query just right of zero is a near miss."
        ),
        "systems": summary,
    }


def render_bootstrap_distributions(
    intervals: Mapping[str, Any], out: Path
) -> dict[str, Any] | None:
    """The bootstrap replicates behind the confidence intervals.

    A percentile interval is a statement about a distribution of estimates,
    and the distribution is the more informative object: it shows whether the
    interval is narrow because the estimate is stable or because the interval
    was cut from a distribution with a long tail.
    """
    plt = setup_plotting()
    series = _bootstrap_series(intervals)
    if not series:
        logger.warning("No bootstrap replicate histograms were found.")
        return None

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    plotted: dict[str, Any] = {}

    for index, (label, histogram) in enumerate(series):
        edges = np.asarray(histogram["edges"], dtype=float)
        counts = np.asarray(histogram["counts"], dtype=float)
        # A histogram has one more edge than it has counts. An artefact that
        # disagrees is trimmed to the shorter of the two rather than being
        # allowed to take the whole figures stage down with it.
        bins = min(len(edges) - 1, len(counts))
        if bins <= 0:
            logger.warning("The bootstrap histogram for %s is empty.", label)
            continue
        if bins != len(counts):
            logger.warning(
                "The bootstrap histogram for %s has %d edges and %d counts; "
                "the extra bin was dropped.",
                label,
                len(edges),
                len(counts),
            )
        edges = edges[: bins + 1]
        counts = counts[:bins]
        centres = (edges[:-1] + edges[1:]) / 2
        widths = np.diff(edges)
        colour = PALETTE[index % len(PALETTE)]
        axes[0].bar(centres, counts, width=widths, color=colour, alpha=0.6, label=label)
        axes[1].plot(centres, counts, color=colour, linewidth=1.2, label=label)
        plotted[label] = {
            "edges": edges.tolist(),
            "counts": counts.tolist(),
            "estimate": histogram.get("estimate"),
            "ci_low": histogram.get("ci_low"),
            "ci_high": histogram.get("ci_high"),
        }

    axes[0].set_xlabel("Estimate")
    axes[0].set_ylabel("Replicates")
    axes[0].set_title("Bootstrap distributions")
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].set_xlabel("Estimate")
    axes[1].set_ylabel("Replicates")
    axes[1].set_title("Same, as a curve")
    axes[1].legend(fontsize=7, frameon=False)

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return {
        "figure": out.name,
        "series": plotted,
        "note": (
            "Each series is the histogram of the bootstrap replicate estimates "
            "behind one reported confidence interval."
        ),
    }


def render_caption_quality_vs_rank(
    per_clip_metrics: Mapping[str, Mapping[str, float]],
    ranks_by_clip: Mapping[str, Sequence[int]],
    out: Path,
) -> dict[str, Any] | None:
    """How caption quality relates to the rank the caption earns.

    This is the correlation matrix the project can actually fill: per-clip
    caption quality on one side, per-clip retrieval rank on the other, over
    the same clips. It answers the question the report makes an argument about,
    which is whether the retrieval failures are the caption's fault.
    """
    plt = setup_plotting()

    clips = sorted(set(per_clip_metrics) & set(ranks_by_clip))
    if len(clips) < 3:
        logger.warning("Too few clips carry both caption metrics and ranks.")
        return None

    quality_names = sorted({key for clip in clips for key in per_clip_metrics[clip]})
    if not quality_names:
        logger.warning("The per-clip caption metrics are empty.")
        return None

    mean_rank = {clip: float(np.mean(list(ranks_by_clip[clip]))) for clip in clips}
    columns: dict[str, list[float]] = {name: [per_clip_metrics[clip].get(name, np.nan) for clip in clips] for name in quality_names}
    columns["mean_rank"] = [mean_rank[clip] for clip in clips]
    names = [*quality_names, "mean_rank"]

    matrix = np.zeros((len(names), len(names)), dtype=float)
    for i, first in enumerate(names):
        for j, second in enumerate(names):
            matrix[i, j] = _spearman(columns[first], columns[second])

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    image = axes[0].imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=30, ha="right")
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(names)
    axes[0].set_title("Spearman correlation, per clip")
    figure.colorbar(image, ax=axes[0], fraction=0.046)

    # The scatter beside the matrix, because a correlation coefficient on its
    # own hides whether the relation is driven by a handful of clips.
    if "BLEU4" in quality_names:
        axes[1].scatter(columns["BLEU4"], mean_rank.values(), s=8, alpha=0.4, color=PALETTE[0])
        axes[1].set_xlabel("Per-clip BLEU-4")
        axes[1].set_ylabel("Mean rank")
        axes[1].set_title("Caption quality against rank")
        axes[1].invert_yaxis()
    else:
        axes[1].text(
            0.5, 0.5, "no per-clip BLEU-4 was recorded",
            ha="center", va="center", transform=axes[1].transAxes, fontsize=8,
        )
        axes[1].set_xticks([])
        axes[1].set_yticks([])

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return {
        "figure": out.name,
        "n_clips": len(clips),
        "variables": names,
        "spearman": {
            names[i]: {names[j]: float(matrix[i, j]) for j in range(len(names))}
            for i in range(len(names))
        },
        "note": (
            "mean_rank is the average rank of the clip's five queries; a "
            "negative correlation between caption quality and mean_rank means "
            "better captions retrieve better."
        ),
    }


def render_failure_rank_matrix(
    report: Mapping[str, Any],
    ranks_by_clip: Mapping[str, Sequence[int]],
    out: Path,
) -> dict[str, Any] | None:
    """Which failure category sits at which depth of the ranking.

    This is the confusion matrix the project can fill. It is not a classifier
    confusion matrix, because nothing here is classified, but the question a
    confusion matrix answers is the same one: which mistake is made where.
    A failure at rank 11 is a different problem from a failure at rank 900.
    """
    plt = setup_plotting()
    counts = report.get("category_counts") or {}
    if not counts or not ranks_by_clip:
        logger.warning("No failure categories or no ranks for the failure matrix.")
        return None

    mean_rank_by_category = report.get("mean_rank_by_category") or {}
    categories = list(counts)
    buckets = RANK_BUCKETS
    edges = [b[1] for b in buckets]

    # The report gives one mean rank per category. Placing a category in a
    # bucket by its mean is a summary of the category, not a count of
    # individual failures, and the dataset says so.
    matrix = np.zeros((len(categories), len(buckets)), dtype=float)
    for row, category in enumerate(categories):
        mean_rank = mean_rank_by_category.get(category)
        if mean_rank is None:
            continue
        bucket = _bucket_index(float(mean_rank), edges)
        matrix[row, bucket] = counts[category]

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 0.6 * len(categories) + 2.4))

    image = axes[0].imshow(matrix, cmap="Blues", aspect="auto")
    axes[0].set_xticks(range(len(buckets)))
    axes[0].set_xticklabels([b[0] for b in buckets], rotation=30, ha="right")
    axes[0].set_yticks(range(len(categories)))
    axes[0].set_yticklabels([c.replace("_", " ") for c in categories])
    axes[0].set_title("Failure category by rank depth")
    figure.colorbar(image, ax=axes[0], fraction=0.046)

    ordered = sorted(
        ((c, mean_rank_by_category.get(c, float("nan"))) for c in categories),
        key=lambda kv: (kv[1] != kv[1], kv[1]),
    )
    axes[1].barh(
        range(len(ordered)),
        [r for _, r in ordered],
        color=PALETTE[0],
        alpha=0.85,
    )
    axes[1].set_yticks(range(len(ordered)))
    axes[1].set_yticklabels([c.replace("_", " ") for c, _ in ordered], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Mean rank of the target")
    axes[1].set_title("How deep the failures are")

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return {
        "figure": out.name,
        "categories": categories,
        "buckets": [b[0] for b in buckets],
        "matrix": {
            category: {
                buckets[b][0]: float(matrix[row, b])
                for b in range(len(buckets))
            }
            for row, category in enumerate(categories)
        },
        "mean_rank_by_category": mean_rank_by_category,
        "note": (
            "Each category is placed in the bucket that holds its mean rank, "
            "so a cell holds the category's failure count, not the count of "
            "failures that happened at that depth."
        ),
    }


def render_compute_cost(cost_report: Mapping[str, Any], out: Path) -> dict[str, Any] | None:
    """The wall-clock and the memory each stage cost.

    The brief asks for the compute cost per stage, and a table of it is
    harder to read at a glance than the bar it comes from.
    """
    plt = setup_plotting()
    stages = cost_report.get("stages") or []
    if not stages:
        logger.warning("The cost report has no stages.")
        return None

    names = [str(stage.get("stage", "?")) for stage in stages]
    wall = [float(stage.get("wall_clock_s", 0.0)) for stage in stages]
    peak = [float(stage.get("peak_gpu_gb", 0.0)) for stage in stages]

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 0.55 * len(stages) + 2.2))

    positions = list(range(len(names)))
    axes[0].barh(positions, wall, color=PALETTE[0], alpha=0.85)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Wall clock (s)")
    axes[0].set_title("Time per stage")

    axes[1].barh(positions, peak, color=PALETTE[1], alpha=0.85)
    axes[1].set_yticks(positions)
    axes[1].set_yticklabels(names, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Peak GPU memory (GiB)")
    axes[1].set_title("Memory per stage")

    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    logger.info("Wrote %s", out)
    return {
        "figure": out.name,
        "stages": [
            {
                "stage": stage.get("stage"),
                "wall_clock_s": stage.get("wall_clock_s"),
                "peak_gpu_gb": stage.get("peak_gpu_gb"),
                "total_tokens": stage.get("total_tokens"),
                "audio_seconds": stage.get("audio_seconds"),
                "gpu_name": stage.get("gpu_name"),
            }
            for stage in stages
        ],
        "total": cost_report.get("total"),
    }


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
#: The rank buckets used by the distribution and matrix figures. The first
#: three are the ones the report quotes, and the rest show the shape beyond
#: them, where the gallery size puts the cut.
RANK_BUCKETS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("1", (1, 1)),
    ("2-3", (2, 3)),
    ("4-10", (4, 10)),
    ("11-50", (11, 50)),
    ("51-100", (51, 100)),
    ("101-500", (101, 500)),
    ("501-1000", (501, 1000)),
    ("1000+", (1001, 10**9)),
)

#: The cut sizes for the recall curve. The first few are the reported ones and
#: the rest trace the curve out to a tenth of the gallery.
RECALL_CURVE_KS: tuple[int, ...] = (1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 500, 1000)


def _bucket_index(rank: float, edges: Sequence[tuple[float, float]]) -> int:
    """The bucket a rank falls in, given the bucket edges."""
    for index, (low, high) in enumerate(edges):
        if low <= rank <= high:
            return index
    return len(edges) - 1


def _bucket_counts(ranks: np.ndarray, buckets: Sequence[tuple[str, tuple[float, float]]]) -> np.ndarray:
    counts = np.zeros(len(buckets), dtype=float)
    for rank in ranks:
        counts[_bucket_index(float(rank), [b[1] for b in buckets])] += 1
    return counts


def _histogram(values: Sequence[float], bins: int = 30) -> dict[str, list[float]]:
    """A histogram as plain lists, so it can be written to JSON."""
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return {"edges": [], "counts": []}
    counts, edges = np.histogram(array, bins=bins)
    return {"edges": edges.tolist(), "counts": counts.tolist()}


def _running_mean(values: Sequence[float], window: int) -> list[float]:
    """A simple moving average, used to make the loss curve readable."""
    array = np.asarray(list(values), dtype=float)
    if array.size == 0 or window <= 1:
        return array.tolist()
    window = min(window, array.size)
    kernel = np.ones(window) / window
    smoothed = np.convolve(array, kernel, mode="same")
    return smoothed.tolist()


def _spearman(first: Sequence[float], second: Sequence[float]) -> float:
    """The Spearman rank correlation of two series, ignoring missing pairs.

    The rank correlation is used rather than the Pearson one because the
    relation being measured is between a rank and a score, and a Pearson
    correlation of those is sensitive to the shape of the tails rather than
    to the ordering, which is the thing the reader is asking about.
    """
    a = np.asarray(list(first), dtype=float)
    b = np.asarray(list(second), dtype=float)
    if a.size != b.size or a.size < 3:
        return float("nan")
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 3:
        return float("nan")
    a_rank = np.argsort(np.argsort(a)).astype(float)
    b_rank = np.argsort(np.argsort(b)).astype(float)
    if a_rank.std() == 0 or b_rank.std() == 0:
        return float("nan")
    return float(np.corrcoef(a_rank, b_rank)[0, 1])


def _bootstrap_series(intervals: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Every bootstrap replicate histogram in a retrieval summary.

    The histograms live under the interval blocks, which the summary writes
    per condition and per metric, and under the paired comparison. The search
    is by shape rather than by path, so a summary that gains a new block does
    not silently lose its figure.

    Each entry is the interval block with the histogram folded into it, so
    the caller has the estimate and the interval next to the distribution
    that produced them, rather than having to find the block again.
    """
    found: list[tuple[str, Mapping[str, Any]]] = []

    def walk(node: Any, prefix: str) -> None:
        if not isinstance(node, Mapping):
            return
        histogram = node.get("replicate_histogram")
        if isinstance(histogram, Mapping) and histogram.get("edges"):
            found.append((prefix, {**node, **histogram}))
            return
        for key, value in node.items():
            walk(value, f"{prefix}/{key}" if prefix else str(key))

    walk(intervals, "")
    return found
