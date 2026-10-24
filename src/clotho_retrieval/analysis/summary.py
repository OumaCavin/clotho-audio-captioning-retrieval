"""The retrieval summary: the numbers the report quotes, and how to rebuild them.

What the evaluation produces is the per-query rank of every query under every
system, and those ranks are saved next to the systems they belong to.
Everything else in the summary is a function of them: the recall and mAP
figures, the bootstrap intervals, the replicate histograms and the paired
zero-shot versus fine-tuned contrast.

That makes the summary derived data, and derived data can be rebuilt without
repeating the work that produced it. The bootstrap needs the ranks and the
clip each query came from, and both are in the saved artefact, so a summary
written by an older version of the code can be brought up to date on a machine
with no GPU and no audio. That matters because the retrieval is the expensive
part and the summary is what the figures read.

The summary is also the file the pipeline used to check before skipping its
own evaluation stage. A stage that skips because its own output exists cannot
notice that the output is out of date, so the artefacts are what the stage
checks and the summary is what it rebuilds.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..metrics.stats import (
    bootstrap_ci,
    cohen_dz,
    compare_metric_table,
    significance_of_difference,
)

logger = logging.getLogger(__name__)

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


def format_ci(result: Mapping[str, Any]) -> str:
    """One cell of the results table: estimate with a bracketed interval."""
    return (
        f"{result['estimate']:.4f} "
        f"[{result['ci_low']:.4f}, {result['ci_high']:.4f}]"
    )


@dataclass
class ConditionArtefacts:
    """One condition's saved retrieval evaluation.

    Attributes:
        condition: The condition name, e.g. ``zero_shot``.
        retrieval_file: Where the artefact was read from.
        payload: The loaded JSON, holding the systems, the ranks and the clip
            each query came from.
        caption_file: The caption file the evaluation used, when known.
    """

    condition: str
    retrieval_file: Path
    payload: Mapping[str, Any]
    caption_file: str | None = None

    def system_name(self, system: str) -> str:
        """The name one retrieval system carries for this condition."""
        return f"gemma4_e2b_{self.condition}_{system}"

    def ranks(self, system: str) -> np.ndarray:
        """The per-query ranks of one system."""
        ranks = self.payload.get("ranks") or {}
        name = self.system_name(system)
        if name not in ranks:
            raise KeyError(
                f"{self.retrieval_file} holds no ranks for {name!r}; it has "
                f"{sorted(ranks)}."
            )
        return np.asarray(ranks[name], dtype=float)

    def groups(self, system: str) -> list[str]:
        """The clip each query came from, which is the resampling unit."""
        groups = self.payload.get("query_clip_ids") or {}
        name = self.system_name(system)
        if name not in groups:
            raise KeyError(
                f"{self.retrieval_file} holds no query clip ids for {name!r}; it "
                f"has {sorted(groups)}."
            )
        return [str(key) for key in groups[name]]

    def systems(self) -> list[dict[str, Any]]:
        """The summary row of every system the evaluation covered."""
        return list(self.payload.get("rows") or [])


def rebuild_summary(
    artefacts: Sequence[ConditionArtefacts],
    *,
    system: str = "dense",
    recall_at: Sequence[int] = (1, 5, 10),
    map_at: Sequence[int] = (10,),
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 3407,
    unit: str = "clip",
    protocol: str = "",
    split: str = "",
) -> dict[str, Any]:
    """Rebuild the retrieval summary from the saved per-condition evaluations.

    The rebuild is not an approximation of the original summary. It computes
    the same quantities from the same ranks with the same bootstrap settings
    and the same seed, so the intervals it produces are the intervals the
    original evaluation produced, plus whatever the current code adds to
    them.

    Args:
        artefacts: One entry per condition, in the order they should appear.
        system: Which retrieval system to bootstrap, ``dense`` or ``bm25``.
        recall_at, map_at: The K values the summary reports.
        n_resamples, confidence_level, seed, unit: The bootstrap settings,
            which have to match the ones the evaluation used or the intervals
            are not the same statistic.
        protocol: The retrieval protocol the numbers belong to.
        split: The split the gallery and the queries came from.

    Returns:
        The summary, in the shape the evaluation stage writes.
    """
    summary: dict[str, Any] = {
        "protocol": protocol,
        "split": split,
        "recall_at": list(recall_at),
        "map_at": list(map_at),
        "bootstrap": {
            "n_resamples": n_resamples,
            "confidence_level": confidence_level,
            "unit_of_resampling": unit,
            "seed": seed,
        },
        "conditions": {},
    }

    scores_by_condition: dict[str, dict[str, np.ndarray]] = {}
    groups_by_condition: dict[str, list[str]] = {}

    for artefact in artefacts:
        condition = artefact.condition
        ranks = artefact.ranks(system)
        groups = artefact.groups(system)
        if len(ranks) != len(groups):
            raise ValueError(
                f"{artefact.retrieval_file} holds {len(ranks)} ranks and "
                f"{len(groups)} query clip ids for {condition!r}; the two have "
                "to describe the same queries."
            )
        scores = per_query_scores(ranks, recall_at, map_at)
        scores_by_condition[condition] = scores
        groups_by_condition[condition] = groups
        summary["conditions"][condition] = {
            "caption_file": artefact.caption_file,
            "retrieval_file": str(artefact.retrieval_file),
            "systems": artefact.systems(),
            "intervals": bootstrap_all(
                scores,
                groups,
                n_resamples=n_resamples,
                confidence_level=confidence_level,
                seed=seed,
                label=condition,
            ),
        }
        logger.info("Rebuilt the intervals for %s from %s", condition, artefact.retrieval_file)

    # Only a comparison between two conditions is meaningful, so the paired
    # block is emitted exactly when there are two arms to pair.
    if len(artefacts) == 2:
        label_a, label_b = artefacts[0].condition, artefacts[1].condition
        if groups_by_condition[label_a] != groups_by_condition[label_b]:
            raise ValueError(
                "The two conditions were not scored on the same queries in the "
                "same order, so the difference between them is not a paired "
                "difference and must not be bootstrapped as one."
            )
        logger.info("Paired bootstrap: %s minus %s", label_a, label_b)
        summary["comparison"] = {
            "system": system,
            "design": "paired percentile bootstrap over clips",
            "metrics": compare_pair(
                scores_by_condition[label_a],
                scores_by_condition[label_b],
                groups_by_condition[label_a],
                label_a=label_a,
                label_b=label_b,
                n_resamples=n_resamples,
                confidence_level=confidence_level,
                seed=seed,
            ),
        }

    return summary


def load_artefact(path: Path | str, condition: str) -> ConditionArtefacts:
    """Read one saved per-condition retrieval evaluation."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ConditionArtefacts(condition=condition, retrieval_file=path, payload=payload)


def summary_rows(summary: Mapping[str, Any]) -> list[str]:
    """The markdown lines of the per-condition table, for printing."""
    lines = [
        "| Condition | Metric | Score [CI] |",
        "|---|---|---:|",
    ]
    for condition, block in summary.get("conditions", {}).items():
        for metric, per_label in block.get("intervals", {}).items():
            if metric not in METRIC_NAMES:
                continue
            lines.append(f"| {condition} | {metric} | {format_ci(per_label[condition])} |")
    return lines


def comparison_rows(summary: Mapping[str, Any]) -> list[str]:
    """The markdown lines of the paired contrast table, for printing."""
    comparison = summary.get("comparison")
    if not comparison:
        return []
    labels = list(comparison["metrics"].get("R@1", {}).get("per_condition", {}))
    delta_keys = [key for key in labels if key.startswith("delta_")]
    if not delta_keys:
        return []
    delta_key = delta_keys[0]
    lines = [
        "| Metric | Difference [95% CI] | Cohen's dz | Verdict |",
        "|---|---:|---:|---|",
    ]
    for metric, entry in comparison["metrics"].items():
        if metric not in METRIC_NAMES:
            continue
        delta = entry["per_condition"][delta_key]
        lines.append(
            f"| {metric} | {format_ci(delta)} | {entry['cohen_dz']:.3f} | "
            f"{entry['verdict']} |"
        )
    return lines
