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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.analysis.figures import (  # noqa: E402
    REJECTED_FIGURES,
    render_bootstrap_distributions,
    render_caption_examples,
    render_caption_metrics,
    render_caption_quality_vs_rank,
    render_compute_cost,
    render_condition_gap,
    render_failure_modes,
    render_failure_rank_matrix,
    render_rank_distribution,
    render_retrieval_comparison,
    render_score_distribution,
    render_training_history,
    write_dataset,
)

logger = logging.getLogger("make_figures")

#: Where the training artefacts land, relative to the repository root.
DEFAULT_TRAINING_DIRS = ("runs/gemma4-e2b-lora",)


def _load(path: Path) -> dict[str, Any] | None:
    """Read a JSON artefact, or say that it is not there."""
    if not path.exists():
        logger.warning("Not found, skipping: %s", path)
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning("Could not read %s (%s).", path, exc)
        return None


#: The splits the pipeline names its artefacts after.
KNOWN_SPLITS = (
    "training",
    "train",
    "validation",
    "development",
    "evaluation",
    "test",
)


def _condition_of(stem: str, prefix: str) -> str:
    """The condition name in an artefact file name.

    The artefacts are named ``<prefix>_<condition>_<split>.json``, so the
    condition is the stem with the prefix and the split removed. The split
    is recognised by name rather than by position, because a condition may
    itself contain an underscore: taking the last token off
    ``failures_gemma4_e2b_dense`` would leave ``gemma4_e2b``, and taking it
    off ``retrieval_zero_shot`` would leave ``zero``.
    """
    name = stem[len(prefix):] if stem.startswith(prefix) else stem
    for split in KNOWN_SPLITS:
        suffix = f"_{split}"
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


@dataclass
class Artefacts:
    """Everything the figures can be built from."""

    summary: dict[str, Any] | None = None
    caption_payloads: dict[str, dict[str, Any]] = field(default_factory=dict)
    caption_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    failure_reports: dict[str, dict[str, Any]] = field(default_factory=dict)
    retrieval_runs: dict[str, dict[str, Any]] = field(default_factory=dict)
    cost_reports: dict[str, dict[str, Any]] = field(default_factory=dict)
    training_history: dict[str, Any] | None = None
    #: The files that were actually read, so the manifest can name them.
    sources: list[str] = field(default_factory=list)
    #: The artefacts that were looked for and not found.
    missing: list[str] = field(default_factory=list)

    def note(self, path: Path, payload: Mapping[str, Any] | None) -> bool:
        """Record a file that was read, or that was missing."""
        if payload is None:
            self.missing.append(str(path))
            return False
        self.sources.append(str(path))
        return True


def collect_artefacts(
    directories: Sequence[Path], training_directories: Sequence[Path] = ()
) -> Artefacts:
    """Gather the artefacts from one or more result directories."""
    artefacts = Artefacts()
    directories = [Path(directory) for directory in directories]

    # The retrieval summary is one artefact and it lives at the root of the
    # results tree. The per-condition directories never hold one, so the miss
    # is recorded once rather than once per directory: a manifest that lists
    # files the project never produces as missing sends the reader looking
    # for something that was never supposed to be there.
    summary_path = directories[0] / "retrieval_summary.json" if directories else None
    for directory in directories:
        path = directory / "retrieval_summary.json"
        if not path.exists():
            continue
        payload = _load(path)
        if artefacts.note(path, payload):
            artefacts.summary = payload
            summary_path = path
            break
    if artefacts.summary is None and summary_path is not None:
        logger.warning("Not found, skipping: %s", summary_path)
        artefacts.missing.append(str(summary_path))

    for directory in directories:
        for path in sorted(directory.glob("captions_*.json")):
            payload = _load(path)
            if artefacts.note(path, payload) and payload is not None:
                artefacts.caption_payloads.setdefault(
                    _condition_of(path.stem, "captions_"), payload
                )
        for path in sorted(directory.glob("caption_metrics_*.json")):
            payload = _load(path)
            if artefacts.note(path, payload) and payload is not None:
                artefacts.caption_metrics.setdefault(
                    _condition_of(path.stem, "caption_metrics_"), payload
                )
        for path in sorted(directory.glob("failures_*.json")):
            payload = _load(path)
            if artefacts.note(path, payload) and payload is not None:
                artefacts.failure_reports.setdefault(path.stem, payload)
        for path in sorted(directory.glob("retrieval_*.json")):
            if path.stem == "retrieval_summary":
                continue
            payload = _load(path)
            if artefacts.note(path, payload) and payload is not None:
                artefacts.retrieval_runs.setdefault(
                    _condition_of(path.stem, "retrieval_"), payload
                )
        for path in sorted(directory.glob("compute_cost*.json")):
            payload = _load(path)
            if artefacts.note(path, payload) and payload is not None:
                artefacts.cost_reports.setdefault(path.name, payload)

    # The training history is one artefact as well, and it is looked for in
    # one place: the run directory the fine-tune stage writes into.
    for directory in training_directories:
        path = Path(directory) / "training_history.json"
        if not path.exists():
            continue
        payload = _load(path)
        if artefacts.note(path, payload):
            artefacts.training_history = payload
            break
    else:
        if training_directories:
            missing = Path(training_directories[0]) / "training_history.json"
            logger.warning("Not found, skipping: %s", missing)
            artefacts.missing.append(str(missing))
    return artefacts


def ranks_by_system(artefacts: Artefacts) -> dict[str, list[int]]:
    """The per-query ranks of every system, keyed by system name."""
    collected: dict[str, list[int]] = {}
    for run in artefacts.retrieval_runs.values():
        ranks = run.get("ranks")
        if not isinstance(ranks, Mapping):
            continue
        for system, values in ranks.items():
            if values and system not in collected:
                collected[str(system)] = [int(value) for value in values]
    return collected


def condition_of_system(system: str) -> str:
    """The condition a retrieval system belongs to.

    The systems are named after the model, the condition and the retriever
    (``gemma4_e2b_zero_shot_dense``), so the condition is the part between
    the model prefix and the retriever. Every comparison in the report is
    between the two conditions, so the figure code needs to be able to tell
    them apart.
    """
    name = system.replace("gemma4_e2b_", "")
    for condition in ("fine_tuned", "zero_shot"):
        if name.startswith(condition):
            return condition
    return name


def per_clip_ranks(artefacts: Artefacts) -> dict[str, dict[str, list[int]]]:
    """The ranks of every system, grouped by the clip the query came from.

    Clotho gives five captions per clip, so a clip contributes five queries
    and therefore five ranks. Grouping by clip is what makes a per-clip
    statistic comparable with a per-clip caption metric.
    """
    collected: dict[str, dict[str, list[int]]] = {}
    for run in artefacts.retrieval_runs.values():
        ranks = run.get("ranks")
        clips = run.get("query_clip_ids")
        if not isinstance(ranks, Mapping) or not isinstance(clips, Mapping):
            continue
        for system, values in ranks.items():
            query_ids = clips.get(system)
            if not isinstance(query_ids, list) or not query_ids:
                continue
            per_clip: dict[str, list[int]] = {}
            for clip, rank in zip(query_ids, values, strict=False):
                per_clip.setdefault(str(clip), []).append(int(rank))
            collected.setdefault(str(system), per_clip)
    return collected


def ranks_by_condition(artefacts: Artefacts) -> dict[str, dict[str, list[int]]]:
    """The per-clip ranks of the caption-based retriever of each condition.

    The dense retriever over the generated captions is the system the report
    is about, so the ranks that go beside a condition's caption quality are
    that condition's dense ranks and no other's. The oracle over the human
    captions is not a candidate: it answers a different question and its
    ranks would say nothing about the captions.
    """
    by_condition: dict[str, dict[str, list[int]]] = {}
    for system, per_clip in per_clip_ranks(artefacts).items():
        if not system.endswith("_dense"):
            continue
        by_condition.setdefault(condition_of_system(system), per_clip)
    return by_condition


def per_clip_caption_metrics(
    artefacts: Artefacts,
) -> dict[str, dict[str, dict[str, float]]]:
    """The per-clip caption metrics of each condition."""
    collected: dict[str, dict[str, dict[str, float]]] = {}
    for condition, payload in artefacts.caption_metrics.items():
        per_clip = payload.get("per_clip")
        if not isinstance(per_clip, Mapping) or not per_clip:
            continue
        rows: dict[str, dict[str, float]] = {}
        for clip, row in per_clip.items():
            if not isinstance(row, Mapping):
                continue
            values: dict[str, float] = {}
            for key, value in row.items():
                try:
                    values[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue
            rows[str(clip)] = values
        if rows:
            collected[condition] = rows
    return collected


def _write_figure(
    name: str,
    dataset: dict[str, Any] | None,
    out: Path,
    written: list[str],
) -> None:
    """Record a figure and its dataset, or say why there was not one."""
    if dataset is None:
        return
    written.append(name)
    write_dataset(dataset, out / "data" / f"{Path(name).stem}.json")


def build_figures(artefacts: Artefacts, out: Path) -> list[str]:
    """Draw every figure the artefacts support, and return their names."""
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    if artefacts.summary is not None:
        summary = artefacts.summary
        _write_figure(
            "retrieval_comparison.png",
            render_retrieval_comparison(summary, out / "retrieval_comparison.png"),
            out,
            written,
        )
        _write_figure(
            "condition_gap.png",
            render_condition_gap(summary, out / "condition_gap.png"),
            out,
            written,
        )
        _write_figure(
            "bootstrap_distributions.png",
            render_bootstrap_distributions(summary, out / "bootstrap_distributions.png"),
            out,
            written,
        )

    if artefacts.failure_reports:
        # One figure per question, with one labelled row per condition inside
        # it. The figure names its own conditions, so its identity does not
        # depend on which condition happened to sort first.
        _write_figure(
            "failure_modes.png",
            render_failure_modes(artefacts.failure_reports, out / "failure_modes.png"),
            out,
            written,
        )
        _write_figure(
            "score_distribution.png",
            render_score_distribution(
                artefacts.failure_reports, out / "score_distribution.png"
            ),
            out,
            written,
        )

    if artefacts.caption_payloads:
        _write_figure(
            "caption_examples.png",
            render_caption_examples(
                artefacts.caption_payloads, out / "caption_examples.png"
            ),
            out,
            written,
        )

    if artefacts.caption_metrics:
        _write_figure(
            "caption_metrics.png",
            render_caption_metrics(
                artefacts.caption_metrics, out / "caption_metrics.png"
            ),
            out,
            written,
        )

    if artefacts.training_history is not None:
        _write_figure(
            "training_history.png",
            render_training_history(
                artefacts.training_history, out / "training_history.png"
            ),
            out,
            written,
        )

    systems = ranks_by_system(artefacts)
    if systems:
        _write_figure(
            "rank_distribution.png",
            render_rank_distribution(systems, out / "rank_distribution.png"),
            out,
            written,
        )

    quality = per_clip_caption_metrics(artefacts)
    condition_ranks = ranks_by_condition(artefacts)
    if quality and condition_ranks:
        _write_figure(
            "caption_quality_vs_rank.png",
            render_caption_quality_vs_rank(
                quality, condition_ranks, out / "caption_quality_vs_rank.png"
            ),
            out,
            written,
        )

    system_ranks = per_clip_ranks(artefacts)
    if artefacts.failure_reports and system_ranks:
        _write_figure(
            "failure_rank_matrix.png",
            render_failure_rank_matrix(
                artefacts.failure_reports, system_ranks, out / "failure_rank_matrix.png"
            ),
            out,
            written,
        )

    if artefacts.cost_reports:
        report = artefacts.cost_reports[sorted(artefacts.cost_reports)[0]]
        _write_figure(
            "compute_cost.png",
            render_compute_cost(report, out / "compute_cost.png"),
            out,
            written,
        )

    return written


def build_manifest(artefacts: Artefacts, written: Sequence[str]) -> dict[str, Any]:
    """The manifest of the figures, their datasets and their inputs."""
    return {
        "figures": [
            {
                "figure": name,
                "dataset": f"data/{Path(name).stem}.json",
            }
            for name in written
        ],
        "artefacts_read": sorted(set(artefacts.sources)),
        "artefacts_missing": sorted(set(artefacts.missing)),
        "conditions": {
            "captions": sorted(artefacts.caption_payloads),
            "caption_metrics": sorted(artefacts.caption_metrics),
            "retrieval": sorted(artefacts.retrieval_runs),
            "failures": sorted(artefacts.failure_reports),
        },
        "rejected_figures": REJECTED_FIGURES,
        "note": (
            "Each figure's dataset is the numbers it was drawn from. The "
            "rejected figures were considered and not produced, with the "
            "reason, so the omission is on the record rather than inferred "
            "from a missing file."
        ),
    }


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
            "  <training>/training_history.json"
        )
        return 1
    print(f"\nWrote {len(written)} figure(s) to {args.out}:")
    for name in written:
        print(f"  {args.out / name}")
    print(f"  {args.out / 'eda_report.json'} (manifest)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
