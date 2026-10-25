"""The report's measured tables, rendered from the artefacts.

Every number the report prints is produced here from a file on disk. The
report states the structure of each table; this module supplies the numbers,
and it will only print a number it found in an artefact. A metric that was
not measured is printed as such, with the reason the artefact gives, because
a blank cell and an invented number look the same to a reader and only one of
them is honest.

The tables sit in the report between HTML comments, so the generator can
replace them without touching the prose around them. That keeps the prose
under version control and the numbers under the artefacts' version control,
which is the arrangement a reviewer can check: every figure in the report
can be traced to a file, and a file that changes changes the report.

The retrieval intervals are bootstrapped here rather than read from the
summary, because the summary bootstraps the dense retriever of each
condition and the report also shows a BM25 control and an oracle. The
settings come from the summary when there is one, so the intervals printed
here are the same intervals the summary holds, computed the same way.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..constants import CLAP_SYSTEM_NAME
from ..metrics.stats import BootstrapResult, bootstrap_ci
from .artefacts import Artefacts, condition_of_system
from .summary import compare_pair, per_query_scores

logger = logging.getLogger(__name__)

#: The conditions the report compares, in report order.
CONDITIONS = ("zero_shot", "fine_tuned")

#: How a condition is named in a table header.
CONDITION_LABELS = {"zero_shot": "Zero-shot", "fine_tuned": "Fine-tuned"}

#: The caption metrics the results table leads with, and how they are named.
CAPTION_METRICS: tuple[tuple[str, str], ...] = (
    ("CIDEr", "CIDEr"),
    ("SPICE", "SPICE"),
    ("METEOR", "METEOR"),
    ("BERTScore_F1", "BERTScore (rescaled)"),
)

#: The published reference bands for the Clotho evaluation split, as quoted in
#: the report. These are literature values, not measurements, so they are
#: written down here rather than read from an artefact.
PUBLISHED_BANDS = {
    "CIDEr": "0.55-0.65",
    "SPICE": "0.11-0.14",
    "METEOR": "0.25-0.28",
}

#: The retrieval systems the results table reports, in report order.
#:
#: The dedicated audio-text system is named by a constant rather than written
#: out here, because the evaluation writes the name and this table reads it.
#: Two spellings of one system produce an empty row and a duplicate one, and
#: the duplicate is the kind of thing a reader does not notice.
REPORTED_SYSTEMS = (
    "gemma4_e2b_zero_shot_dense",
    "gemma4_e2b_fine_tuned_dense",
    "gemma4_e2b_zero_shot_bm25",
    "gemma4_e2b_fine_tuned_bm25",
    "oracle_human_captions",
    CLAP_SYSTEM_NAME,
)

#: The retrieval metrics the results table shows.
RETRIEVAL_METRICS = ("R@1", "R@5", "R@10")

#: The metrics the fine-tuning contrast shows.
CONTRAST_METRICS = ("R@1", "R@5", "R@10", "mAP@10")

#: The K values the scores are computed at.
RECALL_AT = (1, 5, 10)
MAP_AT = (10,)

#: The failure categories, in the order the report lists them, with the
#: remedy the report gives for each.
FAILURE_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("lexical_mismatch", "fuse rankings, or add a cross-encoder"),
    ("caption_omits_detail", "richer captions, or several per clip"),
    ("ambiguous_gallery", "not a captioner defect"),
    ("caption_too_generic", "fine-tune on the target vocabulary"),
    ("gallery_confusion", "fine-grained acoustic discrimination"),
    ("wrong_audio_content", "check preprocessing and grounding"),
)

#: The cost rows the report leads with, in order. A row that was not measured
#: is printed as such rather than dropped, so the reader can see which parts
#: of the pipeline the accounting covers.
COST_ROLES = ("caption_zero_shot", "finetune", "caption_fine_tuned", "retrieval_*")

#: The cost reports that are measured but kept out of the total.
#:
#: The failure analysis re-runs retrieval from scratch because the query
#: embeddings are not persisted, so its bill is a second payment for work the
#: evaluation stage already paid for. Adding it to the total would count
#: that work twice.
EXCLUDED_COST_MARKER = "failure_analysis"

#: The generated blocks of the report, in the order they appear.
BLOCKS = ("captioning", "retrieval", "contrast", "cost", "failures")


@dataclass(frozen=True)
class BootstrapSettings:
    """The bootstrap settings the intervals are built with.

    The settings have to match the ones the evaluation used, or the interval
    printed in the report is not the interval the summary holds. The summary
    records them, so they are read from it when it is there.
    """

    n_resamples: int = 10_000
    confidence_level: float = 0.95
    seed: int = 3407
    unit: str = "clip"

    @classmethod
    def from_summary(cls, summary: Mapping[str, Any] | None) -> BootstrapSettings:
        """The settings the saved summary was built with."""
        if not summary:
            return cls()
        block = summary.get("bootstrap") or {}
        return cls(
            n_resamples=int(block.get("n_resamples", 10_000)),
            confidence_level=float(block.get("confidence_level", 0.95)),
            seed=int(block.get("seed", 3407)),
            unit=str(block.get("unit_of_resampling", "clip")),
        )


def _short_reason(reason: str, limit: int = 240) -> str:
    """A reason short enough to read in a footnote but long enough to act on.

    The scorer reports a missing jar with the whole path to it, and the path
    says more about the cluster the run happened on than it does about the
    metric that could not be scored. The file name is what identifies it, so
    the directory part is dropped. The exception class is dropped for the
    same reason: "FileNotFoundError:" in front of "Cannot find JAR file"
    tells a reader nothing the sentence after it does not already say.
    """
    text = " ".join(reason.split())
    text = re.sub(r"/[\w.\-/]*?([\w.\-]+\.jar)", r"\1", text)
    text = re.sub(r"^\w*(?:Error|Exception|Warning):\s*", "", text)
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."


def _caption_metrics(artefacts: Artefacts) -> list[tuple[str, str]]:
    """The caption metrics the table reports, the headline ones first."""
    ordered: list[tuple[str, str]] = list(CAPTION_METRICS)
    seen = {key for key, _ in ordered}
    for payload in artefacts.caption_metrics.values():
        for key in payload.get("metrics") or {}:
            if key in seen:
                continue
            seen.add(key)
            ordered.append((str(key), str(key)))
    return ordered


def _caption_value(artefacts: Artefacts, condition: str, metric: str) -> str:
    """One cell of the captioning table."""
    payload = artefacts.caption_metrics.get(condition)
    if payload is None:
        return "not measured"
    metrics = payload.get("metrics") or {}
    if metric not in metrics:
        return "not measured"
    try:
        return f"{float(metrics[metric]):.4f}"
    except (TypeError, ValueError):
        return "not measured"


def captioning_table(artefacts: Artefacts) -> list[str]:
    """The captioning table: both conditions against the published bands."""
    lines = [
        "| Metric | Zero-shot | Fine-tuned | Published band |",
        "|---|---|---|---|",
    ]
    for key, label in _caption_metrics(artefacts):
        cells = [_caption_value(artefacts, condition, key) for condition in CONDITIONS]
        band = PUBLISHED_BANDS.get(key, "-")
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {band} |")
    return lines


def captioning_notes(artefacts: Artefacts) -> list[str]:
    """Why each metric was skipped, and what the scorer flagged."""
    notes: list[str] = list(_tokenisation_notes(artefacts))
    for condition in CONDITIONS:
        payload = artefacts.caption_metrics.get(condition)
        if payload is None:
            continue
        skipped = payload.get("skipped") or {}
        for metric, reason in skipped.items():
            notes.append(f"- **{metric}** ({condition}): {_short_reason(str(reason))}")
    for condition in CONDITIONS:
        payload = artefacts.caption_metrics.get(condition)
        if payload is None:
            continue
        for metric, flag in (payload.get("out_of_range_flags") or {}).items():
            notes.append(f"- **{metric}** ({condition}) is out of range: {_short_reason(str(flag))}")
    return notes


def _tokenisation_notes(artefacts: Artefacts) -> list[str]:
    """The tokenisation convention the scores were computed with.

    The convention decides whether the numbers can be compared with the
    published ones at all, and the suite falls back to splitting on whitespace
    when the Stanford tokenizer is not there without failing, so the convention
    is named under the table rather than left in the artefact for a reader to
    go and find.
    """
    by_convention: dict[str, list[str]] = {}
    for condition in CONDITIONS:
        payload = artefacts.caption_metrics.get(condition)
        if payload is None:
            continue
        tokenisation = (payload.get("implementations") or {}).get("tokenisation")
        if not tokenisation:
            continue
        by_convention.setdefault(str(tokenisation), []).append(condition)
    return [
        f"- The {', '.join(conditions)} captions were scored with the {tokenisation} tokeniser."
        for tokenisation, conditions in by_convention.items()
    ]


def _system_scores(
    artefacts: Artefacts, system: str
) -> tuple[dict[str, np.ndarray] | None, list[str]]:
    """The per-query scores of a system and the clip each query came from."""
    for payload in artefacts.retrieval_runs.values():
        ranks = (payload.get("ranks") or {}).get(system)
        clips = (payload.get("query_clip_ids") or {}).get(system)
        if not ranks or not clips or len(ranks) != len(clips):
            continue
        scores = per_query_scores(ranks, RECALL_AT, MAP_AT)
        return scores, [str(clip) for clip in clips]
    return None, []


def _reported_systems(artefacts: Artefacts) -> list[str]:
    """The systems the table reports: the known ones, then any it finds."""
    systems = list(REPORTED_SYSTEMS)
    for payload in artefacts.retrieval_runs.values():
        for system in payload.get("ranks") or {}:
            if system not in systems:
                systems.append(str(system))
    return systems


def _measured_systems(artefacts: Artefacts) -> set[str]:
    """The reported systems this run actually scored.

    The criterion is the one the table itself uses, so a system that carries
    numbers in the table is never described as unmeasured and the other way
    round.
    """
    measured: set[str] = set()
    for system in _reported_systems(artefacts):
        scores, _ = _system_scores(artefacts, system)
        if scores is not None:
            measured.add(system)
    return measured


def retrieval_notes(artefacts: Artefacts) -> list[str]:
    """Which rows this run did not measure, and what the reference row is.

    Whether a row holds numbers is a fact about the run, not about the
    method, so it is read from the artefacts and written under the table
    rather than stated in the prose. Prose that says "this was not run" is
    true until the model is measured and false afterwards, and a report that
    says something false about its own results is worse than one that says
    nothing.
    """
    notes: list[str] = []
    measured = _measured_systems(artefacts)
    for system in _reported_systems(artefacts):
        if system in measured:
            continue
        if system == CLAP_SYSTEM_NAME:
            notes.append(
                f"- `{system}` was not measured in this run. It is the "
                "dedicated audio-text model: it embeds the waveform directly "
                "and never sees a caption, so it is measured only when the run "
                "asks for it (`WITH_CLAP=1` in `run_pipeline_chui.sh`, "
                "`--with-clap` in `scripts/run_retrieval_eval.py`) and its "
                "weights are on the machine. The row is left in place and "
                "marked rather than removed, so the comparison a reader would "
                "want is on the record as missing."
            )
        else:
            notes.append(f"- `{system}` was not measured in this run.")
    if CLAP_SYSTEM_NAME in measured:
        notes.append(
            f"- `{CLAP_SYSTEM_NAME}` is the dedicated audio-text model: it "
            "embeds the waveform directly and never sees a caption, so it is "
            "the reference point the caption-based rows are read against. It "
            "does not depend on the condition and was measured once."
        )
    return notes


def retrieval_intervals(
    artefacts: Artefacts, settings: BootstrapSettings
) -> dict[str, dict[str, BootstrapResult]]:
    """The bootstrap interval of every reported system and metric."""
    intervals: dict[str, dict[str, BootstrapResult]] = {}
    for system in _reported_systems(artefacts):
        scores, groups = _system_scores(artefacts, system)
        if scores is None:
            continue
        per_metric: dict[str, BootstrapResult] = {}
        for metric in RETRIEVAL_METRICS:
            values = scores.get(metric)
            if values is None:
                continue
            per_metric[metric] = bootstrap_ci(
                values,
                name=f"{system}:{metric}",
                groups=groups,
                n_resamples=settings.n_resamples,
                confidence_level=settings.confidence_level,
                seed=settings.seed,
                unit=settings.unit,
            )
        intervals[system] = per_metric
    return intervals


def retrieval_table(
    artefacts: Artefacts, settings: BootstrapSettings
) -> list[str]:
    """The retrieval table: every system under Protocol B, with intervals."""
    intervals = retrieval_intervals(artefacts, settings)
    lines = [
        "| System | R@1 | R@5 | R@10 |",
        "|---|---|---|---|",
    ]
    for system in _reported_systems(artefacts):
        cells = []
        for metric in RETRIEVAL_METRICS:
            result = intervals.get(system, {}).get(metric)
            if result is None:
                cells.append("not run")
                continue
            cells.append(
                f"{result.estimate:.4f} "
                f"[{result.ci_low:.4f}, {result.ci_high:.4f}]"
            )
        lines.append(f"| `{system}` | " + " | ".join(cells) + " |")
    return lines


def contrast_table(artefacts: Artefacts, settings: BootstrapSettings) -> list[str]:
    """The paired contrast between the two conditions.

    The difference is taken fine-tuned minus zero-shot, and the pairing is
    over clips, because both arms were scored on the same clips and the
    between-clip variance dominates the comparison.
    """
    lines = [
        "| Metric | Difference (fine-tuned minus zero-shot) | Cohen's dz | Verdict |",
        "|---|---|---|---|",
    ]
    scores_a, groups_a = _system_scores(artefacts, "gemma4_e2b_fine_tuned_dense")
    scores_b, groups_b = _system_scores(artefacts, "gemma4_e2b_zero_shot_dense")
    if scores_a is None or scores_b is None or groups_a != groups_b:
        for metric in CONTRAST_METRICS:
            lines.append(f"| {metric} | not measured | - | - |")
        return lines

    comparison = compare_pair(
        scores_a,
        scores_b,
        groups_a,
        label_a="fine_tuned",
        label_b="zero_shot",
        n_resamples=settings.n_resamples,
        confidence_level=settings.confidence_level,
        seed=settings.seed,
    )
    delta_key = "delta_fine_tuned_minus_zero_shot"
    for metric in CONTRAST_METRICS:
        entry = comparison.get(metric)
        if entry is None:
            lines.append(f"| {metric} | not measured | - | - |")
            continue
        delta = entry["per_condition"][delta_key]
        lines.append(
            f"| {metric} | {delta['estimate']:.4f} "
            f"[{delta['ci_low']:.4f}, {delta['ci_high']:.4f}] | "
            f"{entry['cohen_dz']:.3f} | {entry['verdict']} |"
        )
    return lines


def _condition_in(text: str) -> str | None:
    """The condition named in a piece of text, if any."""
    lowered = text.lower()
    if "zero_shot" in lowered or "zeroshot" in lowered or "zero-shot" in lowered:
        return "zero_shot"
    if "fine_tuned" in lowered or "finetuned" in lowered or "fine-tuned" in lowered:
        return "fine_tuned"
    return None


def _cost_role(stage: str, path: str) -> str:
    """The report row a cost stage belongs to."""
    lowered = stage.lower()
    if lowered.startswith("retrieval"):
        return "retrieval_*"
    if "finetune" in lowered or "fine_tune" in lowered:
        return "finetune"
    if "caption" in lowered:
        condition = _condition_in(stage) or _condition_in(path)
        return f"caption_{condition}" if condition else "caption"
    return stage


def _empty_cost_row() -> dict[str, Any]:
    """A cost row with nothing measured in it yet."""
    return {
        "wall_clock_s": 0.0,
        "cost_usd": 0.0,
        "peak_gpu_gb": 0.0,
        "gpu": "-",
        "stages": 0,
    }


def _cost_rows(artefacts: Artefacts) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """The cost rows that enter the total, and the ones kept out of it.

    A stage is identified by the report it came from and by its own name, so
    two conditions that each keep a file called ``compute_cost.json`` do not
    collapse into one row.
    """
    rows: dict[str, dict[str, Any]] = {}
    excluded: dict[str, Any] = _empty_cost_row()
    for path, payload in artefacts.cost_reports.items():
        for stage in payload.get("stages") or []:
            if not isinstance(stage, Mapping):
                continue
            name = str(stage.get("stage") or "")
            wall_clock = float(stage.get("wall_clock_s") or 0.0)
            cost = float(stage.get("cost_usd") or 0.0)
            peak = float(stage.get("peak_gpu_gb") or 0.0)
            gpu = str(stage.get("gpu_name") or "-")
            if EXCLUDED_COST_MARKER in path:
                excluded["wall_clock_s"] += wall_clock
                excluded["cost_usd"] += cost
                excluded["peak_gpu_gb"] = max(excluded["peak_gpu_gb"], peak)
                excluded["stages"] += 1
                continue
            role = _cost_role(name, path)
            row = rows.setdefault(role, _empty_cost_row())
            row["wall_clock_s"] += wall_clock
            row["cost_usd"] += cost
            row["peak_gpu_gb"] = max(row["peak_gpu_gb"], peak)
            row["stages"] += 1
            if row["gpu"] == "-" and gpu != "-":
                row["gpu"] = gpu

    # The training run writes its cost into its own outcome file rather than
    # into a cost report, so it is read from there. It is added only when no
    # cost report already carries a fine-tune stage, because two records of
    # the same run would be counted twice.
    outcome = artefacts.training_outcome or {}
    stage_cost = outcome.get("cost")
    if "finetune" not in rows and isinstance(stage_cost, Mapping):
        rows["finetune"] = {
            "wall_clock_s": float(stage_cost.get("wall_clock_s") or 0.0),
            "cost_usd": float(stage_cost.get("cost_usd") or 0.0),
            "peak_gpu_gb": float(stage_cost.get("peak_gpu_gb") or 0.0),
            "gpu": str(stage_cost.get("gpu_name") or "-"),
            "stages": 1,
        }
    elif "finetune" not in rows and float(outcome.get("train_runtime_s") or 0.0):
        # The run was recorded but not priced, because the accelerator it ran
        # on was not named. Its hours were measured, so the row shows them and
        # the price cell says it is not priced. A zero would read as a stage
        # that cost nothing, which is not what happened.
        rows["finetune"] = {
            "wall_clock_s": float(outcome.get("train_runtime_s") or 0.0),
            "cost_usd": None,
            "peak_gpu_gb": float(outcome.get("peak_gpu_gb") or 0.0),
            "gpu": "not named",
            "stages": 1,
        }
    return rows, excluded


def _cost_cell(row: Mapping[str, Any] | None) -> tuple[str, str, str, str]:
    """The four measured cells of a cost row."""
    if row is None:
        return ("not measured in this run", "-", "-", "-")
    minutes = row["wall_clock_s"] / 60.0
    peak = row["peak_gpu_gb"]
    cost = row["cost_usd"]
    return (
        f"{minutes:.1f} min",
        str(row["gpu"]),
        f"{peak:.2f} GB" if peak else "-",
        "not priced" if cost is None else f"{cost:.4f}",
    )


def cost_table(artefacts: Artefacts) -> list[str]:
    """The compute cost table: what each stage cost, and the total.

    Every row the report promises is printed, whether or not it was measured.
    A row that was not measured says so, because a missing row reads as an
    oversight while a row that says it was not measured reads as a fact about
    the run.
    """
    rows, excluded = _cost_rows(artefacts)
    roles = list(COST_ROLES)
    roles += [role for role in sorted(rows) if role not in COST_ROLES]

    lines = [
        "| Stage | Wall clock | GPU | Peak VRAM | Cost (USD) |",
        "|---|---|---|---|---|",
    ]
    total_wall = 0.0
    total_cost = 0.0
    total_peak = 0.0
    total_gpu = "-"
    unpriced = 0
    for role in roles:
        row = rows.get(role)
        wall, gpu, peak, cost = _cost_cell(row)
        lines.append(f"| `{role}` | {wall} | {gpu} | {peak} | {cost} |")
        if row is None:
            continue
        total_wall += row["wall_clock_s"]
        if row["cost_usd"] is None:
            unpriced += 1
        else:
            total_cost += row["cost_usd"]
        total_peak = max(total_peak, row["peak_gpu_gb"])
        if total_gpu == "-" and str(row["gpu"]) != "-":
            total_gpu = str(row["gpu"])
    # The total is a floor when the training run's cost is not in it: either
    # the run's own record was not found, or it was found but could not be
    # priced because the accelerator it ran on was not named. A row that was
    # measured but not priced is in the total's hours and not in its dollars.
    finetune = rows.get("finetune")
    floor = " (floor)" if unpriced or finetune is None else ""
    lines.append(
        f"| **Total** | {total_wall / 60.0:.1f} min | {total_gpu} | "
        f"{total_peak:.2f} GB | **{total_cost:.4f}**{floor} |"
    )
    if excluded["stages"]:
        wall, gpu, peak, cost = _cost_cell(excluded)
        lines.append(
            "| *failure-analysis re-run (not in the total)* | "
            f"{wall} | {gpu} | {peak} | {cost} |"
        )
    return lines


def cost_notes(artefacts: Artefacts) -> list[str]:
    """The rate the dollars were computed at, and what the total excludes."""
    notes: list[str] = []
    rates: dict[str, float] = {}
    for payload in artefacts.cost_reports.values():
        for stage in payload.get("stages") or []:
            if not isinstance(stage, Mapping):
                continue
            gpu = str(stage.get("gpu_name") or "")
            rate = stage.get("gpu_hourly_usd")
            if gpu and rate is not None:
                rates[gpu] = float(rate)
    for gpu, rate in sorted(rates.items()):
        notes.append(f"- {gpu} at ${rate:.2f} per accelerator-hour.")
    rows, excluded = _cost_rows(artefacts)
    # Where the fine-tune row came from is a fact about the artefacts, and it
    # decides whether the total is the whole bill or a floor, so it is written
    # here rather than in the prose, where it would go stale the moment the
    # training record was found.
    finetune = rows.get("finetune")
    if finetune is None:
        notes.append(
            "- The training run's own record was not found, so the `finetune` "
            "row is marked not measured and the total is a floor on the "
            "compute this study spent."
        )
    elif finetune["cost_usd"] is None:
        notes.append(
            "- The `finetune` row carries the hours the training run took, but "
            "they are not priced: the accelerator it ran on was not named, so "
            "the total is a floor on the compute this study spent."
        )
    else:
        notes.append(
            "- The `finetune` row is the training run's own record, read from "
            "its `training_outcome.json`, so the training run is counted once "
            "and only once."
        )
    if excluded["stages"]:
        notes.append(
            f"- The failure-analysis re-run ({excluded['stages']} stages, "
            f"${excluded['cost_usd']:.4f}) is listed but kept out of the total, "
            "because it repeats retrieval the evaluation stage had already paid "
            "for."
        )
    return notes


def _failure_reports(artefacts: Artefacts) -> dict[str, dict[str, Any]]:
    """The failure reports, keyed by the condition they belong to."""
    reports: dict[str, dict[str, Any]] = {}
    for stem, payload in artefacts.failure_reports.items():
        system = stem[len("failures_") :] if stem.startswith("failures_") else stem
        reports.setdefault(condition_of_system(system), payload)
    return reports


def _failure_categories(reports: Mapping[str, dict[str, Any]]) -> list[str]:
    """The categories the table reports, the known ones first."""
    ordered = [name for name, _ in FAILURE_CATEGORIES]
    for payload in reports.values():
        for name in payload.get("category_shares") or {}:
            if name not in ordered:
                ordered.append(str(name))
    return ordered


def failure_table(artefacts: Artefacts) -> list[str]:
    """The failure table: the share of failures in each category."""
    reports = _failure_reports(artefacts)
    remedies = dict(FAILURE_CATEGORIES)
    lines = [
        "| Category | Share (zero-shot) | Mean rank (zero-shot) "
        "| Share (fine-tuned) | Mean rank (fine-tuned) | Remedy |",
        "|---|---|---|---|---|---|",
    ]
    for category in _failure_categories(reports):
        cells = []
        for condition in CONDITIONS:
            payload = reports.get(condition) or {}
            shares = payload.get("category_shares") or {}
            ranks = payload.get("mean_rank_by_category") or {}
            if category not in shares:
                cells.append("not observed")
                cells.append("-")
                continue
            cells.append(f"{float(shares[category]):.4f}")
            if category in ranks:
                cells.append(f"{float(ranks[category]):.1f}")
            else:
                cells.append("-")
        remedy = remedies.get(category, "-")
        lines.append(f"| `{category}` | " + " | ".join(cells) + f" | {remedy} |")
    return lines


def failure_notes(artefacts: Artefacts) -> list[str]:
    """How many queries failed, and over how many, for each condition."""
    notes: list[str] = []
    for condition in CONDITIONS:
        payload = _failure_reports(artefacts).get(condition)
        if payload is None:
            continue
        failures = int(payload.get("n_failures") or 0)
        queries = int(payload.get("n_queries") or 0)
        threshold = int(payload.get("failure_threshold") or 10)
        system = str(payload.get("system") or "the dense retriever")
        if queries:
            share = failures / queries
            notes.append(
                f"- `{system}` ({condition}): {failures:,} of {queries:,} queries "
                f"ranked below {threshold} ({share:.1%})."
            )
        else:
            notes.append(f"- `{system}` ({condition}): {failures:,} failures.")
    return notes


def build_blocks(
    artefacts: Artefacts, settings: BootstrapSettings | None = None
) -> dict[str, list[str]]:
    """Every generated block of the report."""
    settings = settings or BootstrapSettings.from_summary(artefacts.summary)
    captioning = captioning_table(artefacts)
    notes = captioning_notes(artefacts)
    failures = failure_table(artefacts)
    failure_notes_lines = failure_notes(artefacts)
    cost = cost_table(artefacts)
    cost_notes_lines = cost_notes(artefacts)
    retrieval = retrieval_table(artefacts, settings)
    retrieval_notes_lines = retrieval_notes(artefacts)
    return {
        "captioning": captioning + ([""] + notes if notes else []),
        "retrieval": retrieval + ([""] + retrieval_notes_lines if retrieval_notes_lines else []),
        "contrast": contrast_table(artefacts, settings),
        "cost": cost + ([""] + cost_notes_lines if cost_notes_lines else []),
        "failures": failures + ([""] + failure_notes_lines if failure_notes_lines else []),
    }


def markers(name: str) -> tuple[str, str]:
    """The comment pair that delimits a generated block."""
    return f"<!-- BEGIN GENERATED: {name} -->", f"<!-- END GENERATED: {name} -->"


def render_report(text: str, blocks: Mapping[str, Sequence[str]]) -> str:
    """Replace every generated block in the report with the rendered tables.

    Raises:
        ValueError: If the report does not carry the block. A report without
            the marker cannot be filled in, and silently leaving the old
            numbers in place would be worse than refusing.
    """
    for name, lines in blocks.items():
        begin, end = markers(name)
        start = text.find(begin)
        stop = text.find(end)
        if start < 0 or stop < 0:
            raise ValueError(
                f"The report has no generated block for {name!r}. It needs "
                f"the line {begin} and the line {end}."
            )
        if stop < start:
            raise ValueError(
                f"The generated block for {name!r} closes before it opens."
            )
        body = "\n".join(lines)
        text = text[: start + len(begin)] + "\n" + body + "\n" + text[stop:]
    return text


def blank_blocks(text: str) -> str:
    """The report with every generated block emptied and its markers kept.

    A report that is about to be filled in from a fresh run must not carry the
    numbers of an earlier one. The prose is the part that is written by hand
    and the tables are the part the artefacts produce, so a rebuild starts
    from the prose alone and lets the generator put its own numbers in.

    This is also what makes the guard in ``make_report.py`` mean what it
    says. The guard refuses a rebuild that would take measured cells away, so
    a report built from the prose of a repository whose committed tables hold
    a full run's numbers would be refused for exactly the reason it should
    be: it was about to replace them with a different run's.

    Raises:
        ValueError: If the report does not carry every block. A report that
            cannot be filled in is not a report with empty tables, it is a
            report with a different shape, and blanking it would hide that.
    """
    for name in BLOCKS:
        begin, end = markers(name)
        start = text.find(begin)
        stop = text.find(end)
        if start < 0 or stop < 0:
            raise ValueError(
                f"The report has no generated block for {name!r}. It needs "
                f"the line {begin} and the line {end}."
            )
        if stop < start:
            raise ValueError(
                f"The generated block for {name!r} closes before it opens."
            )
        text = text[: start + len(begin)] + "\n" + text[stop:]
    return text


def stale_blocks(text: str, blocks: Mapping[str, Sequence[str]]) -> list[str]:
    """The generated blocks whose content does not match the artefacts."""
    stale: list[str] = []
    for name in blocks:
        begin, end = markers(name)
        start = text.find(begin)
        stop = text.find(end)
        if start < 0 or stop < 0:
            stale.append(name)
            continue
        current = text[start + len(begin) : stop].strip("\n")
        wanted = "\n".join(blocks[name]).strip("\n")
        if current != wanted:
            stale.append(name)
    return stale


#: The cells a table writes when the metric behind them was not measured. A
#: table never leaves a cell blank, because a blank cell and a number look the
#: same to a reader and only one of them is a fact.
EMPTY_CELLS = frozenset(
    {"not measured", "not measured in this run", "not observed", "not run"}
)


def _measured_cells(lines: Iterable[str]) -> int:
    """The cells of a block that carry a measurement.

    A cell counts when it holds something other than an empty state and
    other than a rule, which is what the tables write for a cell they have
    nothing to say about. The header and the rule under it count too, and
    that is deliberate: they are the same in every version of a table, so
    they cancel out of any comparison between two of them.
    """
    count = 0
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        for cell in stripped.strip("|").split("|"):
            text = cell.strip()
            if not text or set(text) <= {"-"}:
                continue
            if text in EMPTY_CELLS:
                continue
            count += 1
    return count


def measured_cells(
    text: str, blocks: Mapping[str, Sequence[str]]
) -> dict[str, tuple[int, int]]:
    """The measured cells of every block: the report's now, the artefacts'.

    The pair is the count in the report as it stands and the count the
    artefacts would produce. A block the report does not carry is left out,
    because there is nothing to compare it against.
    """
    counts: dict[str, tuple[int, int]] = {}
    for name, lines in blocks.items():
        begin, end = markers(name)
        start = text.find(begin)
        stop = text.find(end)
        if start < 0 or stop < 0:
            continue
        current = text[start + len(begin) : stop]
        counts[name] = (
            _measured_cells(current.splitlines()),
            _measured_cells(lines),
        )
    return counts


def lost_measurements(
    text: str, blocks: Mapping[str, Sequence[str]]
) -> dict[str, tuple[int, int]]:
    """The blocks that would lose a measured cell if they were rewritten now.

    This is the failure mode of rebuilding a report from a partial set of
    artefacts. The generator is honest, so it writes *not measured* for
    everything it cannot find, and a report rebuilt from a directory that
    holds only the caption scores loses its retrieval intervals, its compute
    cost and its failure analysis without ever saying that it did. The
    numbers a full run produced are the deliverable, so the rebuild is
    refused rather than allowed to replace them with cells that report
    nothing.

    The count is of cells rather than of tables, because a table can gain
    rows: a metric that only the newer artefacts have adds a row, and a row
    that was never in the report cannot be a loss.
    """
    return {
        name: (before, after)
        for name, (before, after) in measured_cells(text, blocks).items()
        if after < before
    }
