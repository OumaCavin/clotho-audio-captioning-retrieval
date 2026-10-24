"""The artefacts the report and the figures are built from.

The pipeline writes its results as JSON files, one per stage, and both the
report and the figures are derived from them. Both need to find the same
files and read the same names out of them, so the search lives here rather
than in either consumer: a reader asking where a number came from is asking
the same question of the table and of the picture, and it deserves one
answer.

The search is recursive. A result tree holds the artefacts of more than one
layout: the per-condition directories an earlier run used sit beside the
flat layout the current one writes, and a report that silently dropped half
its inputs would be worse than one that names every file it read.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The splits the pipeline names its artefacts after.
KNOWN_SPLITS = (
    "training",
    "train",
    "validation",
    "development",
    "evaluation",
    "test",
)


def read_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON artefact, or say that it is not there."""
    if not path.exists():
        logger.warning("Not found, skipping: %s", path)
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning("Could not read %s (%s).", path, exc)
        return None
    if not isinstance(payload, dict):
        logger.warning("%s does not hold a JSON object.", path)
        return None
    return payload


def condition_of(stem: str, prefix: str) -> str:
    """The condition name in an artefact file name.

    The artefacts are named ``<prefix>_<condition>_<split>.json``, so the
    condition is the stem with the prefix and the split removed. The split
    is recognised by name rather than by position, because a condition may
    itself contain an underscore: taking the last token off
    ``failures_gemma4_e2b_dense`` would leave ``gemma4_e2b``, and taking it
    off ``retrieval_zero_shot`` would leave ``zero``.
    """
    name = stem[len(prefix) :] if stem.startswith(prefix) else stem
    for split in KNOWN_SPLITS:
        suffix = f"_{split}"
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


@dataclass
class Artefacts:
    """Everything the figures and the report can be built from.

    Attributes:
        summary: The retrieval summary, if one was found.
        caption_payloads: The generated captions, keyed by condition.
        caption_metrics: The captioning scores, keyed by condition.
        failure_reports: The failure analyses, keyed by artefact name.
        retrieval_runs: The per-condition retrieval evaluations, keyed by
            condition.
        cost_reports: The compute cost reports, keyed by their path relative
            to the searched directory. The key is a path rather than a file
            name because two conditions each keep a file called
            ``compute_cost.json``, and one of them quietly replacing the
            other would hide a stage from the report.
        training_history: The fine-tune history, if one was found.
        training_outcome: The fine-tune outcome, if one was found. It carries
            the measured cost of the training run, which is the only place
            that cost is written down.
        sources: The files that were read.
        missing: The files that were looked for and not found.
    """

    summary: dict[str, Any] | None = None
    caption_payloads: dict[str, dict[str, Any]] = field(default_factory=dict)
    caption_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    failure_reports: dict[str, dict[str, Any]] = field(default_factory=dict)
    retrieval_runs: dict[str, dict[str, Any]] = field(default_factory=dict)
    cost_reports: dict[str, dict[str, Any]] = field(default_factory=dict)
    training_history: dict[str, Any] | None = None
    training_outcome: dict[str, Any] | None = None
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


def _relative(path: Path, root: Path) -> str:
    """The path of an artefact relative to the directory it was found under."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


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
        payload = read_json(path)
        if artefacts.note(path, payload):
            artefacts.summary = payload
            summary_path = path
            break
    if artefacts.summary is None and summary_path is not None:
        logger.warning("Not found, skipping: %s", summary_path)
        artefacts.missing.append(str(summary_path))

    for directory in directories:
        for path in sorted(directory.rglob("captions_*.json")):
            payload = read_json(path)
            if artefacts.note(path, payload) and payload is not None:
                artefacts.caption_payloads.setdefault(
                    condition_of(path.stem, "captions_"), payload
                )
        for path in sorted(directory.rglob("caption_metrics_*.json")):
            payload = read_json(path)
            if artefacts.note(path, payload) and payload is not None:
                artefacts.caption_metrics.setdefault(
                    condition_of(path.stem, "caption_metrics_"), payload
                )
        for path in sorted(directory.rglob("failures_*.json")):
            payload = read_json(path)
            if artefacts.note(path, payload) and payload is not None:
                artefacts.failure_reports.setdefault(path.stem, payload)
        for path in sorted(directory.rglob("retrieval_*.json")):
            if path.stem == "retrieval_summary":
                continue
            payload = read_json(path)
            if artefacts.note(path, payload) and payload is not None:
                artefacts.retrieval_runs.setdefault(
                    condition_of(path.stem, "retrieval_"), payload
                )
        for path in sorted(directory.rglob("compute_cost*.json")):
            payload = read_json(path)
            if artefacts.note(path, payload) and payload is not None:
                artefacts.cost_reports.setdefault(_relative(path, directory), payload)

    # The training artefacts are one artefact each, and they are looked for in
    # the run directory the fine-tune stage writes into. The run directory may
    # be the one named or a directory inside it, because the pipeline puts the
    # run under ``runs/<run name>`` and the run name is a configuration value.
    #
    # The search stops at the first directory that holds one of them. A second
    # run directory that holds nothing is not a second missing history, and a
    # manifest that lists it as one sends the reader looking for a file the
    # project never put there.
    for directory in training_directories:
        root = Path(directory)
        found = False
        for name, attribute in (
            ("training_history.json", "training_history"),
            ("training_outcome.json", "training_outcome"),
        ):
            found_path = next(iter(sorted(root.rglob(name))), None)
            if found_path is None:
                logger.warning("Not found, skipping: %s", root / name)
                artefacts.missing.append(str(root / name))
                continue
            payload = read_json(found_path)
            if artefacts.note(found_path, payload) and payload is not None:
                setattr(artefacts, attribute, payload)
                found = True
        if found:
            break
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
