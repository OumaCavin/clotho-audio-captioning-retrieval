"""End-to-end retrieval evaluation under the in-split 5-caption protocol.

Three systems are evaluated so the report can place the captioning pipeline on
a scale that means something:

``oracle``
    The five human captions act as the clip description. This is not a real
    system, it is the ceiling that a lossless captioner would reach, and it
    bounds every caption-based result from above.
``dense`` and ``bm25``
    Generated captions, indexed semantically and lexically. These are the
    actual systems.
``clap``
    A dedicated audio-text model reading the waveform directly. This is the
    practical reference point, and the gap between it and the caption-based
    systems is the quantity the research question is actually about.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..analysis.compute_cost import StageCost, peak_gpu_memory_gb, reset_gpu_peak
from ..constants import CLAP_SYSTEM_NAME, RETRIEVAL_AUDIO_TEXT_MODEL
from ..data.clotho import ClothoSplit, iter_query_caption_pairs
from ..metrics.retrieval_metrics import (
    RetrievalMetrics,
    compute_retrieval_metrics,
    ranks_for_queries,
)
from .encoders import AudioTextEncoder, SentenceEncoder
from .index import CaptionIndex

logger = logging.getLogger(__name__)


@dataclass
class RetrievalEvaluation:
    """All metrics produced for one retrieval system, plus its cost."""

    system: str
    metrics: RetrievalMetrics
    cost: StageCost | None = None
    ranks: np.ndarray = field(default_factory=lambda: np.zeros(0))
    query_clip_ids: list[str] = field(default_factory=list)
    query_texts: list[str] = field(default_factory=list)
    query_embeddings: np.ndarray | None = None

    def save(self, path: Path | str) -> Path:
        """Write metrics, ranks and cost to one JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "system": self.system,
            "metrics": self.metrics.to_dict(),
            "cost": self.cost.to_dict() if self.cost else None,
            "ranks": [int(r) for r in np.asarray(self.ranks).tolist()],
            "query_clip_ids": self.query_clip_ids,
            "query_texts": self.query_texts,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def _targets(split: ClothoSplit) -> tuple[list[str], list[str], list[int]]:
    """Flatten a split into queries, source clips and gallery positions."""
    pairs = iter_query_caption_pairs(split)
    position = {clip: index for index, clip in enumerate(split.file_names)}
    query_clips = [clip for clip, _ in pairs]
    query_texts = [text for _, text in pairs]
    targets = [position[clip] for clip in query_clips]
    return query_clips, query_texts, targets


def evaluate_caption_retrieval(
    split: ClothoSplit,
    captions: Mapping[str, str],
    *,
    system: str = "gemma4_e2b_captions",
    text_encoder: SentenceEncoder | None = None,
    scoring: str = "dense",
    recall_at: Sequence[int] = (1, 5, 10),
    map_at: Sequence[int] = (10,),
    report_file_level: bool = True,
    bm25_index: CaptionIndex | None = None,
) -> RetrievalEvaluation:
    """Rank the split against itself using generated captions as the index.

    Args:
        split: Gallery and query source.
        captions: Generated caption per clip id.
        system: Label for the results table.
        text_encoder: Encoder used for both captions and queries. Required for
            dense scoring.
        scoring: ``dense``, ``bm25``, or ``hybrid`` (mean of normalised ranks).
        recall_at, map_at: K values to report.
        report_file_level: Also report "any of five captions hit" recall.
        bm25_index: Prebuilt lexical index, to avoid rebuilding it.
    """
    from ..analysis.compute_cost import Stopwatch

    query_clips, query_texts, targets = _targets(split)

    if scoring in {"dense", "hybrid"} and text_encoder is None:
        raise ValueError(f"scoring={scoring!r} requires a text_encoder.")
    if scoring == "hybrid" and bm25_index is None:
        raise ValueError("scoring='hybrid' requires a bm25_index.")

    stopwatch = Stopwatch(stage=f"retrieval_{system}").start()
    reset_gpu_peak()
    # Lexical scoring never touches the accelerator, so reporting the resident
    # model memory for it would overstate what that stage actually used.
    uses_gpu = scoring != "bm25"

    if scoring == "bm25":
        index = bm25_index or CaptionIndex.from_captions(
            split.file_names, captions, enable_bm25=True
        )
        similarities = index.bm25_similarity(query_texts)
        query_embeddings = None
    else:
        encoder = text_encoder
        if encoder is None:
            raise ValueError("A text encoder is required for dense scoring.")
        ordered_captions = [captions[c] for c in split.file_names]
        caption_embeddings = encoder.encode(ordered_captions)
        query_embeddings = encoder.encode(query_texts)
        similarities = query_embeddings @ caption_embeddings.T

        if scoring == "hybrid":
            lexical = (bm25_index or CaptionIndex.from_captions(
                split.file_names, captions, enable_bm25=True
            )).bm25_similarity(query_texts)
            # Rank fusion rather than score fusion: BM25 scores and cosine
            # similarities live on incomparable scales, so averaging them
            # directly would let whichever has the wider range dominate.
            similarities = _reciprocal_rank_fusion(similarities, lexical)

    elapsed = stopwatch.stop()

    ranks = ranks_for_queries(similarities, targets)
    metrics = compute_retrieval_metrics(
        ranks,
        clip_ids=split.file_names,
        query_clip_ids=query_clips,
        system=system,
        recall_at=recall_at,
        map_at=map_at,
        report_file_level=report_file_level,
    )
    cost = StageCost.from_measurement(
        stage=f"retrieval_{system}",
        wall_clock_s=elapsed,
        n_items=len(query_clips),
        peak_gpu_gb=peak_gpu_memory_gb() if uses_gpu else 0.0,
        notes=f"{scoring} scoring over a {len(split)}-clip gallery",
    )
    logger.info(
        "%s (%s): R@1=%.4f R@5=%.4f R@10=%.4f mAP@10=%.4f median rank=%.0f",
        system,
        scoring,
        metrics.recall_at_k.get(1, float("nan")),
        metrics.recall_at_k.get(5, float("nan")),
        metrics.recall_at_k.get(10, float("nan")),
        metrics.map_at_k.get(10, float("nan")),
        metrics.median_rank,
    )
    return RetrievalEvaluation(
        system=system,
        metrics=metrics,
        cost=cost,
        ranks=ranks,
        query_clip_ids=query_clips,
        query_texts=query_texts,
        query_embeddings=query_embeddings,
    )


def _reciprocal_rank_fusion(
    dense: np.ndarray, lexical: np.ndarray, k: int = 60
) -> np.ndarray:
    """Combine two score matrices by reciprocal rank fusion."""
    def to_ranks(scores: np.ndarray) -> np.ndarray:
        order = np.argsort(-scores, axis=1)
        ranks = np.empty_like(order)
        rows = np.arange(scores.shape[0])[:, None]
        ranks[rows, order] = np.arange(scores.shape[1])[None, :]
        return ranks

    dense_ranks = to_ranks(dense).astype(np.float64)
    lexical_ranks = to_ranks(lexical).astype(np.float64)
    return 1.0 / (k + dense_ranks) + 1.0 / (k + lexical_ranks)


def evaluate_oracle(
    split: ClothoSplit,
    *,
    text_encoder: SentenceEncoder,
    recall_at: Sequence[int] = (1, 5, 10),
    map_at: Sequence[int] = (10,),
) -> RetrievalEvaluation:
    """Score using the five human captions as the clip description.

    This is not a system a user could build. It is the ceiling implied by a
    perfect captioner, and it separates two very different explanations for a
    low caption-based score: the captioner lost information, or the text
    encoder and the gallery size are the binding constraint. When the oracle
    is also weak, no amount of better captioning will help.
    """
    # Join the five human captions into one description per clip, which is
    # strictly more information than a single generated caption can carry.
    oracle_captions = {
        clip: " ".join(item.captions) for clip, item in ((c, split[c]) for c in split.file_names)
    }
    return evaluate_caption_retrieval(
        split,
        oracle_captions,
        system="oracle_human_captions",
        text_encoder=text_encoder,
        recall_at=recall_at,
        map_at=map_at,
    )


def evaluate_clap(
    split: ClothoSplit,
    audio_dir: Path,
    *,
    encoder: AudioTextEncoder | None = None,
    model_name: str = RETRIEVAL_AUDIO_TEXT_MODEL,
    recall_at: Sequence[int] = (1, 5, 10),
    map_at: Sequence[int] = (10,),
) -> RetrievalEvaluation:
    """Score with a dedicated audio-text model, the practical reference point.

    The result is recorded under :data:`~clotho_retrieval.constants.CLAP_SYSTEM_NAME`
    whatever checkpoint was used, because the report reserves one row for the
    dedicated audio-text system and reads it by that name. Deriving the name
    from the model identifier instead produced ``clap_clap-htsat-unfused``,
    which no row in the report was reading.
    """
    from ..analysis.compute_cost import Stopwatch

    query_clips, query_texts, targets = _targets(split)
    audio_dir = Path(audio_dir)

    stopwatch = Stopwatch(stage="retrieval_clap").start()
    reset_gpu_peak()
    encoder = encoder or AudioTextEncoder(model_name)
    encoder.load()

    audio_paths = [audio_dir / clip for clip in split.file_names]
    audio_embeddings = encoder.encode_audio(audio_paths)
    text_embeddings = encoder.encode_text(query_texts)
    similarities = text_embeddings @ audio_embeddings.T
    elapsed = stopwatch.stop()

    ranks = ranks_for_queries(similarities, targets)
    metrics = compute_retrieval_metrics(
        ranks,
        clip_ids=split.file_names,
        query_clip_ids=query_clips,
        system=CLAP_SYSTEM_NAME,
        recall_at=recall_at,
        map_at=map_at,
    )
    cost = StageCost.from_measurement(
        stage="retrieval_clap",
        wall_clock_s=elapsed,
        n_items=len(query_clips),
        peak_gpu_gb=peak_gpu_memory_gb(),
        notes="dedicated audio-text retrieval, no captioning step",
    )
    return RetrievalEvaluation(
        system=metrics.system,
        metrics=metrics,
        cost=cost,
        ranks=ranks,
        query_clip_ids=query_clips,
        query_texts=query_texts,
    )


def compare_to_reference(
    caption_metrics: RetrievalMetrics,
    reference: RetrievalMetrics,
) -> dict[str, Any]:
    """Express a caption-based result as a fraction of the reference model.

    The ratio is the most legible way to answer "how close can a caption-based
    pipeline get to dedicated audio-text retrieval", because it puts the two
    systems on a common scale regardless of gallery size or protocol.
    """
    out: dict[str, Any] = {
        "caption_system": caption_metrics.system,
        "reference_system": reference.system,
        "protocol_match": caption_metrics.protocol == reference.protocol,
        "recall_ratio": {},
        "absolute_gap": {},
    }
    for k, value in caption_metrics.recall_at_k.items():
        if k in reference.recall_at_k:
            ref = reference.recall_at_k[k]
            out["recall_ratio"][f"R@{k}"] = value / ref if ref else float("nan")
            out["absolute_gap"][f"R@{k}"] = ref - value
    for k, value in caption_metrics.map_at_k.items():
        if k in reference.map_at_k:
            ref = reference.map_at_k[k]
            out["recall_ratio"][f"mAP@{k}"] = value / ref if ref else float("nan")
            out["absolute_gap"][f"mAP@{k}"] = ref - value
    return out


def markdown_results_table(evaluations: Sequence[RetrievalEvaluation]) -> str:
    """Render several systems as one comparison table."""
    if not evaluations:
        return "_No results yet._"
    rows = evaluations[0].metrics.summary_row()
    header = list(rows.keys())
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for evaluation in evaluations:
        row = evaluation.metrics.summary_row()
        lines.append("| " + " | ".join(str(row.get(k, "")) for k in header) + " |")
    return "\n".join(lines)


def metrics_to_rows(evaluations: Sequence[RetrievalEvaluation]) -> list[dict[str, Any]]:
    """Flat list of summary rows, ready for pandas."""
    return [evaluation.metrics.summary_row() for evaluation in evaluations]


def save_evaluations(
    path: Path | str, evaluations: Sequence[RetrievalEvaluation]
) -> Path:
    """Write every evaluated system to one JSON file.

    The per-query ranks are written alongside the summary rows. A recall
    figure tells the reader how many queries were retrieved; the ranks tell
    them how the misses were distributed, which is a different question and
    the one the failure analysis turns on. Without the ranks the file holds
    the headline numbers and nothing that can be checked against them.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "systems": [e.metrics.to_dict() for e in evaluations],
        "rows": metrics_to_rows(evaluations),
        "costs": [
            e.cost.to_dict() for e in evaluations if e.cost is not None
        ],
        "ranks": {
            e.system: [int(r) for r in np.asarray(e.ranks).tolist()]
            for e in evaluations
            if np.asarray(e.ranks).size
        },
        "query_clip_ids": {
            e.system: list(e.query_clip_ids)
            for e in evaluations
            if e.query_clip_ids
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Wrote %d retrieval systems to %s", len(evaluations), path)
    return path


def load_evaluation(path: Path | str) -> RetrievalEvaluation:
    """Reload a single system evaluation written by :meth:`RetrievalEvaluation.save`."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    metrics["recall_at_k"] = {int(k): v for k, v in metrics.get("recall_at_k", {}).items()}
    metrics["map_at_k"] = {int(k): v for k, v in metrics.get("map_at_k", {}).items()}
    metrics["file_level_recall_at_k"] = {
        int(k): v for k, v in metrics.get("file_level_recall_at_k", {}).items()
    }
    return RetrievalEvaluation(
        system=payload["system"],
        metrics=RetrievalMetrics(**metrics),
        cost=StageCost.from_dict(payload["cost"]) if payload.get("cost") else None,
        ranks=np.asarray(payload.get("ranks", []), dtype=int),
        query_clip_ids=payload.get("query_clip_ids", []),
        query_texts=payload.get("query_texts", []),
    )


def evaluation_to_dict(evaluation: RetrievalEvaluation) -> dict[str, Any]:
    """JSON-ready representation including cost."""
    return {
        "system": evaluation.system,
        "metrics": evaluation.metrics.to_dict(),
        "cost": asdict(evaluation.cost) if evaluation.cost else None,
    }
