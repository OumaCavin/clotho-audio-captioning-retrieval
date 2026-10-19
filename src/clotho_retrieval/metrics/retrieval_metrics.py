"""Text-to-audio retrieval metrics.

Protocol note, because it is the single largest reproducibility hazard in
Clotho retrieval. Two incompatible conventions are in circulation:

*Protocol A, the DCASE challenger protocol.* Gallery and query set are
disjoint: 1,000 clips, one caption each, all ranked against all 1,000. This
uses a dedicated evaluation release, not the Clotho v2.1 evaluation split.

*Protocol B, the in-split academic protocol.* The gallery is a whole split and
all five human captions of every clip in that split become queries, so a
1,045-clip split yields 5,225 queries. This is the protocol implemented here
and the one the report quotes, because it needs only the standard Clotho
release.

A score from one protocol is not comparable to a score from the other, so
every result produced by this module records which protocol produced it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class RetrievalMetrics:
    """Retrieval quality for one system over one split."""

    system: str
    gallery_size: int
    n_queries: int
    n_clips: int
    protocol: str = "in_split_5_captions"

    recall_at_k: dict[int, float] = field(default_factory=dict)
    map_at_k: dict[int, float] = field(default_factory=dict)
    mean_rank: float = 0.0
    median_rank: float = 0.0
    mrr: float = 0.0

    #: File-level "did any of the five captions retrieve this clip" recall.
    #: This is the number that describes what a user experiences, and it is
    #: noticeably higher than query-level recall.
    file_level_recall_at_k: dict[int, float] = field(default_factory=dict)
    #: Share of queries whose target is not in the top 10 at all, which bounds
    #: how much any reranker could recover.
    unretrieved_at_10: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["recall_at_k"] = {str(k): v for k, v in self.recall_at_k.items()}
        payload["map_at_k"] = {str(k): v for k, v in self.map_at_k.items()}
        payload["file_level_recall_at_k"] = {
            str(k): v for k, v in self.file_level_recall_at_k.items()
        }
        return payload

    def summary_row(self) -> dict[str, Any]:
        """A flat dictionary suitable for a results table."""
        row: dict[str, Any] = {
            "system": self.system,
            "gallery_size": self.gallery_size,
            "n_queries": self.n_queries,
            "mean_rank": round(self.mean_rank, 2),
            "median_rank": round(self.median_rank, 1),
            "mrr": round(self.mrr, 4),
            "unretrieved_at_10": round(self.unretrieved_at_10, 4),
        }
        for k, value in self.recall_at_k.items():
            row[f"R@{k}"] = round(value, 4)
        for k, value in self.map_at_k.items():
            row[f"mAP@{k}"] = round(value, 4)
        for k, value in self.file_level_recall_at_k.items():
            row[f"file-R@{k}"] = round(value, 4)
        return row


def score_queries(
    query_embeddings: np.ndarray,
    gallery_embeddings: np.ndarray,
) -> np.ndarray:
    """Return the full similarity matrix, queries by gallery items.

    Both inputs are L2-normalised by default at the call site, which makes the
    dot product a cosine similarity. Normalising here as well would be
    harmless but would hide a caller mistake, so this function stays a plain
    matrix product and the caller is responsible for normalisation.
    """
    return np.asarray(query_embeddings) @ np.asarray(gallery_embeddings).T


def ranks_for_queries(
    similarities: np.ndarray,
    relevant_indices: Sequence[int],
) -> np.ndarray:
    """Rank of the correct clip for each query, 1-based.

    Args:
        similarities: Query by gallery similarity matrix.
        relevant_indices: Index of the correct gallery item for each query.

    Ties are resolved pessimistically. A caption that scores identically
    against two clips is not evidence that the retrieval worked, and ranking
    the tied item first would inflate every metric. The convention is
    documented here because it shifts scores slightly and different papers
    break ties differently.
    """
    similarities = np.asarray(similarities)
    relevant = np.asarray(relevant_indices, dtype=int)
    if similarities.shape[0] != relevant.shape[0]:
        raise ValueError(
            f"Got {similarities.shape[0]} rows but {relevant.shape[0]} targets."
        )

    rows = np.arange(similarities.shape[0])
    target_scores = similarities[rows, relevant]
    # Pessimistic convention: every item scoring at least as high as the target
    # counts against it, so the target lands at the end of its tie block.
    # Counting only strictly better items would silently award rank 1 to
    # whichever tied item happened to sit first in the gallery, which is an
    # artefact of gallery ordering rather than a retrieval success.
    return np.sum(similarities >= target_scores[:, None], axis=1)


def compute_retrieval_metrics(
    ranks: np.ndarray,
    clip_ids: Sequence[str],
    query_clip_ids: Sequence[str],
    *,
    system: str = "caption_retrieval",
    recall_at: Sequence[int] = (1, 5, 10),
    map_at: Sequence[int] = (10,),
    report_file_level: bool = True,
    protocol: str = "in_split_5_captions",
) -> RetrievalMetrics:
    """Aggregate per-query ranks into the standard retrieval metrics.

    With exactly one relevant item per query, average precision at K reduces
    to ``1/rank`` when the rank is within K and 0 otherwise. That is why mAP@10
    and R@10 are different numbers and must not be reported interchangeably.

    Args:
        ranks: 1-based rank of the correct item for every query.
        clip_ids: Gallery clip identifiers, in gallery order.
        query_clip_ids: Source clip for every query, used for file-level recall.
        system: Label for this system in the results table.
        recall_at: K values for recall@k.
        map_at: K values for mean average precision.
        report_file_level: Also compute "any of the five captions hit" recall.
        protocol: Which evaluation convention produced these numbers.
    """
    ranks = np.asarray(ranks, dtype=float)
    gallery_size = len(clip_ids)
    n_queries = int(ranks.shape[0])

    if len(query_clip_ids) != n_queries:
        raise ValueError("query_clip_ids must have one entry per query.")

    recall: dict[int, float] = {}
    mean_ap: dict[int, float] = {}
    for k in sorted(set(recall_at) | set(map_at)):
        hits = ranks <= k
        if k in recall_at:
            recall[k] = float(np.mean(hits))
        if k in map_at:
            # AP@K = 1/rank when hit, else 0.
            mean_ap[k] = float(np.mean(np.where(hits, 1.0 / ranks, 0.0)))

    file_level: dict[int, float] = {}
    if report_file_level:
        query_clips = np.asarray(query_clip_ids, dtype=object)
        for k in sorted(set(recall_at)):
            best_rank_per_clip: dict[str, float] = {}
            for clip, rank in zip(query_clips, ranks, strict=False):
                current = best_rank_per_clip.get(clip)
                if current is None or rank < current:
                    best_rank_per_clip[clip] = float(rank)
            file_level[k] = float(
                np.mean([rank <= k for rank in best_rank_per_clip.values()])
            )

    return RetrievalMetrics(
        system=system,
        gallery_size=gallery_size,
        n_queries=n_queries,
        n_clips=len(set(map(str, query_clip_ids))),
        protocol=protocol,
        recall_at_k=recall,
        map_at_k=mean_ap,
        mean_rank=float(np.mean(ranks)),
        median_rank=float(np.median(ranks)),
        mrr=float(np.mean(1.0 / ranks)),
        file_level_recall_at_k=file_level,
        unretrieved_at_10=float(np.mean(ranks > 10)),
    )


def ranks_to_frame(ranks: np.ndarray, query_clip_ids: Sequence[str], query_texts: Sequence[str]):
    """Build a tidy DataFrame of per-query results for failure analysis."""
    import pandas as pd

    return pd.DataFrame(
        {
            "query_clip": list(query_clip_ids),
            "query_text": list(query_texts),
            "rank": np.asarray(ranks, dtype=int),
            "hit_at_1": np.asarray(ranks) <= 1,
            "hit_at_5": np.asarray(ranks) <= 5,
            "hit_at_10": np.asarray(ranks) <= 10,
        }
    )
