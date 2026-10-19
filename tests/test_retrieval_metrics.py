"""Tests for the retrieval metrics.

The numbers here are small and constructed by hand so that each metric can be
checked against a value that is obviously right. With one relevant item per
query, average precision at K is 1/rank when the hit is inside K and 0
otherwise, which is why mAP@10 and R@10 must never be reported as the same
quantity.
"""

from __future__ import annotations

import numpy as np
import pytest

from clotho_retrieval.metrics.retrieval_metrics import (
    compute_retrieval_metrics,
    ranks_for_queries,
    ranks_to_frame,
    score_queries,
)


def test_perfect_retrieval_scores_one_everywhere() -> None:
    ranks = np.ones(5, dtype=int)
    metrics = compute_retrieval_metrics(
        ranks,
        [f"clip{i}" for i in range(5)],
        [f"clip{i}" for i in range(5)],
        system="dense",
    )
    assert metrics.recall_at_k[1] == pytest.approx(1.0)
    assert metrics.recall_at_k[10] == pytest.approx(1.0)
    assert metrics.map_at_k[10] == pytest.approx(1.0)
    assert metrics.mrr == pytest.approx(1.0)
    assert metrics.mean_rank == pytest.approx(1.0)
    assert metrics.median_rank == pytest.approx(1.0)
    assert metrics.unretrieved_at_10 == pytest.approx(0.0)


def test_recall_counts_hits_at_or_below_k() -> None:
    ranks = np.array([1, 3, 7, 10, 42])
    metrics = compute_retrieval_metrics(
        ranks,
        [f"c{i}" for i in range(50)],
        [f"c{i}" for i in range(5)],
    )
    assert metrics.recall_at_k[1] == pytest.approx(1 / 5)
    assert metrics.recall_at_k[5] == pytest.approx(2 / 5)
    # Rank 10 is inside R@10, so four of five queries count.
    assert metrics.recall_at_k[10] == pytest.approx(4 / 5)
    assert metrics.unretrieved_at_10 == pytest.approx(1 / 5)


def test_map_at_10_differs_from_recall_at_10() -> None:
    """A deep hit contributes 1/rank, so mAP@10 must be the smaller number."""
    ranks = np.array([1, 10, 10, 10, 10])
    metrics = compute_retrieval_metrics(
        ranks,
        [f"c{i}" for i in range(50)],
        [f"c{i}" for i in range(5)],
    )
    assert metrics.recall_at_k[10] == pytest.approx(1.0)
    assert metrics.map_at_k[10] == pytest.approx((1.0 + 4 * 0.1) / 5)
    assert metrics.map_at_k[10] < metrics.recall_at_k[10]


def test_mean_reciprocal_rank_matches_hand_calculation() -> None:
    ranks = np.array([1, 2, 4, 8, 16])
    metrics = compute_retrieval_metrics(
        ranks, [f"c{i}" for i in range(20)], [f"c{i}" for i in range(5)]
    )
    assert metrics.mrr == pytest.approx(np.mean(1.0 / ranks))
    assert metrics.mean_rank == pytest.approx(31 / 5)


def test_median_rank_is_not_the_mean() -> None:
    ranks = np.array([1, 1, 1, 1, 100])
    metrics = compute_retrieval_metrics(
        ranks, [f"c{i}" for i in range(200)], [f"c{i}" for i in range(5)]
    )
    assert metrics.median_rank == pytest.approx(1.0)
    assert metrics.mean_rank == pytest.approx(104 / 5)


def test_file_level_recall_uses_the_best_of_five_captions() -> None:
    """Clotho ships five captions per clip; file level credits the best one."""
    ranks = np.array([1, 50, 2, 50, 50, 30, 50, 50, 50, 50])
    query_clips = ["a", "a", "a", "a", "a", "b", "b", "b", "b", "b"]
    metrics = compute_retrieval_metrics(
        ranks, [f"c{i}" for i in range(60)], query_clips, system="dense"
    )
    # Clip a has one caption at rank 1, so it is retrieved.
    assert metrics.file_level_recall_at_k[1] == pytest.approx(0.5)
    # Clip b's best rank is 30, outside both cut-offs.
    assert metrics.file_level_recall_at_k[10] == pytest.approx(0.5)
    assert metrics.n_queries == 10
    assert metrics.n_clips == 2


def test_score_queries_is_a_dot_product() -> None:
    queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    gallery = np.array([[1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    similarities = score_queries(queries, gallery)
    assert similarities.shape == (2, 2)
    assert similarities[0, 0] == pytest.approx(1.0)
    assert similarities[0, 1] == pytest.approx(0.5)
    assert similarities[1, 0] == pytest.approx(0.0)


def test_ranks_are_one_based() -> None:
    similarities = np.array([[0.1, 0.9, 0.5]])
    ranks = ranks_for_queries(similarities, [1])
    assert ranks[0] == 1


def test_ties_break_pessimistically() -> None:
    """A tie must not be scored as a success."""
    similarities = np.array([[0.5, 0.5, 0.5]])
    ranks = ranks_for_queries(similarities, [0])
    # Three items tie at 0.5, so the target is counted third.
    assert ranks[0] == 3


def test_ranks_ignore_strictly_worse_items() -> None:
    similarities = np.array([[0.9, 0.1, 0.4]])
    ranks = ranks_for_queries(similarities, [0])
    assert ranks[0] == 1


def test_mismatched_target_count_raises() -> None:
    with pytest.raises(ValueError, match="rows"):
        ranks_for_queries(np.zeros((3, 4)), [0, 1])


def test_query_clip_id_length_is_validated() -> None:
    with pytest.raises(ValueError, match="one entry per query"):
        compute_retrieval_metrics(np.array([1, 2]), ["a", "b", "c"], ["a"])


def test_protocol_is_recorded_in_every_payload() -> None:
    """Numbers from different protocols are not comparable, so the protocol
    string travels with the result."""
    metrics = compute_retrieval_metrics(
        np.array([1]), ["a"], ["a"], protocol="in_split_5_captions"
    )
    assert metrics.to_dict()["protocol"] == "in_split_5_captions"
    assert metrics.summary_row()["system"] == "caption_retrieval"


def test_ranks_to_frame_round_trips_the_inputs() -> None:
    ranks = np.array([1, 4, 9])
    frame = ranks_to_frame(ranks, ["a", "b", "c"], ["first", "second", "third"])
    assert len(frame) == 3
    assert list(frame["query_clip"]) == ["a", "b", "c"]
    assert list(frame["rank"]) == [1, 4, 9]
    assert list(frame["query_text"]) == ["first", "second", "third"]
    # Convenience columns consumed by the failure analysis.
    assert list(frame["hit_at_1"]) == [True, False, False]
    assert list(frame["hit_at_10"]) == [True, True, True]
