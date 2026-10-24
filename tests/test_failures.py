"""Tests for the retrieval failure analysis.

Failure analysis is only worth reporting if every category is reproducible
from measurable quantities. Each test below pins one category to the specific
signal that should produce it.
"""

from __future__ import annotations

import numpy as np
import pytest

from clotho_retrieval.analysis.failures import (
    FailureCategory,
    FailureReport,
    analyse_failures,
    caption_specificity,
    categorise_failure,
    failure_report,
    markdown_failure_table,
    score_margin_distribution,
    top_failure_categories,
)
from clotho_retrieval.metrics.retrieval_metrics import ranks_for_queries


def test_generic_captions_have_low_specificity() -> None:
    """A caption built only from filler vocabulary cannot separate two clips."""
    assert caption_specificity("Some background sound") == 0.0


def test_specific_captions_have_high_specificity() -> None:
    score = caption_specificity("A zip is being pulled repeatedly by a person")
    assert score > 0.4


def test_specificity_of_empty_text_is_zero() -> None:
    assert caption_specificity("") == 0.0


def test_lexical_mismatch_is_detected_first() -> None:
    """A query that BM25 would have ranked inside the top 10 is a lexical miss."""
    category = categorise_failure(
        "a zip is being pulled",
        "A zip is being pulled repeatedly by a person.",
        "Some outdoor ambience with distant traffic.",
        rank=40,
        lexical_rank=2,
    )
    assert category is FailureCategory.LEXICAL_MISMATCH


def test_irrelevant_lexical_rank_does_not_trigger_the_category() -> None:
    """A BM25 rank worse than the dense rank explains nothing."""
    category = categorise_failure(
        "a zip is being pulled",
        "A zip is being pulled repeatedly by a person.",
        "Some outdoor ambience with distant traffic.",
        rank=5,
        lexical_rank=800,
    )
    assert category is not FailureCategory.LEXICAL_MISMATCH


def test_low_term_overlap_means_the_caption_omitted_the_detail() -> None:
    category = categorise_failure(
        "a helicopter flies low over a beach",
        "A loud engine drones somewhere in the distance.",
        "Some outdoor ambience with distant traffic.",
        rank=90,
    )
    assert category is FailureCategory.CAPTION_OMITS_DETAIL


def test_a_close_distractor_means_an_ambiguous_gallery() -> None:
    category = categorise_failure(
        "birds are singing in a garden",
        "Several birds sing among the trees in a garden.",
        "Birds chirping in a quiet garden.",
        rank=3,
        distractor_similarity=0.91,
    )
    assert category is FailureCategory.AMBIGUOUS_GALLERY


def test_generic_target_caption_is_its_own_category() -> None:
    """The caption matches the query but says nothing that discriminates."""
    category = categorise_failure(
        "some background noise is heard indoors",
        "Some background sound is heard.",
        "A quiet room with faint activity.",
        rank=20,
    )
    assert category is FailureCategory.CAPTION_TOO_GENERIC


def test_a_winner_described_the_same_way_is_a_gallery_confusion() -> None:
    """The winning clip is described with the target's own vocabulary, which
    is what two near-duplicate recordings look like in the caption space."""
    category = categorise_failure(
        "a zip is being pulled repeatedly by a person",
        "A zip is being pulled repeatedly by a person.",
        "A person repeatedly pulls a zip on a bag.",
        rank=25,
    )
    assert category is FailureCategory.GALLERY_CONFUSION


def test_an_unrelated_winner_is_wrong_audio_content() -> None:
    """The winner's caption shares nothing with the target, so the pairing is
    a grounding failure rather than a near-duplicate problem."""
    category = categorise_failure(
        "a zip is being pulled repeatedly by a person",
        "A zip is being pulled repeatedly by a person.",
        "A dog barks and runs across gravel.",
        rank=25,
    )
    assert category is FailureCategory.WRONG_AUDIO_CONTENT


def test_every_category_documents_itself_and_a_remedy() -> None:
    """A category without a stated remedy produces a finding, not a fix."""
    for category in FailureCategory:
        assert category.description
        assert category.remedy


def _report_for(ranks: list[int]) -> FailureReport:
    """Build a report over a miniature gallery of three distinct clips."""
    n = len(ranks)
    clip_ids = [f"clip{i % 3}" for i in range(n)]
    captions = {
        "clip0": "A zip is being pulled repeatedly by a person.",
        "clip1": "Several birds sing among the trees in a garden.",
        "clip2": "A crowd is talking loudly in a large plaza.",
    }
    return failure_report(
        np.asarray(ranks),
        clip_ids,
        [f"a query describing clip {i % 3} in detail" for i in range(n)],
        captions,
        ["clip0", "clip1", "clip2"],
    )


def test_failure_report_counts_only_failures() -> None:
    """Ranks at or inside the cut-off are successes and must not be analysed."""
    report = _report_for([1, 3, 7, 40, 500, 2, 900])

    assert report.n_queries == 7
    assert report.n_failures == 3
    assert sum(report.category_counts.values()) <= report.n_failures


def test_failure_report_with_no_failures() -> None:
    assert _report_for([1, 1, 2, 3]).n_failures == 0


def test_failure_report_serialises_and_renders() -> None:
    report = _report_for([1, 50, 700, 3])
    payload = report.to_dict()
    assert payload["n_failures"] == 2
    table = markdown_failure_table(report)
    assert "Failure" in table
    assert "|" in table


def test_top_failure_categories_are_ordered_by_share() -> None:
    report = _report_for([1, 40, 41, 42, 43, 800, 900, 1000])
    top = top_failure_categories(report, n=3)
    assert len(top) <= 3
    shares = [share for _, share in top]
    assert shares == sorted(shares, reverse=True)


# -- the score margin --------------------------------------------------------
def _margin_of(similarities: np.ndarray, target: int = 0) -> dict:
    """The margin distribution for one query against a small gallery."""
    clip_ids = [f"clip{i}" for i in range(similarities.shape[1])]
    return score_margin_distribution(
        similarities, [f"clip{target}"], clip_ids
    )


def test_the_margin_is_negative_when_the_correct_clip_won() -> None:
    """The correct clip beat every competitor, so the margin is negative."""
    distribution = _margin_of(np.asarray([[0.9, 0.4, 0.1]]))
    assert distribution["share_correct_clip_won_outright"] == 1.0
    assert distribution["mean"] < 0.0


def test_the_margin_is_positive_when_another_clip_won() -> None:
    """A competitor beat the correct clip, so the margin is positive."""
    distribution = _margin_of(np.asarray([[0.2, 0.8, 0.1]]))
    assert distribution["share_distractor_won"] == 1.0
    assert distribution["mean"] > 0.0


def test_the_margin_is_zero_on_a_tie() -> None:
    """A tie is not a win, so the margin is zero and not negative."""
    distribution = _margin_of(np.asarray([[0.7, 0.7, 0.1]]))
    assert distribution["share_correct_clip_tied_at_top"] == 1.0
    assert distribution["mean"] == 0.0


def test_winning_outright_is_exactly_recall_at_one() -> None:
    """The share of queries the correct clip beat outright is recall at 1.

    A rank of one needs the correct clip to score strictly higher than every
    other clip, because a tie counts against the target. That is precisely the
    condition the negative margin records, so the two have to agree.
    """
    similarities = np.asarray(
        [
            [0.9, 0.4, 0.1],  # won outright
            [0.2, 0.8, 0.1],  # beaten
            [0.7, 0.7, 0.1],  # tied
            [0.6, 0.3, 0.2],  # won outright
            [0.1, 0.5, 0.9],  # beaten
        ]
    )
    targets = [0, 0, 0, 0, 0]
    ranks = ranks_for_queries(similarities, targets)
    recall_at_one = float(np.mean(ranks == 1))

    clip_ids = ["clip0", "clip1", "clip2"]
    distribution = score_margin_distribution(
        similarities, ["clip0"] * 5, clip_ids
    )
    assert distribution["share_correct_clip_won_outright"] == recall_at_one
    assert recall_at_one == 0.4


def test_the_three_shares_add_up_to_one() -> None:
    """A query is either a win, a tie or a loss, and the shares must say so."""
    similarities = np.asarray([[0.9, 0.4], [0.2, 0.8], [0.7, 0.7]])
    distribution = score_margin_distribution(
        similarities, ["clip0", "clip0", "clip0"], ["clip0", "clip1"]
    )
    total = (
        distribution["share_correct_clip_won_outright"]
        + distribution["share_correct_clip_tied_at_top"]
        + distribution["share_distractor_won"]
    )
    assert total == pytest.approx(1.0)


def test_the_margin_agrees_with_the_per_example_margin_on_a_failure() -> None:
    """For a failed query the two margins are the same number.

    The per-example margin is how much the wrong clip won by, and the
    distribution's margin is how much the best competitor won by. A failed
    query's top-scoring clip is a competitor, so the two agree, and the report
    does not end up with two different quantities under one name.
    """
    similarities = np.asarray([[0.2, 0.8, 0.1], [0.9, 0.4, 0.1], [0.3, 0.6, 0.2]])
    clip_ids = ["clip0", "clip1", "clip2"]
    captions = {name: f"A caption describing {name}." for name in clip_ids}
    report = analyse_failures(
        np.asarray([2, 1, 3]),
        ["clip0", "clip0", "clip0"],
        ["a query", "a query", "a query"],
        captions,
        clip_ids,
        similarities=similarities,
        failure_threshold=1,
    )
    distribution = report.score_margin
    assert distribution["share_distractor_won"] == pytest.approx(2 / 3)
    assert distribution["share_correct_clip_won_outright"] == pytest.approx(1 / 3)

    # The failure margins and the distribution margins describe the same thing.
    failure_margins = sorted(example.margin for example in report.examples)
    assert failure_margins == sorted(
        [
            0.8 - 0.2,  # the first query lost to clip1 by 0.6
            0.6 - 0.3,  # the third query lost to clip1 by 0.3
        ]
    )


def test_the_failure_report_carries_the_distribution() -> None:
    """The distribution has to survive into the artefact the figures read."""
    similarities = np.asarray([[0.9, 0.4, 0.1], [0.2, 0.8, 0.1]])
    clip_ids = ["clip0", "clip1", "clip2"]
    captions = {name: f"A caption describing {name}." for name in clip_ids}
    report = analyse_failures(
        np.asarray([1, 2]),
        ["clip0", "clip0"],
        ["a query", "a query"],
        captions,
        clip_ids,
        similarities=similarities,
        failure_threshold=1,
    )
    payload = report.to_dict()
    assert payload["score_margin"]["n_queries"] == 2
    assert len(payload["score_margin"]["edges"]) == len(
        payload["score_margin"]["counts"]
    ) + 1
    assert sum(payload["score_margin"]["counts"]) == 2


def test_a_report_without_similarities_carries_no_distribution() -> None:
    """Without the similarity matrix there is no margin to report."""
    report = _report_for([1, 40, 700, 3])
    assert report.score_margin == {}
