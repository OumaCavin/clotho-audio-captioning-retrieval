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
    caption_specificity,
    categorise_failure,
    failure_report,
    markdown_failure_table,
    top_failure_categories,
)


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
        [f"clip{i % 3}" for i in range(n)],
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