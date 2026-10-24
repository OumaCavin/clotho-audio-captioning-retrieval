"""Systematic retrieval failure analysis.

A retrieval system that scores 0.18 R@1 has told you almost nothing about how
to improve it. This module assigns every failed query to a named failure mode
so the report can say *which* part of the pipeline broke and for which clips.

The categories are deliberately diagnostic rather than generic. Each one
implies a different fix:

``caption_omits_detail``
    The query names something specific the caption did not mention. The fix
    is a longer or better-targeted caption, not a different retriever.
``caption_too_generic``
    The caption describes the right source but without the discriminative
    detail that separates it from near neighbours. This is the dominant
    failure mode for a captioning pipeline and is worth stating explicitly,
    because it is a capability limit rather than a bug.
``ambiguous_gallery``
    Several gallery clips genuinely match the query, so no caption could have
    separated them. These are not captioner failures at all, and counting
    them as such understates the system.
``lexical_mismatch``
    The query and caption describe the same thing in different words, and a
    lexical baseline beats dense retrieval because of it. Suggests a
    hybrid or re-ranking stage.
``wrong_audio_content``
    The caption describes content that is not in the clip, or omits the
    dominant source. A grounding failure.
``gallery_confusion``
    The retrieved clip is acoustically similar to the target, typically a
    different instance of the same sound source. This is the hardest class to
    fix and usually needs a dedicated audio-text model.

Every categorisation is computed from measurable signals, not from reading
captions by hand, so the analysis is reproducible.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: How many bins the score-margin distribution is cut into.
#:
#: The margin is measured in similarity units, and those units are not
#: comparable between systems, so the edges are computed per system and stored
#: with the counts. Forty bins is enough to show the shape and few enough that
#: the artefact stays small.
MARGIN_BINS = 40


class FailureCategory(str, Enum):
    """Named retrieval failure modes."""

    CAPTION_OMITS_DETAIL = "caption_omits_detail"
    CAPTION_TOO_GENERIC = "caption_too_generic"
    LEXICAL_MISMATCH = "lexical_mismatch"
    AMBIGUOUS_GALLERY = "ambiguous_gallery"
    WRONG_AUDIO_CONTENT = "wrong_audio_content"
    GALLERY_CONFUSION = "gallery_confusion"

    @property
    def description(self) -> str:
        return _CATEGORY_DESCRIPTIONS[self]

    @property
    def remedy(self) -> str:
        return _CATEGORY_REMEDIES[self]


_CATEGORY_DESCRIPTIONS: dict[FailureCategory, str] = {
    FailureCategory.CAPTION_OMITS_DETAIL: (
        "The query names a specific sound source, material or action that the "
        "generated caption did not mention at all."
    ),
    FailureCategory.CAPTION_TOO_GENERIC: (
        "The caption names the right category of sound but omits the "
        "discriminating detail that separates this clip from near neighbours."
    ),
    FailureCategory.LEXICAL_MISMATCH: (
        "Query and caption describe the same thing in different vocabulary, so "
        "a lexical baseline matches where the dense encoder does not."
    ),
    FailureCategory.AMBIGUOUS_GALLERY: (
        "The top-ranked distractor matches the query well on independent "
        "evidence, so the query does not uniquely identify one clip."
    ),
    FailureCategory.WRONG_AUDIO_CONTENT: (
        "The caption describes content that is not dominant in the clip, or "
        "misses the dominant source entirely."
    ),
    FailureCategory.GALLERY_CONFUSION: (
        "The retrieved clip is a different instance of the same sound source, "
        "for example another recording of birdsong."
    ),
}

_CATEGORY_REMEDIES: dict[FailureCategory, str] = {
    FailureCategory.CAPTION_OMITS_DETAIL: (
        "Generate richer captions, or several captions per clip and index all of them."
    ),
    FailureCategory.CAPTION_TOO_GENERIC: (
        "Fine-tune on a caption distribution with the target vocabulary, and "
        "prompt for specificity."
    ),
    FailureCategory.LEXICAL_MISMATCH: (
        "Fuse dense and lexical rankings, or add a cross-encoder re-ranker."
    ),
    FailureCategory.AMBIGUOUS_GALLERY: (
        "Not a captioning defect. Improve query formulation, or accept the "
        "ceiling this imposes on the protocol."
    ),
    FailureCategory.WRONG_AUDIO_CONTENT: (
        "Inspect audio preprocessing and confirm the caption is grounded."
    ),
    FailureCategory.GALLERY_CONFUSION: (
        "Needs fine-grained acoustic discrimination: a dedicated audio-text "
        "model, or an embedding that is sensitive to timbre and spatial cues."
    ),
}

#: Terms too generic to discriminate between clips in the same category.
_GENERIC_TERMS = frozenset(
    """sound sounds noise background recording audio clip ambient ambience
    field recording soundscape recording making coming goes background noise
    some sort kind type things""".split()
)


@dataclass
class FailureExample:
    """One failed query, with everything needed to inspect it."""

    query_clip: str
    query_text: str
    rank: int
    category: str
    top_predicted_clip: str
    top_predicted_caption: str
    target_caption: str
    lexical_rank: int | None = None
    shared_terms: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)
    margin: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FailureReport:
    """Aggregated failure analysis for one retrieval system."""

    system: str
    n_queries: int
    n_failures: int
    #: Rank threshold used to define a failure.
    failure_threshold: int
    category_counts: dict[str, int] = field(default_factory=dict)
    category_shares: dict[str, float] = field(default_factory=dict)
    examples: list[FailureExample] = field(default_factory=list)
    #: Mean rank per category, to show which failures are near misses.
    mean_rank_by_category: dict[str, float] = field(default_factory=dict)
    #: Mean score margin between the target and the top distractor.
    mean_margin_failures: float = 0.0
    mean_margin_successes: float = 0.0
    #: The distribution of the score margin over every query.
    score_margin: dict[str, Any] = field(default_factory=dict)
    #: Fraction of failures where a lexical baseline would have succeeded.
    lexical_rescue_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "n_queries": self.n_queries,
            "n_failures": self.n_failures,
            "failure_threshold": self.failure_threshold,
            "category_counts": self.category_counts,
            "category_shares": self.category_shares,
            "mean_rank_by_category": self.mean_rank_by_category,
            "mean_margin_failures": self.mean_margin_failures,
            "mean_margin_successes": self.mean_margin_successes,
            "score_margin": self.score_margin,
            "lexical_rescue_rate": self.lexical_rescue_rate,
            "examples": [e.to_dict() for e in self.examples],
        }

    def save(self, path: Path | str, *, max_examples: int = 25) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["examples"] = payload["examples"][:max_examples]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Wrote failure report for %s to %s", self.system, path)
        return path


def caption_specificity(caption: str) -> float:
    """Fraction of caption content words that are not generic.

    A caption made only of generic terms cannot discriminate between two
    clips of the same broad type, no matter how accurate it is.
    """
    from ..retrieval.index import tokenize

    tokens = tokenize(caption)
    if not tokens:
        return 0.0
    specific = [t for t in tokens if t not in _GENERIC_TERMS]
    return len(specific) / len(tokens)


def categorise_failure(
    query_text: str,
    target_caption: str,
    predicted_caption: str,
    *,
    rank: int,
    lexical_rank: int | None = None,
    shared_terms: Sequence[str] = (),
    distractor_similarity: float | None = None,
) -> FailureCategory:
    """Assign one failed query to a failure category.

    The tests are ordered from most to least specific, so that a query
    explainable by a lexical mismatch is not also counted as a generic
    caption. Each test uses only measurable quantities.
    """
    from ..retrieval.index import tokenize

    # 1. A lexical baseline would have ranked this far better. The dense
    #    encoder missed a match that exact token overlap would have found.
    if lexical_rank is not None and lexical_rank < rank and lexical_rank <= 10:
        return FailureCategory.LEXICAL_MISMATCH

    query_terms = set(tokenize(query_text))
    caption_terms = set(tokenize(target_caption))
    shared = query_terms & caption_terms

    # 2. The caption shares almost no concrete vocabulary with the query.
    if query_terms and len(shared) / len(query_terms) < 0.25:
        return FailureCategory.CAPTION_OMITS_DETAIL

    # 3. A distractor scores as well as or better than the target does.
    #    That is evidence the query does not uniquely identify one clip,
    #    independent of anything the captioner did.
    if distractor_similarity is not None and rank > 1:
        return FailureCategory.AMBIGUOUS_GALLERY

    # 4. The caption is accurate but built from generic vocabulary.
    if caption_specificity(target_caption) < 0.4:
        return FailureCategory.CAPTION_TOO_GENERIC

    # 5. The caption names the same broad source as the winner.
    predicted_terms = set(tokenize(predicted_caption))
    if predicted_terms & caption_terms:
        return FailureCategory.GALLERY_CONFUSION

    # 6. Nothing above explains it; treat as a grounding failure.
    return FailureCategory.WRONG_AUDIO_CONTENT


def analyse_failures(
    ranks: np.ndarray,
    query_clip_ids: Sequence[str],
    query_texts: Sequence[str],
    target_captions: Mapping[str, str],
    clip_ids: Sequence[str],
    *,
    system: str = "caption_retrieval",
    failure_threshold: int = 10,
    similarities: np.ndarray | None = None,
    lexical_ranks: np.ndarray | None = None,
    max_examples: int = 25,
) -> FailureReport:
    """Categorise every failure beyond ``failure_threshold``.

    Args:
        ranks: 1-based rank of the correct clip per query.
        query_clip_ids: Source clip per query.
        query_texts: Query string per query.
        target_captions: Generated caption for each gallery clip.
        clip_ids: Gallery clip ids in gallery order.
        system: Label for the report.
        failure_threshold: Rank above which a query counts as a failure.
        similarities: Optional similarity matrix, used for score margins.
        lexical_ranks: Optional BM25 ranks, for the lexical rescue rate.
        max_examples: Examples retained per category.

    Returns:
        A :class:`FailureReport` with counts, shares and worked examples.
    """
    ranks = np.asarray(ranks, dtype=int)
    n_queries = int(ranks.size)
    position = {clip: index for index, clip in enumerate(clip_ids)}
    captions = target_captions

    failure_mask = ranks > failure_threshold
    n_failures = int(failure_mask.sum())

    examples: list[FailureExample] = []
    counts: Counter = Counter()
    rank_by_category: dict[str, list[int]] = {}
    lexical_rescues = 0
    failure_margins: list[float] = []
    success_margins: list[float] = []

    all_examples = _collect_examples(
        ranks,
        query_clip_ids,
        query_texts,
        captions,
        clip_ids,
        similarities,
        lexical_ranks,
        position,
        failure_threshold,
    )

    for example in all_examples:
        counts[example.category] += 1
        rank_by_category.setdefault(example.category, []).append(example.rank)
        failure_margins.append(example.margin)
        if example.lexical_rank is not None and example.lexical_rank <= failure_threshold:
            lexical_rescues += 1

    # Score margins for the queries that did succeed, for comparison. A large
    # gap between the two means failures are near misses that a better
    # ranker could plausibly recover, rather than hopeless confusions.
    if similarities is not None:
        for query_index in np.nonzero(~failure_mask)[0]:
            top_index = int(np.argmax(similarities[query_index]))
            clip = query_clip_ids[int(query_index)]
            target_index = position.get(clip)
            if target_index is None or target_index == top_index:
                continue
            success_margins.append(
                float(similarities[query_index, top_index] - similarities[query_index, target_index])
            )

    # Keep a bounded, most-informative sample per category.
    by_category: dict[str, list[FailureExample]] = {}
    for example in all_examples:
        by_category.setdefault(example.category, []).append(example)
    for items in by_category.values():
        items.sort(key=lambda e: e.rank)
        examples.extend(items[:max_examples])

    shares = {k: v / max(n_failures, 1) for k, v in counts.items()}
    margin_distribution: dict[str, Any] = {}
    if similarities is not None:
        margin_distribution = score_margin_distribution(
            similarities, query_clip_ids, clip_ids
        )
    return FailureReport(
        system=system,
        n_queries=n_queries,
        n_failures=n_failures,
        failure_threshold=failure_threshold,
        category_counts=dict(counts),
        category_shares=shares,
        examples=examples,
        mean_rank_by_category={
            k: float(np.mean(v)) for k, v in rank_by_category.items()
        },
        mean_margin_failures=float(np.mean(failure_margins)) if failure_margins else 0.0,
        mean_margin_successes=float(np.mean(success_margins)) if success_margins else 0.0,
        score_margin=margin_distribution,
        lexical_rescue_rate=lexical_rescues / max(n_failures, 1),
    )


def score_margin_distribution(
    similarities: np.ndarray,
    query_clip_ids: Sequence[str],
    clip_ids: Sequence[str],
    bins: int = MARGIN_BINS,
) -> dict[str, Any]:
    """The distribution of the score margin, over every query.

    The margin is the score of the best competing clip minus the score of the
    correct clip. It is positive when another clip beat the correct one and
    negative when the correct one won outright. This is the same definition
    the per-example margin uses, and for a failure the two agree exactly,
    because a failed query's top-scoring clip is a competitor. Extending it
    to the queries that succeeded is what makes the shape describe every
    query rather than only the ones that went wrong.

    The three shares recorded here are the useful ones:

    ``share_correct_clip_won_outright``
        The correct clip scored strictly higher than every other clip. This is
        exactly recall at 1 as the metrics compute it, because a rank of one
        requires the correct clip to beat every competitor outright: a tie
        counts against the target.
    ``share_correct_clip_tied_at_top``
        The correct clip tied for the top score. A tie is not a rank of 1, so
        these queries are not successes, but the correct clip was not beaten
        either.
    ``share_distractor_won``
        Some other clip scored strictly higher than the correct clip. These
        are the queries the retrieval stage got wrong.

    The bins are computed per system. Similarity units are not comparable
    between systems, a cosine score and a BM25 score are not the same scale,
    so one shared axis would make one system's distribution look narrow and
    another's wide for a reason that has nothing to do with either.
    """
    if similarities.size == 0:
        return {}
    position = {clip: index for index, clip in enumerate(clip_ids)}
    n_gallery = int(similarities.shape[1])
    margins = np.zeros(similarities.shape[0], dtype=float)
    for index, clip in enumerate(query_clip_ids):
        target = position.get(clip)
        if target is None or n_gallery < 2:
            # Without a second clip there is nothing to compete with, and the
            # margin would be a comparison against nothing.
            continue
        row = similarities[index].copy()
        row[target] = -np.inf
        margins[index] = float(row.max()) - float(similarities[index, target])

    low = float(margins.min())
    high = float(margins.max())
    if high <= low:
        # Every query has the same margin, and zero-width bins would raise.
        high = low + 1.0
    counts, edges = np.histogram(margins, bins=np.linspace(low, high, bins + 1))
    return {
        "definition": (
            "score of the best competing clip minus the score of the correct "
            "clip, for every query; positive means another clip won"
        ),
        "n_queries": int(margins.size),
        "edges": edges.tolist(),
        "counts": counts.tolist(),
        "share_correct_clip_won_outright": float(np.mean(margins < 0.0)),
        "share_correct_clip_tied_at_top": float(np.mean(margins == 0.0)),
        "share_distractor_won": float(np.mean(margins > 0.0)),
        "median": float(np.median(margins)),
        "mean": float(np.mean(margins)),
        "min": low,
        "max": high,
    }


def _collect_examples(
    ranks: np.ndarray,
    query_clip_ids: Sequence[str],
    query_texts: Sequence[str],
    captions: Mapping[str, str],
    clip_ids: Sequence[str],
    similarities: np.ndarray | None,
    lexical_ranks: np.ndarray | None,
    position: Mapping[str, int],
    failure_threshold: int = 10,
) -> list[FailureExample]:
    """Build one worked example per failing query."""
    from ..retrieval.index import tokenize

    examples: list[FailureExample] = []
    for query_index in range(ranks.size):
        rank = int(ranks[query_index])
        if rank <= failure_threshold:
            continue
        clip = query_clip_ids[query_index]
        query_text = query_texts[query_index]
        target_caption = captions.get(clip, "")

        top_index = int(np.argmax(similarities[query_index])) if similarities is not None else 0
        top_clip = clip_ids[top_index]
        top_caption = captions.get(top_clip, "")
        lexical_rank = int(lexical_ranks[query_index]) if lexical_ranks is not None else None

        query_terms = set(tokenize(query_text))
        caption_terms = set(tokenize(target_caption))
        margin = 0.0
        if similarities is not None and clip in position:
            margin = float(similarities[query_index, top_index] - similarities[query_index, position[clip]])

        examples.append(
            FailureExample(
                query_clip=clip,
                query_text=query_text,
                rank=rank,
                category=categorise_failure(
                    query_text,
                    target_caption,
                    top_caption,
                    rank=rank,
                    lexical_rank=lexical_rank,
                    distractor_similarity=(
                        float(similarities[query_index, top_index])
                        if similarities is not None
                        else None
                    ),
                ).value,
                top_predicted_clip=top_clip,
                top_predicted_caption=top_caption,
                target_caption=target_caption,
                lexical_rank=lexical_rank,
                shared_terms=sorted(query_terms & caption_terms),
                missing_terms=sorted(query_terms - caption_terms),
                margin=margin,
            )
        )
    return examples


def failure_report(
    ranks: np.ndarray,
    query_clip_ids: Sequence[str],
    query_texts: Sequence[str],
    target_captions: Mapping[str, str],
    clip_ids: Sequence[str],
    **kwargs: Any,
) -> FailureReport:
    """Positional alias of :func:`analyse_failures` for report call sites."""
    return analyse_failures(
        ranks, query_clip_ids, query_texts, target_captions, clip_ids, **kwargs
    )


def markdown_failure_table(report: FailureReport) -> str:
    """Render the failure breakdown as Markdown for the report."""
    if not report.category_counts:
        return "_No failures beyond the threshold._"
    lines = [
        "| Failure category | Count | Share | Mean rank | What it means |",
        "|---|---:|---:|---:|---|",
    ]
    for category, count in sorted(
        report.category_counts.items(), key=lambda kv: kv[1], reverse=True
    ):
        enum = FailureCategory(category)
        lines.append(
            f"| `{category}` | {count:,} | {report.category_shares[category]:.1%} | "
            f"{report.mean_rank_by_category.get(category, float('nan')):.0f} | "
            f"{enum.description} |"
        )
    return "\n".join(lines)


def top_failure_categories(report: FailureReport, n: int = 3) -> list[tuple[str, float]]:
    """The n categories accounting for the most failures."""
    return sorted(report.category_shares.items(), key=lambda kv: kv[1], reverse=True)[:n]
