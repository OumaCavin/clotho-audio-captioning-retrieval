"""Tests for the lexical and dense caption indexes."""

from __future__ import annotations

import numpy as np
import pytest

from clotho_retrieval.retrieval.index import BM25Index, CaptionIndex, tokenize

CAPTIONS = {
    "zippers01.wav": "A zip is being pulled repeatedly by a person.",
    "Ambiance, Carnival.wav": "A crowd is talking loudly in a large plaza.",
    "Ambience Birds.wav": "Several birds sing among the trees in a garden.",
    "sandwich01.wav": "A person is cutting a sandwich with a knife.",
}


def test_tokenize_lowercases_and_drops_stopwords() -> None:
    tokens = tokenize("A person is cutting a Sandwich")
    assert "sandwich" in tokens
    assert "a" not in tokens
    assert "is" not in tokens
    assert "person" in tokens


def test_tokenize_can_keep_stopwords() -> None:
    assert "the" in tokenize("the air", remove_stopwords=False)


def test_tokenize_handles_punctuation_and_empty_input() -> None:
    assert tokenize("...!!!") == []
    assert tokenize("") == []


def test_bm25_ranks_the_lexically_correct_document_first() -> None:
    keys = list(CAPTIONS)
    index = BM25Index.build(keys, [CAPTIONS[k] for k in keys])

    scores = index.score("a zip is being pulled")

    assert int(np.argmax(scores)) == keys.index("zippers01.wav")
    assert scores[keys.index("Ambience Birds.wav")] < scores[keys.index("zippers01.wav")]


def test_bm25_is_symmetric_on_an_exact_phrase() -> None:
    keys = list(CAPTIONS)
    index = BM25Index.build(keys, [CAPTIONS[k] for k in keys])
    scores = index.score(CAPTIONS["sandwich01.wav"])
    assert int(np.argmax(scores)) == keys.index("sandwich01.wav")


def test_bm25_returns_zeros_for_an_unknown_query() -> None:
    index = BM25Index.build(list(CAPTIONS), list(CAPTIONS.values()))
    assert np.all(index.score("helicopter submarine") == 0.0)


def test_bm25_returns_zeros_for_a_stopword_only_query() -> None:
    index = BM25Index.build(list(CAPTIONS), list(CAPTIONS.values()))
    assert np.all(index.score("a is the") == 0.0)


def test_bm25_idf_stays_positive() -> None:
    """The Lucene variant must not go negative for very common terms."""
    keys = [f"d{i}" for i in range(10)]
    texts = ["sound of wind"] * 10
    index = BM25Index.build(keys, texts)
    assert all(value > 0.0 for value in index.idf.values())


def test_bm25_exposes_term_overlap_for_failure_analysis() -> None:
    keys = list(CAPTIONS)
    index = BM25Index.build(keys, [CAPTIONS[k] for k in keys])
    position = keys.index("Ambience Birds.wav")
    matched = index.matched_terms("birds sing loudly", position)
    missing = index.missing_terms("birds sing loudly", position)
    assert "birds" in matched and "sing" in matched
    assert missing == ["loudly"]


def test_bm25_document_lengths_are_recorded() -> None:
    index = BM25Index.build(list(CAPTIONS), list(CAPTIONS.values()))
    assert index.doc_lengths.shape == (4,)
    assert index.doc_lengths.min() > 0


def test_caption_index_requires_a_caption_for_every_clip() -> None:
    """A partial gallery would silently shrink the retrieval task."""
    with pytest.raises(KeyError, match="No generated caption"):
        CaptionIndex.from_captions(
            ["zippers01.wav", "missing.wav"], CAPTIONS, enable_bm25=True
        )


def test_caption_index_bm25_scores_have_one_row_per_query() -> None:
    index = CaptionIndex.from_captions(list(CAPTIONS), CAPTIONS)
    scores = index.bm25_similarity(["a zip is being pulled", "birds sing"])
    assert scores.shape == (2, 4)


def test_caption_index_bm25_handles_an_empty_query_list() -> None:
    index = CaptionIndex.from_captions(list(CAPTIONS), CAPTIONS)
    assert index.bm25_similarity([]).shape == (0, 4)


def test_caption_index_clip_position_matches_gallery_order() -> None:
    index = CaptionIndex.from_captions(list(CAPTIONS), CAPTIONS)
    assert index.clip_position("sandwich01.wav") == 3


def test_dense_scoring_requires_embeddings() -> None:
    index = CaptionIndex.from_captions(list(CAPTIONS), CAPTIONS)
    with pytest.raises(RuntimeError, match="no embeddings"):
        index.similarity(np.zeros((1, 8), dtype=np.float32))


def test_dense_similarity_is_a_query_by_clip_matrix() -> None:
    gallery = np.eye(4, dtype=np.float32)  # each clip is its own one-hot vector
    index = CaptionIndex.from_captions(
        list(CAPTIONS), CAPTIONS, text_encoder=None
    )
    index.embeddings = gallery

    scores = index.similarity(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))

    assert scores.shape == (1, 4)
    assert int(np.argmax(scores[0])) == 0


def test_caption_index_round_trips_through_disk(tmp_path) -> None:
    """Saving and reloading must not change the scores."""
    index = CaptionIndex.from_captions(list(CAPTIONS), CAPTIONS)
    index.embeddings = np.eye(4, dtype=np.float32)
    path = index.save(tmp_path / "index.npz")

    reloaded = CaptionIndex.load(path)

    assert reloaded.clip_ids == index.clip_ids
    assert reloaded.captions == index.captions
    np.testing.assert_allclose(reloaded.embeddings, index.embeddings)
    query = "birds singing in trees"
    np.testing.assert_allclose(
        reloaded.bm25_similarity([query]), index.bm25_similarity([query])
    )


def test_bm25_can_be_disabled() -> None:
    index = CaptionIndex.from_captions(list(CAPTIONS), CAPTIONS, enable_bm25=False)
    assert index.bm25 is None
    with pytest.raises(RuntimeError, match="BM25"):
        index.bm25_similarity(["birds"])
