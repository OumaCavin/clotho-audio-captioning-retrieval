"""Caption index: dense semantic search plus a lexical BM25 baseline.

The BM25 baseline is not decoration. A caption-based pipeline can lose to
plain lexical overlap for a structural reason rather than a modelling one:
the generated caption and the human query describe the same recording in
different words, so if they share any concrete noun the lexical signal
survives while the embedding may blur it. Reporting both separates "the
captioner produced a good description" from "the captioner produced a
description that happens to use the query's vocabulary".
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9']+")

#: Function words carry no retrieval signal but dominate term frequencies.
_STOPWORDS = frozenset(
    """a an the of and or in on at to for with from by is are was were be been being
    it its this that these those as into over under near then there here which who
    whom whose what when where how some any both each few more most other such no
    not only own same so than too very can will just should now""".split()
)


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Lowercase word tokenisation shared by the lexical index and analysis."""
    tokens = _TOKEN.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return tokens


@dataclass
class BM25Index:
    """Okapi BM25 over a caption collection.

    Implemented directly rather than pulled from a dependency because the
    scoring has to be inspectable for the failure analysis: when a lexical
    retrieval fails, the report needs to show which query terms were absent
    from the caption, and that requires access to the term statistics.
    """

    k1: float = 1.5
    b: float = 0.75
    keys: list[str] = field(default_factory=list)
    doc_freqs: list[Counter] = field(default_factory=list)
    doc_lengths: np.ndarray = field(default_factory=lambda: np.zeros(0))
    idf: dict[str, float] = field(default_factory=dict)

    @classmethod
    def build(cls, keys: Sequence[str], texts: Sequence[str], **kwargs: Any) -> BM25Index:
        index = cls(keys=list(keys), **kwargs)
        for text in texts:
            index.doc_freqs.append(Counter(tokenize(text)))
        index.doc_lengths = np.asarray(
            [sum(freqs.values()) for freqs in index.doc_freqs], dtype=np.float64
        )
        index._compute_idf()
        return index

    def _compute_idf(self) -> None:
        n_docs = max(len(self.doc_freqs), 1)
        document_frequency: Counter = Counter()
        for freqs in self.doc_freqs:
            document_frequency.update(freqs.keys())
        # Lucene's BM25 idf variant, which stays positive for very common
        # terms instead of going negative and inverting their contribution.
        self.idf = {
            term: float(np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)))
            for term, df in document_frequency.items()
        }

    def score(self, query: str) -> np.ndarray:
        """Score every document against one query string."""
        terms = tokenize(query)
        scores = np.zeros(len(self.doc_freqs), dtype=np.float64)
        if not terms or not self.doc_freqs:
            return scores
        avg_length = float(self.doc_lengths.mean()) if self.doc_lengths.size else 1.0
        if avg_length == 0.0:
            avg_length = 1.0

        for term in terms:
            idf = self.idf.get(term)
            if idf is None:
                continue  # Term absent from the whole collection.
            freqs = np.asarray([f.get(term, 0) for f in self.doc_freqs], dtype=np.float64)
            denominator = freqs + self.k1 * (1.0 - self.b + self.b * self.doc_lengths / avg_length)
            contribution = np.zeros_like(freqs)
            nonzero = denominator > 0
            contribution[nonzero] = idf * (
                freqs[nonzero] * (self.k1 + 1.0) / denominator[nonzero]
            )
            scores += contribution
        return scores

    def matched_terms(self, query: str, doc_index: int) -> list[str]:
        """Query terms present in one document, for failure inspection."""
        terms = tokenize(query)
        freqs = self.doc_freqs[doc_index]
        return [term for term in terms if freqs.get(term, 0) > 0]

    def missing_terms(self, query: str, doc_index: int) -> list[str]:
        """Query terms absent from one document."""
        terms = tokenize(query)
        freqs = self.doc_freqs[doc_index]
        return [term for term in terms if freqs.get(term, 0) == 0]


@dataclass
class CaptionIndex:
    """A searchable index over generated captions for one split."""

    clip_ids: list[str]
    captions: dict[str, str]
    embeddings: np.ndarray | None = None
    text_encoder_name: str = ""
    bm25: BM25Index | None = None

    @classmethod
    def from_captions(
        cls,
        clip_ids: Sequence[str],
        captions: Mapping[str, str],
        *,
        text_encoder: Any = None,
        enable_bm25: bool = True,
    ) -> CaptionIndex:
        """Build an index, embedding captions when an encoder is supplied."""
        missing = [c for c in clip_ids if c not in captions]
        if missing:
            raise KeyError(
                f"No generated caption for {len(missing)} clip(s), e.g. {missing[:3]}. "
                "Run the captioning stage for every clip in the gallery first."
            )

        ordered = [captions[c] for c in clip_ids]
        embeddings = text_encoder.encode(ordered) if text_encoder is not None else None
        bm25 = BM25Index.build(clip_ids, ordered) if enable_bm25 else None

        return cls(
            clip_ids=list(clip_ids),
            captions=dict(captions),
            embeddings=embeddings,
            text_encoder_name=getattr(text_encoder, "model_name", ""),
            bm25=bm25,
        )

    # -- scoring ------------------------------------------------------------
    def similarity(self, query_embeddings: np.ndarray) -> np.ndarray:
        """Query by clip cosine similarity matrix from the dense index."""
        if self.embeddings is None:
            raise RuntimeError(
                "This index has no embeddings; build it with a text encoder to "
                "run dense retrieval."
            )
        return np.asarray(query_embeddings, dtype=np.float32) @ self.embeddings.T

    def bm25_similarity(self, queries: Sequence[str]) -> np.ndarray:
        """Query by clip BM25 score matrix from the lexical index."""
        if self.bm25 is None:
            raise RuntimeError("This index has no BM25 component; enable it when building.")
        return np.stack([self.bm25.score(q) for q in queries]) if queries else np.zeros((0, len(self.clip_ids)))

    def clip_position(self, clip_id: str) -> int:
        """Gallery index of a clip."""
        return self.clip_ids.index(clip_id)

    def save(self, path: Path | str) -> Path:
        """Persist the index so a retrieval run can be reproduced cheaply."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path.with_suffix(".embeddings.npz"),
            embeddings=self.embeddings if self.embeddings is not None else np.zeros((0, 0)),
            clip_ids=np.asarray(self.clip_ids, dtype=object),
        )
        meta = {
            "clip_ids": self.clip_ids,
            "captions": self.captions,
            "text_encoder_name": self.text_encoder_name,
            "has_bm25": self.bm25 is not None,
        }
        path.with_suffix(".captions.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str, *, rebuild_bm25: bool = True) -> CaptionIndex:
        """Reload an index saved by :meth:`save`."""
        path = Path(path)
        meta = json.loads(path.with_suffix(".captions.json").read_text(encoding="utf-8"))
        array = np.load(path.with_suffix(".embeddings.npz"), allow_pickle=True)
        embeddings = array["embeddings"] if array["embeddings"].size else None
        bm25 = (
            BM25Index.build(meta["clip_ids"], [meta["captions"][c] for c in meta["clip_ids"]])
            if rebuild_bm25 and meta.get("has_bm25")
            else None
        )
        return cls(
            clip_ids=meta["clip_ids"],
            captions=meta["captions"],
            embeddings=embeddings,
            text_encoder_name=meta.get("text_encoder_name", ""),
            bm25=bm25,
        )
