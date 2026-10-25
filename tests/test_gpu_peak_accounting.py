"""Tests for peak accelerator memory in the per-stage cost accounting.

The report has a column for the peak memory each stage used. It was empty.
Every retrieval row read ``0.00 GB``, including the row for the dedicated
audio-text model, whose entire purpose in the report is to show what the
practical alternative costs. The stages were running on the accelerator and
nobody was measuring, so the column reported a number that was true only in
the sense that no measurement had been taken.

Two things have to hold for that column to mean anything. The stage has to
read the peak after its own work, not the high-water mark of everything that
ran before it in the same process, which is what the reset is for. And a
stage that never touched the accelerator has to say so, rather than reporting
the memory of a model that happened to be resident while it ran.

The tests here pin both, and they do it without an accelerator: the reading
is stubbed, so the behaviour is checked on a machine with no GPU and the same
test still checks it on a machine with one.
"""

from __future__ import annotations

import numpy as np
import pytest

from clotho_retrieval.analysis.compute_cost import (
    peak_gpu_memory_gb,
    reset_gpu_peak,
)
from clotho_retrieval.data.clotho import (
    ClothoItem,
    ClothoSplit,
    iter_query_caption_pairs,
)
from clotho_retrieval.retrieval import evaluate as evaluate_module


def _split(count: int = 6) -> ClothoSplit:
    """A split of the right shape, without any audio on disk."""
    items = [
        ClothoItem(
            file_name=f"clip_{index:03d}.wav",
            split="evaluation",
            captions=("A caption for the clip", "Another caption for it"),
        )
        for index in range(count)
    ]
    return ClothoSplit(name="evaluation", items=items)


def _captions(split: ClothoSplit) -> dict[str, str]:
    """One generated caption per clip."""
    return {clip: f"A generated caption for {clip}" for clip in split.file_names}


class _StandInTextEncoder:
    """An encoder that gives every distinct string its own direction.

    What the ranking comes out as does not matter to these tests, but an
    encoder that returned nothing at all would let a broken one through.
    """

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._rows: dict[str, int] = {}

    def encode(self, texts, *, show_progress: bool = False) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            index = self._rows.setdefault(text, len(self._rows) % self.dimension)
            vectors[row, index] = 1.0
        return vectors


class _StandInAudioTextEncoder:
    """An audio-text encoder that gives every clip its own dimension."""

    def __init__(self, split: ClothoSplit) -> None:
        self.split = split
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def encode_audio(self, paths) -> np.ndarray:
        return np.eye(len(self.split.file_names))

    def encode_text(self, texts) -> np.ndarray:
        position = {clip: index for index, clip in enumerate(self.split.file_names)}
        pairs = list(iter_query_caption_pairs(self.split))
        embeddings = np.zeros((len(pairs), len(self.split.file_names)))
        for index, (clip, _) in enumerate(pairs):
            embeddings[index, position[clip]] = 1.0
        return embeddings


# -- reading the peak ---------------------------------------------------------


def test_the_peak_is_read_from_the_accelerator(monkeypatch) -> None:
    """The number comes from the device, in the unit the table uses."""
    torch = pytest.importorskip("torch")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 3 * 1024**3)

    assert peak_gpu_memory_gb() == pytest.approx(3.0)


def test_no_accelerator_means_no_peak_to_report(monkeypatch) -> None:
    """A machine without a GPU reports nothing rather than failing.

    The reading is stubbed to a number as well, so the guard is what
    decides the answer. Without the stub the stubbed call would never be
    reached on a CPU-only machine, and this test would pass against a
    guard that had been removed.
    """
    torch = pytest.importorskip("torch")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 8 * 1024**3)

    assert peak_gpu_memory_gb() == 0.0


def test_the_counter_is_reset_before_the_stage_runs(monkeypatch) -> None:
    """Otherwise each stage reports the high-water mark of the run before it."""
    torch = pytest.importorskip("torch")

    calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: calls.append(1))

    reset_gpu_peak()

    assert calls == [1]


# -- the stages report their own peak -----------------------------------------


def test_the_dense_stage_reports_the_peak_memory_it_used(monkeypatch) -> None:
    """The row for the caption pipeline carries the memory it took."""
    monkeypatch.setattr(evaluate_module, "peak_gpu_memory_gb", lambda: 7.5)

    split = _split()
    evaluation = evaluate_module.evaluate_caption_retrieval(
        split,
        _captions(split),
        system="gemma4_e2b_zero_shot_dense",
        text_encoder=_StandInTextEncoder(len(split.file_names)),
        scoring="dense",
    )

    assert evaluation.cost is not None
    assert evaluation.cost.peak_gpu_gb == pytest.approx(7.5)


def test_the_audio_text_stage_reports_the_peak_memory_it_used(monkeypatch, tmp_path) -> None:
    """The row for the dedicated model carries the memory it took.

    This is the row the report reads against the caption pipeline, and it is
    the one that was blank.
    """
    monkeypatch.setattr(evaluate_module, "peak_gpu_memory_gb", lambda: 3.25)

    split = _split()
    evaluation = evaluate_module.evaluate_clap(
        split,
        tmp_path,
        encoder=_StandInAudioTextEncoder(split),
    )

    assert evaluation.cost is not None
    assert evaluation.cost.peak_gpu_gb == pytest.approx(3.25)


def test_the_lexical_stage_reports_no_peak_memory(monkeypatch) -> None:
    """Lexical scoring never reaches the accelerator.

    Reporting the resident model memory for it would overstate what that
    stage used, and the table would read as though the cheap CPU stage were
    the expensive one.
    """
    monkeypatch.setattr(evaluate_module, "peak_gpu_memory_gb", lambda: 7.5)

    split = _split()
    evaluation = evaluate_module.evaluate_caption_retrieval(
        split,
        _captions(split),
        system="gemma4_e2b_zero_shot_bm25",
        scoring="bm25",
    )

    assert evaluation.cost is not None
    assert evaluation.cost.peak_gpu_gb == 0.0


def test_every_stage_starts_from_a_clean_counter(monkeypatch, tmp_path) -> None:
    """The reset happens once per stage, before the stage's work."""
    calls: list[int] = []
    monkeypatch.setattr(evaluate_module, "reset_gpu_peak", lambda: calls.append(1))
    monkeypatch.setattr(evaluate_module, "peak_gpu_memory_gb", lambda: 1.0)

    split = _split()
    evaluate_module.evaluate_caption_retrieval(
        split,
        _captions(split),
        system="gemma4_e2b_zero_shot_dense",
        text_encoder=_StandInTextEncoder(len(split.file_names)),
        scoring="dense",
    )
    evaluate_module.evaluate_caption_retrieval(
        split,
        _captions(split),
        system="gemma4_e2b_zero_shot_bm25",
        scoring="bm25",
    )
    evaluate_module.evaluate_clap(
        split,
        tmp_path,
        encoder=_StandInAudioTextEncoder(split),
    )

    assert len(calls) == 3
