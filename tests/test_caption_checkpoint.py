"""Tests for the checkpoint that lets a captioning run resume.

A captioning pass over the evaluation split is 1,045 clips of GPU work, and
the pass failed several times while this project was being built. Every one
of those failures threw away the clips that had already been captioned and
made the next attempt start again at the first clip. The checkpoint is what
stops the next failure from doing the same.

The tests here use a stand-in for the model, because the behaviour under
test is the bookkeeping around the model, not the model.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from clotho_retrieval.captioning.generate import (
    CaptionCheckpoint,
    CaptionResult,
    _ordered_captions,
    _run_signature,
    caption_split,
)
from clotho_retrieval.config import CaptionConfig, DataConfig
from clotho_retrieval.constants import GEMMA_EXPECTED_SAMPLE_RATE
from clotho_retrieval.data.clotho import ClothoItem, ClothoSplit

# -- the stand-ins ------------------------------------------------------------


class _FakeTensor:
    """The little of a tensor that the captioning path touches."""

    def __init__(self, values: np.ndarray) -> None:
        self._values = np.asarray(values)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._values.shape

    def to(self, device: object) -> _FakeTensor:
        return self


class _FakeInferenceMode:
    def __enter__(self) -> _FakeInferenceMode:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class _FakeCaptioner:
    """A captioner that produces a caption per clip without a GPU.

    It records the clips it was asked about, so a test can tell a resumed
    run from a run that captioned everything again.
    """

    def __init__(self) -> None:
        self.provenance = {"model_id": "fake-model", "adapter_path": None}
        self.device = "cpu"
        self.model = self
        self.processor = self
        self.requested: list[str] = []
        self._current = ""

    def tokenize(self, audio: np.ndarray, prompt: str) -> dict[str, _FakeTensor]:
        # Each test clip is a constant tone whose level identifies it.
        level = float(np.median(audio))
        index = int(round(level * 100)) - 1
        self._current = f"clip{index}.wav"
        self.requested.append(self._current)
        return {"input_ids": _FakeTensor(np.zeros((1, 4), dtype=np.int64))}

    def generate(self, **kwargs: object) -> np.ndarray:
        return np.zeros((1, 7), dtype=np.int64)

    def decode(self, tokens: np.ndarray, skip_special_tokens: bool = True) -> str:
        return f"Caption of {self._current}."


@pytest.fixture(autouse=True)
def fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in for torch, so the captioning path can be tested without it.

    Two things are used: the seed is set so the run is reproducible, and the
    generation runs inside an inference mode.
    """
    module = types.ModuleType("torch")
    module.manual_seed = lambda seed: None  # type: ignore[attr-defined]
    module.inference_mode = lambda: _FakeInferenceMode()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", module)


def _write_clips(audio_dir: Path, n: int) -> ClothoSplit:
    """Write ``n`` one-second clips and return the split that describes them.

    Each clip is a constant tone whose level encodes its index, so the fake
    captioner can tell the clips apart.
    """
    import soundfile as sf

    audio_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for index in range(n):
        name = f"clip{index}.wav"
        level = (index + 1) / 100.0
        wave = np.full(GEMMA_EXPECTED_SAMPLE_RATE, level, dtype=np.float32)
        sf.write(audio_dir / name, wave, GEMMA_EXPECTED_SAMPLE_RATE, subtype="FLOAT")
        items.append(
            ClothoItem(
                file_name=name,
                split="evaluation",
                captions=(f"Reference caption {index}.",),
                duration_s=1.0,
            )
        )
    return ClothoSplit(name="evaluation", items=items, audio_dir=audio_dir)


def _caption(audio_dir: Path, n: int, checkpoint: Path | None = None, **overrides):
    """Caption a split with the fake captioner and return the run."""
    split = _write_clips(audio_dir, n)
    captioner = _FakeCaptioner()
    config = CaptionConfig(batch_size=2, **overrides)
    run = caption_split(
        captioner,
        split,
        config,
        DataConfig(),
        prompt="Describe the sound.",
        condition="zero_shot",
        audio_root=None,
        checkpoint_path=checkpoint,
    )
    return run, captioner


# -- the checkpoint -----------------------------------------------------------


def test_a_checkpoint_survives_a_round_trip(tmp_path: Path) -> None:
    """What is written has to be what is read back."""
    path = tmp_path / "checkpoint.json"
    caption = CaptionResult(
        file_name="clip0.wav",
        split="evaluation",
        caption="A quiet place.",
        raw_output="A quiet place.",
        n_generated_tokens=4,
        prompt_tokens=20,
        duration_s=1.5,
        audio_duration_s=22.0,
    )
    CaptionCheckpoint(
        signature={"condition": "zero_shot"},
        captions=[caption],
        wall_clock_s=12.5,
        peak_gpu_gb=18.0,
    ).save(path)

    loaded = CaptionCheckpoint.load(path)

    assert loaded is not None
    assert loaded.signature == {"condition": "zero_shot"}
    assert loaded.wall_clock_s == pytest.approx(12.5)
    assert loaded.peak_gpu_gb == pytest.approx(18.0)
    assert loaded.done == {"clip0.wav"}
    assert loaded.captions[0].caption == "A quiet place."
    assert loaded.captions[0].n_generated_tokens == 4


def test_a_missing_checkpoint_is_not_an_error(tmp_path: Path) -> None:
    assert CaptionCheckpoint.load(tmp_path / "nothing.json") is None


def test_a_damaged_checkpoint_is_ignored(tmp_path: Path) -> None:
    """A checkpoint that cannot be read costs one run, not the whole result.

    Trusting a half-written checkpoint would give a caption set with a hole
    in it, and the retrieval scores would then be measured against a
    gallery that is smaller than the split.
    """
    path = tmp_path / "checkpoint.json"
    path.write_text("{not json at all", encoding="utf-8")

    assert CaptionCheckpoint.load(path) is None


def test_a_checkpoint_is_written_so_a_killed_run_leaves_one(tmp_path: Path) -> None:
    """The checkpoint is written after every batch, not only at the end."""
    checkpoint = tmp_path / "checkpoint.json"
    _run, _captioner = _caption(tmp_path / "audio", 4, checkpoint=checkpoint)

    assert checkpoint.exists()
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert len(payload["captions"]) == 4


def test_the_checkpoint_is_written_atomically(tmp_path: Path) -> None:
    """No half-written file is left behind.

    The checkpoint is written to a temporary name and moved into place, so a
    run that is killed during the write cannot leave a file that looks
    complete and is not.
    """
    checkpoint = tmp_path / "checkpoint.json"
    _caption(tmp_path / "audio", 2, checkpoint=checkpoint)

    assert not list(tmp_path.glob("*.tmp"))
    assert checkpoint.exists()


# -- resuming -----------------------------------------------------------------


def test_a_run_without_a_checkpoint_captions_every_clip(tmp_path: Path) -> None:
    run, captioner = _caption(tmp_path / "audio", 5)

    assert len(run.captions) == 5
    assert len(captioner.requested) == 5


def test_a_resumed_run_only_captions_the_clips_that_are_missing(tmp_path: Path) -> None:
    """The point of the checkpoint: the work that was done is not done again."""
    checkpoint = tmp_path / "checkpoint.json"

    # A first attempt that gets two of the four clips done and then fails.
    split = _write_clips(tmp_path / "audio", 4)
    config = CaptionConfig(batch_size=2)
    signature = _run_signature(
        condition="zero_shot",
        split="evaluation",
        prompt="Describe the sound.",
        limit=None,
        items=split.items,
        caption_config=config,
        data_config=DataConfig(),
        model_id="fake-model",
        adapter_path=None,
    )
    partial = [
        CaptionResult(
            file_name="clip0.wav",
            split="evaluation",
            caption="Caption of clip0.wav.",
            raw_output="Caption of clip0.wav.",
            n_generated_tokens=4,
            prompt_tokens=20,
            duration_s=0.1,
            audio_duration_s=1.0,
        ),
        CaptionResult(
            file_name="clip1.wav",
            split="evaluation",
            caption="Caption of clip1.wav.",
            raw_output="Caption of clip1.wav.",
            n_generated_tokens=4,
            prompt_tokens=20,
            duration_s=0.1,
            audio_duration_s=1.0,
        ),
    ]
    CaptionCheckpoint(signature=signature, captions=partial).save(checkpoint)

    # The second attempt picks up where the first one stopped.
    second = _FakeCaptioner()
    run = caption_split(
        second,
        split,
        config,
        DataConfig(),
        prompt="Describe the sound.",
        condition="zero_shot",
        checkpoint_path=checkpoint,
    )

    assert second.requested == ["clip2.wav", "clip3.wav"]
    assert [c.file_name for c in run.captions] == [
        "clip0.wav",
        "clip1.wav",
        "clip2.wav",
        "clip3.wav",
    ]
    assert run.captions[0].caption == "Caption of clip0.wav."


def test_a_checkpoint_written_with_other_settings_is_ignored(tmp_path: Path) -> None:
    """A different prompt means different captions, so nothing is reused."""
    checkpoint = tmp_path / "checkpoint.json"
    split = _write_clips(tmp_path / "audio", 3)
    config = CaptionConfig(batch_size=2)

    signature = _run_signature(
        condition="zero_shot",
        split="evaluation",
        prompt="Describe the sound.",
        limit=None,
        items=split.items,
        caption_config=config,
        data_config=DataConfig(),
        model_id="fake-model",
        adapter_path=None,
    )
    CaptionCheckpoint(
        signature=signature,
        captions=[
            CaptionResult(
                file_name="clip0.wav",
                split="evaluation",
                caption="Caption of clip0.wav.",
                raw_output="Caption of clip0.wav.",
                n_generated_tokens=4,
                prompt_tokens=20,
                duration_s=0.1,
                audio_duration_s=1.0,
            )
        ],
    ).save(checkpoint)

    captioner = _FakeCaptioner()
    run = caption_split(
        captioner,
        split,
        config,
        DataConfig(),
        prompt="A different instruction.",
        condition="zero_shot",
        checkpoint_path=checkpoint,
    )

    assert captioner.requested == ["clip0.wav", "clip1.wav", "clip2.wav"]
    assert len(run.captions) == 3


def test_the_cost_of_a_resumed_run_counts_the_earlier_attempts(tmp_path: Path) -> None:
    """The report states what the stage cost, so it has to be the whole cost.

    A run that was started twice spent the time of both attempts on the
    accelerator, and a cost table that only counted the last one would
    understate it.
    """
    checkpoint = tmp_path / "checkpoint.json"
    split = _write_clips(tmp_path / "audio", 2)
    config = CaptionConfig(batch_size=2)

    signature = _run_signature(
        condition="zero_shot",
        split="evaluation",
        prompt="Describe the sound.",
        limit=None,
        items=split.items,
        caption_config=config,
        data_config=DataConfig(),
        model_id="fake-model",
        adapter_path=None,
    )
    CaptionCheckpoint(
        signature=signature,
        captions=[
            CaptionResult(
                file_name="clip0.wav",
                split="evaluation",
                caption="Caption of clip0.wav.",
                raw_output="Caption of clip0.wav.",
                n_generated_tokens=4,
                prompt_tokens=20,
                duration_s=0.1,
                audio_duration_s=1.0,
            )
        ],
        wall_clock_s=600.0,
        peak_gpu_gb=20.0,
    ).save(checkpoint)

    captioner = _FakeCaptioner()
    run = caption_split(
        captioner,
        split,
        config,
        DataConfig(),
        prompt="Describe the sound.",
        condition="zero_shot",
        checkpoint_path=checkpoint,
    )

    assert run.cost is not None
    assert run.cost.wall_clock_s >= 600.0
    assert run.cost.peak_gpu_gb == pytest.approx(20.0)


# -- the invariants of the caption set ----------------------------------------


def test_the_captions_come_out_in_the_order_of_the_split() -> None:
    """The order of the captions follows the split, whatever order they arrived in."""
    items = [
        ClothoItem(file_name="a.wav", split="evaluation", captions=("x",)),
        ClothoItem(file_name="b.wav", split="evaluation", captions=("y",)),
    ]
    captions = [
        CaptionResult(
            file_name="b.wav",
            split="evaluation",
            caption="second",
            raw_output="second",
            n_generated_tokens=1,
            prompt_tokens=1,
            duration_s=0.0,
            audio_duration_s=0.0,
        ),
        CaptionResult(
            file_name="a.wav",
            split="evaluation",
            caption="first",
            raw_output="first",
            n_generated_tokens=1,
            prompt_tokens=1,
            duration_s=0.0,
            audio_duration_s=0.0,
        ),
    ]

    ordered = _ordered_captions(captions, items)

    assert [c.file_name for c in ordered] == ["a.wav", "b.wav"]


def test_a_clip_without_a_caption_is_an_error() -> None:
    """A smaller gallery would be scored against the wrong number of clips."""
    items = [
        ClothoItem(file_name="a.wav", split="evaluation", captions=("x",)),
        ClothoItem(file_name="b.wav", split="evaluation", captions=("y",)),
    ]
    captions = [
        CaptionResult(
            file_name="a.wav",
            split="evaluation",
            caption="first",
            raw_output="first",
            n_generated_tokens=1,
            prompt_tokens=1,
            duration_s=0.0,
            audio_duration_s=0.0,
        )
    ]

    with pytest.raises(RuntimeError, match="have no caption"):
        _ordered_captions(captions, items)


def test_a_clip_that_was_captioned_twice_is_an_error() -> None:
    """Two captions for one clip mean the caption set cannot be trusted."""
    items = [ClothoItem(file_name="a.wav", split="evaluation", captions=("x",))]
    caption = CaptionResult(
        file_name="a.wav",
        split="evaluation",
        caption="first",
        raw_output="first",
        n_generated_tokens=1,
        prompt_tokens=1,
        duration_s=0.0,
        audio_duration_s=0.0,
    )

    with pytest.raises(RuntimeError, match="twice"):
        _ordered_captions([caption, caption], items)


# -- where the checkpoint lives -----------------------------------------------


def test_the_checkpoint_is_not_next_to_the_final_artefact(tmp_path: Path) -> None:
    """The figures stage globs the output directory for caption files.

    A checkpoint that sits beside the artefact would be collected as if it
    were a finished run, and the figures would be drawn from half a
    caption set.
    """
    import dataclasses

    from clotho_retrieval.config import load_config
    from clotho_retrieval.pipeline import ExperimentPipeline

    config = dataclasses.replace(load_config(None), output_dir=str(tmp_path))
    pipeline = ExperimentPipeline(config)

    artefact = pipeline.caption_path("zero_shot")
    checkpoint = pipeline.caption_checkpoint_path("zero_shot")

    assert checkpoint != artefact
    assert checkpoint.parent != artefact.parent
    # The figures glob is not recursive, so the checkpoint cannot be caught.
    assert checkpoint not in list(artefact.parent.glob("captions_*.json"))
