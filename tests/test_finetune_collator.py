"""Tests for the audio-aware collator.

The fine-tune stage on the cluster died in the collator's constructor with::

    AttributeError: 'AudioCaptionCollator' object has no attribute '_tokenizer'

The constructor stored the tokenizer as ``self.tokenizer`` and then read it
back as ``self._tokenizer``. Nothing in the test suite touched the collator
at all, so the mistake survived every local run and every review, and it was
only found by a job that had already loaded the model onto the GPU.

These tests cover the three things the collator is responsible for:

* it can be built from a processor without raising,
* it finds the caption span from the audio markers rather than from a fixed
  offset, and
* it puts the loss on the caption tokens and nowhere else.

The masking tests are the important ones. A collator that supervises the
prompt or the audio placeholder span trains the model on positions that
carry no captioning signal, and the training loss then says very little
about the captions the model actually produces. That failure is silent:
the run completes, the loss falls, and the captions are worse.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from clotho_retrieval.constants import IGNORE_INDEX
from clotho_retrieval.finetune.collator import (
    AudioCaptionCollator,
    build_training_example,
)

#: The special token ids Gemma 4 uses, as the collator's defaults declare them.
AUDIO_TOKEN_ID = 258881
BOA_TOKEN_ID = 256000
EOA_TOKEN_ID = 258883

#: The token ids of a short caption, ``"A dog barks."``.
CAPTION_TOKEN_IDS = (431, 872, 19, 4013)


class _FakeTokenizer:
    """The tokenizer attributes the collator reads."""

    def __init__(
        self,
        pad_token_id: int | None = 0,
        eos_token_id: int | None = 7,
        model_max_length: int | None = 2048,
    ) -> None:
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.model_max_length = model_max_length


class _FakeProcessor:
    """A processor that answers the handful of questions the collator asks.

    ``apply_chat_template`` is the only method that does real work, and it
    returns a prepared batch rather than tokenising anything. That keeps
    these tests about the collator's own logic rather than about Gemma 4's
    chat template.
    """

    def __init__(
        self,
        tokenizer: _FakeTokenizer | None = None,
        *,
        model_config: object = None,
        batch: dict | None = None,
    ) -> None:
        self.tokenizer = tokenizer if tokenizer is not None else _FakeTokenizer()
        self.model_config = model_config
        self._batch = batch
        self.template_calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append({"messages": messages, "kwargs": kwargs})
        if self._batch is None:
            raise AssertionError("The processor was asked for a batch it was not given.")
        return self._batch


class _FakeTensor:
    """The part of a torch tensor that the collator reads.

    The collator calls ``.numpy()`` on the input ids and reads ``.dtype`` and
    ``.device`` off them, so those three are what this stands in for.
    """

    def __init__(self, array) -> None:
        self._array = np.asarray(array)
        self.dtype = self._array.dtype
        self.device = "cpu"

    def numpy(self) -> np.ndarray:
        return self._array

    def __getitem__(self, index):
        return self._array[index]

    def __len__(self) -> int:
        return len(self._array)


class _FakeTorch(types.ModuleType):
    """A stand-in for the one torch call the collator makes.

    ``__call__`` turns the masked label rows into a tensor, because the
    trainer moves them to the device. That conversion is torch's job and not
    the collator's, so it is stubbed and the labels are inspected as the
    arrays they are.
    """

    def __init__(self) -> None:
        super().__init__("torch")

    @staticmethod
    def as_tensor(array, dtype=None, device=None):
        return np.asarray(array)


def _row(*token_ids: int) -> np.ndarray:
    return np.asarray(token_ids, dtype=np.int64)


# -- construction ------------------------------------------------------------


def test_the_collator_can_be_built_from_a_processor() -> None:
    """The regression test for the crash that stopped the fine-tune stage.

    The constructor stored the tokenizer as ``self.tokenizer`` and then read
    it back as ``self._tokenizer``, so every run died with an AttributeError
    before it did any work. Nothing tested the collator, so the mistake was
    only ever found on the cluster.
    """
    collator = AudioCaptionCollator(_FakeProcessor())

    assert collator.tokenizer is not None
    assert collator.pad_token_id == 0


def test_the_tokenizer_is_taken_from_the_processor() -> None:
    """The processor holds the tokenizer, so the id comes from there.

    Gemma 4's processor exposes ``tokenizer`` as a sub-object, and the
    padding id has to be read from that sub-object rather than from the
    processor itself.
    """
    tokenizer = _FakeTokenizer(pad_token_id=5, eos_token_id=7)

    collator = AudioCaptionCollator(_FakeProcessor(tokenizer))

    assert collator.tokenizer is tokenizer
    assert collator.pad_token_id == 5


def test_a_processor_without_a_pad_token_uses_the_end_of_sequence_token() -> None:
    """Gemma 4's tokenizer has no padding token of its own.

    Falling back to the end-of-sequence id keeps the padding detection in
    ``build_labels`` working, because the loop that copies the caption
    tokens has to stop somewhere.
    """
    processor = _FakeProcessor(_FakeTokenizer(pad_token_id=None, eos_token_id=7))

    collator = AudioCaptionCollator(processor)

    assert collator.pad_token_id == 7


def test_a_processor_without_a_pad_or_end_of_sequence_token_still_builds() -> None:
    """A tokenizer with neither falls back to zero rather than to ``None``.

    A ``None`` padding id would silently compare false against every token,
    so the padding would never be detected.
    """
    processor = _FakeProcessor(_FakeTokenizer(pad_token_id=None, eos_token_id=None))

    collator = AudioCaptionCollator(processor)

    assert collator.pad_token_id == 0


def test_the_audio_markers_are_read_from_the_model_config() -> None:
    """The marker ids come from the checkpoint rather than from constants.

    A checkpoint with different special tokens still has to work, which is
    why the ids are looked up rather than hardcoded.
    """
    config = SimpleNamespace(audio_token_id=33, boa_token_id=11, eoa_token_index=22)

    collator = AudioCaptionCollator(_FakeProcessor(model_config=config))

    assert collator.audio_token_id == 33
    assert collator.bos_audio_id == 11
    assert collator.eos_audio_id == 22


def test_a_model_config_that_maps_names_to_ids_is_also_understood() -> None:
    """Some configurations expose a mapping rather than a set of attributes."""
    config = {"audio_token": 44, "begin_of_audio": 12, "end_of_audio": 23}

    collator = AudioCaptionCollator(_FakeProcessor(model_config=config))

    assert collator.audio_token_id == 44
    assert collator.bos_audio_id == 12
    assert collator.eos_audio_id == 23


def test_the_default_marker_ids_are_used_when_nothing_declares_them() -> None:
    """A processor that says nothing still yields a usable collator."""
    collator = AudioCaptionCollator(_FakeProcessor())

    assert collator.audio_token_id == AUDIO_TOKEN_ID
    assert collator.bos_audio_id == BOA_TOKEN_ID
    assert collator.eos_audio_id == EOA_TOKEN_ID


# -- masking -----------------------------------------------------------------


def test_the_loss_is_placed_on_the_caption_tokens_only() -> None:
    """The prompt and the audio span are masked out.

    A row looks like this::

        prompt   BOA   audio audio   EOA   caption tokens
        -100    -100    -100  -100   -100    supervised
    """
    collator = AudioCaptionCollator(_FakeProcessor())
    ids = _row(
        10,
        11,
        BOA_TOKEN_ID,
        AUDIO_TOKEN_ID,
        AUDIO_TOKEN_ID,
        EOA_TOKEN_ID,
        *CAPTION_TOKEN_IDS,
    )

    labels = collator.build_labels(ids)

    assert labels[:6].tolist() == [IGNORE_INDEX] * 6
    assert labels[6:].tolist() == list(CAPTION_TOKEN_IDS)


def test_the_padding_is_masked() -> None:
    """Padding carries no loss.

    A padded batch fills the shorter rows with the pad id, and the loop that
    copies the caption tokens has to stop there rather than carry on
    supervising pad positions.
    """
    collator = AudioCaptionCollator(_FakeProcessor(_FakeTokenizer(pad_token_id=0)))
    ids = _row(10, BOA_TOKEN_ID, AUDIO_TOKEN_ID, EOA_TOKEN_ID, 431, 872, 0, 0)

    labels = collator.build_labels(ids)

    assert labels[4:6].tolist() == [431, 872]
    assert labels[6:].tolist() == [IGNORE_INDEX, IGNORE_INDEX]


def test_the_caption_start_falls_back_to_the_last_audio_token() -> None:
    """A row without an end-of-audio marker still has a caption span.

    The audio span is located by its markers rather than by a fixed offset,
    because the processor emits a number of audio tokens that depends on the
    duration of the clip. The end-of-audio marker is the better anchor, but
    the last audio token is better than nothing.
    """
    collator = AudioCaptionCollator(_FakeProcessor())
    ids = _row(BOA_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, 700, 701)

    labels = collator.build_labels(ids)

    assert labels[:3].tolist() == [IGNORE_INDEX] * 3
    assert labels[3:].tolist() == [700, 701]


def test_a_row_without_any_audio_marker_supervises_the_tail() -> None:
    """Without a locatable span, the tail is supervised rather than nothing.

    Masking everything would train the model on no tokens at all and leave
    the loss undefined. Supervising the last quarter is a crude fallback,
    but it is better than an empty objective.
    """
    collator = AudioCaptionCollator(_FakeProcessor())
    ids = _row(*range(100, 116))

    labels = collator.build_labels(ids)

    assert labels[:8].tolist() == [IGNORE_INDEX] * 8
    assert labels[8:].tolist() == list(range(108, 116))


# -- the training record -----------------------------------------------------


def test_a_training_record_keeps_the_audio_in_its_own_message() -> None:
    """Gemma 4's processor wants the audio as a separate content block.

    Putting the audio inside the text message is not an error the processor
    reports; it produces a record with no audio in it and a model that
    captions from the prompt alone.
    """
    audio = np.zeros(16000, dtype=np.float32)

    example = build_training_example(audio, "A dog barks.", "Describe the audio.")

    messages = example["messages"]
    assert [message["role"] for message in messages] == ["user", "user", "assistant"]
    assert messages[0]["content"][0]["type"] == "text"
    assert messages[0]["content"][0]["text"] == "Describe the audio."
    assert messages[1]["content"][0]["type"] == "audio"
    assert messages[1]["content"][0]["audio"] is audio
    assert messages[2]["content"][0]["text"] == "A dog barks."


# -- collation ---------------------------------------------------------------


def test_the_batch_is_requested_padded_and_as_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    """The collator asks the processor for a padded batch of tensors.

    The padding goes inside ``processor_kwargs`` rather than in the plain
    keywords. Transformers warns once per call when a processor argument is
    handed over the wrong way, and on the cluster that warning was printed
    16,359 times in a single run, which buried every other line of the log.
    """
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())

    processor = _FakeProcessor(batch={"input_ids": _FakeTensor([_row(1, 2, 3)])})
    collator = AudioCaptionCollator(processor)

    collator([{"messages": []}])

    kwargs = processor.template_calls[0]["kwargs"]
    assert kwargs["processor_kwargs"]["padding"] is True
    assert kwargs["return_tensors"] == "pt"
    assert kwargs["tokenize"] is True


def test_the_padding_is_not_passed_as_a_plain_keyword(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plain ``padding`` keyword is the thing the library warns about.

    Transformers moves a stray keyword into the processor arguments and warns
    while it does so. It still reaches the processor, so the batch is the
    same either way, but the warning is printed on every single call.
    """
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())

    processor = _FakeProcessor(batch={"input_ids": _FakeTensor([_row(1, 2, 3)])})
    collator = AudioCaptionCollator(processor)

    collator([{"messages": []}])

    kwargs = processor.template_calls[0]["kwargs"]
    assert "padding" not in kwargs
    assert "return_tensors" not in kwargs["processor_kwargs"]


def test_the_batch_keeps_the_audio_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """The audio tensors must survive collation.

    TRL's default ``remove_unused_columns=True`` strips any column the
    model signature does not name, and the audio tensors are not named by
    it. A batch that loses them trains a text-only model that looks, in
    the loss curve, like a model that is learning.
    """
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())

    ids = _row(10, BOA_TOKEN_ID, AUDIO_TOKEN_ID, EOA_TOKEN_ID, 431, 872)
    batch = {
        "input_ids": _FakeTensor([ids]),
        "input_features": np.zeros((1, 2, 3), dtype=np.float32),
        "input_features_mask": np.ones((1, 2), dtype=np.int64),
    }
    collator = AudioCaptionCollator(_FakeProcessor(batch=batch))

    out = collator([{"messages": []}])

    assert "input_features" in out
    assert "input_features_mask" in out
    assert out["labels"][0].tolist() == [IGNORE_INDEX] * 4 + [431, 872]


def test_a_sequence_longer_than_the_limit_is_reported(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A truncated caption span is worth a warning.

    Nothing raises when the sequence is longer than the limit, so the
    warning is the only signal that the caption may have been cut off.
    """
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())

    ids = _row(*range(100, 130))
    batch = {"input_ids": _FakeTensor([ids])}
    collator = AudioCaptionCollator(_FakeProcessor(batch=batch), max_length=10)

    with caplog.at_level("WARNING"):
        collator([{"messages": []}])

    assert "exceeds max_length" in caplog.text
