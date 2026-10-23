"""Tests for the contract the fine-tune trainer imposes on its dataset.

Job 57936 died on the cluster with::

    TypeError: `train_dataset` must be a `Dataset` or `IterableDataset`, got `AudioCaptionDataset`.

TRL added that check in 1.10.0, and this repository pins ``trl`` without an
upper bound on purpose, so the cluster installed a release that refuses a
plain in-memory list of records. The records cannot simply be written into
Arrow either: each of the five captions of a clip carries its own reference
to the waveform, and Arrow would copy it every time, turning the 5.6 GB of
audio of the development split into roughly 28 GB.

So the trainer is handed an Arrow table of record indices, and the collator
resolves each index back to the record in the in-memory store.

A second defect was hiding behind the first. TRL's ``compute_loss`` counts
the tokens of every batch to report a throughput figure, and since 1.16 it
refuses a batch that carries neither an attention mask nor position ids::

    ValueError: Expected 'attention_mask' or 'position_ids' in inputs.

That one would have killed the run at the first training step, after seven
minutes of decoding audio and loading five billion weights, so the tests
below cover both.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from clotho_retrieval.finetune.collator import (
    RECORD_INDEX_COLUMN,
    AudioCaptionCollator,
    build_training_example,
)
from clotho_retrieval.finetune.data import AudioCaptionDataset

#: The marker ids of the fake processor. Gemma 4's real ids are far higher,
#: but they have to fit inside the tiny model's vocabulary here.
AUDIO_TOKEN_ID = 20
BOA_TOKEN_ID = 19
EOA_TOKEN_ID = 21

#: The padding id, kept apart from the end-of-sequence id so that the
#: attention mask can be told apart from a real end-of-sequence token.
PAD_TOKEN_ID = 0
EOS_TOKEN_ID = 1

#: The vocabulary size of the tiny model the trainer test fits.
VOCAB_SIZE = 64


class _FakeTokenizer:
    """The tokenizer attributes the collator reads."""

    def __init__(
        self,
        pad_token_id: int | None = PAD_TOKEN_ID,
        eos_token_id: int | None = EOS_TOKEN_ID,
    ) -> None:
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.model_max_length = 2048


class _FakeProcessor:
    """A processor that answers the handful of questions the collator asks.

    ``apply_chat_template`` returns a prepared batch rather than tokenising
    anything, which keeps these tests about the dataset contract rather than
    about Gemma 4's chat template.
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


class _RecordingProcessor:
    """A processor that encodes the record number into the token ids.

    The number is recoverable from the batch, so a test can tell which
    records the trainer actually consumed. The processor emits no attention
    mask, so the collator has to supply one, which is what the real trainer
    insists on.
    """

    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()
        self.model_config = SimpleNamespace(
            audio_token_id=AUDIO_TOKEN_ID,
            boa_token_id=BOA_TOKEN_ID,
            eoa_token_index=EOA_TOKEN_ID,
        )
        self.seen: list[int] = []

    def apply_chat_template(self, messages, **kwargs):
        import torch

        rows = []
        for entry in messages:
            number = int(entry[-1]["content"][0]["text"].split()[-1])
            self.seen.append(number)
            rows.append(
                [PAD_TOKEN_ID, BOA_TOKEN_ID, AUDIO_TOKEN_ID, EOA_TOKEN_ID, 10 + number]
            )
        return {"input_ids": torch.tensor(rows, dtype=torch.long)}


def _batch_ids(*rows: tuple[int, ...]):
    """A batch of token ids shaped the way a processor returns them.

    Real torch tensors rather than a stand-in, so that the collator walks
    the same path it walks on the cluster: a numpy dtype would make torch
    refuse the labels, and the test would be measuring the stand-in rather
    than the code.
    """
    import torch

    return torch.tensor([list(row) for row in rows], dtype=torch.long)


def _records(n: int = 4) -> list[dict[str, Any]]:
    """Build ``n`` training records whose caption names the record."""
    records = []
    for index in range(n):
        audio = np.zeros(1600, dtype=np.float32)
        records.append(
            build_training_example(audio, f"caption {index}", "Describe the audio.")
        )
    return records


# -- the Arrow view ----------------------------------------------------------


def test_the_dataset_offers_a_view_the_trainer_accepts() -> None:
    """``to_hf_dataset`` returns the Arrow table TRL asks for.

    TRL 1.10 and later refuse anything that is not a ``datasets.Dataset`` or
    a ``datasets.IterableDataset``. This is the regression test for job
    57936, which died on exactly that check.
    """
    datasets = pytest.importorskip("datasets")

    dataset = AudioCaptionDataset(_records(4))

    view = dataset.to_hf_dataset()

    assert isinstance(view, datasets.Dataset)


def test_the_arrow_view_carries_one_row_per_record() -> None:
    """Every record gets a row, and the rows are numbered in order."""
    pytest.importorskip("datasets")

    dataset = AudioCaptionDataset(_records(4))

    view = dataset.to_hf_dataset()

    assert len(view) == len(dataset)
    assert view.column_names == [RECORD_INDEX_COLUMN]
    assert list(view[RECORD_INDEX_COLUMN]) == [0, 1, 2, 3]


def test_the_arrow_view_does_not_carry_the_audio() -> None:
    """The point of the index table: the waveform stays out of Arrow.

    Arrow would copy the audio once per caption, so the development split
    would go from 5.6 GB to roughly 28 GB of duplicated audio in the
    training table.
    """
    pytest.importorskip("datasets")

    dataset = AudioCaptionDataset(_records(4))

    view = dataset.to_hf_dataset()

    assert "messages" not in view.column_names
    assert "audio" not in view.column_names


def test_the_evaluation_view_is_numbered_after_the_training_view() -> None:
    """Two datasets that share one collator need disjoint index ranges."""
    pytest.importorskip("datasets")

    train = AudioCaptionDataset(_records(4))
    evaluation = AudioCaptionDataset(_records(2))

    train_view = train.to_hf_dataset()
    evaluation_view = evaluation.to_hf_dataset(offset=len(train))

    assert list(train_view[RECORD_INDEX_COLUMN]) == [0, 1, 2, 3]
    assert list(evaluation_view[RECORD_INDEX_COLUMN]) == [4, 5]


# -- resolving an index row into its record -----------------------------------


def test_the_collator_resolves_an_index_row_into_its_record() -> None:
    """A row that names a record is resolved back to that record.

    The trainer hands the collator Arrow rows, and a row names the record it
    stands for rather than carrying it. If the resolution failed, every batch
    would be a copy of the same record and the model would learn one caption
    for the whole dataset.
    """
    pytest.importorskip("torch")

    records = _records(3)
    processor = _FakeProcessor(batch={"input_ids": _batch_ids((1, 2, 3))})
    collator = AudioCaptionCollator(processor, records=records)

    collator([{RECORD_INDEX_COLUMN: 2}])

    messages = processor.template_calls[0]["messages"]
    assert len(messages) == 1
    assert messages[0][-1]["content"][0]["text"] == "caption 2"


def test_a_record_that_carries_its_own_messages_is_used_as_it_is() -> None:
    """A feature with messages does not need the index column.

    This keeps the collator usable directly on records, which is how the
    rest of the test suite and any custom training script use it.
    """
    pytest.importorskip("torch")

    records = _records(3)
    processor = _FakeProcessor(batch={"input_ids": _batch_ids((1, 2, 3))})
    collator = AudioCaptionCollator(processor, records=records)

    collator([records[1]])

    messages = processor.template_calls[0]["messages"]
    assert messages[0][-1]["content"][0]["text"] == "caption 1"


def test_a_row_that_names_nothing_is_reported() -> None:
    """A feature with neither messages nor an index cannot be resolved.

    The alternative is to train on an empty batch, which fails later and far
    from the cause.
    """
    pytest.importorskip("torch")

    processor = _FakeProcessor(batch={"input_ids": _batch_ids((1, 2, 3))})
    collator = AudioCaptionCollator(processor, records=_records(3))

    with pytest.raises(KeyError, match=RECORD_INDEX_COLUMN):
        collator([{"something_else": 1}])


def test_an_index_without_a_record_store_is_reported() -> None:
    """The collator has to be given the store to resolve an index against."""
    pytest.importorskip("torch")

    processor = _FakeProcessor(batch={"input_ids": _batch_ids((1, 2, 3))})
    collator = AudioCaptionCollator(processor)

    with pytest.raises(KeyError, match="record store"):
        collator([{RECORD_INDEX_COLUMN: 0}])


def test_an_index_outside_the_store_is_reported() -> None:
    """An index past the end of the store is a bug, not an empty batch."""
    pytest.importorskip("torch")

    processor = _FakeProcessor(batch={"input_ids": _batch_ids((1, 2, 3))})
    collator = AudioCaptionCollator(processor, records=_records(2))

    with pytest.raises(KeyError, match="outside the store"):
        collator([{RECORD_INDEX_COLUMN: 7}])


# -- the attention mask ------------------------------------------------------


def test_every_batch_carries_an_attention_mask() -> None:
    """TRL refuses a batch that carries neither a mask nor position ids.

    The mask is built from the padding id, because the alternative is a
    trainer that dies at the first step with ``Expected 'attention_mask' or
    'position_ids' in inputs``.
    """
    pytest.importorskip("torch")

    ids = (PAD_TOKEN_ID, BOA_TOKEN_ID, AUDIO_TOKEN_ID, EOA_TOKEN_ID, 30, 31)
    processor = _FakeProcessor(batch={"input_ids": _batch_ids(ids)})
    collator = AudioCaptionCollator(processor, records=_records(2))

    out = collator([{RECORD_INDEX_COLUMN: 0}])

    assert "attention_mask" in out
    mask = np.asarray(out["attention_mask"])
    assert mask[0].tolist() == [0, 1, 1, 1, 1, 1]


def test_a_mask_the_processor_already_provided_is_left_alone() -> None:
    """A processor that emits a mask keeps it.

    Gemma 4's processor emits the mask itself, and rebuilding it would
    overwrite the processor's own padding decisions.
    """
    torch = pytest.importorskip("torch")

    ids = (PAD_TOKEN_ID, BOA_TOKEN_ID, AUDIO_TOKEN_ID, EOA_TOKEN_ID, 30, 31)
    given = torch.ones((1, 6), dtype=torch.long)
    processor = _FakeProcessor(
        batch={"input_ids": _batch_ids(ids), "attention_mask": given}
    )
    collator = AudioCaptionCollator(processor, records=_records(2))

    out = collator([{RECORD_INDEX_COLUMN: 0}])

    assert out["attention_mask"] is given


def test_the_mask_is_not_guessed_when_padding_is_the_end_of_sequence() -> None:
    """A padding id equal to the end-of-sequence id cannot be masked out.

    Masking it would hide real end-of-sequence tokens, and the run would
    fail later with a loss that never moves. The collator says so instead.
    """
    pytest.importorskip("torch")

    processor = _FakeProcessor(
        tokenizer=_FakeTokenizer(pad_token_id=EOS_TOKEN_ID, eos_token_id=EOS_TOKEN_ID)
    )
    collator = AudioCaptionCollator(processor, records=_records(2))

    ids = (PAD_TOKEN_ID, BOA_TOKEN_ID, AUDIO_TOKEN_ID, EOA_TOKEN_ID, 30, 31)
    processor._batch = {"input_ids": _batch_ids(ids)}

    with pytest.raises(ValueError, match="attention mask"):
        collator([{RECORD_INDEX_COLUMN: 0}])


# -- the trainer itself ------------------------------------------------------


def test_the_sft_trainer_accepts_the_dataset_the_repository_builds(tmp_path) -> None:
    """The real ``SFTTrainer`` takes the dataset and trains on it.

    This is the end-to-end regression test for job 57936. The trainer is
    given the Arrow view, the collator resolves the indices, and one epoch
    runs to completion.

    A tiny Llama stands in for Gemma 4: the dataset contract and the
    attention mask are checked by TRL before the model is ever called, so
    the shape of the model does not matter here, and a five-billion-parameter
    checkpoint does not belong in a unit test.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    trl = pytest.importorskip("trl")
    tokenizers = pytest.importorskip("tokenizers")
    pytest.importorskip("datasets")

    records = _records(8)
    dataset = AudioCaptionDataset(records)
    view = dataset.to_hf_dataset()

    processor = _RecordingProcessor()
    collator = AudioCaptionCollator(processor, records=records)

    model = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size=VOCAB_SIZE,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
    )

    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizers.Tokenizer(
            tokenizers.models.WordLevel(
                vocab={f"tok{i}": i for i in range(VOCAB_SIZE)}, unk_token="tok0"
            )
        ),
        unk_token="tok0",
        eos_token="tok1",
        pad_token="tok0",
    )

    args = trl.SFTConfig(
        output_dir=str(tmp_path / "out"),
        per_device_train_batch_size=2,
        num_train_epochs=1,
        logging_steps=100,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=32,
        use_cpu=True,
    )

    trainer = trl.SFTTrainer(
        model=model,
        args=args,
        train_dataset=view,
        data_collator=collator,
        processing_class=tokenizer,
    )

    result = trainer.train()

    # Eight records at a batch size of two is four steps.
    assert result.global_step == 4
    # Every record was seen exactly once, which proves the index table was
    # resolved into the records rather than into one repeated record.
    assert sorted(processor.seen) == list(range(8))
    assert isinstance(trainer.model, torch.nn.Module)
