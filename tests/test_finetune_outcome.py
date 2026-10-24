"""Tests for the record that one fine-tuning run leaves behind.

Job 57954 finished the training and died on the last line of the stage::

    File ".../finetune/train_lora.py", line 114, in save
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    TypeError: Object of type PosixPath is not JSON serializable

The payload carries a copy of the training configuration, and that
configuration declares its output directory as a ``Path``.
``dataclasses.asdict`` copies the path object as it is, and ``json.dumps``
refuses it.

The failure is at the worst possible moment. The adapter was written, the
processor was written, the evaluation had run, and three GPU hours were
spent. The file that says what the run cost is the last thing the stage
writes, so the run produced a perfectly good adapter and no record of
itself. The next submission would then have skipped the stage on the
adapter that was already there, and the outcome would never have existed
at all.

These tests cover the writing of that record:

* an outcome built from a real training configuration can be written,
* what is written can be read back,
* the paths in it are strings rather than path objects, and
* the cost and the audio measurement are in the document.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from clotho_retrieval.config import TrainConfig
from clotho_retrieval.finetune.train_lora import TrainingOutcome


def _an_outcome() -> TrainingOutcome:
    """An outcome built the way the fine-tune stage builds it.

    The hyperparameters are a copy of a real training configuration, which is
    what carries the path into the payload. A configuration assembled by hand
    in a test would not reproduce the failure.
    """
    train_config = TrainConfig()
    return TrainingOutcome(
        run_name=train_config.run_name,
        output_dir="runs/gemma4-e2b-lora",
        adapter_path="runs/gemma4-e2b-lora",
        train_loss=1.83,
        eval_loss=1.779,
        train_runtime_s=10480.0,
        samples_per_second=5.494,
        peak_gpu_gb=41.2,
        n_train_records=19195,
        n_eval_records=5225,
        effective_batch_size=16,
        hyperparams=asdict(train_config) | {"prompt_id": "v1", "model_id": "gemma-4-E2B-it"},
        environment={"python": "3.12.15", "gpu": "NVIDIA A100-SXM4-80GB"},
        measured_tokens_per_record=672.6,
        expected_audio_tokens_per_record=570.0,
    )


def _write_and_read(outcome: TrainingOutcome, tmp_path: Path) -> dict:
    """Write the outcome and read it back as JSON."""
    path = outcome.save(tmp_path / "training_outcome.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_an_outcome_carrying_a_configuration_can_be_written(tmp_path: Path) -> None:
    """The regression test for the crash that ended job 57954.

    Before the fix this raised ``TypeError: Object of type PosixPath is not
    JSON serializable``, after three GPU hours and with a perfectly good
    adapter already on disk.
    """
    outcome = _an_outcome()

    path = outcome.save(tmp_path / "training_outcome.json")

    assert path.exists(), "the outcome was not written"
    assert path.name == "training_outcome.json"


def test_the_configuration_paths_are_written_as_strings(tmp_path: Path) -> None:
    """A path in the document would not survive a round trip.

    The document is read by the notebook and by the report, and a path
    object in it is a path object that has to be handled again downstream.
    A string is what both of them expect.
    """
    outcome = _an_outcome()

    payload = _write_and_read(outcome, tmp_path)

    output_dir = payload["hyperparams"]["output_dir"]
    assert isinstance(output_dir, str), f"the output directory is a {type(output_dir)}"
    assert output_dir == str(TrainConfig().output_dir)


def test_no_path_object_survives_anywhere_in_the_document(tmp_path: Path) -> None:
    """The check is recursive, because a path can sit anywhere in a config.

    A new field of type ``Path`` would otherwise reintroduce the same crash
    at the same place, three GPU hours later.
    """

    def paths_in(value: object) -> list[str]:
        if isinstance(value, Path):
            return [str(value)]
        if isinstance(value, dict):
            return [found for item in value.values() for found in paths_in(item)]
        if isinstance(value, list):
            return [found for item in value for found in paths_in(item)]
        return []

    outcome = _an_outcome()

    path = outcome.save(tmp_path / "training_outcome.json")
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert paths_in(payload) == []


def test_the_outcome_reads_back_with_the_numbers_it_carries(tmp_path: Path) -> None:
    """What is written has to be the run that was measured."""
    outcome = _an_outcome()

    payload = _write_and_read(outcome, tmp_path)

    assert payload["train_loss"] == 1.83
    assert payload["eval_loss"] == 1.779
    assert payload["n_train_records"] == 19195
    assert payload["n_eval_records"] == 5225
    assert payload["effective_batch_size"] == 16
    assert payload["hyperparams"]["prompt_id"] == "v1"


def test_the_cost_of_the_run_is_in_the_document(tmp_path: Path) -> None:
    """The report reads the cost from here, so it has to be there."""
    outcome = _an_outcome()

    payload = _write_and_read(outcome, tmp_path)

    cost = payload["cost"]
    assert cost["stage"] == "finetune"
    assert cost["wall_clock_s"] == 10480.0
    assert cost["n_items"] == 19195


def test_the_audio_measurement_is_in_the_document(tmp_path: Path) -> None:
    """The evidence that the audio reached the model is part of the record.

    The measurement is what the report cites when it says the fine-tuned
    captions are grounded in the audio, so it belongs next to the numbers
    rather than only in a log file that is not kept.
    """
    outcome = _an_outcome()

    payload = _write_and_read(outcome, tmp_path)

    assert payload["measured_tokens_per_record"] == 672.6
    assert payload["expected_audio_tokens_per_record"] == 570.0


def test_an_outcome_without_a_measurement_still_writes(tmp_path: Path) -> None:
    """A run that could not be measured is not a run that cannot be recorded.

    The measurement depends on the trainer's log, and a run that produced no
    usable log still produced an adapter, a loss and a wall clock. Those are
    worth writing down.
    """
    outcome = TrainingOutcome(
        run_name="gemma4-e2b-clotho-lora",
        output_dir="runs/gemma4-e2b-lora",
        adapter_path="runs/gemma4-e2b-lora",
    )

    payload = _write_and_read(outcome, tmp_path)

    assert payload["measured_tokens_per_record"] is None
    assert payload["warnings"] == []


# -- the price of the run -----------------------------------------------------
def test_the_cost_is_priced_on_the_card_the_run_names() -> None:
    """A dollar figure is only comparable with another one when both were
    priced on the same card.

    The captioning and retrieval stages were priced on the L40S at $0.98 an
    hour. The fine-tune left the name out, so it fell back to the default
    $1.29, and the report's total was a sum of dollars that were never
    comparable with one another.
    """
    outcome = TrainingOutcome(
        run_name="run",
        output_dir="runs/gemma4-e2b-lora",
        adapter_path="runs/gemma4-e2b-lora",
        train_runtime_s=3600.0,
        gpu_name="L40S",
    )

    cost = outcome.cost

    assert cost.gpu_name == "L40S"
    assert cost.gpu_hourly_usd == pytest.approx(0.98)
    assert cost.cost_usd == pytest.approx(0.98)


def test_the_rate_the_run_gives_is_used_over_the_built_in_one() -> None:
    """A card the rate table does not carry can still be priced."""
    outcome = TrainingOutcome(
        run_name="run",
        output_dir="runs/gemma4-e2b-lora",
        adapter_path="runs/gemma4-e2b-lora",
        train_runtime_s=3600.0,
        gpu_name="SomeOtherCard",
        gpu_hourly_usd=0.42,
    )

    assert outcome.cost.gpu_hourly_usd == pytest.approx(0.42)
    assert outcome.cost.cost_usd == pytest.approx(0.42)


def test_the_cost_block_can_be_left_out(tmp_path: Path) -> None:
    """A run whose card is not known has no rate to apply to its hours.

    The report would then price the stage at a rate nothing else was priced
    at, and the total would look like a measurement when it was a guess.
    """
    outcome = TrainingOutcome(
        run_name="run",
        output_dir="runs/gemma4-e2b-lora",
        adapter_path="runs/gemma4-e2b-lora",
        train_runtime_s=3600.0,
    )

    path = outcome.save(tmp_path / "training_outcome.json", include_cost=False)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert "cost" not in payload
    assert payload["train_runtime_s"] == 3600.0
