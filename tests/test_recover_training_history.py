"""Tests for recovering the training history from a printed log.

A fine-tuning run that was started before the code that persists the
training history existed leaves no curve behind, and a run that is killed
by the scheduler leaves only the log. The trainer prints every record it
logs, so the log holds the whole history of the run. These tests cover
the parser that recovers it, the script that writes the recovered files,
and the smoothing that makes the curve readable.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from clotho_retrieval.analysis.figures import _running_mean
from clotho_retrieval.finetune.history import (
    HISTORY_FIGURE_FILENAME,
    HISTORY_FILENAME,
    gpu_name_in_log,
    parse_trainer_log,
    recover_training_history,
)

pytest.importorskip("matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[1]

#: A miniature of the real run: sixty steps over two epochs, logged every
#: ten steps, with one evaluation at the end of the first epoch.
TOTAL_STEPS = 60
TRAIN_EVENTS = (
    (10, "0.3333", "6.737"),
    (20, "0.6667", "6.258"),
    (30, "1", "5.194"),
    (40, "1.3333", "4.402"),
    (50, "1.6667", "3.101"),
    (60, "2", "2.604"),
)


# -- a log shaped like the one the trainer writes --------------------------
def _bar(step: int, total: int = TOTAL_STEPS) -> str:
    """One progress-bar redraw, the way tqdm writes it."""
    return f"\r  0%|          | {step}/{total} [00:26<2:23:10,  2.39s/it]"


def _train_record(epoch: str, loss: str) -> str:
    """The dict the trainer prints for a training event."""
    return (
        f"{{'loss': '{loss}', 'grad_norm': '10.02', 'learning_rate': '1.667e-05', "
        f"'entropy': '1.029', 'mean_token_accuracy': '0.2624', "
        f"'num_tokens': '1.064e+05', 'epoch': '{epoch}'}}"
    )


def _train_event(step: int, epoch: str, loss: str) -> str:
    """A training record, with the progress bar that precedes it."""
    return f"{_bar(step)}\r{' ' * 47}\r{_train_record(epoch, loss)}\n"


def _eval_record(epoch: str, loss: str) -> str:
    """The dict the trainer prints for an evaluation event."""
    return (
        f"{{'eval_loss': '{loss}', 'eval_runtime': '282.6', "
        f"'eval_samples_per_second': '18.49', 'eval_steps_per_second': '2.314', "
        f"'eval_entropy': '1.856', 'eval_mean_token_accuracy': '0.6152', "
        f"'eval_num_tokens': '1.291e+07', 'epoch': '{epoch}'}}"
    )


SUMMARY = (
    "{'train_runtime': '1.039e+04', 'train_samples_per_second': '5.54', "
    "'train_steps_per_second': '0.346', 'train_loss': '1.827', 'epoch': '2'}\n"
)


def _log(*, with_bar: bool = True, records_first: bool = False) -> str:
    """A log of a run of two epochs that logged every ten steps.

    ``with_bar`` drops the progress bar, which is what a log written
    without one looks like. ``records_first`` writes the two streams of
    the log out of order: every record is printed before any progress
    bar, so no record has a counter in front of it.
    """
    events: list[str] = []
    for step, epoch, loss in TRAIN_EVENTS:
        events.append(
            _train_event(step, epoch, loss) if with_bar
            else f"{_train_record(epoch, loss)}\n"
        )
        if step == 30:
            events.append(_eval_record("1", "1.835"))
    events.append(SUMMARY)
    if records_first:
        # The two streams of the log interleaved out of order, so no record
        # was preceded by a counter.
        plain = [
            f"{_train_record(epoch, loss)}\n" for step, epoch, loss in TRAIN_EVENTS
        ]
        body = (
            "".join(plain[:3]) + _eval_record("1", "1.835") + "".join(plain[3:]) + SUMMARY
        )
        return body + "".join(_bar(step) for step, _, _ in TRAIN_EVENTS)
    parts = ["INFO Training on 3839 clips of development\n"]
    parts.extend(events)
    return "".join(parts)


# -- the parser --------------------------------------------------------------
def test_the_records_of_a_printed_log_are_recovered() -> None:
    parsed = parse_trainer_log(_log())
    training = [r for r in parsed.records if "loss" in r]
    evaluation = [r for r in parsed.records if "eval_loss" in r]
    assert len(training) == 6
    assert len(evaluation) == 1
    assert training[0]["loss"] == pytest.approx(6.737)


def test_the_printed_numbers_are_read_as_numbers() -> None:
    """The trainer prints its numbers as strings, and they are measurements."""
    parsed = parse_trainer_log(_log())
    training = [r for r in parsed.records if "loss" in r]
    assert isinstance(training[0]["loss"], float)
    assert training[0]["learning_rate"] == pytest.approx(1.667e-05)
    assert training[0]["grad_norm"] == pytest.approx(10.02)


def test_the_step_is_read_off_the_progress_bar() -> None:
    """The trainer does not log the step, so the bar is read instead."""
    parsed = parse_trainer_log(_log())
    training = [r for r in parsed.records if "loss" in r]
    assert [r["step"] for r in training] == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    assert parsed.total_steps == TOTAL_STEPS
    assert parsed.step_source == "progress bar"


def test_the_step_falls_back_to_the_epoch_when_no_record_has_a_counter() -> None:
    """A log whose two streams interleaved out of order still has a scale."""
    parsed = parse_trainer_log(_log(records_first=True))
    training = [r for r in parsed.records if "loss" in r]
    assert [r["step"] for r in training] == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    assert parsed.step_source == "epoch"


def test_the_step_falls_back_to_the_order_when_the_bar_is_missing() -> None:
    """Without a bar the scale is unknown, so the records are numbered."""
    parsed = parse_trainer_log(_log(with_bar=False))
    training = [r for r in parsed.records if "loss" in r]
    assert [r["step"] for r in training] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert parsed.step_source == "record ordinal"


def test_a_scale_that_does_not_add_up_is_discarded() -> None:
    """A total belonging to another bar gives a wrong scale, not a right one.

    The run was killed part way through its last epoch, so the last record
    does not reach the epoch the summary claims, and the scale implied by
    the bar's total and the epoch count does not add up. A wrong scale is
    worse than no scale, so it is discarded.
    """
    records = [
        f"{_train_record(epoch, loss)}\n" for step, epoch, loss in TRAIN_EVENTS
    ]
    records[-1] = f"{_train_record('1.8', '2.604')}\n"
    text = (
        "".join(records[:3])
        + _eval_record("1", "1.835")
        + "".join(records[3:])
        + SUMMARY
        # A progress bar belonging to another run, whose total is not this
        # run's total.
        + _bar(999, 999)
    )
    parsed = parse_trainer_log(text)
    training = [r for r in parsed.records if "loss" in r]
    assert parsed.step_source == "record ordinal"
    assert [r["step"] for r in training] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_the_closing_summary_is_not_one_of_the_records() -> None:
    """The summary holds the run's totals, not a point on the curve."""
    parsed = parse_trainer_log(_log())
    assert all("train_runtime" not in r for r in parsed.records)
    assert parsed.final["train_loss"] == pytest.approx(1.827)
    assert parsed.final["train_runtime_s"] == pytest.approx(10390.0)
    assert parsed.final["epochs"] == pytest.approx(2.0)


def test_the_last_evaluation_loss_is_the_one_recorded() -> None:
    parsed = parse_trainer_log(_log())
    assert parsed.final["eval_loss"] == pytest.approx(1.835)


def test_the_records_are_in_the_order_the_trainer_logged_them() -> None:
    """The evaluation event happened after the third training record."""
    parsed = parse_trainer_log(_log())
    kinds = [
        "evaluation" if "eval_loss" in r else "training" for r in parsed.records
    ]
    assert kinds == [
        "training",
        "training",
        "training",
        "evaluation",
        "training",
        "training",
        "training",
    ]


def test_a_log_with_no_records_is_reported_rather_than_guessed() -> None:
    parsed = parse_trainer_log("INFO nothing happened here\n")
    assert parsed.records == []
    assert parsed.step_source == "none"


def test_a_blob_that_is_not_a_record_is_passed_over() -> None:
    """A nested dict in the log is not a trainer record."""
    parsed = parse_trainer_log('INFO config {"a": {"b": 1}}\n')
    assert parsed.records == []


def test_the_history_says_where_the_step_axis_came_from() -> None:
    """A reader must not have to guess what the axis means."""
    parsed = parse_trainer_log(_log())
    assert parsed.final["step_source"] == "progress bar"
    assert parsed.final["total_steps"] == TOTAL_STEPS


# -- the stage's own summary -------------------------------------------------
#: What the stage prints when it finishes, and what the batch script prints
#: above it: the card the job was given.
STAGE_SUMMARY = (
    "Wall clock: 2.91 h\n"
    "Peak VRAM: 41.2 GB\n"
    "GPU: NVIDIA L40S, 46068 MiB\n"
)


def test_the_wall_clock_the_stage_printed_is_read_from_the_log() -> None:
    """The stage's own wall clock covers the evaluation passes as well.

    The trainer's ``train_runtime`` is the training loop alone, so it leaves
    out the passes the accelerator was busy with at the end of each epoch.
    The two are different numbers and the record has to say which one it
    took, rather than letting the two be confused.
    """
    parsed = parse_trainer_log(_log() + STAGE_SUMMARY)
    assert parsed.final["stage_wall_clock_s"] == pytest.approx(2.91 * 3600.0)
    assert parsed.final["train_runtime_s"] == pytest.approx(10390.0)
    assert parsed.final["stage_wall_clock_s"] != parsed.final["train_runtime_s"]


def test_the_peak_memory_the_stage_printed_is_read_from_the_log() -> None:
    parsed = parse_trainer_log(_log() + STAGE_SUMMARY)
    assert parsed.final["peak_gpu_gb"] == pytest.approx(41.2)


def test_the_accelerator_the_batch_script_named_is_read_from_the_log() -> None:
    """Only the name is the accelerator; the memory beside it is not."""
    parsed = parse_trainer_log(_log() + STAGE_SUMMARY)
    assert parsed.final["gpu_name"] == "L40S"


def test_a_log_without_the_summary_leaves_the_wall_clock_unsaid() -> None:
    """A number that was not measured is not invented."""
    parsed = parse_trainer_log(_log())
    assert "stage_wall_clock_s" not in parsed.final
    assert "gpu_name" not in parsed.final


def test_the_accelerator_is_read_without_the_vendor_prefix() -> None:
    """The rate table is keyed on the card, not on the card and its vendor."""
    assert gpu_name_in_log("GPU: NVIDIA L40S, 46068 MiB") == "L40S"
    assert gpu_name_in_log("GPU: NVIDIA A100-SXM4-80GB\n") == "A100-SXM4-80GB"
    assert gpu_name_in_log("nothing here") is None


def test_the_summary_lines_are_not_records_of_the_curve() -> None:
    """The summary is the run's totals, not points on the curve."""
    parsed = parse_trainer_log(_log() + STAGE_SUMMARY)
    assert len([r for r in parsed.records if "loss" in r]) == 6
    assert all("Wall clock" not in str(record) for record in parsed.records)


# -- the recovery ------------------------------------------------------------
def test_the_history_and_the_curve_are_rebuilt_from_a_log(tmp_path: Path) -> None:
    log = tmp_path / "stage_finetune.log"
    log.write_text(_log(), encoding="utf-8")
    out = tmp_path / "run"

    path = recover_training_history(log, out, run_name="gemma4-e2b-clotho-lora")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["run_name"] == "gemma4-e2b-clotho-lora"
    assert payload["n_records"] == 7
    assert (out / HISTORY_FILENAME).exists()
    assert (out / HISTORY_FIGURE_FILENAME).stat().st_size > 1000
    # The numbers the picture was drawn from are written beside it.
    assert (out / "data" / "training_history.json").exists()


def test_the_numbers_the_outcome_file_holds_are_not_replaced(tmp_path: Path) -> None:
    """The outcome file was written by the run, so it wins."""
    log = tmp_path / "stage_finetune.log"
    log.write_text(_log(), encoding="utf-8")
    out = tmp_path / "run"
    out.mkdir()
    (out / "training_outcome.json").write_text(
        json.dumps({"train_loss": 1.9, "peak_gpu_gb": 11.0}), encoding="utf-8"
    )

    path = recover_training_history(log, out, run_name="run")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["final"]["train_loss"] == pytest.approx(1.9)
    assert payload["final"]["peak_gpu_gb"] == pytest.approx(11.0)


def test_a_run_without_an_outcome_file_still_gets_its_history(tmp_path: Path) -> None:
    log = tmp_path / "stage_finetune.log"
    log.write_text(_log(), encoding="utf-8")
    out = tmp_path / "run"

    path = recover_training_history(log, out, run_name="run")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["final"]["train_loss"] == pytest.approx(1.827)


# -- the script --------------------------------------------------------------
def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "recover_training_history.py"),
            *args,
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )


def test_the_script_rebuilds_the_curve_from_a_log(tmp_path: Path) -> None:
    log = tmp_path / "stage_finetune.log"
    log.write_text(_log(), encoding="utf-8")
    out = tmp_path / "run"

    result = _run_script(
        "--log", str(log), "--out", str(out), "--run-name", "gemma4-e2b-clotho-lora"
    )

    assert result.returncode == 0, result.stderr
    assert (out / HISTORY_FILENAME).exists()
    assert (out / HISTORY_FIGURE_FILENAME).exists()
    payload = json.loads((out / HISTORY_FILENAME).read_text(encoding="utf-8"))
    assert payload["n_records"] == 7
    assert "progress bar" in result.stdout


def test_the_script_fails_when_the_log_holds_no_records(tmp_path: Path) -> None:
    """A script that cannot recover anything must not say it did."""
    log = tmp_path / "stage_finetune.log"
    log.write_text("INFO nothing happened\n", encoding="utf-8")

    result = _run_script("--log", str(log), "--out", str(tmp_path / "run"))

    assert result.returncode == 1
    assert not (tmp_path / "run" / HISTORY_FILENAME).exists()


def test_the_script_fails_when_the_log_is_missing(tmp_path: Path) -> None:
    result = _run_script("--log", str(tmp_path / "absent.log"))
    assert result.returncode == 1


# -- the smoothing -----------------------------------------------------------
def test_the_smoothed_curve_stays_within_the_range_of_the_data() -> None:
    """The mean is over the data that is there, not over the whole window.

    Dividing the sum by the full window at the ends puts a spike at each
    end of the smoothed curve, which says nothing about the run.
    """
    values = [float(v) for v in range(1, 21)]
    smoothed = _running_mean(values, window=5)
    assert min(smoothed) >= min(values)
    assert max(smoothed) <= max(values)
    assert smoothed[10] == pytest.approx(11.0)


def test_the_smoothed_curve_of_a_flat_series_is_flat() -> None:
    smoothed = _running_mean([3.0] * 20, window=5)
    assert all(value == pytest.approx(3.0) for value in smoothed)


def test_a_window_of_one_leaves_the_values_alone() -> None:
    assert _running_mean([1.0, 2.0, 3.0], window=1) == [1.0, 2.0, 3.0]
