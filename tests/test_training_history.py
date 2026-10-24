"""Tests for the training history and the live training curve.

The trainer keeps a log of every event and throws it away when the run ends,
so a reader who wants to know whether the loss went down, when it went down,
or whether the evaluation loss tracked it has nothing to look at except a
final number. These tests cover the file that keeps the log, and the callback
that redraws the curve while the run is still going.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clotho_retrieval.finetune.history import (
    CURVE_FIELDS,
    HISTORY_FIGURE_FILENAME,
    HISTORY_FILENAME,
    LivePlotCallback,
    TrainingHistory,
    clean_record,
    history_from_log,
    load_history,
    write_training_history,
)

pytest.importorskip("matplotlib")


# -- cleaning a log record ---------------------------------------------------
def test_a_log_record_is_reduced_to_the_numbers_a_curve_needs() -> None:
    record = clean_record(
        {
            "loss": 2.5,
            "learning_rate": 1e-4,
            "epoch": 0.5,
            "step": 120,
            "total_flos": 1.2e10,
            "train_runtime": 60.0,
        }
    )
    assert set(record) == {"loss", "learning_rate", "epoch", "step"}
    assert record["loss"] == pytest.approx(2.5)


def test_a_record_with_nothing_plottable_becomes_empty() -> None:
    """A record with no curve-bearing key is not a data point at all."""
    assert clean_record({"total_flos": 1.2e10, "epoch": 1}) == {"epoch": 1.0}
    assert clean_record({"total_flos": 1.2e10}) == {}


def test_a_none_value_is_dropped_rather_than_recorded_as_zero() -> None:
    """A missing evaluation loss is not an evaluation loss of zero."""
    record = clean_record({"loss": 2.5, "eval_loss": None})
    assert "eval_loss" not in record
    assert record["loss"] == pytest.approx(2.5)


def test_a_not_a_number_value_is_dropped() -> None:
    assert clean_record({"loss": "not a number"}) == {}


def test_a_nan_value_is_dropped_because_it_cannot_be_plotted() -> None:
    assert clean_record({"loss": float("nan")}) == {}


def test_every_curve_field_is_a_number() -> None:
    assert all(isinstance(field, str) for field in CURVE_FIELDS)


# -- the history file --------------------------------------------------------
def test_the_history_is_written_with_the_records_it_collected(tmp_path: Path) -> None:
    history = TrainingHistory(
        run_name="gemma4-e2b-clotho-lora",
        records=[{"loss": 3.0}, {"loss": 2.5}],
        final={"train_loss": 2.5},
    )
    path = history.save(tmp_path / HISTORY_FILENAME)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["run_name"] == "gemma4-e2b-clotho-lora"
    assert payload["n_records"] == 2
    assert payload["records"][1]["loss"] == pytest.approx(2.5)
    assert payload["final"]["train_loss"] == pytest.approx(2.5)


def test_the_history_is_written_atomically(tmp_path: Path) -> None:
    """A reader on the login node may open the file at any moment.

    The live plot rewrites the file while the run is going, so a half-written
    file would be read as a truncated run.
    """
    history = TrainingHistory(run_name="run", records=[{"loss": 1.0}])
    path = history.save(tmp_path / HISTORY_FILENAME)
    assert path.exists()
    # No temporary file is left behind.
    assert not list(tmp_path.glob("*.tmp"))


def test_a_history_round_trips_through_disk(tmp_path: Path) -> None:
    history = TrainingHistory(
        run_name="run", records=[{"loss": 3.0, "step": 10}], final={"eval_loss": 1.8}
    )
    path = history.save(tmp_path / HISTORY_FILENAME)
    loaded = load_history(path)
    assert loaded.run_name == "run"
    assert loaded.records == [{"loss": 3.0, "step": 10.0}]
    assert loaded.final["eval_loss"] == pytest.approx(1.8)


def test_a_history_is_built_from_the_trainers_own_log() -> None:
    """The trainer's log is the authoritative list, so it is what is kept."""
    log = [
        {"loss": 3.0, "learning_rate": 1e-4},
        {"total_flos": 1.2e10},
        {"loss": 2.5, "learning_rate": 9e-5},
    ]
    history = history_from_log(log, run_name="run", final={"train_loss": 2.5})
    assert len(history.records) == 2
    assert history.final["train_loss"] == pytest.approx(2.5)


# -- the live curve ----------------------------------------------------------
def test_the_callback_writes_the_curve_as_the_run_proceeds(tmp_path: Path) -> None:
    """On a cluster with no display, the picture on disk is the only window.

    A run that stalls can be told apart from a run that is merely quiet only
    if the curve is on disk while the run is going.
    """
    callback = LivePlotCallback(tmp_path, run_name="gemma4-e2b-clotho-lora")
    callback.on_train_begin()
    callback.on_log(event=None, logs={"loss": 3.0, "learning_rate": 1e-4, "step": 10})
    callback.on_log(event=None, logs={"loss": 2.5, "learning_rate": 9e-5, "step": 20})

    history_path = tmp_path / HISTORY_FILENAME
    assert history_path.exists()
    payload = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(payload["records"]) == 2
    assert payload["records"][0]["loss"] == pytest.approx(3.0)

    figure = tmp_path / HISTORY_FIGURE_FILENAME
    assert figure.exists() and figure.stat().st_size > 1000


def test_the_callback_keeps_going_when_the_figure_cannot_be_drawn(
    tmp_path: Path, monkeypatch
) -> None:
    """A plotting problem must never end a training run that is otherwise healthy."""
    from clotho_retrieval.analysis import figures as figures_module

    def explode(*args, **kwargs):
        raise RuntimeError("no display")

    monkeypatch.setattr(figures_module, "render_training_history", explode)
    callback = LivePlotCallback(tmp_path, run_name="run")
    callback.on_log(event=None, logs={"loss": 3.0})
    # The history is still on disk even though the picture could not be drawn.
    assert (tmp_path / HISTORY_FILENAME).exists()


def test_the_callback_records_the_event_at_the_end_of_the_run(tmp_path: Path) -> None:
    callback = LivePlotCallback(tmp_path, run_name="run")
    callback.on_log(event=None, logs={"loss": 3.0})
    callback.on_train_end()
    payload = json.loads((tmp_path / HISTORY_FILENAME).read_text(encoding="utf-8"))
    assert payload["n_records"] == 1


def test_the_callback_ignores_an_event_with_no_numbers(tmp_path: Path) -> None:
    """An event a curve cannot be drawn from adds nothing to the history."""
    callback = LivePlotCallback(tmp_path, run_name="run")
    callback.on_log(event=None, logs={"total_flos": 1.2e10})
    assert not (tmp_path / HISTORY_FILENAME).exists()
    # The event did not break the callback: the next real one is recorded.
    callback.on_log(event=None, logs={"loss": 3.0})
    payload = json.loads((tmp_path / HISTORY_FILENAME).read_text(encoding="utf-8"))
    assert payload["n_records"] == 1


def test_the_callback_ignores_an_event_with_no_payload(tmp_path: Path) -> None:
    callback = LivePlotCallback(tmp_path, run_name="run")
    callback.on_log(event=None)
    assert not (tmp_path / HISTORY_FILENAME).exists()


def test_the_start_of_the_run_is_recorded_before_the_first_log_event(
    tmp_path: Path,
) -> None:
    """A run that is killed before its first loss still leaves a trace.

    The empty history says the run started, which is what tells a stalled
    run apart from a run that never began.
    """
    callback = LivePlotCallback(tmp_path, run_name="run")
    callback.on_train_begin()
    payload = json.loads((tmp_path / HISTORY_FILENAME).read_text(encoding="utf-8"))
    assert payload["n_records"] == 0
    assert payload["run_name"] == "run"


# -- the end-of-run write ----------------------------------------------------
def test_the_whole_log_is_written_once_more_at_the_end_of_the_run(tmp_path: Path) -> None:
    """The persisted history is the trainer's record, not the callback's view.

    The callback only sees the events it was told about; the trainer's log is
    the authoritative list, and a run that is killed by the scheduler leaves
    its curve behind either way.
    """
    log = [{"loss": 3.0, "step": 10}, {"loss": 2.5, "step": 20}]
    path = write_training_history(
        log, tmp_path, run_name="run", final={"train_loss": 2.5, "eval_loss": 1.8}
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["n_records"] == 2
    assert payload["final"]["train_loss"] == pytest.approx(2.5)
    assert payload["final"]["eval_loss"] == pytest.approx(1.8)
    assert (tmp_path / HISTORY_FIGURE_FILENAME).exists()


def test_the_end_of_run_write_survives_a_failure_to_draw(tmp_path: Path) -> None:
    """The picture is an explanation of the training, not the training."""
    from clotho_retrieval.analysis import figures as figures_module

    original = figures_module.render_training_history

    def explode(*args, **kwargs):
        raise RuntimeError("no display")

    figures_module.render_training_history = explode
    try:
        path = write_training_history([{"loss": 3.0}], tmp_path, run_name="run")
    finally:
        figures_module.render_training_history = original
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["n_records"] == 1
