"""The training curve: what the trainer logged, kept so it can be plotted.

The trainer already keeps a log history in memory. It is thrown away when
the run ends, so a reader who wants to see whether the loss went down, when
it went down, or whether the evaluation loss tracked it has nothing to look
at except a single final number in the outcome file. A final number cannot
answer those questions: a run whose loss fell for two epochs and then
climbed again reports the same final loss as a run that fell monotonically.

This module keeps the log in two places:

``training_history.json``
    The full record, one entry per trainer log event, written next to the
    adapter. The figure is drawn from this file, so the figure can be
    rebuilt without the GPU and the numbers can be checked against it.

``training_history.png``
    The curve itself, redrawn as the run proceeds by
    :class:`LivePlotCallback`. On a cluster with no display, "live plotting"
    means the picture on disk keeps up with the run rather than appearing
    at the end, so the curve can be watched while it is still being
    produced.

Neither is allowed to break the run. A missing matplotlib or a read-only
output directory costs the picture and nothing else: the training itself is
the deliverable, and the picture is an explanation of it.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The name of the persisted history file.
HISTORY_FILENAME = "training_history.json"

#: The name of the live curve.
HISTORY_FIGURE_FILENAME = "training_history.png"

#: The trainer log keys that a curve can be drawn from. Anything else the
#: trainer logs is dropped: the point of the file is to be the dataset the
#: figure is plotted from, not a transcript of the run.
CURVE_FIELDS = (
    "loss",
    "eval_loss",
    "learning_rate",
    "grad_norm",
    "num_tokens",
    "epoch",
    "step",
)


def clean_record(record: Mapping[str, Any]) -> dict[str, float]:
    """One trainer log record, reduced to the numbers a curve needs.

    The trainer's records hold tensors for some versions and plain floats
    for others, and a record with no curve-bearing key is not a data point
    at all. Both are handled here so that the caller does not have to know
    which version is installed.
    """
    out: dict[str, float] = {}
    for key in CURVE_FIELDS:
        if key not in record:
            continue
        value = record[key]
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number != number:  # NaN, which cannot be plotted.
            continue
        out[key] = number
    return out


@dataclass
class TrainingHistory:
    """The trainer's log, kept so that the run can be seen and not just scored."""

    run_name: str
    records: list[dict[str, float]] = field(default_factory=list)
    final: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The JSON representation written to disk."""
        return {
            "run_name": self.run_name,
            "n_records": len(self.records),
            "records": self.records,
            "final": self.final,
        }

    def save(self, path: Path | str) -> Path:
        """Write the history to JSON, atomically.

        The write is atomic because the live plot rewrites this file while
        the run is going, and a reader on the login node may open it at any
        moment. A half-written file would be read as a truncated run.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(temporary, path)
        return path


def history_from_log(
    log_history: Sequence[Mapping[str, Any]],
    *,
    run_name: str,
    final: Mapping[str, Any] | None = None,
) -> TrainingHistory:
    """Build the history from the trainer's own log."""
    records = [clean_record(record) for record in log_history]
    records = [record for record in records if record]
    return TrainingHistory(
        run_name=run_name, records=records, final=dict(final or {})
    )


def load_history(path: Path | str) -> TrainingHistory:
    """Read a history back from disk."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return TrainingHistory(
        run_name=str(payload.get("run_name", "")),
        records=[dict(record) for record in payload.get("records", [])],
        final=dict(payload.get("final", {})),
    )


def _callback_base() -> type:
    """The ``TrainerCallback`` base class, or a stand-in without transformers.

    The trainer refuses a callback that is not a ``TrainerCallback``
    instance, so the class has to be derived from it. The derivation
    happens here rather than at import time because this module is also
    used by the report tooling, which runs without a training stack
    installed.
    """
    try:
        from transformers import TrainerCallback
    except Exception:  # noqa: BLE001 - any import failure means no trainer
        class _StandIn:
            """Used when transformers is not installed."""

        return _StandIn
    return TrainerCallback


class LivePlotCallback(_callback_base()):  # type: ignore[misc]
    """Redraw the training curve as the run proceeds.

    The callback is attached to the trainer and redraws the figure and
    rewrites the history file every time the trainer logs. Two things
    follow from that:

    * The picture on disk is never far behind the run, so the curve can be
      watched while it is still being produced, and a run that stalls can
      be told apart from a run that is merely quiet.
    * The history is written incrementally rather than at the end, so a run
      that is killed by the scheduler still leaves its curve behind. That
      is exactly the run whose curve is worth looking at.

    Every failure here is logged and swallowed. A plotting problem must
    never end a training run that is otherwise healthy.
    """

    def __init__(
        self,
        output_dir: Path | str,
        *,
        run_name: str = "",
        every_n_logs: int = 1,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.run_name = run_name
        self.every_n_logs = max(1, int(every_n_logs))
        self._logs = 0
        self._history = TrainingHistory(run_name=run_name)

    # -- the trainer's hooks -------------------------------------------------
    def on_train_begin(self, *args: Any, **kwargs: Any) -> None:
        """Note the start of the run so the figure says it is live."""
        logger.info(
            "The training curve will be written to %s as the run proceeds.",
            self.output_dir / HISTORY_FIGURE_FILENAME,
        )
        # The history is written now, empty, so that a run that is killed
        # before its first log event still leaves a trace of itself behind.
        self._flush()

    def on_log(self, *args: Any, **kwargs: Any) -> None:
        """Record a log event and redraw."""
        logs = kwargs.get("logs") or {}
        if not isinstance(logs, Mapping):
            return
        self._logs += 1
        if self._logs % self.every_n_logs:
            return
        record = clean_record(logs)
        if not record:
            # The event carried nothing a curve can be drawn from, so it adds
            # nothing to the history and there is nothing to rewrite.
            return
        self._history.records.append(record)
        self._flush()

    def on_train_end(self, *args: Any, **kwargs: Any) -> None:
        """Write the final history."""
        self._flush()

    # -- the writing ---------------------------------------------------------
    @property
    def history_path(self) -> Path:
        """Where the history JSON is written."""
        return self.output_dir / HISTORY_FILENAME

    @property
    def figure_path(self) -> Path:
        """Where the live curve is written."""
        return self.output_dir / HISTORY_FIGURE_FILENAME

    def _flush(self) -> None:
        """Write the history and redraw the figure, ignoring any failure."""
        try:
            self._history.save(self.history_path)
        except OSError as exc:
            logger.warning("The training history could not be written (%s).", exc)
            return
        try:
            self._draw()
        except Exception as exc:  # noqa: BLE001 - the picture is optional
            logger.warning("The live training curve could not be drawn (%s).", exc)

    def _draw(self) -> None:
        """Draw the curve from the history collected so far."""
        from ..analysis.figures import render_training_history

        dataset = render_training_history(self._history.to_dict(), self.figure_path)
        if dataset is None:
            return
        try:
            from ..analysis.figures import write_dataset

            write_dataset(
                dataset,
                self.output_dir / "data" / HISTORY_FIGURE_FILENAME.replace(".png", ".json"),
            )
        except Exception as exc:  # noqa: BLE001 - the data file is optional
            logger.warning("The live training dataset could not be written (%s).", exc)


def write_training_history(
    log_history: Sequence[Mapping[str, Any]],
    output_dir: Path | str,
    *,
    run_name: str,
    final: Mapping[str, Any] | None = None,
) -> Path:
    """Persist the trainer's log next to the adapter, and draw the curve.

    This is the end-of-run counterpart of :class:`LivePlotCallback`: the
    same file and the same figure, written once with the whole log.
    """
    output_dir = Path(output_dir)
    history = history_from_log(log_history, run_name=run_name, final=final)
    path = history.save(output_dir / HISTORY_FILENAME)
    logger.info("Wrote the training history to %s", path)
    try:
        from ..analysis.figures import render_training_history, write_dataset

        dataset = render_training_history(history.to_dict(), output_dir / HISTORY_FIGURE_FILENAME)
        if dataset is not None:
            write_dataset(dataset, output_dir / "data" / "training_history.json")
    except Exception as exc:  # noqa: BLE001 - the picture is optional
        logger.warning("The training curve could not be drawn (%s).", exc)
    return path
