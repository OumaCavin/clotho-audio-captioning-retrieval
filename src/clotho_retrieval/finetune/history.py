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

A third source exists for the same file. The trainer prints every record it
logs, so a log file holds the whole history of a run even when the run was
started before the code that persists the history existed. That is the case
:func:`parse_trainer_log` and :func:`recover_training_history` exist for:
the run is over, the log is what is left, and the curve can still be
recovered from it.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
from bisect import bisect_left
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


# --------------------------------------------------------------------------
# Recovering the history from a printed log
# --------------------------------------------------------------------------

#: The trainer prints each log event as a dict literal.
_RECORD_RE = re.compile(r"\{[^{}]*\}")

#: The trainer's progress bar prints "10/3600 [00:26<2:23:10,  2.39s/it]".
_COUNTER_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*\[")

#: The keys that mark the trainer's closing summary rather than a log event.
_SUMMARY_KEYS = (
    "train_loss",
    "train_runtime",
    "train_samples_per_second",
    "train_steps_per_second",
)

#: The stage prints its own summary when it finishes, and that summary is the
#: only record of the stage's wall clock and peak memory. The trainer's
#: ``train_runtime`` is the training loop alone, so it leaves out the
#: evaluation passes the accelerator was busy with.
_WALL_CLOCK_RE = re.compile(r"^Wall clock:\s*([0-9]*\.?[0-9]+)\s*h\s*$", re.MULTILINE)
_PEAK_VRAM_RE = re.compile(r"^Peak VRAM:\s*([0-9]*\.?[0-9]+)\s*GB\s*$", re.MULTILINE)

#: The batch script names the accelerator it is on. The line holds the name
#: and the memory, so only the name is taken.
_GPU_RE = re.compile(r"^GPU:\s*(.+?)\s*$", re.MULTILINE)

#: The numbers the run's own outcome file holds, and that the history
#: records as well.
_OUTCOME_KEYS = (
    "train_loss",
    "eval_loss",
    "train_runtime_s",
    "peak_gpu_gb",
    "samples_per_second",
    "n_train_records",
    "n_eval_records",
    "effective_batch_size",
    "measured_tokens_per_record",
)


@dataclass
class ParsedTrainerLog:
    """What a printed training log says about the run it recorded.

    The records are in the order the trainer logged them, so the training
    and the evaluation events are interleaved the way they happened.
    """

    records: list[dict[str, float]] = field(default_factory=list)
    final: dict[str, Any] = field(default_factory=dict)
    total_steps: int | None = None
    epochs: float | None = None
    step_source: str = "none"

    def to_history(self, run_name: str) -> TrainingHistory:
        """The recovered history, ready to be written."""
        return TrainingHistory(
            run_name=run_name,
            records=[dict(record) for record in self.records],
            final=dict(self.final),
        )


def _literal_dicts(text: str) -> list[tuple[int, dict[str, Any]]]:
    """Every dict literal in the text, with where it was found.

    The trainer writes its records with ``str`` formatting, so the literal
    is a valid Python dict of strings. Anything that is not one is not a
    record and is passed over.
    """
    found: list[tuple[int, dict[str, Any]]] = []
    for match in _RECORD_RE.finditer(text):
        try:
            value = ast.literal_eval(match.group(0))
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, dict) and all(isinstance(key, str) for key in value):
            found.append((match.start(), value))
    return found


def _progress_counters(text: str) -> list[tuple[int, int, int]]:
    """Every progress-bar counter in the text: where, the count, the total."""
    return [
        (match.start(), int(match.group(1)), int(match.group(2)))
        for match in _COUNTER_RE.finditer(text)
    ]


def _to_float(value: Any) -> float | None:
    """The value as a number, or ``None`` when it is not one."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN, which is not a measurement.
        return None
    return number


def _first_group(pattern: re.Pattern[str], text: str) -> str | None:
    """The first capture group of the first match, or ``None``."""
    match = pattern.search(text)
    return match.group(1) if match else None


def gpu_name_in_log(text: str) -> str | None:
    """The accelerator the log says the run was on.

    The batch script names the card it was given: ``GPU: NVIDIA L40S,
    46068 MiB``. Only the name is the accelerator, and it is returned the way
    the cost table writes it, without the vendor's prefix, so that the hourly
    rate can be looked up by name.

    The stage's own log does not carry this line, because it is the batch
    script that prints it. A run recovered from a stage log therefore has to
    be told which card it was on, rather than being given one by guesswork.
    """
    raw = _first_group(_GPU_RE, text)
    if raw is None:
        return None
    name = raw.split(",")[0].strip().replace("NVIDIA", "").strip()
    return name or None


def _most_common(values: Sequence[int]) -> int | None:
    """The value that appears most often, and the larger one on a tie."""
    counts: dict[int, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda item: (item[1], item[0]))[0]


def _step_source(sources: set[str]) -> str:
    """One word for where the step axis came from.

    The history says which of the three it used, so a reader looking at
    the curve is never left guessing what the axis means.
    """
    if not sources:
        return "none"
    if len(sources) == 1:
        return next(iter(sources))
    return "mixed"


def parse_trainer_log(text: str) -> ParsedTrainerLog:
    """Recover the trainer's records from a printed training log.

    Two things have to be recovered rather than read, and one more has to be
    read from the summary the stage printed when it finished.

    The values
        The trainer prints its numbers as strings, because it writes the
        dict with ``str`` formatting. :func:`clean_record` converts them,
        and drops the ones that are not numbers.

    The step
        The trainer does not log the step at all, so the progress bar is
        read instead. The bar's counter is the step the run had reached
        when the event was logged, and the counter printed immediately
        before a record is that record's step. This is exact.

        Where a record has no counter before it, the step is recovered
        from the epoch instead. The run's total steps come from the bar's
        total and the run's epoch count comes from the trainer's closing
        summary, so a record's epoch says which step it was. That scale is
        only used when it adds up: the last record of the run has to land
        on the run's total, or the total is not the total and the scale
        is discarded.

        Where neither is available the records are numbered in order,
        which keeps the curve monotonic even though the axis is then a
        count of log events rather than a count of steps. The history says
        which of the three it used, so a reader is never left guessing
        what the axis means.

    The stage's own summary
        The stage prints its wall clock and its peak memory when it
        finishes, and those are the numbers the report prices the stage
        with. Its wall clock covers the whole stage, evaluation passes
        included; the trainer's ``train_runtime`` covers the training loop
        alone. Both are kept, and they are not confused.
    """
    events = _literal_dicts(text)
    counters = _progress_counters(text)
    counter_starts = [start for start, _, _ in counters]

    summary: dict[str, Any] = {}
    training: list[tuple[int, dict[str, Any]]] = []
    evaluation: list[tuple[int, dict[str, Any]]] = []
    for position, event in events:
        if any(key in event for key in _SUMMARY_KEYS):
            # The trainer's closing summary. The last one wins, because a
            # log may hold more than one run.
            summary = dict(event)
        elif "eval_loss" in event:
            evaluation.append((position, event))
        elif "loss" in event:
            training.append((position, event))

    # The step of each training record, read off the progress bar.
    bar_steps: dict[int, int] = {}
    bar_totals: list[int] = []
    for position, _ in training:
        index = bisect_left(counter_starts, position) - 1
        if index < 0:
            continue
        count, total = counters[index][1], counters[index][2]
        bar_steps[position] = count
        bar_totals.append(total)
    total_steps = _most_common(bar_totals)
    if total_steps is None and counters:
        # No record was preceded by a counter, which is what a log looks
        # like when its two streams were interleaved out of order. The
        # training bar still says how many steps the run had.
        total_steps = _most_common([total for _, _, total in counters])

    epochs: float | None = None
    if summary.get("epoch") is not None:
        candidate = _to_float(summary.get("epoch"))
        if candidate is not None and candidate > 0:
            epochs = candidate
    if epochs is None:
        for _, event in reversed(evaluation):
            candidate = _to_float(event.get("epoch"))
            if candidate is not None and candidate > 0:
                epochs = candidate
                break

    steps_per_epoch = None
    if total_steps is not None and epochs:
        candidate = total_steps / epochs
        # The scale is only used if the last record of the run lands on the
        # run's total number of steps. A total that belongs to another
        # progress bar in the log would give a plausible but wrong scale,
        # and a wrong scale is worse than no scale.
        last_epoch = _to_float(training[-1][1].get("epoch")) if training else None
        if last_epoch is not None and abs(last_epoch * candidate - total_steps) <= max(
            1.0, 0.01 * total_steps
        ):
            steps_per_epoch = candidate
        else:
            logger.warning(
                "The epoch scale implied by %d total steps does not add up; "
                "the step axis falls back to the order of the records.",
                total_steps,
            )

    # The records, in the order the trainer logged them.
    records: list[dict[str, float]] = []
    sources: set[str] = set()
    ordinal = 0
    for position, event in sorted(training + evaluation, key=lambda item: item[0]):
        record = clean_record(event)
        if not record:
            continue
        if "loss" in record:
            ordinal += 1
            step: float | None = None
            source = "record ordinal"
            bar_total = None
            index = bisect_left(counter_starts, position) - 1
            if index >= 0:
                bar_total = counters[index][2]
            if position in bar_steps and (total_steps is None or bar_total == total_steps):
                step = float(bar_steps[position])
                source = "progress bar"
            elif steps_per_epoch is not None and record.get("epoch") is not None:
                step = float(round(record["epoch"] * steps_per_epoch))
                source = "epoch"
            if step is None:
                step = float(ordinal)
            record["step"] = step
            sources.add(source)
        records.append(record)

    step_source = _step_source(sources)

    final: dict[str, Any] = {}
    train_loss = _to_float(summary.get("train_loss"))
    if train_loss is not None:
        final["train_loss"] = train_loss
    runtime = _to_float(summary.get("train_runtime"))
    if runtime is not None:
        final["train_runtime_s"] = runtime
    rate = _to_float(summary.get("train_samples_per_second"))
    if rate is not None:
        final["samples_per_second"] = rate
    if evaluation:
        last_eval = _to_float(evaluation[-1][1].get("eval_loss"))
        if last_eval is not None:
            final["eval_loss"] = last_eval
    if epochs is not None:
        final["epochs"] = epochs
    if total_steps is not None:
        final["total_steps"] = total_steps
    final["step_source"] = step_source

    # The stage's own summary. Its wall clock is the accelerator-resident time
    # of the whole stage, evaluation passes included, which is the number the
    # report prices the stage with. The trainer's ``train_runtime`` is the
    # training loop alone, so it is kept as well and the two are not confused.
    stage_hours = _to_float(_first_group(_WALL_CLOCK_RE, text))
    if stage_hours is not None:
        final["stage_wall_clock_s"] = stage_hours * 3600.0
    peak_gb = _to_float(_first_group(_PEAK_VRAM_RE, text))
    if peak_gb is not None:
        final["peak_gpu_gb"] = peak_gb
    gpu = gpu_name_in_log(text)
    if gpu:
        final["gpu_name"] = gpu

    logger.info(
        "Recovered %d records from the printed log (%d training, %d evaluation).",
        len(records),
        len(training),
        len(evaluation),
    )
    return ParsedTrainerLog(
        records=records,
        final=final,
        total_steps=total_steps,
        epochs=epochs,
        step_source=step_source,
    )


def history_from_log_text(text: str, *, run_name: str) -> TrainingHistory:
    """The history a printed training log describes."""
    return parse_trainer_log(text).to_history(run_name)


def _outcome_numbers(run_dir: Path) -> dict[str, Any]:
    """The numbers the run's own outcome file holds, if it is there.

    The outcome file was written by the run itself, so it is the better
    source for the closing numbers than a log that has to be parsed.
    """
    path = run_dir / "training_outcome.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("The outcome file could not be read (%s).", exc)
        return {}
    if not isinstance(payload, dict):
        return {}
    return {
        key: payload[key] for key in _OUTCOME_KEYS if payload.get(key) is not None
    }


def recover_training_history(
    log_path: Path | str,
    output_dir: Path | str,
    *,
    run_name: str,
    final: Mapping[str, Any] | None = None,
) -> Path:
    """Rebuild the history and the curve from a printed training log.

    This is the third way to write the same two files. The run it recovers
    was started before the code that persists the history existed, so the
    log is the only record of what happened during it, and the curve can
    still be recovered from it.

    The numbers the run's outcome file already holds win over the ones
    read from the log, and the caller's ``final`` mapping wins over both.
    """
    output_dir = Path(output_dir)
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    parsed = parse_trainer_log(text)
    merged = dict(parsed.final)
    merged.update(_outcome_numbers(output_dir))
    merged.update(final or {})
    return write_training_history(
        parsed.records, output_dir, run_name=run_name, final=merged
    )
