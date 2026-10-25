"""Tests for recovering the record of a run from the log it printed.

Job 58146 trained for two hours and fifty-four minutes and produced a
perfectly good adapter. It never wrote ``training_outcome.json``, because
the stage that writes it was added after the run was submitted, and the
report's cost table therefore had no row for the fine-tune at all.

The run is not repeated. The stage printed its own summary when it
finished, and that summary is enough to rebuild the record: the wall clock,
the peak memory and the loss are all in it.

The accelerator is the one thing the stage's own log does not carry. The
batch script names the card, so the operator says which one the run was on.
That matters because the dollar figure depends on it, and a rate guessed on
the way to filling in a blank is a number the report cannot stand behind.

These tests cover that:

* the record is rebuilt from the log,
* the hours are priced on the card the run was on,
* without a card the hours are recorded and the cost is left out,
* a run that already has a record keeps it, and
* a log that does not say how long the run took gives no record at all.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from clotho_retrieval.constants import GPU_HOURLY_USD
from clotho_retrieval.finetune.train_lora import recover_training_outcome

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The card the job was given, and the rate the cluster charges for it.
GPU = "L40S"
HOURLY = GPU_HOURLY_USD[GPU]


def _log(*, with_summary: bool = True, with_gpu_line: bool = False) -> str:
    """The printed log of a run that took two hours and fifty-four minutes.

    ``with_summary`` drops the stage's own summary, leaving a log that
    describes the training loop but not the stage. ``with_gpu_line`` adds
    the line the batch script prints, naming the card the job was given.
    """
    parts = [
        "INFO Training on 3839 clips of development\n",
        "{'loss': '2.604', 'grad_norm': '10.02', 'epoch': '2'}\n",
        "{'eval_loss': '1.779', 'eval_runtime': '282.6', 'epoch': '2'}\n",
        "{'train_runtime': '1.039e+04', 'train_samples_per_second': '5.54', "
        "'train_loss': '1.827', 'epoch': '2'}\n",
    ]
    if with_summary:
        parts.append("Wall clock: 2.91 h\n")
        parts.append("Peak VRAM: 41.2 GB\n")
    if with_gpu_line:
        parts.append("GPU: NVIDIA L40S, 46068 MiB\n")
    return "".join(parts)


def _write_log(tmp_path: Path, text: str) -> Path:
    log = tmp_path / "stage_finetune.log"
    log.write_text(text, encoding="utf-8")
    return log


# -- the record ---------------------------------------------------------------
def test_the_record_of_the_run_is_rebuilt_from_its_log(tmp_path: Path) -> None:
    log = _write_log(tmp_path, _log())
    out = tmp_path / "run"

    path = recover_training_outcome(log, out, run_name="gemma4-e2b-clotho-lora")

    assert path is not None
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["run_name"] == "gemma4-e2b-clotho-lora"
    assert payload["train_loss"] == pytest.approx(1.827)
    assert payload["eval_loss"] == pytest.approx(1.779)
    assert payload["train_runtime_s"] == pytest.approx(2.91 * 3600.0)
    assert payload["peak_gpu_gb"] == pytest.approx(41.2)


def test_the_cost_is_priced_on_the_card_the_run_was_on(tmp_path: Path) -> None:
    """The fine-tune has to be priced on the same card as every other stage.

    The captioning and retrieval stages were priced on the L40S. The
    fine-tune left the name out, so it was priced at the default rate of
    $1.29 an hour, and the report was adding dollars that were never
    comparable with one another.
    """
    log = _write_log(tmp_path, _log())
    out = tmp_path / "run"

    path = recover_training_outcome(log, out, run_name="run", gpu_name=GPU)

    assert path is not None
    payload = json.loads(path.read_text(encoding="utf-8"))
    cost = payload["cost"]
    assert cost["gpu_name"] == GPU
    assert cost["gpu_hourly_usd"] == pytest.approx(HOURLY)
    assert cost["cost_usd"] == pytest.approx(2.91 * HOURLY)


def test_the_card_named_in_the_log_is_used_when_the_operator_gives_none(
    tmp_path: Path,
) -> None:
    """The batch script names the card, so the log can carry it."""
    log = _write_log(tmp_path, _log(with_gpu_line=True))
    out = tmp_path / "run"

    path = recover_training_outcome(log, out, run_name="run")

    assert path is not None
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["cost"]["gpu_name"] == GPU
    assert payload["cost"]["cost_usd"] == pytest.approx(2.91 * HOURLY)


def test_the_hours_are_recorded_without_a_cost_when_the_card_is_not_named(
    tmp_path: Path,
) -> None:
    """A cost at a guessed rate is worse than no cost at all.

    The record is still written, because the hours are a measurement. The
    cost is left out, because the report would then price this stage at a
    rate nothing else was priced at, and the total would be a sum of
    incomparable dollars.
    """
    log = _write_log(tmp_path, _log())
    out = tmp_path / "run"

    path = recover_training_outcome(log, out, run_name="run")

    assert path is not None
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["train_runtime_s"] == pytest.approx(2.91 * 3600.0)
    assert "cost" not in payload
    assert any("accelerator was not named" in note for note in payload["warnings"])


def test_the_record_says_that_it_was_recovered_rather_than_written(
    tmp_path: Path,
) -> None:
    """A reader has to know which of the two kinds of record this is."""
    log = _write_log(tmp_path, _log())
    out = tmp_path / "run"

    path = recover_training_outcome(log, out, run_name="run", gpu_name=GPU)

    assert path is not None
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert any("Recovered from the printed log" in note for note in payload["warnings"])


def test_a_run_that_already_has_a_record_keeps_it(tmp_path: Path) -> None:
    """The file the run wrote is better evidence than a log read afterwards."""
    log = _write_log(tmp_path, _log())
    out = tmp_path / "run"
    out.mkdir()
    written = out / "training_outcome.json"
    written.write_text(
        json.dumps({"run_name": "run", "train_loss": 1.9, "peak_gpu_gb": 11.0}),
        encoding="utf-8",
    )

    path = recover_training_outcome(log, out, run_name="run", gpu_name=GPU)

    assert path == written
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["train_loss"] == pytest.approx(1.9)
    assert payload["peak_gpu_gb"] == pytest.approx(11.0)


def test_a_placeholder_card_name_is_not_priced(tmp_path: Path) -> None:
    """"unknown" is not a card, so it must not become a price.

    An operator who cannot say which card the job was given writes
    "unknown", and that is a true statement about what they know rather
    than a description of the hardware. Passed on as a name it would be
    priced at the default rate, which is the A100 rate: a dollar figure
    nobody measured, sitting in a table whose every other row was priced
    on the card the run really used.
    """
    log = _write_log(tmp_path, _log())
    out = tmp_path / "run"

    path = recover_training_outcome(log, out, run_name="run", gpu_name="unknown")

    assert path is not None
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["train_runtime_s"] == pytest.approx(2.91 * 3600.0)
    assert "cost" not in payload
    assert any("accelerator was not named" in note for note in payload["warnings"])


def test_a_recovered_record_is_rewritten_when_the_card_is_named_afterwards(
    tmp_path: Path,
) -> None:
    """Naming the card later is how a wrong price gets corrected.

    The record was parsed from a log, so it is the recovery's own record and
    the recovery owns it. The file the training run wrote is a different
    thing and is left alone.
    """
    log = _write_log(tmp_path, _log())
    out = tmp_path / "run"
    out.mkdir()
    written = out / "training_outcome.json"
    written.write_text(
        json.dumps(
            {
                "run_name": "run",
                "train_runtime_s": 2.91 * 3600.0,
                "gpu_name": "unknown",
                "warnings": ["Recovered from the printed log old.log, not written by the run."],
                "cost": {
                    "gpu_name": "unknown",
                    "gpu_hourly_usd": 1.29,
                    "cost_usd": 2.91 * 1.29,
                },
            }
        ),
        encoding="utf-8",
    )

    path = recover_training_outcome(log, out, run_name="run", gpu_name=GPU)

    assert path == written
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["cost"]["gpu_name"] == GPU
    assert payload["cost"]["cost_usd"] == pytest.approx(2.91 * HOURLY)


def test_a_recovered_record_keeps_the_card_it_already_found(tmp_path: Path) -> None:
    """Which machine a run was on does not become unknown again.

    A second invocation that names no card must not un-price a record that
    a previous one priced correctly.
    """
    log = _write_log(tmp_path, _log())
    out = tmp_path / "run"

    first = recover_training_outcome(log, out, run_name="run", gpu_name=GPU)
    assert first is not None

    second = recover_training_outcome(log, out, run_name="run")

    assert second == first
    payload = json.loads(first.read_text(encoding="utf-8"))
    assert payload["cost"]["gpu_name"] == GPU
    assert payload["cost"]["cost_usd"] == pytest.approx(2.91 * HOURLY)


def test_a_log_that_does_not_say_how_long_the_run_took_gives_no_record(
    tmp_path: Path,
) -> None:
    """Without a wall clock there is nothing to record, so nothing is written."""
    log = _write_log(tmp_path, "INFO nothing happened here\n")
    out = tmp_path / "run"

    path = recover_training_outcome(log, out, run_name="run", gpu_name=GPU)

    assert path is None
    assert not (out / "training_outcome.json").exists()


def test_the_training_loop_is_used_when_the_stage_printed_no_wall_clock(
    tmp_path: Path,
) -> None:
    """The trainer's runtime is the loop alone, and the record says so.

    The loop is a shorter time than the stage, because the evaluation
    passes are not part of it. A reader who is not told that would read
    the number as the whole stage.
    """
    log = _write_log(tmp_path, _log(with_summary=False))
    out = tmp_path / "run"

    path = recover_training_outcome(log, out, run_name="run", gpu_name=GPU)

    assert path is not None
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["train_runtime_s"] == pytest.approx(10390.0)
    assert any("training loop" in note for note in payload["warnings"])


# -- the script ---------------------------------------------------------------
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


def test_the_script_writes_the_record_and_prices_it(tmp_path: Path) -> None:
    log = _write_log(tmp_path, _log())
    out = tmp_path / "run"

    result = _run_script(
        "--log", str(log), "--out", str(out), "--run-name", "run", "--gpu-name", GPU
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads((out / "training_outcome.json").read_text(encoding="utf-8"))
    assert payload["cost"]["gpu_name"] == GPU
    assert payload["cost"]["cost_usd"] == pytest.approx(2.91 * HOURLY)
    assert GPU in result.stdout
    assert f"${2.91 * HOURLY:.4f}" in result.stdout


def test_the_script_says_so_when_the_run_cannot_be_priced(tmp_path: Path) -> None:
    """The operator is told what to do about it."""
    log = _write_log(tmp_path, _log())
    out = tmp_path / "run"

    result = _run_script("--log", str(log), "--out", str(out), "--run-name", "run")

    assert result.returncode == 0, result.stderr
    assert "--gpu-name" in result.stdout
    payload = json.loads((out / "training_outcome.json").read_text(encoding="utf-8"))
    assert "cost" not in payload
