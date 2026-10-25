#!/usr/bin/env python3
"""Rebuild the training curve from a printed fine-tuning log.

A fine-tuning run that was started before the code that persists the
training history existed leaves no curve behind. The trainer prints every
record it logs, so the log file holds the whole history of the run, and
this script recovers the curve from it. The run itself is not repeated:
there is no GPU work here, only parsing.

Three files are written into the run directory:

    training_history.json    The recovered records, one per trainer log
                             event, with the training and the evaluation
                             events in the order they happened.
    training_history.png     The curve, drawn from that file.
    data/training_history.json
                             The numbers the picture was drawn from.

The last of the three is the point. A figure that cannot be checked
against its own numbers is a claim rather than a result.

A fourth file is written when the run did not write it itself:

    training_outcome.json    The record of what the run cost. A run that
                             was started before the stage wrote its
                             outcome leaves the report with no cost for
                             the stage that took the most time, and the
                             stage's own printed summary is enough to
                             rebuild it.

The cost needs the accelerator the run was on, because the hourly rate
depends on it. The stage's log does not name it, so it is given on the
command line; without it the hours are recorded and the cost is left out,
rather than priced at a rate no other stage was priced at. A name that only
says the card is unknown, such as "unknown", is treated as no name at all.

A record this script wrote is rewritten when it is run again, so naming the
card afterwards is enough to correct the price: the card is a fact about the
machine, and once it is known there is no reason for a later run to forget
it. A record the training run wrote itself is never touched, because that one
is better evidence than a log parsed after the fact.

The step is recovered, not read. The trainer does not log the step, so the
progress bar is read instead: the counter printed immediately before a
record is the step the run had reached when that record was logged. The
script says which source it used, and checks the two independent sources
against each other, so a reader is never left guessing what the axis means.

The log is not in the repository. The batch script keeps one per stage under
the scratch root, at ``${SCRATCH_ROOT}/logs/stage_<stage>.log``, and truncates
it when the stage runs, so the log of a run that has already finished is the
only copy of that run.

Examples:
    python scripts/recover_training_history.py \
        --log ~/scratch/clotho_retrieval/logs/stage_finetune.log \
        --out runs/gemma4-e2b-lora --run-name gemma4-e2b-clotho-lora
    python scripts/recover_training_history.py \
        --log ~/scratch/clotho_retrieval/logs/stage_finetune.log \
        --gpu-name L40S
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clotho_retrieval.finetune.history import (  # noqa: E402
    parse_trainer_log,
    recover_training_history,
)
from clotho_retrieval.finetune.train_lora import recover_training_outcome  # noqa: E402

logger = logging.getLogger("recover_training_history")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log",
        type=Path,
        required=True,
        help="The printed fine-tuning log to recover the curve from.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/gemma4-e2b-lora"),
        help="The run directory to write the history into.",
    )
    parser.add_argument(
        "--run-name",
        default="gemma4-e2b-clotho-lora",
        help="The name the recovered history is filed under.",
    )
    parser.add_argument(
        "--gpu-name",
        default=None,
        help=(
            "The accelerator the run was on, such as L40S. The hourly rate "
            "comes from it, so the cost of the run is only written when it is "
            "named. A placeholder such as 'unknown' counts as not named: it "
            "says what the operator knows rather than what the hardware was, "
            "and pricing a stage at a rate nothing else was priced at is "
            "worse than not pricing it."
        ),
    )
    parser.add_argument(
        "--gpu-hourly-usd",
        type=float,
        default=None,
        help="The hourly rate of that accelerator, when it is not the built-in one.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.log.exists():
        logger.error("The log %s does not exist.", args.log)
        return 1

    text = args.log.read_text(encoding="utf-8", errors="replace")
    parsed = parse_trainer_log(text)
    if not parsed.records:
        logger.error("No trainer records were found in %s.", args.log)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    path = recover_training_history(
        args.log, args.out, run_name=args.run_name
    )
    logger.info("Wrote %s (%d records).", path, len(parsed.records))

    outcome_path = recover_training_outcome(
        args.log,
        args.out,
        run_name=args.run_name,
        gpu_name=args.gpu_name,
        gpu_hourly_usd=args.gpu_hourly_usd,
    )

    final = json.loads(path.read_text(encoding="utf-8")).get("final", {})
    training = [r for r in parsed.records if "loss" in r]
    evaluation = [r for r in parsed.records if "eval_loss" in r]
    print(f"Recovered {len(training)} training and {len(evaluation)} evaluation records.")
    print(f"  step axis: {parsed.step_source}")
    if parsed.total_steps is not None:
        print(f"  total steps: {parsed.total_steps}")
    if parsed.epochs is not None:
        print(f"  epochs: {parsed.epochs:g}")
    if training:
        print(f"  first step {training[0]['step']:g}, last step {training[-1]['step']:g}")
    for key in ("train_loss", "eval_loss", "train_runtime_s", "peak_gpu_gb"):
        if final.get(key) is not None:
            print(f"  {key}: {final[key]}")
    print(f"  history: {path}")
    if outcome_path is None:
        print("  cost: not recovered, the log does not say how long the run took")
    else:
        outcome = json.loads(outcome_path.read_text(encoding="utf-8"))
        cost = outcome.get("cost")
        if cost is None:
            print(
                "  cost: not written, the accelerator was not named; "
                "give --gpu-name to price the run"
            )
        else:
            print(
                f"  cost: {cost['wall_clock_s'] / 3600.0:.2f} h on {cost['gpu_name']} "
                f"for ${cost['cost_usd']:.4f}"
            )
        print(f"  outcome: {outcome_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
