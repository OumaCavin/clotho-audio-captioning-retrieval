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

The step is recovered, not read. The trainer does not log the step, so the
progress bar is read instead: the counter printed immediately before a
record is the step the run had reached when that record was logged. The
script says which source it used, and checks the two independent sources
against each other, so a reader is never left guessing what the axis means.

Examples:
    python scripts/recover_training_history.py --log logs/stage_finetune.log
    python scripts/recover_training_history.py --log logs/stage_finetune.log \
        --out runs/gemma4-e2b-lora --run-name gemma4-e2b-clotho-lora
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
