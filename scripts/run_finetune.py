#!/usr/bin/env python3
"""LoRA fine-tune Gemma 4 E2B for Clotho-style audio captioning.

The development split supplies 3,839 clips with five human captions each, so
the trainer sees each clip once per epoch with a different reference caption.
That is deliberate: it matches the evaluation protocol, where the same five
captions also serve as the retrieval queries.

The initial loss is expected to land in the 10-20 range. A loss near 2-3 at
step one means the audio tokens were dropped before the forward pass, which
is the single most common way this setup silently fails.

Examples:
    python scripts/run_finetune.py --config configs/finetune.yaml
    python scripts/run_finetune.py --config configs/finetune.yaml --epochs 1
    python scripts/run_finetune.py --limit 32 --epochs 1  # smoke test
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.captioning.model import check_dependency_versions  # noqa: E402
from clotho_retrieval.config import load_config  # noqa: E402
from clotho_retrieval.data.clotho import load_split  # noqa: E402
from clotho_retrieval.finetune.train_lora import run_lora_finetune  # noqa: E402

logger = logging.getLogger("run_finetune")


def _limited(split, limit: int | None):
    """The first ``limit`` clips of a split, or the whole split.

    The trainer takes a split rather than a count, so a smoke test is made by
    handing it a shorter split. The lookup index is rebuilt with it, because
    it is derived from the items: a truncated split that kept the full index
    would still answer for clips that are not there.
    """
    if limit is None or limit >= len(split):
        return split
    return dataclasses.replace(split, items=split.items[:limit])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/finetune.yaml"))
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Train on the first N clips only, to validate the setup.",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip the per-epoch evaluation on the validation split.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    check_dependency_versions()
    config = load_config(args.config)
    if args.epochs is not None:
        # Config is frozen so a run can be reproduced from one immutable
        # object; dataclasses.replace rebuilds rather than mutating in place.
        config = dataclasses.replace(
            config,
            train=dataclasses.replace(config.train, num_train_epochs=args.epochs),
        )

    # The trainer takes the four configuration objects and the two splits
    # separately, the same way the command line interface calls it. Building
    # the splits here keeps the trainer independent of the data layout.
    train_split = _limited(
        load_split(config.data.root, config.data.train_split, require_audio=True),
        args.limit,
    )
    eval_split = None
    if not args.no_eval:
        eval_split = _limited(
            load_split(config.data.root, config.data.validation_split, require_audio=True),
            args.limit,
        )
    logger.info(
        "Training on %d clips of %s, evaluating on %d clips of %s",
        len(train_split),
        config.data.train_split,
        len(eval_split) if eval_split is not None else 0,
        config.data.validation_split,
    )

    outcome = run_lora_finetune(
        config.train,
        config.model,
        config.data,
        config.caption,
        output_dir=config.train.output_dir,
        train_split=train_split,
        eval_split=eval_split,
    )

    print(f"\nAdapter written to {outcome.adapter_path}")
    # The summary is the last thing the stage prints, so it is read off the
    # outcome object itself. An earlier revision asked for attribute names
    # that the outcome does not have, and the summary raised an
    # AttributeError after the training had finished, which stopped the
    # pipeline before the captioning, scoring and retrieval stages.
    loss_text = f"{outcome.train_loss:.4f}" if outcome.train_loss is not None else "not reported"
    print(f"Final training loss: {loss_text}")
    print(f"Wall clock:          {outcome.cost.wall_clock_h:.2f} h")
    print(f"Estimated GPU cost:  ${outcome.cost.cost_usd:.2f}")
    print(f"Peak VRAM:           {outcome.peak_gpu_gb:.1f} GB")
    print(
        "\nPoint model.adapter_path at this adapter directory, then rerun\n"
        "scripts/run_captioning.py --condition fine_tuned."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
