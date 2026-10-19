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
from clotho_retrieval.finetune.train_lora import run_lora_finetune  # noqa: E402

logger = logging.getLogger("run_finetune")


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

    outcome = run_lora_finetune(config, limit=args.limit)

    print(f"\nAdapter written to {outcome.adapter_path}")
    print(f"Final training loss: {outcome.final_loss:.4f}")
    print(f"Wall clock:          {outcome.wall_clock_s / 3600:.2f} h")
    print(f"Estimated GPU cost:  ${outcome.cost_usd:.2f}")
    print(f"Peak VRAM:           {outcome.peak_gpu_gb:.1f} GB")
    print(
        "\nPoint model.adapter_path at this adapter directory, then rerun\n"
        "scripts/run_captioning.py --condition fine_tuned."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
