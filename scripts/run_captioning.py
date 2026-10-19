#!/usr/bin/env python3
"""Generate captions for one split with Gemma 4 E2B.

Run once per condition. The two conditions differ only in whether a LoRA
adapter is attached and which prompt variant is used, so a fair comparison
means changing nothing else.

Examples:
    python scripts/run_captioning.py --condition zero_shot
    python scripts/run_captioning.py --condition fine_tuned --limit 50
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.config import load_config  # noqa: E402
from clotho_retrieval.pipeline import ExperimentPipeline  # noqa: E402

logger = logging.getLogger("run_captioning")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/zeroshot.yaml"),
    )
    parser.add_argument(
        "--condition",
        default="zero_shot",
        choices=["zero_shot", "fine_tuned"],
        help="Label recorded with the run and used in the output filename.",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Split to caption. Defaults to the configured evaluation split.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Caption only the first N clips, for a quick smoke test.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    config = load_config(args.config)
    pipeline = ExperimentPipeline(config)

    logger.info("Captioning %s split with model %s", args.condition, config.model.model_id)
    output = pipeline.caption(args.condition, limit=args.limit)
    pipeline.write_cost_report()

    print(f"\nCaptions written to {output}")
    payload = json.loads(output.read_text(encoding="utf-8"))
    print(f"Condition: {payload['condition']}   Split: {payload['split']}")
    print(f"Clips:     {len(payload['captions'])}")
    print("\nFirst three captions:")
    for record in payload["captions"][:3]:
        print(f"  {record['file_name']}: {record['caption']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
