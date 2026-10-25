#!/usr/bin/env python3
"""Write the report's measured tables from the artefacts the pipeline saved.

The report's prose is written by hand and lives under version control. The
numbers in it are not: they are read from the JSON artefacts the pipeline
writes, and this script puts them into the report between the markers that
delimit each table. Running it again after a new run rewrites the numbers
without touching a word of the prose, and a report whose numbers disagree with
the artefacts cannot be produced at all.

The generator never invents a number. A metric that was not measured is
written as *not measured*, with the reason the artefact gives, because a blank
cell and a fabricated one look identical to a reader and only one of them is
honest.

The retrieval intervals are recomputed here rather than copied from the
summary, so that the BM25 control and the oracle can carry intervals too.
The bootstrap settings are read from the summary when there is one, so the
intervals printed here are the intervals the summary holds, computed the same
way.

Examples:
    python scripts/make_report_tables.py
    python scripts/make_report_tables.py --results results results/zeroshot results/finetuned
    python scripts/make_report_tables.py --check
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.analysis.artefacts import collect_artefacts  # noqa: E402
from clotho_retrieval.analysis.report_tables import (  # noqa: E402
    BLOCKS,
    BootstrapSettings,
    build_blocks,
    lost_measurements,
    render_report,
    stale_blocks,
)

logger = logging.getLogger("make_report_tables")

#: Where the training artefacts land, relative to the repository root.
DEFAULT_TRAINING_DIRS = ("runs/gemma4-e2b-lora",)


def _report_lost(
    text: str, blocks: dict[str, list[str]]
) -> dict[str, tuple[int, int]]:
    """The blocks a rebuild would strip of measured cells, logged as it goes.

    The generator never invents a number, so a rebuild from a partial set of
    artefacts writes *not measured* for everything it cannot find. That is
    the right thing to print in a report built from those artefacts, and the
    wrong thing to print over a report that a full run already filled in.
    """
    lost = lost_measurements(text, blocks)
    for name, (before, after) in sorted(lost.items()):
        logger.error(
            "The %s table holds %d measured cell(s) and the artefacts found "
            "would measure %d.",
            name,
            before,
            after,
        )
    return lost


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        nargs="+",
        type=Path,
        default=[Path("results")],
        help=(
            "The directories holding the artefacts. Every directory is "
            "searched recursively, so the per-condition directories and the "
            "flat layout can be given together."
        ),
    )
    parser.add_argument(
        "--training",
        nargs="+",
        type=Path,
        default=[Path(directory) for directory in DEFAULT_TRAINING_DIRS],
        help="The directories holding the fine-tune run artefacts.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/report.md"),
        help="The report to fill in.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Do not write. Report which tables no longer match the artefacts "
            "and exit non-zero if any do, so a stale report fails a gate."
        ),
    )
    parser.add_argument(
        "--print",
        dest="print_only",
        action="store_true",
        help="Print the tables to standard output and leave the report alone.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Write even when the artefacts found would replace measured "
            "numbers with cells that report nothing. The rebuild is refused "
            "by default, because a report whose numbers came from a full run "
            "is the deliverable and a partial set of artefacts cannot "
            "reproduce it."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.report.exists():
        logger.error("No report at %s.", args.report)
        return 1

    artefacts = collect_artefacts(args.results, args.training)
    settings = BootstrapSettings.from_summary(artefacts.summary)
    logger.info(
        "Read %d artefacts from %d files; bootstrapping %d resamples over %s.",
        len(artefacts.sources),
        len(artefacts.sources),
        settings.n_resamples,
        settings.unit,
    )

    blocks = build_blocks(artefacts, settings)

    if args.print_only:
        for name in BLOCKS:
            print(f"\n### {name}\n")
            for line in blocks[name]:
                print(line)
        return 0

    text = args.report.read_text(encoding="utf-8")

    if args.check:
        stale = stale_blocks(text, blocks)
        lost = _report_lost(text, blocks)
        if stale:
            logger.error(
                "These tables in %s no longer match the artefacts: %s.",
                args.report,
                ", ".join(stale),
            )
        if stale or lost:
            return 1
        print(f"Every table in {args.report} matches the artefacts.")
        return 0

    lost = _report_lost(text, blocks)
    if lost and not args.force:
        logger.error(
            "Nothing was written to %s. The artefacts found are not the ones "
            "the report was built from, and rebuilding from them would "
            "replace measured numbers with cells that report nothing. Point "
            "--results at the artefacts of the run the report was built from, "
            "or pass --force to write the smaller set anyway.",
            args.report,
        )
        return 1

    try:
        updated = render_report(text, blocks)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    args.report.write_text(updated, encoding="utf-8")
    print(f"Report tables written to {args.report}")
    for name in BLOCKS:
        print(f"  {name}: {len(blocks[name])} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
