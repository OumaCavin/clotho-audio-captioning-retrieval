#!/usr/bin/env python3
"""Build the report: its figures and its measured tables, in one command.

The report is the deliverable, and it has two kinds of content. The prose is
written by hand and lives under version control. The numbers and the panels
are not: they are read out of the JSON artefacts the pipeline writes, and
they are regenerated from those artefacts whenever a new run lands.

Those two halves used to be two commands, and the order between them
mattered. Drawing the figures wrote the panels into one directory and
filling the tables wrote the numbers into another file, so a run that did
the first and not the second left a report whose panels and whose numbers
came from different runs. This script does both from one read of the
artefacts, and then checks what it wrote: the tables in the report have to
match the artefacts, and every panel the report shows has to be on disk.
Either check failing exits non-zero, so a report that does not add up is
not committed by accident.

The script also refuses a rebuild that would take measurements away. The
generator never invents a number, so it writes *not measured* for whatever
it cannot find in the artefacts, and a report rebuilt from a directory that
holds only part of a run would replace its retrieval intervals, its compute
cost and its failure analysis with cells that report nothing. Those numbers
are the deliverable, so the rebuild is refused and the report is left as it
is; ``--force`` writes it anyway, for the case where the smaller set is
what is wanted.

The figures go into the ``figures/`` directory beside the report, which is
``reports/figures/`` for the report in this repository. That is where the
report reads its panels from and the only place the PNGs are tracked; the
top-level ``figures/`` is scratch and is not committed.

Nothing here repeats any GPU work. Every number and every panel comes from a
file the pipeline has already written.

Examples:
    python scripts/make_report.py
    python scripts/make_report.py --results results results/zeroshot results/finetuned
    python scripts/make_report.py --check
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.analysis.artefacts import collect_artefacts  # noqa: E402
from clotho_retrieval.analysis.figures import build_figures, build_manifest  # noqa: E402
from clotho_retrieval.analysis.report_tables import (  # noqa: E402
    BLOCKS,
    BootstrapSettings,
    build_blocks,
    lost_measurements,
    render_report,
    stale_blocks,
)

logger = logging.getLogger("make_report")

#: Where the training artefacts land, relative to the repository root.
DEFAULT_TRAINING_DIRS = ("runs/gemma4-e2b-lora",)


def _panel_references(text: str) -> list[str]:
    """The panels the report shows, in the order it shows them."""
    return re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)


def _missing_panels(report: Path, text: str) -> list[str]:
    """The panels the report shows that are not on disk where it looks.

    The reference is resolved against the report's own directory, because
    that is how a reader resolves it: the report names the panel and the
    panel has to be next to it. A figure written anywhere else is a broken
    link in the deliverable.
    """
    return [
        reference
        for reference in _panel_references(text)
        if not (report.parent / reference).exists()
    ]


def _lost(text: str, blocks: dict[str, list[str]]) -> dict[str, tuple[int, int]]:
    """The blocks a rebuild would strip of measured cells, logged as it goes.

    The generator never invents a number, so a rebuild from a partial set of
    artefacts writes *not measured* for everything it cannot find. That is
    the right thing to print in a report built from those artefacts, and the
    wrong thing to print over a report that a full run already filled in.
    The numbers are the deliverable, so the rebuild is refused rather than
    allowed to quietly replace them.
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
    if lost:
        logger.error(
            "The artefacts found are not the ones the report was built from, "
            "so a rebuild from them would replace measured numbers with "
            "cells that report nothing."
        )
    return lost


def _check(report: Path, figures: Path, blocks: dict[str, list[str]]) -> int:
    """Check the report against the artefacts and the panels against the disk.

    The tables are compared with the blocks the artefacts produce, which is
    the same comparison the writer makes, so a report that was just written
    passes and a report that was edited by hand does not. The panels are
    compared with the filesystem, because a panel the report names and the
    disk does not hold is a broken link that no table can catch.
    """
    text = report.read_text(encoding="utf-8")
    stale = stale_blocks(text, blocks)
    missing = _missing_panels(report, text)
    lost = _lost(text, blocks)
    if stale:
        logger.error(
            "These tables in %s no longer match the artefacts: %s.",
            report,
            ", ".join(stale),
        )
    if missing:
        logger.error(
            "The report shows %d panel(s) that are not on disk: %s.",
            len(missing),
            ", ".join(missing),
        )
        logger.error(
            "The report reads its panels from %s; the figures directory is %s.",
            report.parent / "figures",
            figures,
        )
    if stale or missing or lost:
        return 1
    print(f"Every table in {report} matches the artefacts.")
    print("Every panel the report shows is on disk.")
    return 0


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
        nargs="*",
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
        "--figures",
        type=Path,
        default=None,
        help=(
            "The directory to write the figures into. It defaults to the "
            "figures directory beside the report, which is where the report "
            "reads its panels from."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Do not write. Report which tables no longer match the artefacts "
            "and which panels are missing, and exit non-zero if any do, so a "
            "stale report fails a gate."
        ),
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

    if args.figures is None:
        # The report names its panels as ``figures/<name>.png``, so they
        # resolve against the report's own directory. Writing them anywhere
        # else leaves the deliverable pointing at nothing, which is what
        # happened when the figures went to the top-level scratch directory.
        args.figures = args.report.parent / "figures"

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

    if args.check:
        return _check(args.report, args.figures, blocks)

    text = args.report.read_text(encoding="utf-8")
    lost = _lost(text, blocks)
    if lost and not args.force:
        logger.error(
            "Nothing was written to %s. Point --results at the artefacts of "
            "the run the report was built from, or pass --force to write the "
            "smaller set anyway.",
            args.report,
        )
        return 1

    written = build_figures(artefacts, args.figures)
    manifest = build_manifest(artefacts, written)
    (args.figures / "eda_report.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    if written:
        print(f"Wrote {len(written)} figure(s) to {args.figures}:")
        for name in written:
            print(f"  {args.figures / name}")
        print(f"  {args.figures / 'eda_report.json'} (manifest)")
    else:
        print(
            "\nNo figures written. Expected at least one of:\n"
            "  <results>/retrieval_summary.json\n"
            "  <results>/failures_*.json\n"
            "  <results>/captions_*.json\n"
            "  <results>/caption_metrics_*.json\n"
            "  <results>/compute_cost*.json\n"
            "  <training>/training_history.json\n"
            "  <training>/training_outcome.json"
        )

    try:
        updated = render_report(text, blocks)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1
    args.report.write_text(updated, encoding="utf-8")
    print(f"Report tables written to {args.report}")
    for name in BLOCKS:
        print(f"  {name}: {len(blocks[name])} lines")

    return _check(args.report, args.figures, blocks)


if __name__ == "__main__":
    raise SystemExit(main())
