"""Command line interface.

Every stage is reachable as a subcommand so a run can be resumed from the
middle on a Colab session that has disconnected, and so each stage's cost can
be measured in isolation.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def _load(args: argparse.Namespace):
    return load_config(args.config)


# --------------------------------------------------------------------------
# Subcommands
# --------------------------------------------------------------------------
def cmd_download(args: argparse.Namespace) -> int:
    from .constants import CLOTHO_SPLITS
    from .data.clotho import dataset_statistics
    from .data.download import download_clotho

    config = _load(args)
    splits = tuple(args.splits) if args.splits else CLOTHO_SPLITS

    report = download_clotho(
        Path(args.root) if args.root else Path(config.data.root),
        splits,
        include_audio=not args.metadata_only,
        extract_audio=not args.no_extract,
        verify=not args.no_verify,
    )
    print(report.summary())

    if args.stats:
        stats = dataset_statistics(
            Path(args.root) if args.root else Path(config.data.root), splits
        )
        print(json.dumps(stats, indent=2))
    return 0


def cmd_caption(args: argparse.Namespace) -> int:
    from .pipeline import ExperimentPipeline

    config = _load(args)
    pipeline = ExperimentPipeline(config)
    path = pipeline.caption(condition=args.condition, limit=args.limit)
    print(f"Wrote captions to {path}")
    pipeline.write_cost_report()
    return 0


def cmd_finetune(args: argparse.Namespace) -> int:
    from .data.clotho import load_split
    from .finetune.train_lora import run_lora_finetune

    config = _load(args)
    train_split = load_split(config.data.root, config.data.train_split, require_audio=True)
    eval_split = (
        load_split(config.data.root, config.data.validation_split, require_audio=True)
        if args.with_eval
        else None
    )

    outcome = run_lora_finetune(
        config.train,
        config.model,
        config.data,
        config.caption,
        output_dir=args.output_dir,
        train_split=train_split,
        eval_split=eval_split,
    )
    print(json.dumps({k: v for k, v in outcome.__dict__.items() if k != "environment"}, indent=2))
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    from .captioning.generate import CaptionRun
    from .pipeline import ExperimentPipeline
    from .retrieval.evaluate import markdown_results_table

    config = _load(args)
    pipeline = ExperimentPipeline(config)

    caption_file = Path(args.captions) if args.captions else pipeline.caption_path(args.condition)
    if not caption_file.exists():
        print(
            f"No caption file at {caption_file}. Run the caption stage first:\n"
            f"  clotho-retrieval caption --condition {args.condition}",
            file=sys.stderr,
        )
        return 1

    run = CaptionRun.load(caption_file)
    path, evaluations = pipeline.retrieve(
        caption_file,
        condition=args.condition,
        include_oracle=not args.no_oracle,
        include_bm25=not args.no_bm25,
        include_clap=args.clap,
    )

    print(markdown_results_table(list(evaluations.values())))
    print(f"\nWrote retrieval results to {path}")

    if not args.no_failures:
        captions = {c.file_name: c.caption for c in run.captions}
        failure_path = pipeline.analyse_failures(evaluations, captions)
        print(f"Wrote failure analysis to {failure_path}")

    pipeline.write_cost_report()
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    from .pipeline import ExperimentPipeline

    config = _load(args)
    pipeline = ExperimentPipeline(config)
    caption_file = Path(args.captions) if args.captions else pipeline.caption_path(args.condition)
    path = pipeline.score_captions(caption_file)
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(payload.get("metrics", {}), indent=2))
    if payload.get("skipped"):
        print("\nSkipped metrics:", file=sys.stderr)
        for name, reason in payload["skipped"].items():
            print(f"  {name}: {reason}", file=sys.stderr)
    print(f"\nWrote caption metrics to {path}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Validate the environment and the dataset without touching a GPU."""
    from .analysis.compute_cost import environment_fingerprint
    from .captioning.model import check_dependency_versions
    from .data.clotho import dataset_statistics, split_paths

    config = _load(args)
    root = Path(config.data.root)

    print("Environment")
    print(json.dumps(environment_fingerprint(), indent=2))

    print("\nModelling stack")
    try:
        versions = check_dependency_versions(strict=False)
        for package, parsed in versions.items():
            print(f"  {package}: {'.'.join(str(p) for p in parsed)}")
    except Exception as exc:
        print(f"  unavailable: {exc}", file=sys.stderr)

    print("\nClotho files")
    for split in ("development", "validation", "evaluation"):
        paths = split_paths(root, split)
        present = {k: p.exists() for k, p in paths.items()}
        print(f"  {split}: " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in present.items()))

    if any(paths["captions"].exists() for _ in (0,)):
        print("\nSplit statistics")
        print(json.dumps(dataset_statistics(root, ("evaluation",)), indent=2))
    else:
        print("\nNo caption CSVs found. Run: clotho-retrieval download --metadata-only")
    return 0


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clotho-retrieval",
        description=(
            "Text-to-audio retrieval on Clotho v2.1 built on audio captioning "
            "with Gemma 4 E2B."
        ),
    )
    parser.add_argument("-c", "--config", default=None, help="Path to a YAML config file.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="Fetch Clotho v2.1 from Zenodo.")
    download.add_argument("--root", default=None, help="Destination directory.")
    download.add_argument(
        "--splits", nargs="+", default=None,
        help="Splits to fetch: development validation evaluation.",
    )
    download.add_argument(
        "--metadata-only", action="store_true",
        help="Fetch only the caption and metadata CSVs (a few megabytes).",
    )
    download.add_argument("--no-extract", action="store_true", help="Skip 7z extraction.")
    download.add_argument("--no-verify", action="store_true", help="Skip MD5 verification.")
    download.add_argument("--stats", action="store_true", help="Print split statistics.")
    download.set_defaults(func=cmd_download)

    caption = subparsers.add_parser("caption", help="Caption a split with Gemma 4 E2B.")
    caption.add_argument(
        "--condition", default="zero_shot", choices=["zero_shot", "fine_tuned"],
    )
    caption.add_argument("--limit", type=int, default=None, help="Caption only the first N clips.")
    caption.set_defaults(func=cmd_caption)

    finetune = subparsers.add_parser("finetune", help="LoRA fine-tune Gemma 4 E2B.")
    finetune.add_argument("--output-dir", default=None)
    finetune.add_argument("--with-eval", action="store_true", help="Evaluate on the validation split.")
    finetune.set_defaults(func=cmd_finetune)

    retrieve = subparsers.add_parser("retrieve", help="Evaluate caption-based retrieval.")
    retrieve.add_argument("--condition", default="zero_shot")
    retrieve.add_argument("--captions", default=None, help="Path to a caption JSON file.")
    retrieve.add_argument("--no-oracle", action="store_true", help="Skip the human-caption ceiling.")
    retrieve.add_argument("--no-bm25", action="store_true", help="Skip the lexical baseline.")
    retrieve.add_argument("--no-failures", action="store_true", help="Skip failure analysis.")
    retrieve.add_argument(
        "--clap", action="store_true",
        help="Also run a dedicated audio-text model as the reference ceiling.",
    )
    retrieve.set_defaults(func=cmd_retrieve)

    score = subparsers.add_parser("score", help="Compute audio captioning metrics.")
    score.add_argument("--condition", default="zero_shot")
    score.add_argument("--captions", default=None)
    score.set_defaults(func=cmd_score)

    check = subparsers.add_parser("check", help="Validate the environment and dataset.")
    check.set_defaults(func=cmd_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        if args.verbose:
            raise
        print(f"\nError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
