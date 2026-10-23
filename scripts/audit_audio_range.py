#!/usr/bin/env python3
"""Measure the amplitude range of a directory of WAV files.

The pipeline refuses to feed the model a waveform outside [-1, 1], and it
raises when a file could not have been decoded correctly. Both decisions rest
on numbers, and a number that is not measured is a guess. This script is how
the numbers are measured, so that a threshold can be changed against evidence
rather than against a hunch.

Two peaks are reported for every file, and the difference between them is the
whole point:

* the decoded peak, which is the file's own content, and
* the resampled peak, which is what the 44.1 kHz to 16 kHz conversion
  produces from it.

A resampler reconstructs a bandlimited signal and the reconstruction rings, so
the resampled peak of a file whose samples never leave [-1, 1] can be well
past it. On the released Clotho audio a clip whose peak is exactly 1.0 comes
out of the conversion at 1.368, and a synthetic full-scale white signal
reaches 1.763. A ceiling on the resampled peak therefore cannot separate a
resampling artefact from a decoding bug, because the two overlap. The
ceiling the pipeline enforces is on the decoded file, and this script is the
record of what the decoded peaks actually are.

Examples:
    python scripts/audit_audio_range.py --audio-dir data/clotho/evaluation
    python scripts/audit_audio_range.py --root data/clotho --split evaluation
    python scripts/audit_audio_range.py --audio-dir data/clotho/evaluation \
        --json reports/audio_range_evaluation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from clotho_retrieval.constants import (  # noqa: E402
    AUDIO_DECODE_CEILING,
    AUDIO_FULL_SCALE,
    GEMMA_EXPECTED_SAMPLE_RATE,
    GEMMA_RESAMPLE_TYPE,
    INTEGER_AUDIO_SUBTYPES,
)

#: The thresholds the summary counts files against. They are the numbers the
#: pipeline has used, the number it used before, and the numbers in between.
REPORT_THRESHOLDS: tuple[float, ...] = (1.0, 1.25, 1.5, AUDIO_DECODE_CEILING)

#: How many of the worst offenders the summary lists by name.
WORST_COUNT = 10


class FileRange(TypedDict):
    """What the audit measured for one file."""

    file: str
    subtype: str | None
    sample_rate: int
    decoded_peak: float
    resampled_peak: float
    would_raise: bool


def _resampled_peak(
    audio: np.ndarray,
    sample_rate: int,
    target_sample_rate: int,
    resample_type: str,
) -> float:
    """The peak a waveform reaches after the conversion the pipeline performs."""
    if sample_rate == target_sample_rate:
        return float(np.abs(audio).max()) if audio.size else 0.0
    import librosa

    resampled = librosa.resample(
        audio,
        orig_sr=sample_rate,
        target_sr=target_sample_rate,
        res_type=resample_type,
    )
    return float(np.abs(resampled).max()) if resampled.size else 0.0


def _read_one(
    path: Path,
    *,
    target_sample_rate: int,
    resample_type: str,
    measure_resampled: bool,
) -> FileRange:
    """Measure one file: its subtype and its two peaks."""
    import soundfile as sf

    info = sf.info(str(path))
    waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = np.ascontiguousarray(waveform[:, 0], dtype=np.float32)
    decoded_peak = float(np.abs(mono).max()) if mono.size else 0.0

    resampled = decoded_peak
    if measure_resampled:
        resampled = _resampled_peak(
            mono, sample_rate, target_sample_rate, resample_type
        )

    subtype = info.subtype
    # A file with an integer subtype cannot decode past full scale, so a peak
    # above it means the decode is broken rather than that the recording is
    # loud. The pipeline raises on that; this script reports which files it
    # would raise on.
    would_raise = decoded_peak > AUDIO_FULL_SCALE and (
        subtype in INTEGER_AUDIO_SUBTYPES or decoded_peak >= AUDIO_DECODE_CEILING
    )
    return FileRange(
        file=path.name,
        subtype=subtype,
        sample_rate=int(sample_rate),
        decoded_peak=decoded_peak,
        resampled_peak=resampled,
        would_raise=bool(would_raise),
    )


def audit_directory(
    audio_dir: Path,
    *,
    target_sample_rate: int = GEMMA_EXPECTED_SAMPLE_RATE,
    resample_type: str = GEMMA_RESAMPLE_TYPE,
    limit: int | None = None,
    measure_resampled: bool = True,
) -> dict[str, object]:
    """Measure every WAV file in a directory and summarise the result.

    Args:
        audio_dir: The directory to measure.
        target_sample_rate: The rate the pipeline converts to.
        resample_type: The resampling algorithm the pipeline uses.
        limit: Stop after this many files. ``None`` measures all of them.
        measure_resampled: Whether to run the conversion at all. Skipping it
            makes the audit cheap when only the decoded peaks matter.

    Returns:
        A summary dictionary, with the per-file measurements under
        ``"files"``.
    """
    paths = sorted(Path(audio_dir).glob("*.wav"))
    if not paths:
        raise FileNotFoundError(f"No WAV files found in {audio_dir}")
    if limit is not None:
        paths = paths[:limit]

    records = [
        _read_one(
            path,
            target_sample_rate=target_sample_rate,
            resample_type=resample_type,
            measure_resampled=measure_resampled,
        )
        for path in paths
    ]

    decoded = np.array([r["decoded_peak"] for r in records], dtype=np.float64)
    resampled = np.array([r["resampled_peak"] for r in records], dtype=np.float64)

    subtype_counts: dict[str, int] = {}
    for record in records:
        key = str(record["subtype"])
        subtype_counts[key] = subtype_counts.get(key, 0) + 1

    above = {
        f"{threshold:g}": int(np.count_nonzero(decoded > threshold))
        for threshold in REPORT_THRESHOLDS
    }
    above_resampled = {
        f"{threshold:g}": int(np.count_nonzero(resampled > threshold))
        for threshold in REPORT_THRESHOLDS
    }

    worst = sorted(records, key=lambda r: r["resampled_peak"], reverse=True)
    worst_files = [
        {
            "file": r["file"],
            "decoded_peak": r["decoded_peak"],
            "resampled_peak": r["resampled_peak"],
        }
        for r in worst[:WORST_COUNT]
    ]

    return {
        "audio_dir": str(audio_dir),
        "n_files": len(records),
        "subtypes": subtype_counts,
        "decoded_peak": {
            "min": float(decoded.min()),
            "median": float(np.median(decoded)),
            "mean": float(decoded.mean()),
            "max": float(decoded.max()),
        },
        "resampled_peak": {
            "min": float(resampled.min()),
            "median": float(np.median(resampled)),
            "mean": float(resampled.mean()),
            "max": float(resampled.max()),
        },
        "n_decoded_above": above,
        "n_resampled_above": above_resampled,
        "n_would_raise": sum(1 for r in records if r["would_raise"]),
        "worst_files": worst_files,
        "files": records,
    }


def _print_summary(summary: dict[str, object]) -> None:
    """Print the summary in the form a person reads it in."""
    print(f"audio directory: {summary['audio_dir']}")
    print(f"files measured:  {summary['n_files']}")
    subtypes = summary["subtypes"]
    assert isinstance(subtypes, dict)
    print(
        "subtypes:        "
        + ", ".join(f"{name} x{count}" for name, count in sorted(subtypes.items()))
    )

    for which in ("decoded_peak", "resampled_peak"):
        stats = summary[which]
        assert isinstance(stats, dict)
        print(
            f"{which:<16} min {stats['min']:.6f}  median {stats['median']:.6f}  "
            f"mean {stats['mean']:.6f}  max {stats['max']:.6f}"
        )

    above = summary["n_decoded_above"]
    above_resampled = summary["n_resampled_above"]
    assert isinstance(above, dict) and isinstance(above_resampled, dict)
    print("\nfiles above a threshold")
    print(f"{'threshold':>12} {'decoded':>9} {'resampled':>11}")
    for threshold in sorted(above, key=float):
        print(
            f"{threshold:>12} {above[threshold]:>9d} {above_resampled[threshold]:>11d}"
        )

    print(
        f"\nfiles the pipeline would raise on: {summary['n_would_raise']}"
    )
    print("\nworst by resampled peak")
    worst = summary["worst_files"]
    assert isinstance(worst, list)
    for entry in worst:
        print(
            f"  {entry['file']:<40} decoded {entry['decoded_peak']:.6f}  "
            f"resampled {entry['resampled_peak']:.6f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio-dir",
        type=Path,
        help="A directory of WAV files to measure.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/clotho"),
        help="The Clotho data root, used when --split is given.",
    )
    parser.add_argument(
        "--split",
        choices=("development", "validation", "evaluation"),
        help="A Clotho split to measure under --root.",
    )
    parser.add_argument(
        "--target-sample-rate",
        type=int,
        default=GEMMA_EXPECTED_SAMPLE_RATE,
        help="The rate to measure the resampled peak at.",
    )
    parser.add_argument(
        "--resample-type",
        default=GEMMA_RESAMPLE_TYPE,
        choices=("scipy", "fft", "soxr_hq"),
        help="The resampling algorithm to measure with.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Measure only the first N files.",
    )
    parser.add_argument(
        "--no-resample",
        action="store_true",
        help="Only measure the decoded peaks, which is much faster.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        help="Write the full result, including the per-file measurements, here.",
    )
    args = parser.parse_args()

    audio_dir = args.audio_dir
    if audio_dir is None and args.split is not None:
        audio_dir = args.root / args.split
    if audio_dir is None:
        parser.error("one of --audio-dir or --split is required")
    if not audio_dir.is_dir():
        print(f"ERROR: {audio_dir} is not a directory.", file=sys.stderr)
        return 2

    try:
        summary = audit_directory(
            audio_dir,
            target_sample_rate=args.target_sample_rate,
            resample_type=args.resample_type,
            limit=args.limit,
            measure_resampled=not args.no_resample,
        )
    except FileNotFoundError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    _print_summary(summary)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json}")

    print(
        "\nThe pipeline raises on a file whose decoded peak is past full scale "
        "with an integer subtype, or past "
        f"{AUDIO_DECODE_CEILING} with a float subtype. A resampled peak past "
        "full scale is the resampler's ringing and is clipped, not raised."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
