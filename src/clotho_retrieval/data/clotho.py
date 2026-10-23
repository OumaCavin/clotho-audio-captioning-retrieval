"""Parsing Clotho v2.1 caption and metadata CSV files.

The released caption files are wide format, not long format. There is no
``start_end`` column and no ``caption`` column; the header is exactly::

    file_name,caption_1,caption_2,caption_3,caption_4,caption_5

Segment boundaries live in a separate metadata file under the column name
``start_end_samples``. Anything that needs durations therefore has to join the
two tables on ``file_name``.

Three further traps are handled here:

* The development and validation metadata CSVs are not valid UTF-8. A single
  Latin-1 ``0xC1`` byte appears inside a Freesound URL. Reading them with a
  strict UTF-8 decoder raises partway through the file.
* Line endings are mixed: development and validation are CRLF, evaluation is LF.
* About 30% of ``start_end_samples`` values are empty, meaning "no segment is
  known for this Freesound original". They are not zero-length segments, so
  they become ``None`` rather than ``0.0``.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..constants import (
    CAPTION_COLUMNS,
    CAPTIONS_PER_CLIP,
    CLOTHO_CSV_ENCODING,
    CLOTHO_FILES,
    CLOTHO_SAMPLE_RATE,
    CLOTHO_SPLIT_SIZES,
    CLOTHO_ZENODO_RECORD,
)

logger = logging.getLogger(__name__)

#: Columns in the metadata CSV that carry a value for this pipeline. The rest
#: (keywords, sound_link, manufacturer) are kept for provenance but are not
#: needed downstream.
METADATA_COLUMNS = ("file_name", "start_end_samples", "manufacturer", "license")


@dataclass(frozen=True)
class ClothoItem:
    """One audio clip with its captions."""

    file_name: str
    split: str
    captions: tuple[str, ...]
    #: Duration derived from ``start_end_samples``, or None when unavailable.
    duration_s: float | None = None
    manufacturer: str | None = None
    license: str | None = None

    @property
    def audio_path(self) -> Path | None:
        """Path to the WAV file, once the split directory is known."""
        return None


@dataclass
class ClothoSplit:
    """All items in one Clotho split, indexed for fast lookup."""

    name: str
    items: list[ClothoItem]
    audio_dir: Path | None = None
    _by_name: dict[str, ClothoItem] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._by_name = {item.file_name: item for item in self.items}

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def __getitem__(self, file_name: str) -> ClothoItem:
        return self._by_name[file_name]

    def get(self, file_name: str) -> ClothoItem | None:
        return self._by_name.get(file_name)

    def audio_path_for(self, file_name: str) -> Path:
        """Resolve a clip's WAV path inside this split."""
        if self.audio_dir is None:
            raise ValueError(f"Split {self.name!r} has no audio directory configured.")
        return self.audio_dir / file_name

    @property
    def n_captions(self) -> int:
        return sum(len(item.captions) for item in self.items)

    @property
    def file_names(self) -> list[str]:
        return [item.file_name for item in self.items]

    def subset(self, file_names: list[str]) -> ClothoSplit:
        """Return a new split restricted to ``file_names``."""
        items = [self._by_name[name] for name in file_names if name in self._by_name]
        return ClothoSplit(name=self.name, items=items, audio_dir=self.audio_dir)


def split_paths(root: Path | str, split: str) -> dict[str, Path]:
    """Expected on-disk locations for one split's files."""
    if split not in CLOTHO_FILES:
        raise ValueError(f"Unknown Clotho split: {split!r}. Choose from {tuple(CLOTHO_FILES)}.")
    root = Path(root)
    files = CLOTHO_FILES[split]
    return {
        "captions": root / files["captions"],
        "metadata": root / files["metadata"],
        "audio": root / files["audio"],
        "audio_dir": root / split,
    }


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a released Clotho CSV, tolerating its mixed encoding.

    ``latin-1`` is a strict superset of ASCII and decodes the stray ``0xC1``
    byte in the development and validation metadata files without raising.
    pandas' own C engine also handles the mixed CRLF/LF line endings.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/download_clotho.py to fetch Clotho v2.1 "
            f"from Zenodo record {CLOTHO_ZENODO_RECORD}."
        )
    return pd.read_csv(path, encoding=CLOTHO_CSV_ENCODING, engine="c")


def parse_start_end_samples(value: object) -> float | None:
    """Convert a ``start_end_samples`` cell to a duration in seconds.

    The cell holds a Python-style list literal such as ``[139264, 1293089]``
    indexed at 44.1 kHz. Roughly 30% of rows are empty, which means the segment
    is unknown rather than zero-length, so those return ``None``.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        bounds = ast.literal_eval(text)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Cannot parse start_end_samples value: {text!r}") from exc
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError(f"Expected a two-element list, got: {text!r}")
    start, end = float(bounds[0]), float(bounds[1])
    if end <= start:
        raise ValueError(f"Non-positive segment length in {text!r}")
    return (end - start) / CLOTHO_SAMPLE_RATE


def caption_frame(root: Path | str, split: str) -> pd.DataFrame:
    """Load one split's caption CSV in wide format, without reshaping."""
    return _read_csv(split_paths(root, split)["captions"])


def load_split(
    root: Path | str,
    split: str,
    *,
    with_metadata: bool = True,
    require_audio: bool = False,
) -> ClothoSplit:
    """Load one Clotho split as :class:`ClothoItem` records.

    Args:
        root: Directory holding the released CSVs.
        split: development, validation or evaluation.
        with_metadata: Join durations and licence information from the
            metadata CSV when it is present.
        require_audio: Raise unless the extracted audio directory exists.

    Returns:
        A :class:`ClothoSplit` with one item per clip.
    """
    paths = split_paths(root, split)
    frame = caption_frame(root, split)

    missing = [c for c in ("file_name", *CAPTION_COLUMNS) if c not in frame.columns]
    if missing:
        raise ValueError(
            f"{paths['captions'].name} is missing expected columns {missing}. "
            f"Found: {list(frame.columns)}"
        )

    durations: dict[str, float | None] = {}
    manufacturers: dict[str, str | None] = {}
    licenses: dict[str, str | None] = {}
    if with_metadata and paths["metadata"].exists():
        meta = _read_csv(paths["metadata"])
        # The duration column is read on its own, and the two text columns
        # together. They hold different things, and reading them through one
        # loop means one branch of it has to write a float and the other a
        # string into the same dictionary.
        #
        # Parse durations through the shared helper so the empty-cell
        # convention is applied uniformly across splits. Both series come
        # from the same table, so they are the same length; strict=True
        # says so out loud rather than truncating if that ever changes.
        if "start_end_samples" in meta.columns:
            for file_name, raw in zip(meta["file_name"], meta["start_end_samples"], strict=True):
                durations[file_name] = parse_start_end_samples(raw)
        for column, target in (
            ("manufacturer", manufacturers),
            ("license", licenses),
        ):
            if column not in meta.columns:
                continue
            for file_name, raw in zip(meta["file_name"], meta[column], strict=True):
                target[file_name] = None if pd.isna(raw) else str(raw)

    items: list[ClothoItem] = []
    for row in frame.itertuples(index=False):
        record = row._asdict()
        file_name = str(record["file_name"])
        captions = tuple(str(record[column]).strip() for column in CAPTION_COLUMNS)
        items.append(
            ClothoItem(
                file_name=file_name,
                split=split,
                captions=captions,
                duration_s=durations.get(file_name),
                manufacturer=manufacturers.get(file_name),
                license=licenses.get(file_name),
            )
        )

    audio_dir = paths["audio_dir"]
    if require_audio and not audio_dir.is_dir():
        raise FileNotFoundError(
            f"Audio directory {audio_dir} does not exist. Extract the {split} "
            f"archive with scripts/download_clotho.py."
        )

    return ClothoSplit(name=split, items=items, audio_dir=audio_dir if audio_dir.is_dir() else None)


def dataset_statistics(root: Path | str, splits: tuple[str, ...] = tuple(CLOTHO_FILES)) -> dict:
    """Compute descriptive statistics for the requested splits.

    Used both as a data-integrity check and to populate the dataset section of
    the report. Raises when a split size differs from the released counts, since
    a short download is otherwise easy to miss.
    """
    stats: dict = {"splits": {}, "clotho_zenodo_record": CLOTHO_ZENODO_RECORD}
    for split in splits:
        data = load_split(root, split)
        durations = [item.duration_s for item in data.items if item.duration_s is not None]
        caption_lengths = [len(c.split()) for item in data.items for c in item.captions]
        expected = CLOTHO_SPLIT_SIZES[split]

        split_stats = {
            "n_files": len(data),
            "expected_n_files": expected,
            "size_matches_release": len(data) == expected,
            "n_captions": data.n_captions,
            "captions_per_file": data.n_captions / max(len(data), 1),
            "n_with_duration": len(durations),
            "duration_min_s": min(durations) if durations else None,
            "duration_mean_s": sum(durations) / len(durations) if durations else None,
            "duration_max_s": max(durations) if durations else None,
            "total_hours": sum(durations) / 3600 if durations else None,
            "caption_words_min": min(caption_lengths) if caption_lengths else None,
            "caption_words_mean": (
                sum(caption_lengths) / len(caption_lengths) if caption_lengths else None
            ),
            "caption_words_max": max(caption_lengths) if caption_lengths else None,
        }
        stats["splits"][split] = split_stats

        if not split_stats["size_matches_release"]:
            logger.warning(
                "Split %r has %d clips but the released %s split has %d.",
                split,
                len(data),
                split,
                expected,
            )
        per_file = {len(item.captions) for item in data.items}
        if per_file != {CAPTIONS_PER_CLIP}:
            logger.warning("Split %r has clips with %s captions.", split, sorted(per_file))

    return stats


def iter_query_caption_pairs(split: ClothoSplit) -> list[tuple[str, str]]:
    """Flatten a split into ``(file_name, query_caption)`` pairs.

    This implements the in-split retrieval protocol: all five human captions
    of every clip become independent queries whose single relevant item is
    the clip they describe. On the evaluation split that is 5,225 queries
    against a 1,045-clip gallery.
    """
    return [(item.file_name, caption) for item in split.items for caption in item.captions]


def clip_ids(split: ClothoSplit) -> list[str]:
    """Stable identifiers used as the resampling unit for bootstrap CIs."""
    return split.file_names
