"""Tests for Clotho v2.1 parsing.

The fixtures deliberately reproduce the awkward parts of the real release:
wide-format captions, filenames containing commas and quotes, mixed CRLF/LF
line endings, and an empty ``start_end_samples`` cell.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from clotho_retrieval.constants import CAPTION_COLUMNS, CLOTHO_SPLIT_SIZES
from clotho_retrieval.data.clotho import (
    iter_query_caption_pairs,
    load_split,
    parse_start_end_samples,
    split_paths,
)


def test_parses_wide_caption_format(sample_split) -> None:
    """Each clip expands to exactly five captions in column order."""
    assert len(sample_split) == 3
    for item in sample_split.items:
        assert len(item.captions) == 5
        assert all(caption.strip() for caption in item.captions)


def test_preserves_awkward_filenames(sample_split) -> None:
    """Commas and quotes in file names survive the round trip."""
    names = set(sample_split.file_names)
    assert "Ambiance, Carnival.wav" in names
    assert "Ambience Birds.wav" in names


def test_captions_are_in_column_order(sample_split) -> None:
    first = sample_split["Ambiance, Carnival.wav"]
    assert first.captions[0].startswith("A crowd is talking")
    assert first.captions[4].startswith("There is a lot of chatter")


def test_durations_parsed_from_metadata(sample_split) -> None:
    """Known segments convert to seconds at the released 44.1 kHz rate."""
    carnival = sample_split["Ambiance, Carnival.wav"]
    assert carnival.duration_s == pytest.approx((1323000 - 1024) / 44_100, rel=1e-9)
    assert carnival.license == "Hammer et al."


def test_empty_start_end_becomes_none(sample_split) -> None:
    """An empty cell means unknown, not zero-length."""
    birds = sample_split["Ambience Birds.wav"]
    assert birds.duration_s is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("[139264, 1293089]", (1293089 - 139264) / 44_100),
        ("[1024, 845524]", (845524 - 1024) / 44_100),
        ("", None),
        ("   ", None),
        (None, None),
        (float("nan"), None),
    ],
)
def test_parse_start_end_samples(value: object, expected: float | None) -> None:
    if expected is None:
        assert parse_start_end_samples(value) is None
    else:
        assert parse_start_end_samples(value) == pytest.approx(expected)


@pytest.mark.parametrize("bad", ["[1, 2, 3]", "not a list", "[5, 5]", "[9, 2]"])
def test_parse_start_end_rejects_malformed(bad: str) -> None:
    """Malformed values raise rather than silently yielding a wrong duration."""
    with pytest.raises(ValueError):
        parse_start_end_samples(bad)


def test_query_pairs_follow_in_split_protocol(sample_split) -> None:
    """Five captions per clip become five independent queries."""
    pairs = iter_query_caption_pairs(sample_split)
    assert len(pairs) == 3 * 5
    assert len({clip for clip, _ in pairs}) == 3


def test_split_paths_uses_released_filenames(tmp_path: Path) -> None:
    paths = split_paths(tmp_path, "evaluation")
    assert paths["captions"].name == "clotho_captions_evaluation.csv"
    assert paths["audio_dir"] == tmp_path / "evaluation"


def test_unknown_split_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown Clotho split"):
        split_paths(tmp_path, "test")


def test_missing_file_gives_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_clotho"):
        load_split(tmp_path, "evaluation")


def test_released_split_sizes() -> None:
    """Guard against a config drift that would silently change the protocol."""
    assert CLOTHO_SPLIT_SIZES == {"development": 3_839, "validation": 1_045, "evaluation": 1_045}
    assert len(CAPTION_COLUMNS) == 5
