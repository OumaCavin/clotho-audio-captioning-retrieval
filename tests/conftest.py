"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def sample_rate() -> int:
    from clotho_retrieval.constants import GEMMA_EXPECTED_SAMPLE_RATE

    return GEMMA_EXPECTED_SAMPLE_RATE


@pytest.fixture
def synthetic_audio(sample_rate: int) -> np.ndarray:
    """A 3 s 440 Hz tone plus noise, in the exact format the model expects."""
    rng = np.random.default_rng(0)
    t = np.arange(3 * sample_rate) / sample_rate
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    return (tone + 0.05 * rng.standard_normal(t.size)).astype(np.float32)


#: Header of the released Clotho caption files. Each clip owns five columns.
CAPTION_HEADER = "file_name,caption_1,caption_2,caption_3,caption_4,caption_5"

#: Header of the released Clotho metadata files.
METADATA_HEADER = "file_name,keywords,sound_id,manufacturer,license,start_end_samples"

#: Three miniature clips whose names exercise the awkward parts of the real
#: release: a comma, a quote character and an unremarkable name.
CAPTION_ROWS = [
    [
        "Ambiance, Carnival.wav",
        "A crowd is talking loudly in a large plaza",
        "People are shouting and moving around outdoors",
        "A busy public space full of voices and footsteps",
        "Many voices overlap in an open area",
        "There is a lot of chatter and activity outside",
    ],
    [
        "Ambience Birds.wav",
        "Birds are chirping softly in a quiet garden",
        "Several birds sing among the trees",
        "A calm outdoor place with birdsong",
        "Gentle bird calls fill the air",
        "Birds calling in a peaceful setting",
    ],
    [
        "zippers01.wav",
        "A zip is being pulled repeatedly",
        "A person zips a bag",
        "Fabric and a zipper make a light sound",
        "A small repetitive fastening noise",
        "Somebody closes a bag with a zipper",
    ],
]

#: One row carries an empty ``start_end_samples`` cell so that the
#: missing-duration path is exercised by the parsing tests.
METADATA_ROWS = [
    ["Ambiance, Carnival.wav", "crowd", "123", "Zoom", "Hammer et al.", "[1024, 1323000]"],
    ["Ambience Birds.wav", "birds", "124", "Zoom", "Hammer et al.", ""],
    ["zippers01.wav", "zip", "125", "Zoom", "Hammer et al.", "[512, 1310000]"],
]


def _csv_field(value: str) -> str:
    """Quote a field only when the released CSVs would have quoted it."""
    if any(character in value for character in ',"\n'):
        escaped = value.replace('"', '""')
        return f'"{escaped}"'
    return value


def _write_csv(path: Path, header: str, rows: list[list[str]]) -> None:
    lines = [",".join(header.split(","))]
    lines.extend(",".join(_csv_field(cell) for cell in row) for row in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def synthetic_clotho_csv(tmp_path: Path) -> Path:
    """A miniature Clotho release with the real wide-format headers.

    The header and the awkward filenames are copied from the actual dataset so
    that a parser change which breaks on real data fails here too.
    """
    _write_csv(tmp_path / "clotho_captions_evaluation.csv", CAPTION_HEADER, CAPTION_ROWS)
    _write_csv(tmp_path / "clotho_metadata_evaluation.csv", METADATA_HEADER, METADATA_ROWS)
    return tmp_path


@pytest.fixture
def sample_split(synthetic_clotho_csv: Path):
    from clotho_retrieval.data.clotho import load_split

    return load_split(synthetic_clotho_csv, "evaluation", require_audio=False)
