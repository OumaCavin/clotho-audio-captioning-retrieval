"""Shared pytest fixtures."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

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


# -- putting stand-ins where the library looks for them ------------------------


@pytest.fixture
def install_transformers_classes(monkeypatch: pytest.MonkeyPatch):
    """Install stand-in classes as the ``transformers`` module itself.

    The fixture hands back a callable. Give it the classes to put in place,
    keyed by the name they are exported under, and it installs them where
    ``from transformers import ...`` finds them::

        install_transformers_classes(ClapModel=StandIn, ClapProcessor=StandIn)

    Why a module and not a patched attribute
    ---------------------------------------

    Patching ``transformers.ClapModel`` does not put a stand-in where the
    encoder looks for one, and the failure is silent.

    ``transformers`` is a lazy module: reading an attribute that has not been
    resolved yet imports the module that defines it. The first such read also
    imports ``transformers.processing_utils``, which re-executes
    ``transformers/__init__.py`` in a fresh namespace to collect the processor
    attribute classes. That re-execution ends with
    ``sys.modules["transformers"] = _LazyModule(...)``, so the entry in
    ``sys.modules`` is replaced by a new object while the name ``transformers``
    still refers to the old one.

    A patch applied to the name therefore lands on a module the import system
    no longer consults. The encoder's ``from transformers import ClapModel``
    then reads the real class, the real checkpoint is downloaded, and the test
    still passes, because the real model is in evaluation mode as well.

    Installing the stand-in as ``sys.modules["transformers"]`` puts it where
    the import statement looks, which is the only place that matters. The
    stand-in carries the real package's ``__path__`` as well, so that a
    submodule imported inside a test still resolves.
    """

    def install(**classes: Any) -> types.ModuleType:
        import transformers

        stand_in = types.ModuleType("transformers")
        stand_in.__path__ = list(getattr(transformers, "__path__", []))
        for name, value in classes.items():
            setattr(stand_in, name, value)
        monkeypatch.setitem(sys.modules, "transformers", stand_in)
        return stand_in

    return install
