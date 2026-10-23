"""Tests for the training dataset builder.

The trainer is handed the Clotho root and has to find the split directory
inside it. Getting that wrong is quiet rather than loud: the dataset comes
back empty, the trainer fits nothing, and the loss curve is flat.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from clotho_retrieval.config import DataConfig
from clotho_retrieval.data.clotho import ClothoItem, ClothoSplit
from clotho_retrieval.finetune.data import collate_split

PROMPT = "Describe the audio recording."

#: The five captions every released clip carries.
CAPTIONS = (
    "A low hum",
    "A steady tone",
    "A continuous sound",
    "A drone in the background",
    "A hum continues throughout",
)


def _write_wav(path: Path, seconds: float = 0.5, sample_rate: int = 16000) -> None:
    """Write a short tone, at the rate the model consumes."""
    import soundfile as sf

    t = np.arange(int(seconds * sample_rate)) / sample_rate
    tone = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(path, tone, sample_rate, subtype="FLOAT")


def _write_captions(root: Path, name: str, file_names: tuple[str, ...]) -> None:
    """Write the wide-format caption CSV the loader expects."""
    header = "file_name,caption_1,caption_2,caption_3,caption_4,caption_5"
    rows = [",".join([file_name, *CAPTIONS]) for file_name in file_names]
    (root / f"clotho_captions_{name}.csv").write_text(
        "\n".join([header, *rows]) + "\n", encoding="utf-8"
    )


def _split_with_audio(root: Path, name: str = "development") -> ClothoSplit:
    """A split whose clips sit in ``root / name``, the released layout."""
    audio_dir = root / name
    audio_dir.mkdir(parents=True, exist_ok=True)
    file_names = ("one.wav", "two.wav")
    for file_name in file_names:
        _write_wav(audio_dir / file_name)
    _write_captions(root, name, file_names)
    items = [
        ClothoItem(file_name=file_name, split=name, captions=CAPTIONS)
        for file_name in file_names
    ]
    return ClothoSplit(name=name, items=items, audio_dir=audio_dir)


def test_the_audio_root_is_the_directory_that_holds_the_splits(tmp_path: Path) -> None:
    """``data.root`` holds the split directories, so it is the audio root.

    The trainer once passed ``data.root / "clotho"`` here, which pointed the
    run at a directory that does not exist.
    """
    root = tmp_path / "clotho"
    split = _split_with_audio(root)
    data_config = DataConfig(root=root)

    dataset = collate_split(split, PROMPT, data_config, audio_root=data_config.root)

    # Two clips, five captions each.
    assert len(dataset) == 10
    assert dataset.n_clips == 2


def test_the_audio_root_must_exist(tmp_path: Path) -> None:
    """A root that points nowhere has to fail loudly.

    The alternative is an empty dataset, which the trainer would fit without
    complaint and which would still produce a report.
    """
    root = tmp_path / "clotho"
    split = _split_with_audio(root)
    wrong_root = root / "clotho"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        collate_split(split, PROMPT, DataConfig(root=wrong_root), audio_root=wrong_root)


def test_the_split_directory_is_used_when_no_root_is_given(tmp_path: Path) -> None:
    """Without an audio root the split knows where its own audio is."""
    root = tmp_path / "clotho"
    split = _split_with_audio(root)

    dataset = collate_split(split, PROMPT, DataConfig(root=root))

    assert len(dataset) == 10


def test_the_root_the_trainer_passes_points_at_the_clips(tmp_path: Path) -> None:
    """The root and the split directory have to agree.

    This is the combination the trainer actually uses: ``data.root`` from the
    config, and the split loaded from that same root.
    """
    from clotho_retrieval.data.clotho import load_split

    root = tmp_path / "clotho"
    split = _split_with_audio(root)
    data_config = DataConfig(root=root)

    # The split resolves its audio under the root, so the two agree.
    assert split.audio_dir == data_config.root / split.name

    # And the split the loader hands back finds the same directory.
    loaded = load_split(root, split.name, require_audio=True)
    assert loaded.audio_dir == split.audio_dir
