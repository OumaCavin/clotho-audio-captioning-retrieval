"""Training dataset construction for audio captioning.

Audio is decoded and resampled once in the dataset worker rather than in the
collator, because a collator runs for every sample in every epoch while a
dataset with a small worker cache pays the decode cost once.

Each clip contributes one training record per human caption, matched by
position: caption 1 of a clip is paired with caption 1 of its audio. Training
on all five teaches the model that several valid descriptions exist for the
same audio, which is exactly the distribution Clotho evaluates against.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..config import DataConfig
from ..constants import CAPTIONS_PER_CLIP, GEMMA_EXPECTED_SAMPLE_RATE
from ..data.audio import assert_gemma_compatible, load_audio
from ..data.clotho import ClothoSplit
from .collator import build_training_example

logger = logging.getLogger(__name__)


class AudioCaptionDataset:
    """A list of chat-format audio-caption records.

    Kept as an in-memory list rather than a Hugging Face ``Dataset`` because
    audio has to be resampled to 16 kHz on the way in, and the arrow-backed
    dataset object would either store 44.1 kHz waveforms that the processor
    then mis-encodes, or require a custom encode/decode pair for no benefit at
    this scale.
    """

    def __init__(self, records: Sequence[dict[str, Any]], captions_per_clip: int = CAPTIONS_PER_CLIP):
        self.records = list(records)
        self.captions_per_clip = captions_per_clip

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]

    def __iter__(self):
        return iter(self.records)

    @property
    def n_clips(self) -> int:
        return len(self) // max(self.captions_per_clip, 1)


def collate_split(
    split: ClothoSplit,
    prompt: str,
    data_config: DataConfig | None = None,
    *,
    audio_root: Path | str | None = None,
    captions_per_clip: int = CAPTIONS_PER_CLIP,
    limit: int | None = None,
    seed: int = 3407,
) -> AudioCaptionDataset:
    """Build a training dataset from one Clotho split.

    Args:
        split: The split to read captions and audio from.
        prompt: Instruction used at both training and inference time. A
            mismatch here is a common and silent cause of disappointing
            fine-tuned scores.
        data_config: Audio preprocessing settings.
        audio_root: Directory containing the split subdirectories. Defaults to
            the split's own audio directory.
        captions_per_clip: How many of the five human captions to use per clip.
        limit: Optional cap on the number of clips, for smoke tests.
        seed: Seed for shuffling.

    Returns:
        An :class:`AudioCaptionDataset`.
    """
    data_config = data_config or DataConfig()
    audio_dir = Path(audio_root) / split.name if audio_root else split.audio_dir
    if audio_dir is None:
        raise ValueError(
            f"Split {split.name!r} has no audio directory. Run scripts/download_clotho.py first."
        )
    if not audio_dir.is_dir():
        # Without this the missing directory would skip every clip and the
        # trainer would fit an empty dataset instead of failing.
        raise FileNotFoundError(
            f"Audio directory {audio_dir} does not exist. Run scripts/download_clotho.py first."
        )

    rng = np.random.default_rng(seed)
    items = list(split.items)
    if limit is not None:
        items = items[:limit]

    records: list[dict[str, Any]] = []
    skipped: list[tuple[str, str]] = []

    for index, item in enumerate(items):
        path = audio_dir / item.file_name
        if not path.exists():
            skipped.append((item.file_name, "audio file missing"))
            continue
        try:
            audio = load_audio(
                path,
                target_sample_rate=data_config.target_sample_rate,
                mono=data_config.mono,
                resample_type=data_config.resample_type,
                max_duration_s=data_config.max_duration_s,
                truncate_to_max=data_config.truncate_to_max,
            )
            assert_gemma_compatible(audio, data_config.target_sample_rate)
        except Exception as exc:
            skipped.append((item.file_name, str(exc)))
            continue

        # Sample which human captions to train on, keeping all five by default.
        available = list(item.captions)
        if captions_per_clip < len(available):
            picks = rng.choice(len(available), size=captions_per_clip, replace=False)
            available = [available[int(p)] for p in sorted(picks)]

        for caption in available:
            if caption.strip():
                records.append(build_training_example(audio, caption.strip(), prompt))

        if (index + 1) % 500 == 0:
            logger.info("Prepared %d/%d clips", index + 1, len(items))

    if skipped:
        logger.warning(
            "Skipped %d clip(s); first few: %s",
            len(skipped),
            skipped[:3],
        )

    logger.info(
        "Built %d training records from %d clips (%d captions each)",
        len(records),
        len(items) - len(skipped),
        captions_per_clip,
    )
    return AudioCaptionDataset(records, captions_per_clip=captions_per_clip)


def estimate_audio_tokens(
    n_records: int,
    mean_duration_s: float,
    *,
    ms_per_token: int = 40,
) -> int:
    """Total audio tokens in a training set, for cost estimation.

    Useful for planning before committing GPU time: at 25 audio tokens per
    second, a 22.8 s mean clip costs about 570 tokens, so each epoch over the
    development split is on the order of 11M audio tokens plus text.
    """
    return int(n_records * mean_duration_s * (1000.0 / ms_per_token))


def mean_clip_duration(split: ClothoSplit, default: float = 22.8) -> float:
    """Mean clip duration in seconds, falling back to the published value.

    About 30% of Clotho rows have no ``start_end_samples``, so the mean is
    usually computed from a subset. The documented 22.8 s development-split
    mean is used when no durations are available at all.
    """
    durations = [item.duration_s for item in split.items if item.duration_s is not None]
    return float(np.mean(durations)) if durations else default


def audio_token_budget(
    split: ClothoSplit,
    captions_per_clip: int = CAPTIONS_PER_CLIP,
    mean_duration_s: float | None = None,
) -> dict[str, float]:
    """Audio token counts for one split, for the compute cost section."""
    duration = mean_duration_s or mean_clip_duration(split)
    n_records = len(split.items) * captions_per_clip
    return {
        "n_clips": float(len(split.items)),
        "n_records": float(n_records),
        "mean_duration_s": duration,
        "audio_tokens_per_clip": duration * (1000.0 / 40.0),
        "audio_tokens_total": estimate_audio_tokens(n_records, duration),
        "sample_rate": float(GEMMA_EXPECTED_SAMPLE_RATE),
    }
