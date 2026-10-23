"""Data acquisition and preprocessing for Clotho v2.1."""

from .audio import (
    AudioStats,
    assert_decoded_in_range,
    constrain_to_full_scale,
    load_audio,
    resample_for_gemma,
    waveform_stats,
)
from .clotho import (
    ClothoItem,
    ClothoSplit,
    caption_frame,
    dataset_statistics,
    load_split,
    parse_start_end_samples,
    split_paths,
)
from .download import DownloadReport, download_clotho, ensure_metadata

__all__ = [
    "AudioStats",
    "ClothoItem",
    "ClothoSplit",
    "DownloadReport",
    "assert_decoded_in_range",
    "caption_frame",
    "constrain_to_full_scale",
    "dataset_statistics",
    "download_clotho",
    "ensure_metadata",
    "load_audio",
    "load_split",
    "parse_start_end_samples",
    "resample_for_gemma",
    "split_paths",
    "waveform_stats",
]
