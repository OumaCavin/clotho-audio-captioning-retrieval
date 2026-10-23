"""Audio loading and resampling for the Gemma 4 E2B front-end.

Two things about Clotho audio and the Gemma 4 audio contract are easy to get
wrong, and both fail silently rather than loudly:

1. Clotho is released at 44.1 kHz while the Gemma 4 front-end expects 16 kHz.
   Feeding 44.1 kHz straight in produces degraded or hallucinated output with
   no exception, so the sample rate is asserted rather than assumed.
2. Clotho is already silence-trimmed at -60 dB by the dataset authors. A
   second VAD or trim pass shortens clips further and misaligns them with
   ``start_end_samples``, so this module does not trim by default.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..constants import (
    AUDIO_DURATION_TOLERANCE_S,
    AUDIO_OVERSHOOT_LIMIT,
    CLOTHO_MAX_DURATION_S,
    CLOTHO_SAMPLE_RATE,
    GEMMA_EXPECTED_SAMPLE_RATE,
    GEMMA_RESAMPLE_TYPE,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioStats:
    """Descriptive statistics used to audit a preprocessing run."""

    duration_s: float
    sample_rate: int
    channels: int
    n_samples: int
    peak: float
    rms: float
    #: Fraction of the clip below the full-scale amplitude, a cheap proxy for
    #: how much silence the clip contains.
    silence_fraction: float
    clipped_fraction: float


def load_audio(
    path: Path | str,
    *,
    target_sample_rate: int | None = GEMMA_EXPECTED_SAMPLE_RATE,
    mono: bool = True,
    resample_type: str = GEMMA_RESAMPLE_TYPE,
    max_duration_s: float | None = None,
    truncate_to_max: bool = False,
) -> np.ndarray:
    """Load a WAV file as float32 in [-1, 1] at ``target_sample_rate``.

    The returned waveform is guaranteed to be inside [-1, 1]. Resampling can
    push the peak past full scale, so the range is enforced here rather than
    left to the caller; see :func:`constrain_to_full_scale`.

    Args:
        path: Path to a WAV file.
        target_sample_rate: Resample to this rate, or ``None`` to keep native.
        mono: Average channels down to a single channel.
        resample_type: Resampling algorithm. ``scipy`` is the Fourier method
            the Gemma 4 audio front-end was trained with; the librosa default
            is measurably worse for caption quality.
        max_duration_s: Upper bound on clip length.
        truncate_to_max: If False (default), exceeding the bound by more than
            ``AUDIO_DURATION_TOLERANCE_S`` raises. Clotho clips are 15-30 s,
            so a clip that is genuinely longer than that is a decoding
            problem rather than a long clip, and a silent cut would hide it.

    Returns:
        A 1-D float32 array.

    Raises:
        ValueError: If the clip is longer than ``max_duration_s`` by more
            than the tolerance and truncation was not requested, or if the
            waveform was not decoded correctly.
    """
    import soundfile as sf

    waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)

    if mono and waveform.shape[1] > 1:
        waveform = waveform.mean(axis=1, keepdims=True)
    elif mono:
        waveform = waveform[:, :1]
    audio = np.ascontiguousarray(waveform[:, 0], dtype=np.float32)

    if target_sample_rate is not None and sample_rate != target_sample_rate:
        audio = _resample(audio, sample_rate, target_sample_rate, resample_type)
        sample_rate = target_sample_rate

    if max_duration_s is not None:
        limit = int(round(max_duration_s * sample_rate))
        if len(audio) > limit:
            slack = int(round(AUDIO_DURATION_TOLERANCE_S * sample_rate))
            if len(audio) > limit + slack and not truncate_to_max:
                raise ValueError(
                    f"{path} is {len(audio) / sample_rate:.2f}s, above the "
                    f"{max_duration_s}s limit. Clotho clips are 15-30s, so this "
                    "indicates a decoding problem rather than a genuinely long clip."
                )
            if len(audio) <= limit + slack:
                # A released clip that the resampler pushed a sample or two
                # past the ceiling. The model truncates the waveform at
                # exactly this limit, so cutting it here changes nothing the
                # model would not have done itself.
                logger.warning(
                    "%s is %.6fs, a fraction past the %.1fs limit; it is cut "
                    "to the limit, which is where the model truncates it anyway.",
                    path,
                    len(audio) / sample_rate,
                    max_duration_s,
                )
            audio = audio[:limit]

    # Resampling can push the peak past full scale, so the range is enforced
    # here rather than left to the caller. See constrain_to_full_scale.
    audio = constrain_to_full_scale(audio, label=str(path))

    return np.ascontiguousarray(audio, dtype=np.float32)


def _resample(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int,
    resample_type: str = GEMMA_RESAMPLE_TYPE,
) -> np.ndarray:
    """Resample using the Fourier method the model front-end expects."""
    import librosa

    if resample_type not in {"scipy", "fft", "soxr_hq"}:
        raise ValueError(f"Unsupported resample_type: {resample_type!r}")
    resampled = librosa.resample(
        audio, orig_sr=orig_sr, target_sr=target_sr, res_type=resample_type
    )
    return np.ascontiguousarray(resampled, dtype=np.float32)


def constrain_to_full_scale(
    audio: np.ndarray,
    *,
    label: str | None = None,
) -> np.ndarray:
    """Bring a waveform back inside the range the model accepts.

    Resampling does not preserve the amplitude range of its input. A
    resampler reconstructs a bandlimited signal, and the reconstruction of a
    signal with a discontinuity rings: the Gibbs overshoot of an ideal sinc
    is about 9.6 percent of the size of the jump. A 16-bit PCM file is
    bounded by construction at 0.99997, but a full-scale transient in it
    comes out of the resampler at about 1.065, and a full-scale square wave
    at about 1.19.

    That is a property of the resampler, not of the recording, and every
    resampler this project allows does it. The waveform has to be brought
    back inside [-1, 1] before the model sees it, because the processor
    treats anything past full scale as out of range.

    The correction is a clip rather than a rescale. A rescale would move the
    level of the clip, and the level is part of what distinguishes one
    recording from another. A clip touches only the handful of samples that
    the ringing pushed out of range and leaves the rest of the waveform bit
    for bit unchanged.

    A peak beyond what a resampler can produce is not an artefact. It means
    the samples were never divided by 32768, and clipping that would hide a
    real decoding bug, so it is raised instead.

    Args:
        audio: The waveform to constrain.
        label: What to call the waveform in the log and in the error.

    Returns:
        A float32 waveform inside [-1, 1].

    Raises:
        ValueError: If the peak is beyond the overshoot limit, which means
            the waveform was not decoded correctly.
    """
    if audio.size == 0:
        return audio
    peak = float(np.abs(audio).max())
    if peak <= 1.0:
        return audio
    if peak > AUDIO_OVERSHOOT_LIMIT:
        raise ValueError(
            f"{label or 'The waveform'} has a peak of {peak:.3f}, past the "
            f"{AUDIO_OVERSHOOT_LIMIT} that resampling can explain. The samples "
            "were probably never divided by 32768."
        )
    logger.warning(
        "Clipping %s back to full scale: the resampler pushed the peak to %.4f.",
        label or "a waveform",
        peak,
    )
    return np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)


def resample_for_gemma(audio: np.ndarray, orig_sr: int = CLOTHO_SAMPLE_RATE) -> np.ndarray:
    """Convert a waveform to exactly what the Gemma 4 processor expects.

    Use this when audio has already been decoded outside this module, for
    example inside a data loader collate function.
    """
    if orig_sr == GEMMA_EXPECTED_SAMPLE_RATE:
        converted = np.ascontiguousarray(audio, dtype=np.float32)
    else:
        converted = _resample(
            audio, orig_sr, GEMMA_EXPECTED_SAMPLE_RATE, GEMMA_RESAMPLE_TYPE
        )
    return constrain_to_full_scale(converted)


def waveform_stats(audio: np.ndarray, sample_rate: int) -> AudioStats:
    """Summarise a waveform for a preprocessing audit."""
    if audio.size == 0:
        return AudioStats(0.0, sample_rate, 1, 0, 0.0, 0.0, 1.0, 0.0)
    absolute = np.abs(audio)
    # Below -60 dBFS, matching the threshold the Clotho authors used.
    silence_threshold = 10 ** (-60.0 / 20.0)
    return AudioStats(
        duration_s=len(audio) / sample_rate,
        sample_rate=sample_rate,
        channels=1,
        n_samples=int(audio.size),
        peak=float(absolute.max()),
        rms=float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))),
        silence_fraction=float(np.mean(absolute < silence_threshold)),
        clipped_fraction=float(np.mean(absolute >= 0.999)),
    )


def assert_gemma_compatible(audio: np.ndarray, sample_rate: int) -> None:
    """Fail fast if a waveform would be silently mis-encoded by the model.

    The Gemma 4 front-end assumes 16 kHz mono float32 in [-1, 1]. Violating
    the sample rate or amplitude range does not raise inside the model; it
    just produces worse captions, so the check belongs here.
    """
    if sample_rate != GEMMA_EXPECTED_SAMPLE_RATE:
        raise ValueError(
            f"Sample rate is {sample_rate} Hz but Gemma 4 E2B expects "
            f"{GEMMA_EXPECTED_SAMPLE_RATE} Hz. Resample first."
        )
    if audio.ndim != 1:
        raise ValueError(f"Expected a 1-D mono waveform, got shape {audio.shape}.")
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak > 1.0 + 1e-4:
        raise ValueError(f"Waveform peak is {peak:.3f}; expected values in [-1, 1].")
    duration = audio.size / sample_rate
    if duration > CLOTHO_MAX_DURATION_S + AUDIO_DURATION_TOLERANCE_S:
        raise ValueError(
            f"Clip is {duration:.2f}s; Gemma 4 E2B is trained for at most "
            f"{CLOTHO_MAX_DURATION_S}s."
        )


def summarize_split_audio(audio_dir: Path, limit: int | None = 200) -> dict[str, float]:
    """Aggregate waveform statistics over a directory of WAV files.

    Used as a sanity check that decoding and resampling behaved: durations
    should sit inside the documented 15-30 s band and peaks should be well
    inside full scale.

    ``n_files_at_full_scale`` counts the files that reach full scale, which
    is where the resampler's overshoot shows up once the waveform has been
    clipped back into range.
    """
    paths = sorted(Path(audio_dir).glob("*.wav"))
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No WAV files found in {audio_dir}")

    stats = [waveform_stats(load_audio(p), GEMMA_EXPECTED_SAMPLE_RATE) for p in paths]
    return {
        "n_files": len(stats),
        "duration_min_s": min(s.duration_s for s in stats),
        "duration_mean_s": float(np.mean([s.duration_s for s in stats])),
        "duration_max_s": max(s.duration_s for s in stats),
        "peak_max": max(s.peak for s in stats),
        "rms_mean": float(np.mean([s.rms for s in stats])),
        "silence_fraction_mean": float(np.mean([s.silence_fraction for s in stats])),
        "clipped_fraction_max": max(s.clipped_fraction for s in stats),
        "n_files_at_full_scale": sum(1 for s in stats if s.clipped_fraction > 0.0),
    }
