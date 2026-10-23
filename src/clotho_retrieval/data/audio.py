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
    AUDIO_DECODE_CEILING,
    AUDIO_DURATION_TOLERANCE_S,
    AUDIO_FULL_SCALE,
    CLOTHO_MAX_DURATION_S,
    CLOTHO_SAMPLE_RATE,
    GEMMA_EXPECTED_SAMPLE_RATE,
    GEMMA_RESAMPLE_TYPE,
    INTEGER_AUDIO_SUBTYPES,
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

    The returned waveform is guaranteed to be inside [-1, 1]. Two different
    things can push a waveform past that range and they are handled
    separately, because only one of them is a fault:

    * the file itself. It is checked before anything else touches it, with
      :func:`assert_decoded_in_range`, and a file that cannot have decoded
      correctly is raised rather than repaired.
    * the resampler. Its reconstruction rings, so the resampled peak of a
      waveform that never left [-1, 1] can be well past it. That is a
      property of the resampler, so it is clipped and logged; see
      :func:`constrain_to_full_scale`.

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

    # The file is checked while it is still exactly what was on disk. A peak
    # above full scale here is the file's own doing, and the subtype says
    # whether that is possible: an integer file cannot decode past full
    # scale, so it means the decode is broken.
    assert_decoded_in_range(audio, label=str(path), subtype=_read_subtype(path))
    audio = constrain_to_full_scale(audio, label=str(path), cause="recording")

    if target_sample_rate is not None and sample_rate != target_sample_rate:
        audio = _resample(audio, sample_rate, target_sample_rate, resample_type)
        sample_rate = target_sample_rate
        # The reconstruction rings at every discontinuity, so the peak of the
        # resampled waveform can be well past full scale even though the file
        # never was. That is the resampler's doing and it is clipped.
        audio = constrain_to_full_scale(audio, label=str(path), cause="resampler")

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

    return np.ascontiguousarray(audio, dtype=np.float32)


def _read_subtype(path: Path | str) -> str | None:
    """The sample subtype of a file, or None if the header cannot be read.

    The subtype is what tells a bounded file from an unbounded one, so it is
    worth a second header read. A file whose header cannot be read is
    reported by the decode itself, a moment later and with a better message.
    """
    import soundfile as sf

    try:
        return sf.info(str(path)).subtype
    except (RuntimeError, OSError, ValueError):
        return None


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


def assert_decoded_in_range(
    audio: np.ndarray,
    *,
    label: str | None = None,
    subtype: str | None = None,
) -> None:
    """Raise if a decoded waveform is not something a released file can be.

    The check belongs on the *decoded* file, before any resampling, because
    that is the only point where the file's own content can be told apart
    from the artefacts of processing it.

    A file with an integer subtype cannot decode past full scale. soundfile
    divides an integer sample by its scale factor, so the largest value a
    16-bit file can produce is 32767/32768. A peak above 1.0 in one of them
    means the samples were never scaled, which is a broken decode, and it is
    raised rather than clipped because clipping it would hide the fault.

    A floating-point file has no such guarantee. It may hold a recording
    that was mastered above full scale, which is clipped, or it may hold raw
    integers that were never scaled, which is a broken decode. The two are
    separated by ``AUDIO_DECODE_CEILING``, which sits above any recording
    and at or below the smallest peak either classic bug produces: samples
    that were never divided by 32768 decode to 32767, and samples divided
    by 2**14 rather than 2**15 decode to exactly 2.0.

    Args:
        audio: The decoded waveform.
        label: What to call the waveform in the error.
        subtype: The soundfile subtype the waveform was decoded from, if it
            is known. ``None`` means only the numeric ceiling applies.

    Raises:
        ValueError: If the waveform could not have come out of a released
            file.
    """
    if audio.size == 0:
        return
    peak = float(np.abs(audio).max())
    if peak <= AUDIO_FULL_SCALE:
        return
    name = label or "The waveform"
    if subtype in INTEGER_AUDIO_SUBTYPES:
        raise ValueError(
            f"{name} decoded to a peak of {peak:.3f}, but a {subtype} file "
            "cannot exceed full scale: its samples were never divided by "
            "their scale factor."
        )
    if peak >= AUDIO_DECODE_CEILING:
        raise ValueError(
            f"{name} has a peak of {peak:.3f}, past the {AUDIO_DECODE_CEILING} "
            "a released recording can reach. The samples were probably never "
            "divided by 32768."
        )


def constrain_to_full_scale(
    audio: np.ndarray,
    *,
    label: str | None = None,
    cause: str = "resampler",
) -> np.ndarray:
    """Bring a waveform back inside the range the model accepts.

    Resampling does not preserve the amplitude range of its input. A
    resampler reconstructs a bandlimited signal, and the reconstruction of a
    signal with a discontinuity rings: the Gibbs overshoot of an ideal sinc
    is about 9.6 percent of the size of the jump. A 16-bit PCM file is
    bounded by construction at 0.99997, but the peak of the file says
    nothing about the peak of the resampled waveform. Measured on the
    released Clotho audio, a clip whose peak is exactly 1.0 comes out of
    the 44.1 kHz to 16 kHz conversion at 1.368, and a synthetic full-scale
    white signal reaches 1.763.

    That is a property of the resampler, not of the recording, and every
    resampler this project allows does it. The waveform has to be brought
    back inside [-1, 1] before the model sees it, because the processor
    treats anything past full scale as out of range.

    The correction is a clip rather than a rescale. A rescale would move the
    level of the clip, and the level is part of what distinguishes one
    recording from another. A clip touches only the handful of samples that
    the ringing pushed out of range and leaves the rest of the waveform bit
    for bit unchanged.

    Nothing is raised here. A resampled waveform is the resampler's doing,
    so the peak of one cannot be used to diagnose the file it came from;
    the file is checked by :func:`assert_decoded_in_range` instead, before
    it is resampled.

    Args:
        audio: The waveform to constrain.
        label: What to call the waveform in the log.
        cause: What pushed the waveform past full scale. ``"resampler"``
            for the ringing of a bandlimited reconstruction, and
            ``"recording"`` for a file that was mastered above full scale.

    Returns:
        A float32 waveform inside [-1, 1].
    """
    if audio.size == 0:
        return audio
    peak = float(np.abs(audio).max())
    if peak <= AUDIO_FULL_SCALE:
        return audio
    if cause == "recording":
        logger.warning(
            "Clipping %s back to full scale: the recording itself peaks at %.4f.",
            label or "a waveform",
            peak,
        )
    else:
        logger.warning(
            "Clipping %s back to full scale: the resampler pushed the peak to %.4f.",
            label or "a waveform",
            peak,
        )
    return np.ascontiguousarray(
        np.clip(audio, -AUDIO_FULL_SCALE, AUDIO_FULL_SCALE), dtype=np.float32
    )


def resample_for_gemma(audio: np.ndarray, orig_sr: int = CLOTHO_SAMPLE_RATE) -> np.ndarray:
    """Convert a waveform to exactly what the Gemma 4 processor expects.

    Use this when audio has already been decoded outside this module, for
    example inside a data loader collate function.
    """
    assert_decoded_in_range(audio)
    if orig_sr == GEMMA_EXPECTED_SAMPLE_RATE:
        converted = np.ascontiguousarray(audio, dtype=np.float32)
    else:
        converted = _resample(
            audio, orig_sr, GEMMA_EXPECTED_SAMPLE_RATE, GEMMA_RESAMPLE_TYPE
        )
    return constrain_to_full_scale(converted, cause="resampler")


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
