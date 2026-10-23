"""Tests for audio decoding and the Gemma 4 input contract.

The Gemma 4 audio front-end does not raise when it is handed the wrong
sample rate or the wrong amplitude range; it just produces worse captions.
Every check below therefore guards a failure that is silent inside the model.
"""

from __future__ import annotations

import numpy as np
import pytest

from clotho_retrieval.constants import (
    AUDIO_DURATION_TOLERANCE_S,
    CLOTHO_MAX_DURATION_S,
    CLOTHO_SAMPLE_RATE,
    GEMMA_EXPECTED_SAMPLE_RATE,
)
from clotho_retrieval.data.audio import (
    assert_gemma_compatible,
    load_audio,
    resample_for_gemma,
    waveform_stats,
)


def _write_wav(path, audio: np.ndarray, sample_rate: int) -> None:
    import soundfile as sf

    sf.write(path, audio, sample_rate, subtype="FLOAT")


def test_resampling_produces_the_expected_sample_rate(tmp_path) -> None:
    """44.1 kHz source audio becomes a 16 kHz mono float32 waveform."""
    seconds = 2.0
    t = np.arange(int(seconds * CLOTHO_SAMPLE_RATE)) / CLOTHO_SAMPLE_RATE
    source = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    path = tmp_path / "clip.wav"
    _write_wav(path, source, CLOTHO_SAMPLE_RATE)

    loaded = load_audio(path)

    assert loaded.dtype == np.float32
    assert loaded.ndim == 1
    # 2 s at 16 kHz, within one sample of rounding.
    assert abs(loaded.size - int(seconds * GEMMA_EXPECTED_SAMPLE_RATE)) <= 1


def test_resampling_preserves_the_tone(tmp_path) -> None:
    """A converted 220 Hz tone is still a 220 Hz tone at 16 kHz."""
    seconds = 2.0
    t = np.arange(int(seconds * CLOTHO_SAMPLE_RATE)) / CLOTHO_SAMPLE_RATE
    source = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    path = tmp_path / "tone.wav"
    _write_wav(path, source, CLOTHO_SAMPLE_RATE)

    converted = load_audio(path)

    converted_t = np.arange(converted.size) / GEMMA_EXPECTED_SAMPLE_RATE
    spectrum = np.abs(np.fft.rfft(converted * np.hanning(converted.size)))
    frequencies = np.fft.rfftfreq(converted.size, d=1.0 / GEMMA_EXPECTED_SAMPLE_RATE)
    assert frequencies[int(np.argmax(spectrum))] == pytest.approx(220, abs=2.0)
    # The converted tone should still correlate with the analytic original.
    expected = np.sin(2 * np.pi * 220 * converted_t)
    correlation = float(np.corrcoef(converted, expected)[0, 1])
    assert correlation > 0.95
    assert converted_t.size == converted.size


def test_stereo_is_folded_to_mono(tmp_path) -> None:
    """Clotho is mono, but a stereo input must not reach the model as 2-D."""
    seconds = 1.0
    t = np.arange(int(seconds * GEMMA_EXPECTED_SAMPLE_RATE)) / GEMMA_EXPECTED_SAMPLE_RATE
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.zeros_like(t)], axis=1).astype(np.float32)
    path = tmp_path / "stereo.wav"
    _write_wav(path, stereo, GEMMA_EXPECTED_SAMPLE_RATE)

    loaded = load_audio(path, target_sample_rate=None)

    assert loaded.ndim == 1


def test_overlong_clip_raises_unless_truncation_is_requested(tmp_path) -> None:
    """Silently cutting audio at 30 s would caption only the first part."""
    seconds = CLOTHO_MAX_DURATION_S + 5.0
    n = int(seconds * GEMMA_EXPECTED_SAMPLE_RATE)
    path = tmp_path / "long.wav"
    _write_wav(path, np.zeros(n, dtype=np.float32), GEMMA_EXPECTED_SAMPLE_RATE)

    with pytest.raises(ValueError, match="decoding problem"):
        load_audio(path, max_duration_s=CLOTHO_MAX_DURATION_S)

    truncated = load_audio(
        path, max_duration_s=CLOTHO_MAX_DURATION_S, truncate_to_max=True
    )
    assert truncated.size <= int(CLOTHO_MAX_DURATION_S * GEMMA_EXPECTED_SAMPLE_RATE) + 1


def test_a_clip_a_fraction_over_the_limit_is_cut_rather_than_rejected(tmp_path) -> None:
    """A released clip must not be rejected over one sample.

    The limit is applied to the sample count after resampling, and a
    resampler does not return exactly the number of samples the ratio
    implies. A released clip of 30.00002 s at 44.1 kHz becomes 480,001
    samples at 16 kHz, one past the limit, and the message that came out of
    that read "is 30.00s, above the 30.0s limit" because the duration is
    rounded to two decimals.

    The model truncates the waveform at exactly 480,000 samples anyway, so
    rejecting the clip would fail a thousand-clip run over one sample.
    """
    n_source = 1_323_001  # 30.0000227 s at 44.1 kHz.
    path = tmp_path / "one_sample_over.wav"
    _write_wav(path, np.zeros(n_source, dtype=np.float32), CLOTHO_SAMPLE_RATE)

    loaded = load_audio(path, max_duration_s=CLOTHO_MAX_DURATION_S)

    limit = int(round(CLOTHO_MAX_DURATION_S * GEMMA_EXPECTED_SAMPLE_RATE))
    assert loaded.size == limit
    # The cut waveform is still accepted by the front-end contract.
    assert_gemma_compatible(loaded, GEMMA_EXPECTED_SAMPLE_RATE)


def test_a_clip_far_over_the_limit_is_still_rejected(tmp_path) -> None:
    """The tolerance must not become a way to accept a broken file.

    A clip that is well past the ceiling is a decoding problem, and the
    tolerance is a rounding allowance rather than a licence to cut
    arbitrarily.
    """
    seconds = CLOTHO_MAX_DURATION_S + AUDIO_DURATION_TOLERANCE_S + 1.0
    n = int(seconds * GEMMA_EXPECTED_SAMPLE_RATE)
    path = tmp_path / "far_too_long.wav"
    _write_wav(path, np.zeros(n, dtype=np.float32), GEMMA_EXPECTED_SAMPLE_RATE)

    with pytest.raises(ValueError, match="decoding problem"):
        load_audio(path, max_duration_s=CLOTHO_MAX_DURATION_S)


def test_resample_for_gemma_is_idempotent(sample_rate: int, synthetic_audio) -> None:
    """Feeding already-converted audio through again must not resample it."""
    once = resample_for_gemma(synthetic_audio, orig_sr=sample_rate)
    twice = resample_for_gemma(once, orig_sr=sample_rate)
    assert once.shape == twice.shape
    assert np.array_equal(once, twice)


def test_resample_for_gemma_converts_native_rate(synthetic_audio) -> None:
    """An array arriving at the native 44.1 kHz rate is converted."""
    seconds = synthetic_audio.size / GEMMA_EXPECTED_SAMPLE_RATE
    at_native = np.interp(
        np.linspace(0, synthetic_audio.size - 1, int(seconds * CLOTHO_SAMPLE_RATE)),
        np.arange(synthetic_audio.size),
        synthetic_audio,
    ).astype(np.float32)

    converted = resample_for_gemma(at_native, orig_sr=CLOTHO_SAMPLE_RATE)

    assert abs(converted.size - synthetic_audio.size) <= 1


def test_waveform_stats_reports_duration_and_peak(synthetic_audio, sample_rate) -> None:
    stats = waveform_stats(synthetic_audio, sample_rate)
    assert stats.duration_s == pytest.approx(3.0, rel=1e-3)
    assert stats.channels == 1
    assert stats.n_samples == synthetic_audio.size
    # 0.5 amplitude tone plus noise, so the peak sits a little above 0.5.
    assert 0.5 < stats.peak <= 0.8
    assert stats.rms > 0.0
    assert stats.clipped_fraction == 0.0


def test_waveform_stats_handles_empty_input(sample_rate) -> None:
    stats = waveform_stats(np.zeros(0, dtype=np.float32), sample_rate)
    assert stats.n_samples == 0
    assert stats.duration_s == 0.0
    assert stats.peak == 0.0


def test_waveform_stats_flags_clipped_audio(sample_rate) -> None:
    hot = np.ones(sample_rate, dtype=np.float32)
    stats = waveform_stats(hot, sample_rate)
    assert stats.clipped_fraction > 0.99


def test_assert_gemma_compatible_accepts_a_valid_clip(synthetic_audio, sample_rate) -> None:
    assert_gemma_compatible(synthetic_audio, sample_rate)


def test_assert_gemma_compatible_rejects_wrong_sample_rate(synthetic_audio) -> None:
    with pytest.raises(ValueError, match="16000 Hz"):
        assert_gemma_compatible(synthetic_audio, CLOTHO_SAMPLE_RATE)


def test_assert_gemma_compatible_rejects_stereo(sample_rate) -> None:
    stereo = np.zeros((2, sample_rate), dtype=np.float32)
    with pytest.raises(ValueError, match="mono"):
        assert_gemma_compatible(stereo, sample_rate)


def test_assert_gemma_compatible_rejects_hot_signal(sample_rate) -> None:
    """Float WAVs can exceed 1.0; the processor would clip or mis-encode them."""
    hot = (np.ones(sample_rate, dtype=np.float32) * 2.0)
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        assert_gemma_compatible(hot, sample_rate)


def test_assert_gemma_compatible_rejects_overlong_clip(sample_rate) -> None:
    n = int((CLOTHO_MAX_DURATION_S + 1.0) * sample_rate)
    with pytest.raises(ValueError, match="at most"):
        assert_gemma_compatible(np.zeros(n, dtype=np.float32), sample_rate)


def test_assert_gemma_compatible_accepts_a_clip_within_the_tolerance(sample_rate) -> None:
    """The contract check and the loader have to agree about the ceiling.

    The loader cuts a clip that is a fraction over the limit, and the check
    runs on what the loader returns. If the check were stricter than the
    loader, a clip the loader accepted would still be rejected a moment
    later, and the two would be blaming each other.
    """
    n = int((CLOTHO_MAX_DURATION_S + AUDIO_DURATION_TOLERANCE_S / 2) * sample_rate)
    assert_gemma_compatible(np.zeros(n, dtype=np.float32), sample_rate)
