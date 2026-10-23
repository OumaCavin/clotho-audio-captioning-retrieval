"""Tests for the amplitude range the Gemma 4 front-end requires.

The pipeline once failed with ``ValueError: Waveform peak is 1.101; expected
values in [-1, 1]`` on a perfectly ordinary Clotho clip, and later with
``has a peak of 1.368, past the 1.25 that resampling can explain`` on
``driveaway.wav``. The cause was not a damaged file and not a bug in the model
wrapper: a resampler reconstructs a bandlimited signal, and the reconstruction
of a signal with a discontinuity rings. That ringing is Gibbs overshoot, and
its height is proportional to the size of the jump rather than to the peak of
the clip.

The file cannot be responsible. A 16-bit PCM sample is an integer in
[-32768, 32767] and soundfile divides it by 32768, so a file decodes to at
most 0.99997. Every peak above 1.0 that appears after resampling came from
the resampler.

The overshoot is also larger than a textbook figure suggests, and the ceiling
the code used to carry was below what the released material produces. The
released clip ``driveaway.wav`` peaks at exactly 1.0 and comes out of the
44.1 kHz to 16 kHz conversion at 1.368, and a synthetic full-scale white
signal reaches 1.763. So no ceiling on the *resampled* peak can tell a
resampling artefact from a decoding bug: the two overlap.

The ceiling therefore moved to where the file can still be judged on its own,
before anything has been done to it. An integer subtype cannot decode past
full scale, so a peak above 1.0 in one of them means the decode is broken and
is raised. A floating-point file may legitimately hold a recording mastered
above full scale, so it is clipped and reported, and only a peak no recording
can reach is raised.

These tests therefore pin down four separate things:

* the premise, that a 16-bit file never exceeds full scale;
* the mechanism, that the resampler does push such a file past it, by more
  than the ceiling the code used to carry;
* the fix, that :func:`load_audio` hands the model a waveform inside the range
  whatever the resampler does to it;
* the guard, that a genuinely broken decode is still raised rather than
  quietly clipped.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from clotho_retrieval.constants import (
    AUDIO_DECODE_CEILING,
    AUDIO_FULL_SCALE,
    CLOTHO_SAMPLE_RATE,
    GEMMA_EXPECTED_SAMPLE_RATE,
)
from clotho_retrieval.data.audio import (
    assert_decoded_in_range,
    assert_gemma_compatible,
    constrain_to_full_scale,
    load_audio,
    resample_for_gemma,
    summarize_split_audio,
)

#: The largest value a 16-bit PCM sample can hold, once soundfile has
#: divided it by 32768.
PCM16_FULL_SCALE = 32767.0 / 32768.0

#: The resamplers :func:`clotho_retrieval.data.audio._resample` accepts.
RESAMPLERS = ("scipy", "fft", "soxr_hq")

#: The ceiling the code used to carry, which the released material exceeds.
#: It is kept here as the thing the tests have to prove was wrong.
OLD_OVERSHOOT_LIMIT = 1.25


def _square_wave(seconds: float = 2.0, freq: float = 220.0) -> np.ndarray:
    """A full-scale square wave: the largest jump a signal can contain."""
    t = np.arange(int(seconds * CLOTHO_SAMPLE_RATE)) / CLOTHO_SAMPLE_RATE
    return np.sign(np.sin(2 * np.pi * freq * t)) * PCM16_FULL_SCALE


def _white_signal(seconds: float = 2.0, seed: int = 20261023) -> np.ndarray:
    """A full-scale signal with energy right up to the old Nyquist rate.

    This is the shape that reaches furthest past full scale when it is
    resampled, because the reconstruction filter has to fight content that
    sits in the band it is removing.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * CLOTHO_SAMPLE_RATE)
    return rng.choice([-PCM16_FULL_SCALE, PCM16_FULL_SCALE], size=n)


def _transient(seconds: float = 3.0) -> np.ndarray:
    """A full-scale click whose decay is a smooth envelope.

    The ringing of this signal is a single overshoot on one sample, which
    makes it useful for telling a clip apart from a rescale.
    """
    n = int(seconds * CLOTHO_SAMPLE_RATE)
    signal = np.zeros(n)
    hit = int(0.5 * CLOTHO_SAMPLE_RATE)
    signal[hit] = PCM16_FULL_SCALE
    for i in range(1, 4000):
        signal[hit + i] = PCM16_FULL_SCALE * np.exp(-i / 200.0)
    return signal


def _write_pcm16(path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    import soundfile as sf

    sf.write(path, audio.astype(np.float64), sample_rate, subtype="PCM_16")
    return path


def _resampled_peak(path: Path, resample_type: str = "scipy") -> float:
    """The peak a file reaches after the conversion the pipeline performs."""
    import librosa
    import soundfile as sf

    raw, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    resampled = librosa.resample(
        raw[:, 0],
        orig_sr=sample_rate,
        target_sr=GEMMA_EXPECTED_SAMPLE_RATE,
        res_type=resample_type,
    )
    return float(np.abs(resampled).max())


# ---------------------------------------------------------------------------
# The premise
# ---------------------------------------------------------------------------


def test_a_16_bit_file_cannot_exceed_full_scale(tmp_path) -> None:
    """The source of the overshoot must be the resampler, not the file.

    soundfile divides an integer sample by 32768, so the largest value a
    16-bit file can produce is 32767/32768. Nothing in the file can be out of
    range before a resampler touches it.
    """
    import soundfile as sf

    path = _write_pcm16(tmp_path / "square.wav", _square_wave(), CLOTHO_SAMPLE_RATE)
    decoded, _ = sf.read(str(path), dtype="float32", always_2d=True)

    assert float(np.abs(decoded).max()) <= 1.0
    assert float(np.abs(decoded).max()) == pytest.approx(PCM16_FULL_SCALE, abs=1e-6)


def test_the_decoder_does_not_inflate_the_peak(tmp_path) -> None:
    """Reading a file must not push it over full scale either."""
    path = _write_pcm16(tmp_path / "square.wav", _square_wave(), CLOTHO_SAMPLE_RATE)

    loaded = load_audio(path, target_sample_rate=None)

    assert float(np.abs(loaded).max()) <= 1.0


# ---------------------------------------------------------------------------
# The mechanism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("resample_type", RESAMPLERS)
def test_resampling_pushes_a_full_scale_signal_past_full_scale(
    tmp_path, resample_type: str
) -> None:
    """The resampler rings at a discontinuity and overshoots full scale.

    This is the step that produced the 1.101 peak that stopped the pipeline.
    It is a property of bandlimited interpolation, so it is reproduced here
    for every resampler the project allows rather than for one, which is also
    why changing the resampler would not have been a fix.
    """
    path = _write_pcm16(tmp_path / "square.wav", _square_wave(), CLOTHO_SAMPLE_RATE)

    peak = _resampled_peak(path, resample_type)

    # The overshoot is real, and it is large.
    assert peak > 1.05

    # And the loader still hands the model something inside the range.
    loaded = load_audio(path, resample_type=resample_type)
    assert float(np.abs(loaded).max()) <= 1.0


def test_the_overshoot_is_larger_for_a_bigger_jump(tmp_path) -> None:
    """Overshoot tracks the size of the discontinuity, not the clip's level.

    A smooth click rings for one sample, a square wave rings to nearly 1.2.
    A single global scale factor cannot explain both, which is what rules out
    "the resampler simply applies a gain".
    """
    square_path = _write_pcm16(
        tmp_path / "square.wav", _square_wave(), CLOTHO_SAMPLE_RATE
    )
    transient_path = _write_pcm16(
        tmp_path / "transient.wav", _transient(), CLOTHO_SAMPLE_RATE
    )

    peaks = [_resampled_peak(square_path), _resampled_peak(transient_path)]

    assert peaks[0] > peaks[1] > 1.0


def test_the_overshoot_can_exceed_the_ceiling_the_code_used_to_carry(tmp_path) -> None:
    """The old limit of 1.25 was below what the resampler produces.

    The released clip ``driveaway.wav`` peaks at exactly 1.0 and comes out of
    the conversion at 1.368, so a ceiling of 1.25 on the resampled peak
    rejected legitimate material. This is the same failure with a shape that
    can be written down: a full-scale signal with energy across the whole
    band reaches further still.
    """
    path = _write_pcm16(tmp_path / "white.wav", _white_signal(), CLOTHO_SAMPLE_RATE)

    peak = _resampled_peak(path)

    assert peak > OLD_OVERSHOOT_LIMIT, (
        "the resampler overshoots past the old ceiling, which is why the "
        "ceiling has to move to the file rather than to the resampled signal"
    )
    assert peak > 1.5


# ---------------------------------------------------------------------------
# The fix
# ---------------------------------------------------------------------------


def test_load_audio_returns_a_waveform_inside_the_model_range(tmp_path) -> None:
    """The contract the model relies on: the peak never exceeds 1.0."""
    path = _write_pcm16(tmp_path / "square.wav", _square_wave(), CLOTHO_SAMPLE_RATE)

    loaded = load_audio(path)

    assert float(np.abs(loaded).max()) <= 1.0
    assert loaded.dtype == np.float32
    assert loaded.ndim == 1


def test_an_overshoot_past_the_old_ceiling_is_clipped_rather_than_raised(tmp_path) -> None:
    """The failure of job 57928, reproduced end to end.

    The pipeline used to raise on a resampled peak above 1.25. A clip whose
    file peaks at exactly 1.0 can come out of the conversion at 1.368, so
    that raise stopped a run over a perfectly good recording. The waveform
    the model receives has to be inside the range, and the run has to
    continue.
    """
    path = _write_pcm16(tmp_path / "white.wav", _white_signal(), CLOTHO_SAMPLE_RATE)

    loaded = load_audio(path)

    assert float(np.abs(loaded).max()) <= AUDIO_FULL_SCALE
    assert_gemma_compatible(loaded, GEMMA_EXPECTED_SAMPLE_RATE)


def test_a_pathological_clip_passes_the_model_contract(tmp_path) -> None:
    """The exact failure of the pipeline, reproduced end to end.

    Job 57912 loaded a normal Clotho clip, resampled it, and got
    ``Waveform peak is 1.101``. The two steps that used to disagree are the
    loader and the contract check, so they are exercised together here.
    """
    path = _write_pcm16(tmp_path / "square.wav", _square_wave(), CLOTHO_SAMPLE_RATE)

    loaded = load_audio(path)

    # This call raised ValueError before the fix.
    assert_gemma_compatible(loaded, GEMMA_EXPECTED_SAMPLE_RATE)


def test_a_waveform_inside_the_range_is_left_untouched() -> None:
    """The correction must not touch audio that was already valid.

    Every ordinary Clotho clip is already inside the range, so a correction
    that altered it would be changing the recordings for no reason.
    """
    rng = np.random.default_rng(5)
    t = np.arange(16000) / 16000.0
    audio = (0.4 * np.sin(2 * np.pi * 300 * t) + 0.02 * rng.standard_normal(16000)).astype(
        np.float32
    )

    constrained = constrain_to_full_scale(audio)

    assert np.array_equal(constrained, audio)
    assert constrained.dtype == np.float32


def test_resample_for_gemma_constrains_the_range() -> None:
    """The helper used by data loaders gets the same guarantee."""
    hot = (np.ones(16000, dtype=np.float32) * 1.05)

    constrained = resample_for_gemma(hot, orig_sr=GEMMA_EXPECTED_SAMPLE_RATE)

    assert float(np.abs(constrained).max()) <= 1.0


def test_resample_for_gemma_constrains_after_resampling() -> None:
    """A waveform that overshoots only after the rate conversion is caught."""
    overshooting = (np.ones(44100, dtype=np.float32) * 1.05)

    constrained = resample_for_gemma(overshooting, orig_sr=CLOTHO_SAMPLE_RATE)

    assert float(np.abs(constrained).max()) <= 1.0


def test_clipping_is_reported(tmp_path, caplog) -> None:
    """A clipped clip is visible in the log, not silently rewritten.

    Silent clipping would turn a resampling artefact into an invisible change
    to the recording, and the audit of a run would show a clean waveform.
    """
    path = _write_pcm16(tmp_path / "square.wav", _square_wave(), CLOTHO_SAMPLE_RATE)

    with caplog.at_level(logging.WARNING, logger="clotho_retrieval.data.audio"):
        load_audio(path)

    messages = [record.getMessage() for record in caplog.records]
    assert any("full scale" in message for message in messages)
    assert any("square.wav" in message for message in messages)


def test_the_log_names_the_resampler_as_the_cause(tmp_path, caplog) -> None:
    """A resampling artefact and a loud recording are not the same thing.

    Both are clipped, but they are different facts about the clip, and an
    audit that cannot tell them apart cannot tell a normal run from one
    where the source material was hot.
    """
    path = _write_pcm16(tmp_path / "white.wav", _white_signal(), CLOTHO_SAMPLE_RATE)

    with caplog.at_level(logging.WARNING, logger="clotho_retrieval.data.audio"):
        load_audio(path)

    messages = [record.getMessage() for record in caplog.records]
    assert any("the resampler pushed the peak" in message for message in messages)
    assert not any("the recording itself peaks" in message for message in messages)


def test_the_correction_clips_rather_than_rescales(tmp_path) -> None:
    """Clipping preserves the level; rescaling would change every sample.

    The two are easy to confuse and they are not equivalent. A rescale
    multiplies the whole waveform by 0.94 to make room for the overshoot,
    which changes the loudness of the recording. A clip touches only the
    handful of samples that the ringing pushed out of range.
    """
    path = _write_pcm16(tmp_path / "transient.wav", _transient(), CLOTHO_SAMPLE_RATE)
    import librosa
    import soundfile as sf

    raw, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    resampled = librosa.resample(
        raw[:, 0], orig_sr=sample_rate, target_sr=GEMMA_EXPECTED_SAMPLE_RATE
    )
    assert float(np.abs(resampled).max()) > 1.0

    constrained = constrain_to_full_scale(resampled)

    # A clip leaves the samples that were already in range bit for bit
    # identical; a rescale cannot do that.
    in_range = np.abs(resampled) <= 1.0
    assert np.array_equal(constrained[in_range], resampled[in_range])

    # And it changes only the samples that were out of range.
    changed = int((constrained != resampled).sum())
    assert changed == int((np.abs(resampled) > 1.0).sum())
    assert changed < resampled.size // 100

    # The peak lands exactly on full scale either way, so the peak alone
    # cannot tell the two apart; the RMS can.
    def rms(waveform: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))

    rescale = resampled / np.abs(resampled).max()
    assert abs(rms(constrained) - rms(resampled)) / rms(resampled) < 0.01
    assert abs(rms(rescale) - rms(resampled)) / rms(resampled) > 0.01


# ---------------------------------------------------------------------------
# The guard, and the bug it must not hide
# ---------------------------------------------------------------------------


def test_a_peak_no_recording_can_reach_is_raised(tmp_path) -> None:
    """A genuinely broken file must fail loudly rather than be clipped.

    Clipping a peak of 32767 would hide a file whose samples were never
    divided by 32768, and the model would caption the result as if it were
    a recording.
    """
    import soundfile as sf

    path = tmp_path / "broken.wav"
    sf.write(path, np.ones(16000, dtype=np.float32) * 32767.0, 16000, subtype="FLOAT")

    with pytest.raises(ValueError, match="32768"):
        load_audio(path, target_sample_rate=None)


def test_an_integer_file_that_decoded_past_full_scale_is_raised() -> None:
    """The structural guard: an integer file cannot exceed full scale.

    This is the check that does not depend on a guessed number. soundfile
    divides an integer sample by its scale factor, so a peak above 1.0 in a
    16-bit file means the decode is broken whatever the ceiling is.
    """
    waveform = np.ones(16000, dtype=np.float32) * 32767.0

    with pytest.raises(ValueError, match="PCM_16"):
        assert_decoded_in_range(waveform, label="broken.wav", subtype="PCM_16")


def test_a_float_file_above_full_scale_is_clipped_and_reported(tmp_path, caplog) -> None:
    """A recording mastered above full scale is clipped, not raised.

    A floating-point file has no guarantee attached to it, so a peak above
    full scale in one may be a hot master rather than a broken decode. It
    is clipped, and the log says that the recording is the cause.
    """
    import soundfile as sf

    path = tmp_path / "hot.wav"
    sf.write(path, np.ones(16000, dtype=np.float32) * 1.4, 16000, subtype="FLOAT")

    with caplog.at_level(logging.WARNING, logger="clotho_retrieval.data.audio"):
        loaded = load_audio(path, target_sample_rate=None)

    assert float(np.abs(loaded).max()) <= AUDIO_FULL_SCALE
    messages = [record.getMessage() for record in caplog.records]
    assert any("the recording itself peaks" in message for message in messages)


def test_the_decode_ceiling_is_at_or_below_the_smallest_plausible_decoding_bug() -> None:
    """There must be room between "a loud recording" and "a decode bug".

    The smallest peak a decode bug can produce is 2.0, which is what an
    int16 array divided by 2**14 instead of 2**15 looks like. The ceiling
    has to sit at or below that, or the bug is clipped away.
    """
    assert AUDIO_DECODE_CEILING <= 2.0


def test_the_decode_ceiling_is_above_what_a_released_recording_reaches() -> None:
    """The ceiling has to clear the material, or it rejects it.

    Every released Clotho file is 16-bit PCM, so it decodes to at most
    0.99997 and never reaches the ceiling at all.
    """
    assert PCM16_FULL_SCALE < AUDIO_DECODE_CEILING


def test_the_ceiling_is_not_applied_to_a_resampled_waveform() -> None:
    """A resampled peak is the resampler's doing and is never raised.

    This is the rule that the old ceiling broke. The resampler can produce
    a peak of 1.368 on the released Clotho audio and 1.763 on a full-scale
    white signal, so a ceiling on the resampled peak cannot be separated
    from a decoding bug. Nothing is raised here.
    """
    waveform = np.ones(16000, dtype=np.float32) * 5.0

    constrained = constrain_to_full_scale(waveform)

    assert float(np.abs(constrained).max()) <= AUDIO_FULL_SCALE


def test_assert_gemma_compatible_still_rejects_a_hot_waveform() -> None:
    """The contract check keeps its teeth.

    The loader now guarantees the range, so the check is a backstop for
    audio that reaches the model by another route. It must still reject an
    out-of-range waveform rather than trust the loader.
    """
    hot = np.ones(16000, dtype=np.float32) * 2.0

    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        assert_gemma_compatible(hot, GEMMA_EXPECTED_SAMPLE_RATE)


def test_the_audit_reports_clipped_clips(tmp_path) -> None:
    """A run that clipped something says so in its summary."""
    import soundfile as sf

    for index in range(2):
        path = tmp_path / f"clip{index}.wav"
        sf.write(
            path,
            np.ones(16000, dtype=np.float32) * 0.5,
            GEMMA_EXPECTED_SAMPLE_RATE,
            subtype="FLOAT",
        )
    # One clip that is loud enough for the resampler to ring past full scale.
    sf.write(
        tmp_path / "clip2.wav",
        np.ones(44100, dtype=np.float32) * PCM16_FULL_SCALE,
        CLOTHO_SAMPLE_RATE,
        subtype="FLOAT",
    )

    summary = summarize_split_audio(tmp_path, limit=None)

    assert summary["n_files"] == 3
    assert summary["n_files_at_full_scale"] >= 1
