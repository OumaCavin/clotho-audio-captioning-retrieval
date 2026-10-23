"""Tests for the measurement that settles whether the audio reached the model.

Job 57954 trained for two hours and fifty-four minutes, evaluated at a loss of
1.779, and then printed this five times::

    WARNING: Initial loss 6.74 is below the expected 10.0-20.0 range. On an
    audio sample this usually means the audio was dropped and the model
    trained as text-only.

The warning was wrong, and it was wrong in a way that would have been fatal to
the project. Every number in the report depends on the fine-tuned captions
being grounded in the audio. If the warning were right, the adapter would have
been worthless and the whole run would have to be repeated with a different
collator.

The reasoning behind the warning runs backwards. A caption cannot be predicted
from the prompt alone, so a run whose audio never arrived starts *higher* than
one whose audio did: near ``ln(V)``, about 12.5, instead of 6.7. A loss below
the range is evidence that the model is already good at the task, which is
exactly what an audio-grounded run looks like on a model that already captions
audio well.

So the loss cannot answer the question, and the check now measures instead.
The trainer counts the input tokens it has seen and reports that count as
``num_tokens`` alongside the cumulative ``epoch``. Both are cumulative, so the
ratio of their differences gives the tokens in one training record, without
anything else having to be known: the batch size, the gradient accumulation
factor and the logging interval all cancel out.

On the real run that is 673 tokens per record. A Clotho clip averages 22.8 s,
which is 570 audio tokens at 40 ms per token, and the prompt and caption add
about a hundred more. A record without its audio would have held about 96
tokens. The two cases differ by a factor of seven, so no threshold can confuse
them.

These tests cover the measurement and the check built on it:

* the real log series measures about 673 tokens per record,
* the real run is not reported as audio-dropped,
* a run whose records carry only the text is reported,
* the evaluation records do not break the series,
* the loss checks report only what is genuinely wrong,
* a log without token counts measures nothing rather than guessing.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from clotho_retrieval.finetune.data import estimate_audio_tokens
from clotho_retrieval.finetune.train_lora import (
    AUDIO_TOKEN_PRESENCE_RATIO,
    DEFAULT_MEAN_CLIP_DURATION_S,
    MAX_PLAUSIBLE_EVAL_LOSS,
    MAX_PLAUSIBLE_INITIAL_LOSS,
    _mean_clip_duration,
    _sanity_check_eval_loss,
    _sanity_check_loss,
    check_audio_grounding,
    measure_tokens_per_record,
)

#: How many records the training set held on job 57954.
#:
#: 3,839 development clips, five captions each.
N_TRAIN_RECORDS = 19195

#: The audio tokens a 22.8 s Clotho clip implies, at 40 ms per token.
EXPECTED_AUDIO_TOKENS = 570

#: The trainer's records from job 57954, in the order it wrote them.
#:
#: A subset of the 360 training records, chosen to span the whole run. The
#: values are the ones the trainer logged: ``epoch`` is cumulative and
#: ``num_tokens`` is the cumulative count of input tokens it has seen.
JOB_57954_TRAINING_RECORDS: list[dict[str, Any]] = [
    {"loss": 6.737, "epoch": 0.008335, "num_tokens": 106400.0},
    {"loss": 6.282, "epoch": 0.01667, "num_tokens": 211900.0},
    {"loss": 5.231, "epoch": 0.02501, "num_tokens": 320500.0},
    {"loss": 3.863, "epoch": 0.03334, "num_tokens": 430100.0},
    {"loss": 2.002, "epoch": 0.08335, "num_tokens": 1.078e6},
    {"loss": 1.955, "epoch": 0.1667, "num_tokens": 2.154e6},
    {"loss": 1.909, "epoch": 0.2501, "num_tokens": 3.236e6},
    {"loss": 1.857, "epoch": 0.3334, "num_tokens": 4.309e6},
    {"loss": 1.809, "epoch": 0.5001, "num_tokens": 6.455e6},
    {"loss": 1.868, "epoch": 0.6668, "num_tokens": 8.61e6},
    {"loss": 1.832, "epoch": 0.8335, "num_tokens": 1.076e7},
    {"loss": 1.813, "epoch": 1.0, "num_tokens": 1.291e7},
    {"loss": 1.792, "epoch": 1.25, "num_tokens": 1.613e7},
    {"loss": 1.733, "epoch": 1.5, "num_tokens": 1.935e7},
    {"loss": 1.771, "epoch": 1.75, "num_tokens": 2.258e7},
    {"loss": 1.805, "epoch": 2.0, "num_tokens": 2.582e7},
    {"loss": 1.594, "epoch": 2.25, "num_tokens": 2.904e7},
    {"loss": 1.684, "epoch": 2.5, "num_tokens": 3.227e7},
    {"loss": 1.71, "epoch": 2.75, "num_tokens": 3.55e7},
    {"loss": 1.708, "epoch": 2.992, "num_tokens": 3.862e7},
    {"loss": 1.78, "epoch": 3.0, "num_tokens": 3.873e7},
]

#: The three evaluation records from job 57954.
#:
#: They carry their token count under ``eval_num_tokens`` and their loss
#: under ``eval_loss``, and they report the cumulative training counter rather
#: than a count of their own.
JOB_57954_EVAL_RECORDS: list[dict[str, Any]] = [
    {
        "eval_loss": 1.828,
        "eval_runtime": 281.5,
        "eval_num_tokens": 1.291e7,
        "epoch": 1.0,
    },
    {
        "eval_loss": 1.786,
        "eval_runtime": 285.3,
        "eval_num_tokens": 2.582e7,
        "epoch": 2.0,
    },
    {
        "eval_loss": 1.779,
        "eval_runtime": 282.5,
        "eval_num_tokens": 3.873e7,
        "epoch": 3.0,
    },
]


def _the_real_history() -> list[dict[str, Any]]:
    """The log of job 57954 as the trainer wrote it.

    The evaluation records sit where the trainer put them: after the last
    training record of each epoch.
    """
    history: list[dict[str, Any]] = []
    for record in JOB_57954_TRAINING_RECORDS:
        history.append(record)
        epoch = record["epoch"]
        for eval_record in JOB_57954_EVAL_RECORDS:
            if eval_record["epoch"] == epoch:
                history.append(eval_record)
    return history


def _a_text_only_history(tokens_per_record: float = 96.0) -> list[dict[str, Any]]:
    """The same run, with the audio missing from every record.

    The epochs are the ones the real run logged. The token counts are what the
    same run would have produced if the audio had never been inserted, so only
    the prompt and the caption are counted.
    """
    history: list[dict[str, Any]] = []
    for record in JOB_57954_TRAINING_RECORDS:
        records_seen = record["epoch"] * N_TRAIN_RECORDS
        history.append(
            {
                "loss": record["loss"],
                "epoch": record["epoch"],
                "num_tokens": records_seen * tokens_per_record,
            }
        )
    return history


# -- the measurement ---------------------------------------------------------


def test_the_real_run_measures_about_673_tokens_per_record() -> None:
    """The measurement reproduces what the real run did.

    The value is the one the outcome file of the next run will carry, and the
    report cites it as the evidence that the audio was in the records.
    """
    measured = measure_tokens_per_record(_the_real_history(), N_TRAIN_RECORDS)

    assert measured is not None, "the real log measured nothing"
    assert 660.0 < measured < 690.0, f"the real run measured {measured} tokens per record"


def test_the_measurement_does_not_depend_on_the_logging_interval() -> None:
    """A sparser log gives the same answer.

    The batch size, the gradient accumulation factor and the logging interval
    all cancel out of the ratio, so the measurement survives a change to any
    of them. That is what makes the check usable on a run whose configuration
    is not the one it was written against.
    """
    sparse = [JOB_57954_TRAINING_RECORDS[0], JOB_57954_TRAINING_RECORDS[5],
              JOB_57954_TRAINING_RECORDS[11], JOB_57954_TRAINING_RECORDS[20]]

    measured = measure_tokens_per_record(sparse, N_TRAIN_RECORDS)

    assert measured is not None
    assert 660.0 < measured < 690.0


def test_the_evaluation_records_do_not_break_the_series() -> None:
    """An evaluation record must not be mistaken for a training record.

    The evaluation records carry an ``epoch`` and a token count, but under
    their own names. A run that had an evaluation record counted as a
    training record would see its token count jump at the evaluation point
    and the median would drift with it.
    """
    with_evaluations = measure_tokens_per_record(_the_real_history(), N_TRAIN_RECORDS)
    without_evaluations = measure_tokens_per_record(
        list(JOB_57954_TRAINING_RECORDS), N_TRAIN_RECORDS
    )

    assert with_evaluations is not None
    assert without_evaluations is not None
    assert abs(with_evaluations - without_evaluations) < 1.0


def test_the_printed_form_of_the_records_is_understood() -> None:
    """The log file writes the numbers as short strings.

    The trainer prints its logs through four significant digits, so the file
    on disk holds ``'1.064e+05'`` rather than ``106400.0``. A measurement
    that could only read floats would find nothing in the log the operator
    actually has.
    """
    printed = [
        {"loss": "6.737", "epoch": "0.008335", "num_tokens": "1.064e+05"},
        {"loss": "6.282", "epoch": "0.01667", "num_tokens": "2.119e+05"},
        {"loss": "1.78", "epoch": "3", "num_tokens": "3.873e+07"},
    ]

    measured = measure_tokens_per_record(printed, N_TRAIN_RECORDS)

    assert measured is not None
    assert 660.0 < measured < 690.0


def test_a_log_without_token_counts_measures_nothing() -> None:
    """No token counts means no measurement, rather than a wrong one.

    A trainer that does not count its input tokens, or a run that failed
    before it logged any, leaves the check with nothing to work on. It must
    say so rather than report a number that would be mistaken for a result.
    """
    history = [{"loss": 6.737, "epoch": 0.008335}, {"loss": 1.78, "epoch": 3.0}]

    assert measure_tokens_per_record(history, N_TRAIN_RECORDS) is None


def test_a_log_with_no_records_measures_nothing() -> None:
    """An empty training set cannot be divided into."""
    assert measure_tokens_per_record(_the_real_history(), 0) is None


def test_the_first_record_is_measured_against_the_start_of_the_run() -> None:
    """One record is enough, because the origin is known.

    The trainer counts its tokens from the moment ``train()`` began, and it
    reports the epoch from the same moment, so the first record is measured
    against (0, 0). A run that logs only once still produces a measurement.
    """
    measured = measure_tokens_per_record(JOB_57954_TRAINING_RECORDS[:1], N_TRAIN_RECORDS)

    assert measured is not None
    assert 660.0 < measured < 690.0


# -- the grounding check -----------------------------------------------------


def test_the_real_run_is_not_reported_as_having_lost_the_audio() -> None:
    """The regression test for the five false alarms on job 57954."""
    measured = measure_tokens_per_record(_the_real_history(), N_TRAIN_RECORDS)

    warnings = check_audio_grounding(measured, EXPECTED_AUDIO_TOKENS)

    assert warnings == [], f"the real run was reported as broken: {warnings}"


def test_a_run_without_the_audio_is_reported() -> None:
    """A run whose records carry only the text has to be caught.

    This is the failure the old warning was trying to catch, and the one the
    report's validity rests on.
    """
    measured = measure_tokens_per_record(_a_text_only_history(), N_TRAIN_RECORDS)

    warnings = check_audio_grounding(measured, EXPECTED_AUDIO_TOKENS)

    assert len(warnings) == 1, f"the text-only run was not reported: {warnings}"
    assert "never reached the model" in warnings[0]


def test_the_report_names_the_numbers_it_compared() -> None:
    """A warning that says nothing actionable is worth little on a cluster."""
    warnings = check_audio_grounding(96.0, EXPECTED_AUDIO_TOKENS)

    assert len(warnings) == 1
    assert "96" in warnings[0]
    assert "570" in warnings[0]


def test_the_threshold_sits_between_the_two_cases() -> None:
    """A text-only record and an audio-grounded one are far apart.

    The two cases differ by a factor of seven, so the threshold can be
    anywhere between them. It is checked here to keep a change to one of the
    two numbers from quietly moving the boundary onto the wrong side.
    """
    text_only = measure_tokens_per_record(_a_text_only_history(), N_TRAIN_RECORDS)
    grounded = measure_tokens_per_record(_the_real_history(), N_TRAIN_RECORDS)

    assert text_only is not None and grounded is not None
    assert text_only / EXPECTED_AUDIO_TOKENS < AUDIO_TOKEN_PRESENCE_RATIO
    assert grounded / EXPECTED_AUDIO_TOKENS > AUDIO_TOKEN_PRESENCE_RATIO


def test_nothing_is_reported_when_there_is_nothing_to_measure() -> None:
    """A missing measurement is not evidence of a missing audio.

    The check reports a warning only when it has measured something and the
    measurement is short. An unmeasurable run gets no warning from this
    check, because a warning here would be a guess.
    """
    assert check_audio_grounding(None, EXPECTED_AUDIO_TOKENS) == []


def test_the_expected_span_comes_from_the_clip_durations() -> None:
    """The comparison is against what the clips imply, not a constant.

    A Clotho clip averages 22.8 s and Gemma 4 spends 40 ms of audio on one
    soft token, so a record that carries its audio holds about 570 of them.
    """
    assert estimate_audio_tokens(1, DEFAULT_MEAN_CLIP_DURATION_S) == EXPECTED_AUDIO_TOKENS


# -- the mean clip duration --------------------------------------------------


def test_the_mean_clip_duration_is_read_from_the_split() -> None:
    """The expected span follows the split that was actually trained on.

    The durations come from the split, so a split of longer clips implies a
    longer audio span and the check stays honest.
    """
    split = SimpleNamespace(
        items=[
            SimpleNamespace(duration_s=20.0),
            SimpleNamespace(duration_s=25.0),
        ]
    )

    assert _mean_clip_duration(split) == 22.5


def test_a_split_without_durations_falls_back_to_the_documented_mean() -> None:
    """About 30 % of the Clotho rows carry no duration at all.

    A split where every row is missing one still has a mean, and the
    published 22.8 s is a better estimate than nothing.
    """
    split = SimpleNamespace(items=[SimpleNamespace(duration_s=None)])

    assert _mean_clip_duration(split) == DEFAULT_MEAN_CLIP_DURATION_S


def test_a_split_that_cannot_be_read_falls_back_to_the_documented_mean() -> None:
    """A diagnostic is not worth failing three GPU hours over.

    The number feeds a warning, and a warning that costs the whole run is
    worse than a warning that assumes the published mean.
    """
    assert _mean_clip_duration(object()) == DEFAULT_MEAN_CLIP_DURATION_S


# -- the loss checks ---------------------------------------------------------


def test_a_low_initial_loss_is_not_reported() -> None:
    """The regression test for the false alarm.

    The run started at 6.74, with the audio present, and was reported as
    broken five times. A caption is unpredictable from the prompt alone, so a
    loss that is too low is not the fault it was taken for.
    """
    assert _sanity_check_loss(6.737) == []


def test_a_loss_that_is_too_high_is_still_reported() -> None:
    """The upper end of the range is a real fault.

    A loss that starts near ``ln(V)`` is what a run whose audio never
    arrived looks like, so the check that can catch it stays.
    """
    warnings = _sanity_check_loss(MAX_PLAUSIBLE_INITIAL_LOSS + 1.0)

    assert len(warnings) == 1
    assert "above" in warnings[0]


def test_a_loss_at_the_limit_is_not_reported() -> None:
    """The limit itself is not a fault."""
    assert _sanity_check_loss(MAX_PLAUSIBLE_INITIAL_LOSS) == []


def test_the_real_evaluation_loss_is_not_reported() -> None:
    """Job 57954 evaluated at 1.779, which is what a healthy run looks like."""
    assert _sanity_check_eval_loss(1.779) == []


def test_an_evaluation_loss_that_is_too_high_is_reported() -> None:
    """A run that ends near ``ln(V)`` learned nothing.

    This is the second half of the answer to "did the audio arrive": a
    healthy audio-grounded run settles near 1.8, and one that never saw the
    audio settles near 12.5.
    """
    warnings = _sanity_check_eval_loss(MAX_PLAUSIBLE_EVAL_LOSS + 0.1)

    assert len(warnings) == 1
    assert "never saw the audio" in warnings[0]


def test_a_run_without_an_evaluation_is_not_reported() -> None:
    """A run that was never evaluated has no evaluation loss to judge."""
    assert _sanity_check_eval_loss(None) == []
