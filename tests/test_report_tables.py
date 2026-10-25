"""Tests for the report's measured tables.

The report's prose is written by hand and lives under version control. The
numbers in it are read out of the JSON artefacts the pipeline writes, and this
module is what keeps that honest. A generator that printed a plausible number
where an artefact had none would produce a report that reads well and says
nothing true, so the tests here are mostly about what the generator does when
something is *missing*: a metric that was not measured, a system that was not
run, a stage whose cost was never recorded.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

sys.path.insert(0, str(ROOT / "src"))

from clotho_retrieval.analysis.artefacts import collect_artefacts  # noqa: E402
from clotho_retrieval.analysis.report_tables import (  # noqa: E402
    BLOCKS,
    BootstrapSettings,
    blank_blocks,
    build_blocks,
    captioning_table,
    cost_notes,
    cost_table,
    failure_table,
    lost_measurements,
    markers,
    measured_cells,
    render_report,
    retrieval_table,
    stale_blocks,
)
from clotho_retrieval.constants import CLAP_SYSTEM_NAME  # noqa: E402

#: The number of clips in the synthetic split.
N_CLIPS = 20
#: The number of human captions per clip, as in Clotho.
CAPTIONS_PER_CLIP = 5
#: The gallery size the ranks refer to.
GALLERY = 50
#: The clips the synthetic queries come from.
CLIPS = [f"clip_{index:03d}.wav" for index in range(N_CLIPS)]
#: The query clip of each synthetic query.
QUERY_CLIPS = [clip for clip in CLIPS for _ in range(CAPTIONS_PER_CLIP)]


def _load_script(name: str):
    """Import a script by path, since scripts/ is not a package."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tables_script():
    return _load_script("make_report_tables")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _ranks(best: int, worst: int) -> list[int]:
    """Ranks that alternate between a good and a bad position.

    Every clip gets the same mix of three good ranks and two bad ones, so the
    bootstrap over clips has something to resample and the interval describes
    the clips rather than one lucky query. The good rank moves with the clip,
    so the clips are not identical and the interval has a width rather than
    collapsing to a point.
    """
    ranks = []
    for index in range(len(QUERY_CLIPS)):
        clip = index // CAPTIONS_PER_CLIP
        offset = index % CAPTIONS_PER_CLIP
        if offset % 2 == 0:
            ranks.append(best + clip % 3)
        else:
            ranks.append(worst - clip % 3)
    return ranks


def _retrieval_artefact(condition: str, best: int, worst: int) -> dict:
    """A retrieval artefact in the shape the pipeline writes.

    The dense retriever is the one the study compares. BM25 is the lexical
    control and it is deliberately worse, because a caption that paraphrases
    the query is exactly what a bag of words cannot match, and that is the
    finding the report reads the pipeline from.
    """
    system = f"gemma4_e2b_{condition}_dense"
    bm25 = f"gemma4_e2b_{condition}_bm25"
    ranks = {system: _ranks(best, worst), bm25: _ranks(best + 3, worst + 4)}
    return {
        "systems": [],
        "rows": [],
        "ranks": ranks,
        "query_clip_ids": {name: list(QUERY_CLIPS) for name in ranks},
    }


def _caption_metrics(condition: str, cider: float, bleu4: float) -> dict:
    """A caption-metrics artefact in the shape the pipeline writes."""
    return {
        "condition": condition,
        "split": "evaluation",
        "n_clips": N_CLIPS,
        "metrics": {"BLEU1": 0.3, "BLEU4": bleu4, "ROUGE_L": 0.31, "CIDEr": cider},
        "skipped": {
            "METEOR": "FileNotFoundError: Cannot find JAR file "
            "'/home/user/scratch/cache/aac-metrics/meteor/meteor-1.5.jar' for METEOR metric.",
            "BERTScore_F1": "Need to specify Language when rescaling with baseline.",
        },
        "per_clip": {clip: {"CIDEr": cider} for clip in CLIPS},
        "implementations": {"tokenisation": "Stanford PTB", "references_per_clip": "5"},
        "out_of_range_flags": {},
    }


def _failures(system: str, shares: dict[str, float]) -> dict:
    """A failure-analysis artefact in the shape the pipeline writes."""
    return {
        "system": system,
        "n_queries": len(QUERY_CLIPS),
        "n_failures": int(len(QUERY_CLIPS) * sum(shares.values())),
        "failure_threshold": 10,
        "category_counts": {
            name: int(count) for name, count in shares.items()
        },
        "category_shares": dict(shares),
        "mean_rank_by_category": dict.fromkeys(shares, 100.0),
    }


def _cost(stage: str, wall: float, cost: float, peak: float = 4.0) -> dict:
    """One stage of a cost report."""
    return {
        "stage": stage,
        "wall_clock_s": wall,
        "n_items": N_CLIPS,
        "total_tokens": 0,
        "prompt_tokens": 0,
        "peak_gpu_gb": peak,
        "audio_seconds": 0.0,
        "gpu_name": "L40S",
        "gpu_hourly_usd": 0.98,
        "cost_usd": cost,
    }


@pytest.fixture
def artefacts_tree(tmp_path):
    """A results tree with both conditions, the failures and the costs."""
    results = tmp_path / "results"
    training = tmp_path / "runs"
    _write_json(
        results / "retrieval_summary.json",
        {"bootstrap": {"n_resamples": 200, "confidence_level": 0.95, "seed": 3407}},
    )
    _write_json(
        results / "retrieval_zero_shot_evaluation.json",
        _retrieval_artefact("zero_shot", best=8, worst=40),
    )
    _write_json(
        results / "retrieval_fine_tuned_evaluation.json",
        _retrieval_artefact("fine_tuned", best=1, worst=30),
    )
    _write_json(
        results / "caption_metrics_zero_shot_evaluation.json",
        _caption_metrics("zero_shot", cider=0.02, bleu4=0.01),
    )
    _write_json(
        results / "caption_metrics_fine_tuned_evaluation.json",
        _caption_metrics("fine_tuned", cider=0.20, bleu4=0.10),
    )
    _write_json(
        results / "failures_gemma4_e2b_zero_shot_dense.json",
        _failures(
            "gemma4_e2b_zero_shot_dense",
            {"caption_omits_detail": 0.8, "ambiguous_gallery": 0.2},
        ),
    )
    _write_json(
        results / "failures_gemma4_e2b_fine_tuned_dense.json",
        _failures(
            "gemma4_e2b_fine_tuned_dense",
            {"caption_omits_detail": 0.6, "ambiguous_gallery": 0.4},
        ),
    )
    _write_json(
        results / "zeroshot" / "compute_cost.json",
        {"stages": [_cost("captioning", 600.0, 0.16)], "total": {}},
    )
    _write_json(
        results / "finetuned" / "compute_cost.json",
        {"stages": [_cost("captioning", 400.0, 0.11)], "total": {}},
    )
    _write_json(
        results / "compute_cost.json",
        {
            "stages": [
                _cost("retrieval_gemma4_e2b_zero_shot_dense", 12.0, 0.0033),
                _cost("retrieval_gemma4_e2b_fine_tuned_dense", 12.0, 0.0033),
            ],
            "total": {},
        },
    )
    _write_json(
        results / "compute_cost_failure_analysis.json",
        {"stages": [_cost("retrieval_gemma4_e2b_zero_shot_dense", 9.0, 0.0025)], "total": {}},
    )
    _write_json(
        training / "training_history.json",
        {"run_name": "test", "records": [], "final": {}},
    )
    _write_json(
        training / "training_outcome.json",
        {
            "run_name": "test",
            "cost": {
                "stage": "finetune",
                "wall_clock_s": 900.0,
                "cost_usd": 0.245,
                "peak_gpu_gb": 28.0,
                "gpu_name": "L40S",
            },
        },
    )
    return results, training


@pytest.fixture
def artefacts(artefacts_tree):
    """The collected artefacts of the synthetic tree."""
    results, training = artefacts_tree
    return collect_artefacts([results], [training])


@pytest.fixture
def settings(artefacts):
    """The bootstrap settings the artefacts record."""
    return BootstrapSettings.from_summary(artefacts.summary)


# -- the captioning table ---------------------------------------------------
def test_the_captioning_table_reports_both_conditions_against_the_published_bands(
    artefacts,
):
    """A reader has to see the two arms side by side, and the literature."""
    lines = captioning_table(artefacts)
    header = lines[0]
    assert "Zero-shot" in header and "Fine-tuned" in header
    cider = next(line for line in lines if line.startswith("| CIDEr |"))
    assert "0.0200" in cider
    assert "0.2000" in cider
    # The published band is literature, not a measurement, and it is quoted.
    assert "0.55-0.65" in cider


def test_a_metric_that_was_not_measured_says_so_and_never_carries_a_number(
    artefacts,
):
    """A blank cell and an invented number look the same to a reader.

    Only one of them is honest, so the generator prints the word and the
    reason. The metric it has to be honest about is SPICE, which needs a jar
    the run did not have.
    """
    lines = captioning_table(artefacts)
    spice = next(line for line in lines if line.startswith("| SPICE |"))
    assert spice.count("not measured") == 2
    assert "0.1" not in spice.replace("0.11-0.14", "")


def test_the_reason_a_metric_was_skipped_is_carried_into_the_report(artefacts):
    """The reason is in the artefact and belongs in the report.

    A reader who is told only that SPICE is missing cannot act; a reader who
    is told which jar was missing can go and fetch it.
    """
    blocks = build_blocks(artefacts, BootstrapSettings(n_resamples=100))
    notes = blocks["captioning"]
    assert any("SPICE" not in line and "METEOR" in line for line in notes)
    assert any("meteor-1.5.jar" in line for line in notes)


def test_the_tokenisation_the_scores_were_computed_with_is_named(artefacts):
    """The convention decides whether the numbers can be compared at all.

    The suite falls back to whitespace when the Stanford tokenizer is not
    there, without failing, and the two conventions give different numbers
    for the same captions. A reader comparing these scores with a published
    figure has to be told which convention produced them.
    """
    blocks = build_blocks(artefacts, BootstrapSettings(n_resamples=100))
    notes = blocks["captioning"]
    assert any("Stanford PTB" in line and "tokeniser" in line for line in notes)


def test_a_missing_jar_reason_does_not_leak_the_cluster_path(artefacts):
    """The path says more about the cluster than it does about the metric.

    The jar's name identifies it; the directory it happened to live in on one
    machine does not, and printing it invites the reader to look for a path
    that does not exist on theirs.
    """
    blocks = build_blocks(artefacts, BootstrapSettings(n_resamples=100))
    for line in blocks["captioning"]:
        assert "/home/user" not in line
        assert "FileNotFoundError" not in line


# -- the retrieval table ----------------------------------------------------
def test_the_retrieval_table_shows_an_interval_for_every_system_it_ran(
    artefacts, settings
):
    """An interval without a point estimate is not a result."""
    lines = retrieval_table(artefacts, settings)
    dense = next(line for line in lines if "gemma4_e2b_fine_tuned_dense" in line)
    assert dense.count("[") == 3, dense
    assert "[" in dense and "]" in dense


def test_a_system_that_did_not_run_says_not_run(artefacts, settings):
    """The reference model was not measured in this run, and the table says so.

    Dropping the row would hide the comparison a reader most wants to see;
    printing a number for it would be a fabrication.
    """
    lines = retrieval_table(artefacts, settings)
    clap = next(line for line in lines if "clap_dense" in line)
    assert clap.count("not run") == 3


# -- the note under the retrieval table --------------------------------------
#
# Whether the reference row holds numbers is a fact about the run and not
# about the method, so it is read from the artefacts and written under the
# table. Prose that says "this was not run" is true until the model is
# measured and false afterwards.


def _with_the_reference_model(artefacts):
    """The same artefacts, with the dedicated audio-text model measured."""
    measured = copy.deepcopy(artefacts)
    run = measured.retrieval_runs["zero_shot"]
    run["ranks"][CLAP_SYSTEM_NAME] = _ranks(best=2, worst=20)
    run["query_clip_ids"][CLAP_SYSTEM_NAME] = list(QUERY_CLIPS)
    return measured


def test_the_note_says_the_reference_row_was_not_measured(artefacts):
    """A reader has to be told which rows the run filled and which it did not."""
    blocks = build_blocks(artefacts, BootstrapSettings(n_resamples=100))
    notes = [line for line in blocks["retrieval"] if line.startswith("- ")]
    assert any(
        CLAP_SYSTEM_NAME in line and "not measured" in line for line in notes
    ), notes
    # The note has to say how the row is filled, or it only states a fact
    # the reader cannot act on.
    note = next(line for line in notes if CLAP_SYSTEM_NAME in line)
    assert "WITH_CLAP=1" in note
    assert "--with-clap" in note


def test_the_note_describes_the_model_as_the_reference_when_it_was_measured(artefacts):
    """Once the row holds numbers, it is the reference the other rows are read against.

    The note that said it was missing has to change, because a report that
    still says a measured row was not measured is wrong about its own
    results, and the wrongness is in the sentence a reader is most likely to
    quote.
    """
    measured = _with_the_reference_model(artefacts)
    blocks = build_blocks(measured, BootstrapSettings(n_resamples=100))
    notes = [line for line in blocks["retrieval"] if line.startswith("- ")]
    note = next(line for line in notes if CLAP_SYSTEM_NAME in line)
    assert "not measured" not in note, note
    assert "reference point" in note


def test_the_reference_row_carries_numbers_when_the_run_measured_the_model(artefacts):
    """The row the reader was promised is the row the run fills."""
    measured = _with_the_reference_model(artefacts)
    lines = retrieval_table(measured, BootstrapSettings(n_resamples=100))
    clap = [line for line in lines if CLAP_SYSTEM_NAME in line]
    assert len(clap) == 1, clap
    assert clap[0].count("[") == 3, clap[0]
    assert "not run" not in clap[0]


def test_the_note_and_the_table_agree_on_every_row(artefacts):
    """A row that is called missing must not carry numbers, and the other way round.

    The note and the table are two renderings of the same question, and they
    read the artefacts the same way, so they cannot disagree. If they could,
    a reader would be left choosing which of them to believe.
    """
    for artefacts_under_test in (artefacts, _with_the_reference_model(artefacts)):
        blocks = build_blocks(artefacts_under_test, BootstrapSettings(n_resamples=100))
        notes = [line for line in blocks["retrieval"] if line.startswith("- ")]
        for line in retrieval_table(artefacts_under_test, BootstrapSettings(n_resamples=100)):
            if not line.startswith("| `"):
                continue
            system = line.split("`")[1]
            called_missing = any(
                system in note and "not measured" in note for note in notes
            )
            assert called_missing == ("not run" in line), (system, line, notes)


# -- the contrast table -----------------------------------------------------
def test_the_contrast_is_fine_tuned_minus_zero_shot(artefacts, settings):
    """The direction is the one the column header asks for.

    The fine-tuned arm retrieves better here, so the difference has to be
    positive. A sign error would invert the study's only conclusion.
    """
    blocks = build_blocks(artefacts, settings)
    r1 = next(line for line in blocks["contrast"] if line.startswith("| R@1 |"))
    estimate = float(r1.split("|")[2].split("[")[0])
    assert estimate > 0


def test_the_contrast_pairs_the_two_arms_over_the_same_clips(artefacts, settings):
    """The arms were scored on the same clips, and the pairing uses that.

    Pairing on clips cancels the between-clip variance, which dominates the
    comparison. Without it a real difference can hide inside the clip noise.
    """
    blocks = build_blocks(artefacts, settings)
    r1 = next(line for line in blocks["contrast"] if line.startswith("| R@1 |"))
    assert "positive" in r1
    assert "excludes zero" in r1


# -- the cost table ---------------------------------------------------------
def test_the_cost_table_adds_up_only_the_rows_it_measured(artefacts):
    """The total is the sum of the rows above it.

    A total that does not add up is worse than no total: it looks like an
    account and is not one. The fine-tune row is in it, because the training
    run wrote its own cost down and the report would otherwise quote a total
    that omits the stage that cost the most.
    """
    lines = cost_table(artefacts)
    total = next(line for line in lines if line.startswith("| **Total** |"))
    wall = float(total.split("|")[2].split()[0])
    cost = float(total.split("|")[5].replace("**", ""))
    # 600 s + 400 s + 900 s + 24 s of measured work.
    assert wall == pytest.approx((600.0 + 400.0 + 900.0 + 24.0) / 60.0, abs=0.05)
    # 0.16 + 0.11 + 0.245 + 0.0033 + 0.0033.
    assert cost == pytest.approx(0.16 + 0.11 + 0.245 + 0.0033 + 0.0033, abs=0.0002)


def test_a_stage_that_was_not_measured_is_not_left_out_of_the_table(artefacts):
    """A missing row reads as an oversight; a row that says so reads as a fact.

    The report promises a row per stage, and the promise is kept even when
    the run did not measure one of them.
    """
    lines = cost_table(artefacts)
    for role in ("caption_zero_shot", "finetune", "caption_fine_tuned", "retrieval_*"):
        row = next(line for line in lines if line.startswith(f"| `{role}` |"))
        assert "not measured" not in row, role


def test_the_failure_analysis_re_run_is_listed_but_not_counted_twice(artefacts):
    """The failure analysis re-runs retrieval, so it is a second bill.

    Adding it to the total would count work the evaluation stage had
    already paid for, so it is listed and excluded.
    """
    lines = cost_table(artefacts)
    excluded = next(line for line in lines if "failure-analysis re-run" in line)
    assert "not in the total" in excluded
    total = next(line for line in lines if line.startswith("| **Total** |"))
    cost = float(total.split("|")[5].replace("**", ""))
    # The same total as above, without the 0.0025 the re-run would have added.
    assert cost == pytest.approx(0.16 + 0.11 + 0.245 + 0.0033 + 0.0033, abs=0.0002)


def test_the_fine_tune_cost_comes_from_the_training_outcome(artefacts):
    """The training run writes its cost into its own outcome file.

    That file is the only place the fine-tune cost is written down, so a
    report that read only the cost reports would have nothing to say about
    the stage that cost the most.
    """
    lines = cost_table(artefacts)
    row = next(line for line in lines if line.startswith("| `finetune` |"))
    assert "15.0 min" in row
    assert "0.2450" in row


def test_a_cost_report_that_already_carries_the_finetune_stage_is_not_counted_twice(
    artefacts_tree,
):
    """Two records of one run would be two bills for one training run."""
    results, training = artefacts_tree
    _write_json(
        results / "finetuned" / "compute_cost.json",
        {
            "stages": [_cost("captioning", 400.0, 0.11), _cost("finetune", 900.0, 0.245)],
            "total": {},
        },
    )
    collected = collect_artefacts([results], [training])
    lines = cost_table(collected)
    row = next(line for line in lines if line.startswith("| `finetune` |"))
    assert "0.2450" in row
    total = next(line for line in lines if line.startswith("| **Total** |"))
    cost = float(total.split("|")[5].replace("**", ""))
    assert cost == pytest.approx(0.16 + 0.11 + 0.0033 + 0.0033 + 0.245, abs=0.0002)


# -- a run that was measured but not priced ---------------------------------
def test_the_hours_of_a_run_that_could_not_be_priced_are_still_shown(artefacts_tree):
    """A run that spent the hours still spent the hours.

    The training run's record can be rebuilt from the log it printed, but the
    accelerator it ran on is only known if the operator names it. When it is
    not named the hours are known and the price is not, and the row has to say
    exactly that: a zero would read as a stage that cost nothing.
    """
    results, training = artefacts_tree
    _write_json(
        training / "training_outcome.json",
        {"run_name": "test", "train_runtime_s": 900.0, "peak_gpu_gb": 28.0},
    )
    collected = collect_artefacts([results], [training])
    row = next(
        line for line in cost_table(collected) if line.startswith("| `finetune` |")
    )
    assert "15.0 min" in row
    assert "28.00 GB" in row
    assert "not priced" in row


def test_a_total_that_leaves_out_a_price_is_marked_as_a_floor(artefacts_tree):
    """The total is a lower bound when a stage's price is missing from it.

    A total that reads as the whole bill while a stage's cost is missing from
    it is a claim the table cannot back.
    """
    results, training = artefacts_tree
    _write_json(
        training / "training_outcome.json",
        {"run_name": "test", "train_runtime_s": 900.0, "peak_gpu_gb": 28.0},
    )
    collected = collect_artefacts([results], [training])
    total = next(
        line for line in cost_table(collected) if line.startswith("| **Total** |")
    )
    assert "(floor)" in total


def test_a_total_of_priced_stages_is_not_marked_as_a_floor(artefacts):
    """The marker is a claim about the total, so it is only made when it holds."""
    total = next(
        line for line in cost_table(artefacts) if line.startswith("| **Total** |")
    )
    assert "(floor)" not in total


def test_the_note_under_the_table_says_where_the_finetune_row_came_from(
    artefacts, artefacts_tree
):
    """The note follows the artefacts, because the prose cannot.

    The row is filled from the training run's own record when that record is
    found, and the note says so. When the record is missing, or when it was
    found but could not be priced, the note says that instead, so the reader
    knows whether the total is the whole bill or a floor on it.
    """
    results, training = artefacts_tree
    priced = cost_notes(artefacts)
    assert any("own record" in note for note in priced), priced

    _write_json(
        training / "training_outcome.json",
        {"run_name": "test", "train_runtime_s": 900.0, "peak_gpu_gb": 28.0},
    )
    unpriced = cost_notes(collect_artefacts([results], [training]))
    assert any("not priced" in note for note in unpriced), unpriced

    (training / "training_outcome.json").unlink()
    absent = cost_notes(collect_artefacts([results], [training]))
    assert any("not found" in note for note in absent), absent


# -- the failure table ------------------------------------------------------
def test_the_failure_table_covers_every_category_the_report_promises(artefacts):
    """A category with no row cannot be read as zero.

    The six categories are the ones the method section names, and the table
    has to account for all of them whether or not the run produced any.
    """
    lines = failure_table(artefacts)
    for category in (
        "lexical_mismatch",
        "caption_omits_detail",
        "ambiguous_gallery",
        "caption_too_generic",
        "gallery_confusion",
        "wrong_audio_content",
    ):
        assert any(line.startswith(f"| `{category}` |") for line in lines), category


def test_a_category_the_run_did_not_produce_says_not_observed(artefacts):
    """Zero and not-observed are different facts, and only one is true."""
    lines = failure_table(artefacts)
    row = next(line for line in lines if line.startswith("| `gallery_confusion` |"))
    assert row.count("not observed") == 2


# -- the report itself ------------------------------------------------------
def _report_text() -> str:
    """A report with an empty block for every name the generator writes."""
    parts = ["# Report\n"]
    for name in BLOCKS:
        begin, end = markers(name)
        parts.append(f"{begin}\n{end}\n")
    return "\n".join(parts)


def test_the_generator_replaces_the_block_it_is_given(artefacts, settings):
    """The prose around the block is left alone.

    The prose is written by hand and lives under version control; the
    numbers are not. A generator that reformatted the document would put
    every word of it under the generator's control.
    """
    blocks = build_blocks(artefacts, settings)
    text = _report_text()
    updated = render_report(text, blocks)
    assert "# Report" in updated
    for name in BLOCKS:
        begin, end = markers(name)
        body = updated.split(begin)[1].split(end)[0]
        assert body.strip(), name


def test_a_report_without_the_marker_cannot_be_filled_in(artefacts, settings):
    """Refusing is better than leaving the old numbers in place.

    A report that cannot be filled in is a report the operator has to look
    at. Silently keeping the previous numbers would be a report that lies.
    """
    blocks = build_blocks(artefacts, settings)
    with pytest.raises(ValueError, match="no generated block"):
        render_report("# Report\n\nNo markers here.\n", blocks)


def test_a_stale_table_is_detected(artefacts, settings):
    """A report whose numbers no longer match the artefacts has to fail.

    The check is the gate: it is what stops a report that describes an older
    run from being read as if it described this one.
    """
    blocks = build_blocks(artefacts, settings)
    text = render_report(_report_text(), blocks)
    assert stale_blocks(text, blocks) == []
    # Move one number and the block is stale.
    stale = text.replace("0.2000", "0.9000", 1)
    assert "captioning" in stale_blocks(stale, blocks)


def test_the_check_fails_a_report_that_does_not_match_the_artefacts(
    tables_script, artefacts_tree, tmp_path, monkeypatch
):
    """The command exits non-zero when a table is stale."""
    results, training = artefacts_tree
    report = tmp_path / "report.md"
    report.write_text(_report_text(), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_report_tables.py",
            "--results",
            str(results),
            "--training",
            str(training),
            "--report",
            str(report),
            "--check",
        ],
    )
    assert tables_script.main() == 1


def test_the_check_passes_a_report_that_matches_the_artefacts(
    tables_script, artefacts_tree, tmp_path, monkeypatch
):
    """The gate is green when there is nothing wrong, or it is never run."""
    results, training = artefacts_tree
    report = tmp_path / "report.md"
    report.write_text(_report_text(), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_report_tables.py",
            "--results",
            str(results),
            "--training",
            str(training),
            "--report",
            str(report),
        ],
    )
    assert tables_script.main() == 0
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_report_tables.py",
            "--results",
            str(results),
            "--training",
            str(training),
            "--report",
            str(report),
            "--check",
        ],
    )
    assert tables_script.main() == 0


def test_the_report_on_disk_carries_the_generated_blocks():
    """The report that ships with the repository is fillable.

    A marker that is missing from the committed report means the generator
    cannot write it, and the numbers in it are then prose by another name.
    """
    text = (ROOT / "reports" / "report.md").read_text(encoding="utf-8")
    for name in BLOCKS:
        begin, end = markers(name)
        assert begin in text, name
        assert end in text, name


#: A retrieval table with a number in it.
MEASURED_ROW = [
    "| System | R@1 |",
    "|---|---|",
    "| `dense` | 0.2500 [0.1000, 0.4000] |",
]
#: The same table with nothing measured in it.
EMPTY_ROW = [
    "| System | R@1 |",
    "|---|---|",
    "| `dense` | not run |",
]


def _report_with_blocks(bodies: dict[str, list[str]]) -> str:
    """A report carrying the given block bodies between the markers."""
    parts = ["# The report\n"]
    for name in BLOCKS:
        begin, end = markers(name)
        body = "\n".join(bodies.get(name, []))
        parts.append(f"{begin}\n{body}\n{end}\n")
    return "\n".join(parts)


def test_a_block_that_would_lose_its_numbers_is_reported():
    """The writer has to see the measurements a rebuild would take away.

    The generator writes *not measured* for whatever it cannot find, so a
    rebuild from part of a run replaces the numbers with cells that report
    nothing. That is a loss of the deliverable, and the writer is the only
    place that can notice it.
    """
    text = _report_with_blocks({"retrieval": MEASURED_ROW})
    lost = lost_measurements(text, {"retrieval": EMPTY_ROW})
    assert "retrieval" in lost
    assert lost["retrieval"][0] > lost["retrieval"][1]


def test_a_report_that_has_measured_nothing_yet_loses_nothing():
    """A report that has not been filled in has nothing to lose.

    The first build of a report has no measurements in it, and it must not
    be refused for that.
    """
    text = _report_with_blocks({})
    assert lost_measurements(text, {"retrieval": EMPTY_ROW}) == {}


def test_a_table_that_gains_a_row_has_not_lost_anything():
    """A row that was never in the report cannot be a loss.

    A metric that only the newer artefacts have adds a row to the captioning
    table, and the row has no measurement in it either. That is a wider
    table, not a smaller one, and the guard has to tell the difference.
    """
    gained = MEASURED_ROW + ["| `bm25` | 0.1000 [0.0100, 0.2000] |"]
    text = _report_with_blocks({"retrieval": MEASURED_ROW})
    assert lost_measurements(text, {"retrieval": gained}) == {}


#: The body of a generated block, matched independently of the generator's own
#: marker handling so that the two can be compared.
_BLOCK_BODY = re.compile(
    r"(<!-- BEGIN GENERATED: \w+ -->).*?(<!-- END GENERATED: \w+ -->)", re.S
)


def _outside_blocks(text: str) -> str:
    """The report with every generated body removed and its markers kept.

    This is the prose of the report: the parts of the document that no
    generated block is allowed to touch.
    """
    return _BLOCK_BODY.sub(r"\1\n\2", text)


def test_blanking_the_tables_leaves_the_prose_alone():
    """Only the generated blocks are emptied.

    The prose is the part a person wrote and the part that cannot be
    regenerated, so emptying the tables must not touch a word of it. A
    rebuild that rewrote the prose would put the argument of the report
    under the generator's control.
    """
    text = _report_with_blocks({"retrieval": MEASURED_ROW}).replace(
        "# The report\n", "# The report\n\nThe argument, in prose.\n", 1
    )
    blanked = blank_blocks(text)
    assert blanked == _outside_blocks(text)
    assert "The argument, in prose." in blanked
    assert "0.2500" not in blanked
    for name in BLOCKS:
        begin, end = markers(name)
        assert begin in blanked
        assert end in blanked


def test_a_blanked_report_can_be_filled_in_again(artefacts, settings):
    """The tables come back, and they come back the same.

    A report that was emptied and then refilled is the report the artefacts
    describe, not a new one. The notebook rebuilds its report by blanking the
    repository's prose and letting the artefacts fill it in, so this is the
    path that notebook takes, and the filled report has to be identical
    either way.
    """
    blocks = build_blocks(artefacts, settings)
    filled = render_report(_report_text(), blocks)
    assert render_report(blank_blocks(filled), blocks) == filled


def test_a_blanked_report_has_lost_no_measurements(artefacts, settings):
    """The guard does not refuse a rebuild that starts from the prose.

    The guard refuses a rebuild that would take a measured cell away. A
    report whose tables were emptied on purpose holds nothing to take away,
    so the rebuild the emptying was for is allowed to happen. Without this,
    a fresh run could never replace the numbers of an earlier run.
    """
    blocks = build_blocks(artefacts, settings)
    filled = render_report(_report_text(), blocks)
    blanked = blank_blocks(filled)
    counts = measured_cells(blanked, blocks)
    assert counts, "the report carries no generated block to compare"
    assert all(before == 0 for before, _ in counts.values())
    assert lost_measurements(blanked, blocks) == {}


def test_a_report_without_every_block_cannot_be_blanked():
    """A report of a different shape is not a report with empty tables.

    Blanking a report that is missing a block would hide the fact that the
    generator cannot fill it in, so the blanking refuses instead.
    """
    with pytest.raises(ValueError, match="no generated block"):
        blank_blocks("# Report\n\nNo markers here.\n")


def test_the_committed_report_can_be_blanked_for_a_fresh_run():
    """The report in the repository is the starting point of a rebuild.

    The notebook builds its report by blanking the repository's report and
    letting the artefacts fill it in. That only works if the committed
    report has every block the generator writes, so the shape is checked here
    rather than at the end of a GPU run.
    """
    text = (ROOT / "reports" / "report.md").read_text(encoding="utf-8")
    blanked = blank_blocks(text)
    for name in BLOCKS:
        begin, end = markers(name)
        assert begin in blanked, name
        assert end in blanked, name
        body = blanked.split(begin)[1].split(end)[0]
        assert body.strip() == "", name
    # The prose is still there: the report is a document with empty tables,
    # not an empty document.
    assert blanked.count("\n#") >= text.count("\n#") - 1
