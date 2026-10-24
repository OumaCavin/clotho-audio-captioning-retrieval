"""Tests for the retrieval summary and the rebuild that produces it.

The summary is derived data. What the retrieval evaluation produces is the
per-query rank of every query under every system, and everything else in the
summary is a function of those ranks: the recall and mAP figures, the
bootstrap intervals, the replicate histograms and the paired zero-shot
versus fine-tuned contrast.

That makes the summary the one artefact in this project that can be rebuilt
without repeating the expensive part of the work, and the rebuild is what
the pipeline runs when the evaluations on disk are current. So the rebuild
has to produce the same summary the evaluation produced, and the tests below
are about that agreement rather than about the arithmetic of the bootstrap,
which the statistics module covers on its own.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from clotho_retrieval.analysis.summary import (
    ConditionArtefacts,
    bootstrap_all,
    compare_pair,
    comparison_rows,
    format_ci,
    per_query_scores,
    rebuild_summary,
    summary_rows,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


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
def rebuild_script():
    return _load_script("rebuild_retrieval_summary")


# -- per-query scores -------------------------------------------------------


def test_per_query_scores_agree_with_the_metrics_module():
    """The bootstrapped vector must be the same statistic as the headline.

    If these diverge the confidence interval describes a different quantity
    from the point estimate, which is the one mistake a results table can hide
    completely.
    """
    from clotho_retrieval.metrics.retrieval_metrics import compute_retrieval_metrics

    ranks = np.array([1, 2, 5, 10, 11, 400])
    scores = per_query_scores(ranks, recall_at=(1, 5, 10), map_at=(10,))
    assert set(scores) == {"R@1", "R@5", "R@10", "mAP@10", "MRR"}
    assert scores["R@1"].tolist() == [1, 0, 0, 0, 0, 0]
    assert scores["R@5"].tolist() == [1, 1, 1, 0, 0, 0]
    assert scores["R@10"].tolist() == [1, 1, 1, 1, 0, 0]
    # AP@10 is 1/rank inside the cut-off and 0 outside it.
    assert scores["mAP@10"].tolist() == [1.0, 0.5, 0.2, 0.1, 0.0, 0.0]
    assert scores["MRR"].tolist() == [1.0, 0.5, 0.2, 0.1, 1 / 11, 1 / 400]
    metrics = compute_retrieval_metrics(
        ranks,
        clip_ids=[f"c{i}" for i in range(6)],
        query_clip_ids=[f"c{i}" for i in range(6)],
        recall_at=(1, 5, 10),
        map_at=(10,),
        report_file_level=False,
    )
    assert float(scores["R@1"].mean()) == metrics.recall_at_k[1]
    assert float(scores["mAP@10"].mean()) == metrics.map_at_k[10]


def test_per_query_scores_respects_the_requested_k_values():
    scores = per_query_scores(np.array([3]), recall_at=(1, 3), map_at=(5,))
    assert "R@3" in scores and "mAP@5" in scores
    assert "R@10" not in scores


# -- intervals ---------------------------------------------------------------


def test_bootstrap_all_is_keyed_by_metric_then_condition():
    scores = {"R@1": np.array([1.0, 0.0, 1.0, 1.0])}
    groups = ["a", "a", "b", "b"]
    out = bootstrap_all(
        scores,
        groups,
        n_resamples=200,
        confidence_level=0.95,
        seed=3407,
        label="zero_shot",
    )
    assert set(out) == {"R@1"}
    entry = out["R@1"]["zero_shot"]
    assert entry["estimate"] == pytest.approx(0.75)
    assert entry["ci_low"] <= entry["estimate"] <= entry["ci_high"]
    # The interval must be reported over clips, not over queries.
    assert entry["n_units"] == 2
    assert entry["unit"] == "clip"


def test_compare_pair_reports_a_paired_delta_with_an_effect_size():
    # Six clips of two queries each, with fine-tuned strictly better on every
    # clip. A fixture in which some clips do not move would let the cluster
    # bootstrap draw an all-zero replicate, and the lower bound would sit on
    # zero for want of clusters rather than for want of effect.
    groups = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f"]
    a = {"R@1": np.ones(12)}
    b = {"R@1": np.array([1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0], dtype=float)}
    out = compare_pair(
        a,
        b,
        groups,
        label_a="fine_tuned",
        label_b="zero_shot",
        n_resamples=200,
        confidence_level=0.95,
        seed=3407,
    )
    entry = out["R@1"]
    assert entry["per_condition"]["fine_tuned"]["estimate"] == pytest.approx(1.0)
    assert entry["per_condition"]["zero_shot"]["estimate"] == pytest.approx(1 / 3)
    delta = entry["per_condition"]["delta_fine_tuned_minus_zero_shot"]
    assert delta["estimate"] == pytest.approx(2 / 3)
    # Every clip improved, so no resample can pull the mean below 0.5.
    assert delta["ci_low"] >= 0.5
    assert "excludes zero" in entry["verdict"]
    assert entry["cohen_dz"] > 0.0


def test_compare_pair_reports_no_difference_when_conditions_are_identical():
    groups = ["a", "a", "b", "b"]
    scores = {"R@1": np.array([1.0, 0.0, 1.0, 1.0])}
    entry = compare_pair(
        scores,
        scores,
        groups,
        label_a="fine_tuned",
        label_b="zero_shot",
        n_resamples=200,
        confidence_level=0.95,
        seed=3407,
    )["R@1"]
    delta = entry["per_condition"]["delta_fine_tuned_minus_zero_shot"]
    assert delta["estimate"] == pytest.approx(0.0)
    assert "not distinguishable from zero" in entry["verdict"]
    assert entry["cohen_dz"] == pytest.approx(0.0)


def test_format_ci_renders_estimate_and_both_limits():
    text = format_ci({"estimate": 0.1234, "ci_low": 0.1, "ci_high": 0.2})
    assert text == "0.1234 [0.1000, 0.2000]"


# -- the rebuild -------------------------------------------------------------


def _artefact(condition: str, ranks: list[int], clips: list[str]) -> ConditionArtefacts:
    """A saved evaluation, in the shape the pipeline writes."""
    system = f"gemma4_e2b_{condition}_dense"
    return ConditionArtefacts(
        condition=condition,
        retrieval_file=Path(f"retrieval_{condition}.json"),
        payload={
            "rows": [{"system": system, "R@1": 0.5}],
            "ranks": {system: ranks},
            "query_clip_ids": {system: clips},
        },
        caption_file=f"captions_{condition}.json",
    )


def test_the_rebuilt_summary_carries_the_bootstrap_histogram():
    """The figure of the bootstrap distribution reads the summary.

    A summary without the replicate histogram is a summary the figure
    cannot draw, and the figure is how the interval is explained. This is
    the reason the rebuild exists at all: a summary written before the
    histogram was kept stayed without one, and the figures stage had
    nothing to draw.
    """
    artefact = _artefact("zero_shot", [1, 2, 1, 3], ["a", "a", "b", "b"])
    summary = rebuild_summary(
        [artefact],
        n_resamples=200,
        confidence_level=0.95,
        seed=3407,
        unit="clip",
    )
    interval = summary["conditions"]["zero_shot"]["intervals"]["R@1"]["zero_shot"]
    histogram = interval["replicate_histogram"]
    assert histogram["edges"], "the histogram has no bin edges"
    assert histogram["counts"], "the histogram has no counts"
    assert sum(histogram["counts"]) == 200
    # The histogram has to describe the same distribution as the interval.
    assert histogram["edges"][0] <= interval["ci_low"]
    assert histogram["edges"][-1] >= interval["ci_high"]


def test_the_rebuilt_summary_reports_the_interval_over_clips():
    artefact = _artefact("zero_shot", [1, 2, 1, 3], ["a", "a", "b", "b"])
    summary = rebuild_summary(
        [artefact], n_resamples=100, confidence_level=0.95, seed=3407, unit="clip"
    )
    interval = summary["conditions"]["zero_shot"]["intervals"]["R@1"]["zero_shot"]
    # Four queries, two clips. An interval over the four queries would be
    # narrower than the data supports.
    assert interval["n_units"] == 2
    assert interval["unit"] == "clip"


def test_the_rebuilt_summary_pairs_only_when_there_are_two_conditions():
    """A difference between one condition and nothing is not a difference."""
    artefact = _artefact("zero_shot", [1, 2, 1, 3], ["a", "a", "b", "b"])
    summary = rebuild_summary(
        [artefact], n_resamples=100, confidence_level=0.95, seed=3407
    )
    assert "comparison" not in summary
    assert comparison_rows(summary) == []


def test_the_rebuilt_summary_pairs_two_conditions_on_the_same_queries():
    clips = ["a", "a", "b", "b"]
    summary = rebuild_summary(
        [
            _artefact("zero_shot", [1, 2, 1, 3], clips),
            _artefact("fine_tuned", [1, 1, 1, 1], clips),
        ],
        n_resamples=200,
        confidence_level=0.95,
        seed=3407,
        unit="clip",
    )
    comparison = summary["comparison"]
    assert comparison["system"] == "dense"
    assert "paired" in comparison["design"]
    delta = comparison["metrics"]["R@1"]["per_condition"][
        "delta_zero_shot_minus_fine_tuned"
    ]
    assert delta["estimate"] == pytest.approx(-0.5)
    assert "excludes zero" in comparison["metrics"]["R@1"]["verdict"]


def test_the_rebuild_refuses_to_pair_two_different_sets_of_queries():
    """A paired interval over different queries is not a paired interval."""
    with pytest.raises(ValueError, match="same queries"):
        rebuild_summary(
            [
                _artefact("zero_shot", [1, 2, 1, 3], ["a", "a", "b", "b"]),
                _artefact("fine_tuned", [1, 1, 1, 1], ["a", "b", "c", "d"]),
            ],
            n_resamples=100,
            confidence_level=0.95,
            seed=3407,
        )


def test_the_rebuild_refuses_an_evaluation_whose_ranks_and_clips_disagree():
    with pytest.raises(ValueError, match="same queries"):
        rebuild_summary(
            [_artefact("zero_shot", [1, 2, 1, 3], ["a", "a", "b"])],
            n_resamples=100,
            confidence_level=0.95,
            seed=3407,
        )


def test_the_summary_rows_cover_the_reported_metrics():
    artefact = _artefact("zero_shot", [1, 2, 1, 3], ["a", "a", "b", "b"])
    summary = rebuild_summary(
        [artefact], n_resamples=100, confidence_level=0.95, seed=3407
    )
    rows = summary_rows(summary)
    assert rows[0].startswith("| Condition | Metric | Score [CI] |")
    assert any("R@1" in row for row in rows)
    assert any("mAP@10" in row for row in rows)


# -- the rebuild script ------------------------------------------------------


def _write_evaluation(
    directory: Path, condition: str, split: str, ranks: list[int], clips: list[str]
) -> None:
    """Write one per-condition evaluation, in the shape the pipeline writes."""
    system = f"gemma4_e2b_{condition}_dense"
    payload = {
        "rows": [{"system": system, "R@1": 0.5}],
        "ranks": {system: ranks},
        "query_clip_ids": {system: clips},
    }
    path = directory / f"retrieval_{condition}_{split}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_the_rebuild_script_writes_a_summary_from_the_saved_evaluations(
    rebuild_script, tmp_path, monkeypatch
):
    clips = ["a", "a", "b", "b"]
    _write_evaluation(tmp_path, "zero_shot", "eval", [1, 2, 1, 3], clips)
    _write_evaluation(tmp_path, "fine_tuned", "eval", [1, 1, 1, 1], clips)
    out = tmp_path / "retrieval_summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rebuild_retrieval_summary.py",
            "--config",
            str(ROOT / "configs" / "default.yaml"),
            "--results",
            str(tmp_path),
            "--split",
            "eval",
            "--out",
            str(out),
        ],
    )
    assert rebuild_script.main() == 0
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert set(summary["conditions"]) == {"zero_shot", "fine_tuned"}
    assert "comparison" in summary
    histogram = summary["conditions"]["zero_shot"]["intervals"]["R@1"]["zero_shot"][
        "replicate_histogram"
    ]
    assert histogram["edges"]


def test_the_rebuild_script_reports_a_missing_evaluation(
    rebuild_script, tmp_path, monkeypatch
):
    """A missing evaluation is reported, not silently skipped.

    A rebuild that quietly produced a summary of one condition would leave
    the report quoting a fine-tuning contrast that is not there.
    """
    _write_evaluation(tmp_path, "zero_shot", "eval", [1, 2, 1, 3], ["a", "a", "b", "b"])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rebuild_retrieval_summary.py",
            "--config",
            str(ROOT / "configs" / "default.yaml"),
            "--results",
            str(tmp_path),
            "--split",
            "eval",
            "--out",
            str(tmp_path / "retrieval_summary.json"),
        ],
    )
    assert rebuild_script.main() == 1
    assert not (tmp_path / "retrieval_summary.json").exists()


def test_the_rebuild_script_keeps_the_caption_file_of_the_summary_it_replaces(
    rebuild_script, tmp_path, monkeypatch
):
    """The record of what was evaluated is worth keeping.

    The artefact does not say which caption file was evaluated, so the
    rebuild carries the value over from the summary it replaces rather than
    writing a blank.
    """
    clips = ["a", "a", "b", "b"]
    _write_evaluation(tmp_path, "zero_shot", "eval", [1, 2, 1, 3], clips)
    _write_evaluation(tmp_path, "fine_tuned", "eval", [1, 1, 1, 1], clips)
    out = tmp_path / "retrieval_summary.json"
    out.write_text(
        json.dumps(
            {
                "conditions": {
                    "zero_shot": {"caption_file": "/data/captions_zero_shot.json"}
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rebuild_retrieval_summary.py",
            "--config",
            str(ROOT / "configs" / "default.yaml"),
            "--results",
            str(tmp_path),
            "--split",
            "eval",
            "--out",
            str(out),
        ],
    )
    assert rebuild_script.main() == 0
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert (
        summary["conditions"]["zero_shot"]["caption_file"]
        == "/data/captions_zero_shot.json"
    )
