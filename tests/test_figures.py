"""Tests for the report figures and the data behind them.

A figure that cannot be checked against its own numbers is a claim rather
than a result, so every renderer here is tested twice: once for the picture
it writes, and once for the dataset it returns. The second is the one that
matters, because the dataset is what a reader checks the panel against, and
because a renderer that plots the right shape from the wrong numbers is
indistinguishable from a correct one by looking at it.

The renderers can only fail at draw time, so they are exercised against
synthetic payloads shaped exactly like the artefacts the pipeline writes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clotho_retrieval.analysis.figures import (
    REJECTED_FIGURES,
    _step_axis_label,
    collect_system_rows,
    normalise_system_row,
    render_bootstrap_distributions,
    render_caption_examples,
    render_caption_metrics,
    render_caption_quality_vs_rank,
    render_compute_cost,
    render_condition_gap,
    render_failure_modes,
    render_failure_rank_matrix,
    render_rank_distribution,
    render_retrieval_comparison,
    render_score_distribution,
    render_training_history,
    write_dataset,
)

matplotlib = pytest.importorskip("matplotlib")


# -- the payloads the pipeline writes --------------------------------------
def _system_row(name: str, r1: float = 0.05, r5: float = 0.10, r10: float = 0.15):
    """A row in the flat shape the summary table is built from."""
    return {
        "system": name,
        "R@1": r1,
        "R@5": r5,
        "R@10": r10,
        "mAP@10": r10 / 3,
        "MRR": r1 * 2,
        "median_rank": 12,
        "mean_rank": 40.5,
        "n_queries": 60,
        "gallery_size": 12,
    }


def _nested_system_row(name: str, r1: float = 0.05):
    """A row in the nested shape the per-system metrics carry."""
    return {
        "system": name,
        "recall_at_k": {"1": r1, "5": 0.1, "10": 0.15},
        "map_at_k": {"10": 0.05},
    }


def _interval(replicate: bool = True) -> dict:
    """An interval block, with the replicate histogram the bootstrap figure needs."""
    block = {
        "estimate": 0.25,
        "ci_low": 0.15,
        "ci_high": 0.35,
        "confidence_level": 0.95,
        "n_resamples": 200,
        "n_units": 12,
        "unit": "clip",
    }
    if replicate:
        block["replicate_histogram"] = {
            "edges": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "counts": [5, 30, 100, 55, 10],
        }
    return block


def _summary_payload() -> dict:
    """A retrieval summary shaped exactly like the one the pipeline writes."""
    return {
        "conditions": {
            "zero_shot": {
                "systems": [_system_row("gemma4_e2b_zero_shot_dense", 0.05, 0.10, 0.15)],
                "intervals": {"R@1": {"zero_shot": _interval()}},
            },
            "fine_tuned": {
                "systems": [_system_row("gemma4_e2b_fine_tuned_dense", 0.20, 0.35, 0.50)],
                "intervals": {"R@1": {"fine_tuned": _interval()}},
            },
        },
        "comparison": {
            "system": "gemma4_e2b_dense",
            "design": "paired percentile bootstrap over clips",
            "metrics": {
                metric: {
                    "per_condition": {
                        "zero_shot": _interval(),
                        "fine_tuned": _interval(),
                        "delta_fine_tuned_minus_zero_shot": {
                            "estimate": 0.15,
                            "ci_low": 0.08,
                            "ci_high": 0.22,
                            "confidence_level": 0.95,
                            "n_resamples": 200,
                            "n_units": 12,
                            "unit": "clip",
                        },
                    },
                    "cohen_dz": 0.9,
                    "verdict": "fine_tuned is better",
                }
                for metric in ("R@1", "R@5", "R@10", "mAP@10")
            },
        },
    }


def _failure_report(system: str = "gemma4_e2b_fine_tuned_dense") -> dict:
    return {
        "system": system,
        "n_queries": 60,
        "n_failures": 45,
        "category_counts": {
            "caption_omits_detail": 30,
            "ambiguous_gallery": 10,
            "lexical_mismatch": 5,
        },
        "category_shares": {
            "caption_omits_detail": 0.67,
            "ambiguous_gallery": 0.22,
            "lexical_mismatch": 0.11,
        },
        "mean_rank_by_category": {
            "caption_omits_detail": 257.6,
            "ambiguous_gallery": 58.5,
            "lexical_mismatch": 43.5,
        },
        "mean_margin_failures": 0.29,
        "mean_margin_successes": 0.07,
    }


# -- payload normalisation ---------------------------------------------------
def test_normalise_system_row_flattens_the_nested_recall() -> None:
    """The two shapes of a system row have to end up in the same place.

    A figure that reads only one of them silently loses half its systems,
    which is what happened to ``retrieval_comparison.png``: it looked for
    the nested shape in a payload that held the flat one and reported no
    systems at all.
    """
    row = normalise_system_row(_nested_system_row("dense"))
    assert row["R@1"] == 0.05
    assert row["R@5"] == 0.1
    assert row["R@10"] == 0.15
    assert row["mAP@10"] == 0.05


def test_normalise_system_row_leaves_the_flat_shape_alone() -> None:
    row = normalise_system_row(_system_row("dense"))
    assert row["R@1"] == 0.05
    assert row["system"] == "dense"


def test_collect_system_rows_finds_the_rows_under_every_condition() -> None:
    """The summary nests the rows under ``conditions``, not at the top level."""
    payload = _summary_payload()
    rows = collect_system_rows(payload)
    names = {row["system"] for row in rows}
    assert names == {
        "gemma4_e2b_zero_shot_dense",
        "gemma4_e2b_fine_tuned_dense",
    }


def test_collect_system_rows_finds_the_top_level_rows() -> None:
    payload = {"systems": [_system_row("a")], "rows": [_system_row("b")]}
    names = {row["system"] for row in collect_system_rows(payload)}
    assert names == {"a", "b"}


def test_collect_system_rows_deduplicates_by_system_name() -> None:
    """The per-system artefact holds the same systems twice, under two keys."""
    payload = {"systems": [_system_row("a")], "rows": [_system_row("a")]}
    rows = collect_system_rows(payload)
    assert [row["system"] for row in rows] == ["a"]


def test_collect_system_rows_ignores_a_payload_with_nothing_in_it() -> None:
    assert collect_system_rows({}) == []
    assert collect_system_rows({"systems": "not a list"}) == []


# -- the retrieval comparison ------------------------------------------------
def test_the_retrieval_figure_finds_the_systems_in_a_nested_summary(tmp_path: Path) -> None:
    """The figure that was silently skipped is the one this guards.

    The payload holds the rows under ``conditions``, and the figure used to
    look for them at the top level, so it reported no systems and wrote no
    picture while the stage reported success.
    """
    out = tmp_path / "retrieval_comparison.png"
    dataset = render_retrieval_comparison(_summary_payload(), out)
    assert dataset is not None, "the summary holds two systems with recall values"
    assert out.exists() and out.stat().st_size > 1000
    assert len(dataset["systems"]) == 2


def test_the_retrieval_figure_returns_nothing_when_there_is_nothing_to_plot(
    tmp_path: Path,
) -> None:
    """No systems means no picture, not an empty one."""
    assert render_retrieval_comparison({"systems": []}, tmp_path / "r.png") is None
    assert not (tmp_path / "r.png").exists()


def test_the_retrieval_figure_skips_a_system_missing_a_recall_value(tmp_path: Path) -> None:
    payload = {
        "systems": [
            _system_row("complete"),
            {"system": "no_r@5", "R@1": 0.1},
        ]
    }
    dataset = render_retrieval_comparison(payload, tmp_path / "r.png")
    assert dataset is not None
    assert [row["system"] for row in dataset["systems"]] == ["complete"]


def test_the_retrieval_dataset_carries_the_recall_it_plotted(tmp_path: Path) -> None:
    """The panel and the dataset must agree, or the dataset is decoration."""
    dataset = render_retrieval_comparison(_summary_payload(), tmp_path / "r.png")
    assert dataset is not None
    by_name = {row["system"]: row for row in dataset["systems"]}
    fine = by_name["gemma4_e2b_fine_tuned_dense"]
    assert fine["recall"]["R@1"] == 0.20
    assert fine["recall"]["R@10"] == 0.50
    assert dataset["published_reference"]["R@1"] > 0


# -- the condition gap -------------------------------------------------------
def test_the_condition_gap_recovers_the_labels_from_the_delta_key(tmp_path: Path) -> None:
    """The label pair is encoded in the key, so no order may be assumed."""
    dataset = render_condition_gap(_summary_payload(), tmp_path / "gap.png")
    assert dataset is not None
    assert dataset["delta_key"] == "delta_fine_tuned_minus_zero_shot"
    assert dataset["conditions"] == ["fine_tuned", "zero_shot"]


def test_the_condition_gap_reads_the_labels_the_other_way_round(tmp_path: Path) -> None:
    payload = {
        "comparison": {
            "metrics": {
                "R@1": {
                    "per_condition": {
                        "zero_shot": {"estimate": 0.1, "ci_low": 0.05, "ci_high": 0.15},
                        "fine_tuned": {"estimate": 0.2, "ci_low": 0.15, "ci_high": 0.25},
                        "delta_zero_shot_minus_fine_tuned": {
                            "estimate": -0.1, "ci_low": -0.15, "ci_high": -0.05,
                        },
                    }
                }
            }
        }
    }
    dataset = render_condition_gap(payload, tmp_path / "gap.png")
    assert dataset is not None
    assert dataset["conditions"] == ["zero_shot", "fine_tuned"]
    assert dataset["metrics"]["R@1"]["difference"] == pytest.approx(-0.1)


def test_the_condition_gap_reports_the_interval_it_drew(tmp_path: Path) -> None:
    dataset = render_condition_gap(_summary_payload(), tmp_path / "gap.png")
    assert dataset is not None
    entry = dataset["metrics"]["R@1"]
    assert entry["ci_low"] == pytest.approx(0.08)
    assert entry["ci_high"] == pytest.approx(0.22)
    assert entry["cohen_dz"] == pytest.approx(0.9)


def test_the_condition_gap_returns_nothing_without_a_comparison(tmp_path: Path) -> None:
    assert render_condition_gap({}, tmp_path / "gap.png") is None


# -- the failure modes -------------------------------------------------------
def test_the_failure_figure_normalises_counts_to_shares(tmp_path: Path) -> None:
    dataset = render_failure_modes(
        {"fine_tuned": _failure_report()}, tmp_path / "f.png"
    )
    assert dataset is not None
    fine_tuned = dataset["systems"]["gemma4_e2b_fine_tuned_dense"]
    assert fine_tuned["n_failures"] == 45
    by_name = {row["category"]: row for row in fine_tuned["categories"]}
    assert by_name["caption_omits_detail"]["share"] == pytest.approx(30 / 45)
    # The categories are ordered by how many failures they account for.
    assert [row["category"] for row in fine_tuned["categories"]][0] == (
        "caption_omits_detail"
    )


def test_the_failure_figure_keeps_the_conditions_apart(tmp_path: Path) -> None:
    """The two conditions fail differently, so their numbers must not be mixed.

    The share is of the condition's own failures, and the figure says which
    condition each row belongs to, because a panel that does not name its
    condition is a number without a meaning.
    """
    zero_shot = _failure_report(system="gemma4_e2b_zero_shot_dense")
    zero_shot["category_counts"] = {"caption_omits_detail": 10, "ambiguous_gallery": 20}
    zero_shot["n_failures"] = 30

    dataset = render_failure_modes(
        {"zero_shot": zero_shot, "fine_tuned": _failure_report()},
        tmp_path / "f.png",
    )

    assert dataset is not None
    systems = dataset["systems"]
    assert set(systems) == {
        "gemma4_e2b_zero_shot_dense",
        "gemma4_e2b_fine_tuned_dense",
    }
    # The zero-shot share is of the zero-shot failures, not of all of them.
    by_name = {
        row["category"]: row for row in systems["gemma4_e2b_zero_shot_dense"]["categories"]
    }
    assert by_name["ambiguous_gallery"]["share"] == pytest.approx(20 / 30)
    assert systems["gemma4_e2b_fine_tuned_dense"]["n_failures"] == 45


def test_the_failure_figure_returns_nothing_without_categories(tmp_path: Path) -> None:
    assert render_failure_modes(
        {"fine_tuned": {"category_counts": {}}}, tmp_path / "f.png"
    ) is None


# -- the captions ------------------------------------------------------------
def test_the_caption_figure_records_the_length_and_the_specificity(tmp_path: Path) -> None:
    payloads = {
        "zero_shot": {
            "captions": [
                {"file_name": "a.wav", "caption": "Birds chirping in a quiet garden"},
                {"file_name": "b.wav", "caption": "Some background noise is heard"},
            ]
        },
        "fine_tuned": {
            "captions": [
                {"file_name": "a.wav", "caption": "A lawnmower cuts grass near a hedge"},
            ]
        },
    }
    dataset = render_caption_examples(payloads, tmp_path / "c.png")
    assert dataset is not None
    zero = dataset["conditions"]["zero_shot"]
    assert zero["n_clips"] == 2
    assert zero["mean_length"] == pytest.approx((6.0 + 5.0) / 2)
    assert "specificity_histogram" in zero


def test_the_caption_figure_returns_nothing_without_captions(tmp_path: Path) -> None:
    assert render_caption_examples({"zero_shot": {"captions": []}}, tmp_path / "c.png") is None


def test_the_caption_metrics_figure_records_the_scores_and_the_skips(
    tmp_path: Path,
) -> None:
    """The skipped metrics belong in the dataset, not only in the log.

    A score that could not be computed has to be visible next to the ones
    that could, or the reader cannot tell a low score from a missing one.
    """
    payloads = {
        "zero_shot": {
            "metrics": {"BLEU1": 0.31, "BLEU4": 0.08},
            "skipped": {"SPICE": "the spice jar is missing"},
            "implementations": {"tokenisation": "whitespace"},
            "per_clip": {"a": {"caption_words": 7.0}},
        },
        "fine_tuned": {
            "metrics": {"BLEU1": 0.42, "BLEU4": 0.15},
            "skipped": {},
            "implementations": {"tokenisation": "Stanford PTB"},
            "per_clip": {"a": {"caption_words": 11.0}},
        },
    }
    dataset = render_caption_metrics(payloads, tmp_path / "m.png")
    assert dataset is not None
    assert dataset["metrics"] == ["BLEU1", "BLEU4"]
    assert dataset["conditions"]["zero_shot"]["BLEU1"] == 0.31
    assert dataset["skipped"]["zero_shot"]["SPICE"] == "the spice jar is missing"
    assert dataset["implementations"]["fine_tuned"]["tokenisation"] == "Stanford PTB"


def test_the_caption_metrics_figure_returns_nothing_without_metrics(tmp_path: Path) -> None:
    assert render_caption_metrics({"zero_shot": {"metrics": {}}}, tmp_path / "m.png") is None


# -- the training curve ------------------------------------------------------
def _training_history() -> dict:
    return {
        "run_name": "gemma4-e2b-clotho-lora",
        "n_records": 12,
        "records": [
            {"loss": 6.7 - index * 0.4, "learning_rate": 2e-4, "epoch": index / 4, "step": index * 10}
            for index in range(10)
        ]
        + [
            {"eval_loss": 1.9 - index * 0.2, "epoch": index + 1, "step": (index + 1) * 40}
            for index in range(2)
        ],
        "final": {"train_loss": 1.7, "eval_loss": 1.8},
    }


def test_the_training_curve_is_drawn_from_the_trainers_own_log(tmp_path: Path) -> None:
    out = tmp_path / "training_history.png"
    dataset = render_training_history(_training_history(), out)
    assert dataset is not None
    assert out.exists() and out.stat().st_size > 1000
    assert dataset["run_name"] == "gemma4-e2b-clotho-lora"
    assert dataset["n_records"] == 12
    assert dataset["final"]["eval_loss"] == 1.8


def test_the_training_curve_returns_nothing_without_records(tmp_path: Path) -> None:
    assert render_training_history({"records": []}, tmp_path / "t.png") is None


def test_the_axis_says_when_it_counts_events_rather_than_steps() -> None:
    """A figure that mislabels its own axis is a claim rather than a result.

    A history recovered from a printed log says where its step axis came
    from. Where the axis is a count of log events rather than a count of
    steps, the label has to say that.
    """
    assert _step_axis_label("progress bar") == "Step"
    assert _step_axis_label("epoch") == "Step"
    assert _step_axis_label("record ordinal") == "Log event"


# -- the rank distribution ---------------------------------------------------
def test_the_rank_distribution_puts_a_bucket_on_the_axis(tmp_path: Path) -> None:
    """The x axis is the rank bucket, and the systems are the bars in it.

    The heights are per-bucket shares, so the positions have to be per-bucket
    too. With one position per system the two axes disagree and the draw
    fails outright.
    """
    systems = {
        "gemma4_e2b_zero_shot_dense": [1, 2, 3, 5, 11, 400, 900],
        "gemma4_e2b_fine_tuned_dense": [1, 1, 2, 4, 9, 20, 60],
    }
    dataset = render_rank_distribution(systems, tmp_path / "r.png")
    assert dataset is not None
    assert dataset["buckets"][0] == "1"
    assert dataset["systems"]["gemma4_e2b_fine_tuned_dense"]["top1_share"] == (
        pytest.approx(2 / 7)
    )
    # The bucket shares of a system add up to one.
    shares = dataset["systems"]["gemma4_e2b_zero_shot_dense"]["shares"]
    assert sum(shares.values()) == pytest.approx(1.0)


def test_the_rank_distribution_returns_nothing_without_ranks(tmp_path: Path) -> None:
    assert render_rank_distribution({}, tmp_path / "r.png") is None


# -- the bootstrap distributions ---------------------------------------------
def test_the_bootstrap_figure_plots_the_replicates_behind_the_interval(
    tmp_path: Path,
) -> None:
    """A percentile interval is a statement about a distribution."""
    dataset = render_bootstrap_distributions(_summary_payload(), tmp_path / "b.png")
    assert dataset is not None
    assert dataset["series"], "the summary carries replicate histograms"
    first = next(iter(dataset["series"].values()))
    assert first["edges"] and first["counts"]
    assert first["estimate"] == pytest.approx(0.25)
    # A histogram has one more edge than it has counts.
    assert len(first["edges"]) == len(first["counts"]) + 1


def test_the_bootstrap_figure_trims_a_histogram_whose_lengths_disagree(
    tmp_path: Path,
) -> None:
    """A malformed artefact must not take the figures stage down with it.

    The edges and the counts are written by different code paths, and a
    disagreement between them is a warning about one interval, not a reason
    to lose every figure.
    """
    payload = {
        "conditions": {
            "zero_shot": {
                "intervals": {
                    "R@1": {
                        "zero_shot": {
                            "estimate": 0.25,
                            "ci_low": 0.15,
                            "ci_high": 0.35,
                            "replicate_histogram": {
                                "edges": [0.0, 0.1, 0.2, 0.3, 0.4],
                                "counts": [5, 30, 100, 55, 10],
                            },
                        }
                    }
                }
            }
        }
    }
    dataset = render_bootstrap_distributions(payload, tmp_path / "b.png")
    assert dataset is not None
    first = next(iter(dataset["series"].values()))
    assert len(first["edges"]) == len(first["counts"]) + 1


def test_the_bootstrap_figure_skips_an_empty_histogram(tmp_path: Path) -> None:
    payload = {
        "conditions": {
            "zero_shot": {
                "intervals": {
                    "R@1": {
                        "zero_shot": {
                            "replicate_histogram": {"edges": [], "counts": []},
                        }
                    }
                }
            }
        }
    }
    assert render_bootstrap_distributions(payload, tmp_path / "b.png") is None


def test_the_bootstrap_figure_returns_nothing_without_histograms(tmp_path: Path) -> None:
    assert render_bootstrap_distributions({"conditions": {}}, tmp_path / "b.png") is None


# -- caption quality against rank --------------------------------------------
def test_the_quality_against_rank_figure_correlates_on_the_same_clips(
    tmp_path: Path,
) -> None:
    """Better captions should retrieve better, so the correlation is negative.

    ``mean_rank`` is the average rank of the clip's five queries, and a lower
    rank is a better one, so a better caption has to produce a negative
    correlation with it.
    """
    quality = {
        f"clip{index}": {"BLEU4": 0.6 - 0.1 * index, "caption_words": 12.0 - index}
        for index in range(6)
    }
    ranks = {f"clip{index}": [index + 1] * 5 for index in range(6)}
    dataset = render_caption_quality_vs_rank(
        {"fine_tuned": quality}, {"fine_tuned": ranks}, tmp_path / "q.png"
    )
    assert dataset is not None
    condition = dataset["conditions"]["fine_tuned"]
    assert condition["n_clips"] == 6
    correlation = condition["spearman"]["BLEU4"]["mean_rank"]
    assert correlation == pytest.approx(-1.0)


def test_the_quality_against_rank_figure_reads_each_condition_against_its_own_ranks(
    tmp_path: Path,
) -> None:
    """A condition's captions are read against its own retriever's ranks.

    Reading the fine-tuned captions against the zero-shot ranks would answer
    a question nobody asked, and would answer it wrongly.
    """
    quality = {f"clip{index}": {"BLEU4": 0.6 - 0.1 * index} for index in range(6)}
    zero_shot_ranks = {f"clip{index}": [index + 1] * 5 for index in range(6)}
    fine_tuned_ranks = {f"clip{index}": [6 - index] * 5 for index in range(6)}

    dataset = render_caption_quality_vs_rank(
        {"zero_shot": quality, "fine_tuned": quality},
        {"zero_shot": zero_shot_ranks, "fine_tuned": fine_tuned_ranks},
        tmp_path / "q.png",
    )

    assert dataset is not None
    conditions = dataset["conditions"]
    assert conditions["zero_shot"]["spearman"]["BLEU4"]["mean_rank"] == pytest.approx(-1.0)
    assert conditions["fine_tuned"]["spearman"]["BLEU4"]["mean_rank"] == pytest.approx(1.0)


def test_the_quality_against_rank_figure_needs_three_clips(tmp_path: Path) -> None:
    """Two clips give a correlation of one whatever the data says."""
    quality = {"a": {"BLEU4": 0.1}, "b": {"BLEU4": 0.9}}
    ranks = {"a": [1], "b": [50]}
    assert render_caption_quality_vs_rank(
        {"fine_tuned": quality}, {"fine_tuned": ranks}, tmp_path / "q.png"
    ) is None


# -- the failure rank matrix -------------------------------------------------
def test_the_failure_matrix_places_a_category_by_its_mean_rank(tmp_path: Path) -> None:
    report = _failure_report()
    ranks = {f"clip{index}": [index + 1] for index in range(6)}
    dataset = render_failure_rank_matrix(
        {"fine_tuned": report},
        {"gemma4_e2b_fine_tuned_dense": ranks},
        tmp_path / "x.png",
    )
    assert dataset is not None
    matrix = dataset["systems"]["gemma4_e2b_fine_tuned_dense"]
    assert matrix["categories"] == [
        "caption_omits_detail",
        "ambiguous_gallery",
        "lexical_mismatch",
    ]
    # A category is placed in the bucket that holds its mean rank.
    placed = matrix["matrix"]["lexical_mismatch"]
    assert sum(placed.values()) == 5


def test_the_failure_matrix_skips_a_condition_without_ranks_of_its_own(
    tmp_path: Path,
) -> None:
    """A category's mean rank is a statement about its own system.

    Placing the fine-tuned categories in the buckets of the zero-shot ranks
    would describe a ranking that never happened.
    """
    dataset = render_failure_rank_matrix(
        {"fine_tuned": _failure_report()},
        {"gemma4_e2b_zero_shot_dense": {"clip0": [1]}},
        tmp_path / "x.png",
    )
    assert dataset is None


def test_the_failure_matrix_returns_nothing_without_failures(tmp_path: Path) -> None:
    assert render_failure_rank_matrix(
        {"fine_tuned": {"category_counts": {}}}, {}, tmp_path / "x.png"
    ) is None


# -- the compute cost --------------------------------------------------------
def test_the_cost_figure_reports_the_time_and_the_memory_of_each_stage(
    tmp_path: Path,
) -> None:
    report = {
        "stages": [
            {"stage": "caption_zero_shot", "wall_clock_s": 820.0, "peak_gpu_gb": 12.5},
            {"stage": "finetune", "wall_clock_s": 420.0, "peak_gpu_gb": 28.0},
            {"stage": "retrieval", "wall_clock_s": 95.0, "peak_gpu_gb": 4.0},
        ],
        "total": {"wall_clock_s": 1335.0},
    }
    dataset = render_compute_cost(report, tmp_path / "c.png")
    assert dataset is not None
    # The stages keep the order of the report, and each one names itself.
    stages = {stage["stage"]: stage for stage in dataset["stages"]}
    assert stages["finetune"]["wall_clock_s"] == 420.0
    assert stages["finetune"]["peak_gpu_gb"] == 28.0
    assert stages["caption_zero_shot"]["wall_clock_s"] == 820.0


def test_the_cost_figure_returns_nothing_without_stages(tmp_path: Path) -> None:
    assert render_compute_cost({"stages": []}, tmp_path / "c.png") is None


# -- the dataset files -------------------------------------------------------
def test_the_dataset_is_written_as_json_with_sorted_keys(tmp_path: Path) -> None:
    """Two runs that produced the same numbers produce the same bytes."""
    path = write_dataset({"b": 2, "a": 1}, tmp_path / "data" / "d.json")
    assert path.exists()
    assert path.read_text(encoding="utf-8") == json.dumps(
        {"b": 2, "a": 1}, indent=2, sort_keys=True
    )


# -- the score distribution --------------------------------------------------
def _failure_report_with_margins() -> dict:
    """A failure report carrying the score-margin distribution."""
    report = _failure_report()
    report["score_margin"] = {
        "definition": (
            "score of the best competing clip minus the score of the correct "
            "clip, for every query; positive means another clip won"
        ),
        "n_queries": 60,
        "edges": [-0.4, -0.2, 0.0, 0.2, 0.4],
        "counts": [10, 20, 15, 15],
        "share_correct_clip_won_outright": 0.5,
        "share_correct_clip_tied_at_top": 0.0,
        "share_distractor_won": 0.5,
        "median": 0.01,
        "mean": 0.02,
        "min": -0.4,
        "max": 0.4,
    }
    return report


def test_the_score_distribution_plots_the_counts_it_was_given(
    tmp_path: Path,
) -> None:
    """The dataset has to carry the histogram the panel was drawn from."""
    dataset = render_score_distribution(
        {"failures_gemma4_e2b_dense": _failure_report_with_margins()},
        tmp_path / "s.png",
    )
    assert dataset is not None
    system = dataset["systems"]["gemma4_e2b_fine_tuned_dense"]
    assert system["counts"] == [10, 20, 15, 15]
    assert system["edges"] == [-0.4, -0.2, 0.0, 0.2, 0.4]
    assert sum(system["counts"]) == 60


def test_the_score_distribution_records_the_share_that_was_beaten(
    tmp_path: Path,
) -> None:
    """The reader needs the share of queries a distractor beat."""
    dataset = render_score_distribution(
        {"failures_gemma4_e2b_dense": _failure_report_with_margins()},
        tmp_path / "s.png",
    )
    assert dataset is not None
    system = dataset["systems"]["gemma4_e2b_fine_tuned_dense"]
    assert system["share_distractor_won"] == 0.5
    assert system["share_correct_clip_won_outright"] == 0.5


def test_the_score_distribution_draws_one_panel_per_system(
    tmp_path: Path,
) -> None:
    """Two systems give two panels and two entries in the dataset."""
    other = _failure_report_with_margins()
    other["system"] = "gemma4_e2b_zero_shot_dense"
    dataset = render_score_distribution(
        {
            "failures_a": _failure_report_with_margins(),
            "failures_b": other,
        },
        tmp_path / "s.png",
    )
    assert dataset is not None
    assert set(dataset["systems"]) == {
        "gemma4_e2b_fine_tuned_dense",
        "gemma4_e2b_zero_shot_dense",
    }


def test_the_score_distribution_returns_nothing_without_one(tmp_path: Path) -> None:
    """A report with no distribution in it has nothing to draw."""
    assert render_score_distribution({"failures": _failure_report()}, tmp_path / "s.png") is None
    assert render_score_distribution({}, tmp_path / "s.png") is None


# -- the rejected figures ----------------------------------------------------
def test_every_rejected_figure_carries_a_reason() -> None:
    """An omission that is on the record is a decision; one that is not is a gap."""
    assert REJECTED_FIGURES
    for name, reason in REJECTED_FIGURES.items():
        assert name.endswith(".png"), name
        assert len(reason) > 40, f"{name} has no usable reason"


def test_the_rejected_figures_are_not_the_ones_the_project_produces() -> None:
    """A figure cannot be both rejected and produced."""
    produced = {
        "retrieval_comparison.png",
        "condition_gap.png",
        "bootstrap_distributions.png",
        "failure_modes.png",
        "score_distribution.png",
        "caption_examples.png",
        "caption_metrics.png",
        "training_history.png",
        "rank_distribution.png",
        "caption_quality_vs_rank.png",
        "failure_rank_matrix.png",
        "compute_cost.png",
    }
    assert not produced & set(REJECTED_FIGURES)


def test_every_candidate_figure_is_either_made_or_declined() -> None:
    """Each candidate is produced or declined with a reason, never silently dropped.

    The candidate list came from outside the project, so the only way to be
    sure none of them was quietly forgotten is to check every name against
    both lists. A name in neither is an omission nobody decided on.
    """
    candidates = {
        "bootstrap_distributions.png",
        "calibration_comparison.png",
        "confusion_matrix.png",
        "correlation_matrix.png",
        "eda_report.json",
        "fairness_analysis.png",
        "localizers_analysis.png",
        "precision_recall_curve.png",
        "reliability_diagram_calibrated.png",
        "reliability_diagram_uncalibrated.png",
        "roc_curve.png",
        "score_distribution.png",
        "training_history.png",
    }
    produced = {
        "retrieval_comparison.png",
        "condition_gap.png",
        "bootstrap_distributions.png",
        "failure_modes.png",
        "score_distribution.png",
        "caption_examples.png",
        "caption_metrics.png",
        "training_history.png",
        "rank_distribution.png",
        "caption_quality_vs_rank.png",
        "failure_rank_matrix.png",
        "compute_cost.png",
        # The manifest is not a figure, but it is the artefact that names the
        # figures and their datasets.
        "eda_report.json",
    }
    declined = set(REJECTED_FIGURES)
    assert not candidates - produced - declined, "a candidate was silently dropped"
