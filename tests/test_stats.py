"""Tests for the confidence-interval machinery.

Clotho gives five captions per clip, so the 5,225 evaluation queries are not
independent: they come from 1,045 clusters. Resampling queries individually
produces intervals that are far too narrow, so every interval in this project
resamples clips.
"""

from __future__ import annotations

import numpy as np
import pytest

from clotho_retrieval.metrics.stats import (
    bootstrap_by_group,
    bootstrap_ci,
    cohen_dz,
    compare_conditions,
    compare_metric_table,
    paired_difference,
    significance_of_difference,
)


def test_bootstrap_recovers_the_sample_mean() -> None:
    values = [0.1, 0.4, 0.2, 0.9, 0.3, 0.5]
    result = bootstrap_ci(values, name="R@1", n_resamples=2000)
    assert result.estimate == pytest.approx(np.mean(values))
    assert result.ci_low <= result.estimate <= result.ci_high
    assert result.name == "R@1"


def test_bootstrap_is_reproducible_for_a_fixed_seed() -> None:
    values = list(np.random.default_rng(0).random(40))
    first = bootstrap_ci(values, n_resamples=1000, seed=99)
    second = bootstrap_ci(values, n_resamples=1000, seed=99)
    assert (first.ci_low, first.ci_high) == (second.ci_low, second.ci_high)


def test_bootstrap_of_a_constant_is_degenerate() -> None:
    result = bootstrap_ci([0.42] * 30, n_resamples=500)
    assert result.estimate == pytest.approx(0.42)
    assert result.ci_low == pytest.approx(0.42)
    assert result.ci_high == pytest.approx(0.42)
    assert result.std_error == pytest.approx(0.0)


def test_cluster_resampling_widens_the_interval() -> None:
    """The decisive property: clustered resampling is never narrower than naive.

    Five perfectly correlated queries per clip make the naive interval far too
    confident, which is exactly the mistake this project must not make.
    """
    rng = np.random.default_rng(7)
    per_clip = rng.random(60)                      # 60 independent clip effects
    values: list[float] = []
    groups: list[str] = []
    for i, effect in enumerate(per_clip):
        for _ in range(5):                          # five captions per clip
            values.append(effect)
            groups.append(f"clip{i}")

    naive = bootstrap_ci(values, n_resamples=3000, seed=1)
    clustered = bootstrap_ci(values, groups=groups, n_resamples=3000, seed=1)

    assert clustered.ci_high - clustered.ci_low > naive.ci_high - naive.ci_low
    assert clustered.n_units == 60


def test_group_length_is_validated() -> None:
    with pytest.raises(ValueError, match="one entry per value"):
        bootstrap_ci([1.0, 2.0], groups=["a"], n_resamples=100)


def test_confidence_level_is_validated() -> None:
    with pytest.raises(ValueError, match="confidence_level"):
        bootstrap_ci([1.0], confidence_level=1.5, n_resamples=100)


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="at least one observation"):
        bootstrap_ci([], n_resamples=100)


def test_wider_intervals_for_lower_confidence() -> None:
    values = list(np.random.default_rng(3).random(50))
    narrow = bootstrap_ci(values, confidence_level=0.80, n_resamples=2000)
    wide = bootstrap_ci(values, confidence_level=0.99, n_resamples=2000)
    assert wide.width > narrow.width


def test_bootstrap_by_group_reduces_to_one_value_per_clip() -> None:
    values = [1.0, 1.0, 1.0, 1.0, 1.0, 8.0, 8.0, 8.0, 8.0, 8.0]
    groups = ["a"] * 5 + ["b"] * 5
    result = bootstrap_by_group(values, groups, n_resamples=1000)
    # Per-clip means are 1.0 and 8.0, so the overall mean is 4.5.
    assert result.estimate == pytest.approx(4.5)
    assert result.n_units == 2


def test_paired_difference_removes_between_clip_variance() -> None:
    """Both conditions are scored on the same clips, so pairing is essential."""
    rng = np.random.default_rng(11)
    clip_effect = rng.normal(0.0, 0.4, size=200)
    zero_shot = 0.10 + clip_effect
    fine_tuned = 0.16 + clip_effect + rng.normal(0.0, 0.01, size=200)

    unpaired_spread = float(np.std(zero_shot) + np.std(fine_tuned))
    result = paired_difference(
        fine_tuned, zero_shot, [f"clip{i}" for i in range(200)], n_resamples=2000
    )

    assert result.estimate == pytest.approx(np.mean(fine_tuned - zero_shot))
    # The interval reflects the within-clip improvement only, so it is far
    # tighter than the spread of either condition on its own.
    assert result.width < unpaired_spread


def test_paired_difference_detects_a_real_improvement() -> None:
    rng = np.random.default_rng(5)
    base = rng.random(120)
    improved = base + 0.08
    groups = [f"clip{i // 5}" for i in range(120)]
    result = paired_difference(improved, base, groups, n_resamples=2000)
    assert result.ci_low > 0.0
    assert significance_of_difference(result).startswith("positive")


def test_a_perfectly_paired_difference_still_produces_a_histogram() -> None:
    """A constant difference must not take the whole evaluation down.

    Every replicate is the same number, so the spread is smaller than the
    resolution of a float and numpy refuses to build sixty bins across it.
    The histogram is only ever a picture, and losing it is cheap; the
    ValueError it used to raise was not.
    """
    rng = np.random.default_rng(5)
    base = rng.random(120)
    improved = base + 0.08
    groups = [f"clip{i // 5}" for i in range(120)]
    result = paired_difference(improved, base, groups, n_resamples=500)
    histogram = result.replicate_histogram
    assert histogram["edges"]
    assert histogram["counts"]
    assert sum(histogram["counts"]) == 500
    assert len(histogram["edges"]) == len(histogram["counts"]) + 1


def test_a_histogram_of_replicates_that_never_move_is_still_a_histogram() -> None:
    result = bootstrap_ci([0.5] * 20, n_resamples=200)
    histogram = result.replicate_histogram
    assert len(histogram["edges"]) == len(histogram["counts"]) + 1
    assert sum(histogram["counts"]) == 200


def test_paired_difference_detects_no_change() -> None:
    rng = np.random.default_rng(6)
    base = rng.random(120)
    groups = [f"clip{i // 5}" for i in range(120)]
    result = paired_difference(base, base, groups, n_resamples=2000)
    assert result.estimate == pytest.approx(0.0)
    assert "contains zero" in significance_of_difference(result)


def test_paired_difference_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        paired_difference([1.0, 2.0], [1.0], ["a", "b"], n_resamples=100)


def test_compare_conditions_covers_one_metric() -> None:
    rng = np.random.default_rng(12)
    clip_effect = rng.random(50)
    groups = [f"clip{i}" for i in range(50)]
    comparison = compare_conditions(
        clip_effect * 0.3, clip_effect * 0.2, groups, n_resamples=500
    )

    assert set(comparison) == {
        "fine_tuned",
        "zero_shot",
        "delta_fine_tuned_minus_zero_shot",
    }
    assert comparison["fine_tuned"].estimate > comparison["zero_shot"].estimate
    assert comparison["delta_fine_tuned_minus_zero_shot"].ci_low > 0.0


def test_compare_metric_table_covers_every_shared_metric() -> None:
    rng = np.random.default_rng(12)
    clip_effect = rng.random(50)
    groups = [f"clip{i}" for i in range(50)]
    fine_tuned = {"R@1": clip_effect * 0.3, "R@5": clip_effect * 0.6}
    zero_shot = {"R@1": clip_effect * 0.2, "R@5": clip_effect * 0.5}

    table = compare_metric_table(fine_tuned, zero_shot, groups, n_resamples=500)

    assert set(table) == {"R@1", "R@5"}
    entry = table["R@1"]
    assert entry["fine_tuned"].estimate > entry["zero_shot"].estimate
    assert entry["delta_fine_tuned_minus_zero_shot"].ci_low > 0.0


def test_compare_metric_table_ignores_unshared_metrics() -> None:
    """A metric only one condition computed cannot be compared."""
    table = compare_metric_table(
        {"R@1": [1.0, 0.0], "only_a": [1.0, 1.0]},
        {"R@1": [0.0, 0.0]},
        ["a", "b"],
        n_resamples=200,
    )
    assert set(table) == {"R@1"}


def test_compare_metric_table_without_shared_metrics_raises() -> None:
    with pytest.raises(ValueError, match="no metric names"):
        compare_metric_table({"R@1": [1.0]}, {"R@5": [1.0]}, ["a"], n_resamples=100)


def test_overlapping_intervals_are_detected() -> None:
    rng = np.random.default_rng(13)
    values = list(rng.random(200))
    a = bootstrap_ci(values, n_resamples=1000)
    b = bootstrap_ci(values, n_resamples=1000)
    c = bootstrap_ci([v + 10.0 for v in values], n_resamples=1000)
    assert a.overlaps(b)
    assert not a.overlaps(c)


def test_cohen_dz_is_zero_without_variation() -> None:
    assert cohen_dz([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) == 0.0


def test_cohen_dz_sign_follows_the_difference() -> None:
    a = [0.5, 0.6, 0.55, 0.52, 0.58]
    b = [0.4, 0.45, 0.42, 0.44, 0.41]
    value = cohen_dz(a, b)
    assert value > 1.0


def test_result_serialises_for_the_report() -> None:
    payload = bootstrap_ci([0.1, 0.2, 0.3], name="mAP@10", n_resamples=200).to_dict()
    assert payload["name"] == "mAP@10"
    assert set(payload) >= {"estimate", "ci_low", "ci_high", "confidence_level", "n_units"}
