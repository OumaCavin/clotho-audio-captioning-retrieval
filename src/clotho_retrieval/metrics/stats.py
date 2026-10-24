"""Bootstrap confidence intervals and paired condition comparison.

The subtlety that matters here is the resampling unit. Clotho gives five human
captions for every clip, and those five are not independent draws: they
describe the same recording and they overlap heavily in vocabulary. Resampling
all 5,225 queries as if they were independent understates the variance and
produces intervals that are far too narrow. The default here resamples whole
clips and moves all five of a clip's queries together.

For the same reason, zero-shot and fine-tuned conditions are compared with a
paired bootstrap over clips rather than two independent intervals, since the
paired design cancels the between-clip variance that dominates the
comparison.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: One series of per-observation scores. The retrieval evaluation builds its
#: metric series as NumPy arrays, and every function here converts its input
#: to an array anyway, so an array is accepted wherever a sequence is.
ScoreSeries = Sequence[float] | np.ndarray


@dataclass
class BootstrapResult:
    """A point estimate with a percentile bootstrap interval."""

    name: str
    estimate: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n_resamples: int
    n_units: int
    unit: str
    #: The bootstrap replicates, kept as a histogram.
    #:
    #: A percentile interval is a statement about a distribution of
    #: estimates, and the distribution is the more informative object: it
    #: shows whether the interval is narrow because the estimate is stable
    #: or because it was cut from a distribution with a long tail. Keeping
    #: the replicates means the report can show how its interval was
    #: derived and a reader can check it, instead of taking the two
    #: numbers on trust.
    #:
    #: A histogram rather than the raw replicates, because ten thousand
    #: floats per interval would make the summary file large enough that
    #: reading it becomes the problem. For a discrete statistic such as
    #: recall the distribution is concentrated on a few values, and the
    #: histogram shows that honestly.
    replicate_histogram: dict[str, list[float]] = field(default_factory=dict)

    @property
    def std_error(self) -> float:
        return (self.ci_high - self.ci_low) / 2 / 1.039  # approx. normal 95% factor

    @property
    def width(self) -> float:
        return self.ci_high - self.ci_low

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ci_width"] = self.width
        return payload

    def overlaps(self, other: BootstrapResult) -> bool:
        """Whether two intervals overlap.

        Overlap is a weak test and is easy to over-read: two intervals that
        barely touch are not evidence of no difference. Use
        :func:`compare_conditions` for a proper paired test.
        """
        return not (self.ci_high < other.ci_low or other.ci_high < self.ci_low)


#: The number of bins in a replicate histogram.
HISTOGRAM_BINS = 60


def _replicate_histogram(replicates: np.ndarray) -> dict[str, list[float]]:
    """Summarise bootstrap replicates as a histogram of plain lists.

    The number of bins follows the data rather than being fixed. A fixed
    count asks numpy for bins narrower than the spread of the replicates,
    and numpy refuses to build them: a bootstrap of a nearly constant
    statistic produces exactly that, and the ValueError it raises would
    take the whole evaluation down with the histogram that was only ever
    meant to be a picture. So the count is halved until numpy can build
    the bins, and one bin is always possible.
    """
    if replicates.size == 0:
        return {"edges": [], "counts": []}
    finite = replicates[np.isfinite(replicates)]
    if finite.size == 0:
        return {"edges": [], "counts": []}
    bins = max(1, min(HISTOGRAM_BINS, int(finite.size)))
    while bins > 1:
        try:
            counts, edges = np.histogram(finite, bins=bins)
        except ValueError:
            bins = max(1, bins // 2)
            continue
        return {"edges": edges.tolist(), "counts": counts.tolist()}
    counts, edges = np.histogram(finite, bins=1)
    return {"edges": edges.tolist(), "counts": counts.tolist()}


def _group_indices(keys: Sequence[str]) -> dict[str, np.ndarray]:
    """Map each resampling unit to the indices of its members."""
    grouped: dict[str, list[int]] = {}
    for index, key in enumerate(keys):
        grouped.setdefault(str(key), []).append(index)
    return {key: np.asarray(indices) for key, indices in grouped.items()}


def bootstrap_ci(
    values: ScoreSeries,
    *,
    name: str = "value",
    groups: Sequence[str] | None = None,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 3407,
    unit: str = "clip",
) -> BootstrapResult:
    """Percentile bootstrap interval for the mean of ``values``.

    Args:
        values: Per-observation statistic.
        name: Label used in the results table.
        groups: Resampling unit identifier per observation. Observations
            sharing a group are resampled together. ``None`` resamples
            individual observations, which is only correct when they really
            are independent.
        n_resamples: Bootstrap replicates.
        confidence_level: Central interval mass, e.g. 0.95 for a 95% interval.
        seed: Fixed for reproducibility.
        unit: Description of the resampling unit, recorded in the result.

    Returns:
        A :class:`BootstrapResult`.
    """
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("bootstrap_ci() requires at least one observation.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1.")

    rng = np.random.default_rng(seed)
    point_estimate = float(np.mean(array))

    if groups is None:
        n_units = array.size
        replicate_estimates = _resample_rows(array, n_units, n_resamples, rng)
    else:
        if len(groups) != array.size:
            raise ValueError("groups must have one entry per value.")
        members = _group_indices(groups)
        unit_keys = list(members.keys())
        n_units = len(unit_keys)
        replicate_estimates = np.empty(n_resamples, dtype=float)
        for r in range(n_resamples):
            picks = rng.integers(0, n_units, size=n_units)
            replicate_estimates[r] = float(
                np.mean(array[np.concatenate([members[unit_keys[p]] for p in picks])])
            )

    alpha = (1.0 - confidence_level) / 2.0
    ci_low, ci_high = np.quantile(replicate_estimates, [alpha, 1.0 - alpha])

    return BootstrapResult(
        name=name,
        estimate=point_estimate,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        n_units=n_units,
        unit=unit,
        replicate_histogram=_replicate_histogram(replicate_estimates),
    )


def _resample_rows(
    values: np.ndarray, n_units: int, n_resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """Vectorised row bootstrap for the independent-observation case."""
    chunk = max(1, n_resamples // 20)
    out = np.empty(n_resamples, dtype=float)
    filled = 0
    while filled < n_resamples:
        take = min(chunk, n_resamples - filled)
        picks = rng.integers(0, n_units, size=(take, n_units))
        out[filled : filled + take] = values[picks].mean(axis=1)
        filled += take
    return out


def bootstrap_by_group(
    values: Sequence[float],
    groups: Sequence[str],
    *,
    name: str = "value",
    statistic: Callable[[np.ndarray], float] = np.mean,
    **kwargs: Any,
) -> BootstrapResult:
    """Bootstrap a general per-unit statistic with cluster-aware resampling.

    :func:`bootstrap_ci` always bootstraps the mean. When a different
    statistic is needed, compute it per unit first and pass the resulting
    unit-level scores with ``groups`` of unit length; this helper does that
    grouping for you.
    """
    members = _group_indices(groups)
    unit_keys = list(members.keys())
    unit_scores = np.asarray(
        [statistic(np.asarray(values, dtype=float)[members[key]]) for key in unit_keys]
    )
    return bootstrap_ci(
        unit_scores, name=name, unit="clip", **{k: v for k, v in kwargs.items() if k != "name"}
    )


def paired_difference(
    values_a: ScoreSeries,
    values_b: ScoreSeries,
    groups: Sequence[str],
    *,
    name: str = "difference",
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 3407,
) -> BootstrapResult:
    """Bootstrap the paired difference ``mean(A) - mean(B)`` over clips.

    Both conditions are scored on the same clips, so the paired design
    removes the between-clip variance that dominates the unpaired
    comparison. This is the statistic to quote when claiming that
    fine-tuning improved retrieval.
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    if len(groups) != a.size:
        raise ValueError("groups must have one entry per value.")

    differences = a - b
    members = _group_indices(groups)
    unit_keys = list(members.keys())
    rng = np.random.default_rng(seed)
    n_units = len(unit_keys)

    replicates = np.empty(n_resamples, dtype=float)
    for r in range(n_resamples):
        picks = rng.integers(0, n_units, size=n_units)
        replicates[r] = float(
            np.mean(differences[np.concatenate([members[unit_keys[p]] for p in picks])])
        )

    alpha = (1.0 - confidence_level) / 2.0
    ci_low, ci_high = np.quantile(replicates, [alpha, 1.0 - alpha])
    return BootstrapResult(
        name=name,
        estimate=float(np.mean(differences)),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        n_units=n_units,
        unit="clip",
        replicate_histogram=_replicate_histogram(replicates),
    )


def compare_conditions(
    scores_a: ScoreSeries,
    scores_b: ScoreSeries,
    groups: Sequence[str],
    *,
    label_a: str = "fine_tuned",
    label_b: str = "zero_shot",
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 3407,
) -> dict[str, BootstrapResult]:
    """Compare two retrieval conditions on a single metric.

    Args:
        scores_a: Per-query score for condition A, for example a hit indicator.
        scores_b: Per-query score for condition B, aligned to A.
        groups: Clip identifier per query, defining the paired unit.
        label_a: Name used for condition A in the returned keys.
        label_b: Name used for condition B in the returned keys.

    Returns:
        Intervals for A, for B, and for the paired difference, so the report
        can state both levels and the gap between them. Use
        :func:`compare_metric_table` when several metrics must be compared at
        once.
    """
    results = {
        label_a: bootstrap_ci(
            scores_a, name=label_a, groups=groups,
            n_resamples=n_resamples, confidence_level=confidence_level, seed=seed,
        ),
        label_b: bootstrap_ci(
            scores_b, name=label_b, groups=groups,
            n_resamples=n_resamples, confidence_level=confidence_level, seed=seed,
        ),
        f"delta_{label_a}_minus_{label_b}": paired_difference(
            scores_a, scores_b, groups, name=f"delta_{label_a}_minus_{label_b}",
            n_resamples=n_resamples, confidence_level=confidence_level, seed=seed,
        ),
    }
    return results


def compare_metric_table(
    scores_a: Mapping[str, ScoreSeries],
    scores_b: Mapping[str, ScoreSeries],
    groups: Sequence[str],
    *,
    label_a: str = "fine_tuned",
    label_b: str = "zero_shot",
    **kwargs: Any,
) -> dict[str, dict[str, BootstrapResult]]:
    """Compare two conditions across every metric, for the results table.

    The report has to state R@1, R@5 and R@10 for both conditions together
    with the paired gap for each. This walks the metric names present in both
    mappings and delegates to :func:`compare_conditions` for each, so the
    bootstrap settings stay identical across metrics and the table cannot
    drift into comparing intervals built with different seeds.
    """
    shared = [key for key in scores_a if key in scores_b]
    if not shared:
        raise ValueError("The two conditions share no metric names.")
    return {
        metric: compare_conditions(
            scores_a[metric],
            scores_b[metric],
            groups,
            label_a=label_a,
            label_b=label_b,
            **kwargs,
        )
        for metric in shared
    }


def significance_of_difference(result: BootstrapResult) -> str:
    """Describe a paired difference relative to zero.

    ``excludes_zero`` is the decision that matters. Whether the interval
    merely excludes or merely includes zero is a statement about the data,
    not a p-value, and this pipeline deliberately does not report one.
    """
    if result.ci_low > 0:
        return "positive (interval excludes zero)"
    if result.ci_high < 0:
        return "negative (interval excludes zero)"
    return "not distinguishable from zero (interval contains zero)"


def cohen_dz(a: ScoreSeries, b: ScoreSeries) -> float:
    """Paired effect size: mean difference over the standard deviation of it.

    Reported alongside the interval because a paired interval describes
    precision, not magnitude, and a very tight interval around a negligible
    improvement should not read as an important one.
    """
    differences = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    sd = float(np.std(differences, ddof=1)) if differences.size > 1 else 0.0
    if sd == 0.0:
        return 0.0
    return float(np.mean(differences) / sd)
