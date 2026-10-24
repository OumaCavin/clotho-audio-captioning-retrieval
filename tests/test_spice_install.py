"""Tests for where the metric library's jars are looked for.

The reference library resolves its cache in one order: the path it is handed,
then ``AAC_METRICS_CACHE_PATH``, then ``~/.cache``. The installer, the setup
script and the metric stage all have to resolve it the same way, because a
parser installed into one directory and looked for in another is a metric that
never gets measured, with nothing in the log to say why.

These tests pin that rule down in one place.
"""

from __future__ import annotations

from pathlib import Path

from clotho_retrieval.metrics.spice_install import (
    metric_cache_path,
    spice_directory,
    spice_jar_path,
)


def test_the_variable_names_the_directory_when_it_is_set() -> None:
    resolved = metric_cache_path({"AAC_METRICS_CACHE_PATH": "/scratch/cache/aac_metrics"})
    assert resolved == "/scratch/cache/aac_metrics"


def test_the_home_cache_is_used_when_the_variable_is_not_set() -> None:
    assert metric_cache_path({}) == str(Path.home() / ".cache")


def test_an_empty_variable_is_treated_as_unset() -> None:
    """A variable that is exported but empty names no directory."""
    assert metric_cache_path({"AAC_METRICS_CACHE_PATH": "   "}) == str(Path.home() / ".cache")


def test_a_home_relative_path_is_expanded() -> None:
    """The library expands the value it reads, so this rule does too."""
    resolved = metric_cache_path({"AAC_METRICS_CACHE_PATH": "~/cache/aac_metrics"})
    assert resolved == str(Path.home() / "cache" / "aac_metrics")


def test_the_jar_is_where_the_library_looks_for_it() -> None:
    """The layout is the library's own, not this project's."""
    jar = spice_jar_path("/scratch/cache/aac_metrics")
    assert jar == Path("/scratch/cache/aac_metrics/aac-metrics/spice/spice-1.0.jar")
    assert jar.parent == spice_directory("/scratch/cache/aac_metrics")
