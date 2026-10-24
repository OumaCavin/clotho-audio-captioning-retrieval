"""Compute accounting and failure analysis."""

from .compute_cost import (
    StageCost,
    Stopwatch,
    peak_gpu_memory_gb,
    reset_gpu_peak,
    summarise_stages,
    total_cost,
)
from .failures import (
    FailureCategory,
    analyse_failures,
    categorise_failure,
    failure_report,
)

__all__ = [
    "FailureCategory",
    "StageCost",
    "Stopwatch",
    "analyse_failures",
    "categorise_failure",
    "failure_report",
    "peak_gpu_memory_gb",
    "reset_gpu_peak",
    "summarise_stages",
    "total_cost",
]
