"""Per-stage compute accounting.

The report has to state what each stage cost, so every stage records a
:class:`StageCost` from its own measurements rather than from a paper or an
external profiler. Costs are reported as wall clock, accelerator hours and
currency, with electricity and embodied carbon derived from the measured time.

Two conventions keep the numbers comparable across stages:

* Time is always accelerator-resident wall clock. Downloading Clotho is a
  network cost and is reported separately rather than folded into a compute
  stage, because pretending 7 GiB of HTTP is "compute" makes the totals
  meaningless.
* A dollar figure is always accompanied by the GPU model and the hourly rate
  used, since the same wall clock differs by 7x between a T4 and an H100.
"""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..constants import GPU_HOURLY_USD

#: Electricity only, in USD per kWh. Facility overhead is applied separately
#: through the PUE factor rather than being hidden in this number.
USD_PER_KWH: float = 0.08
#: Average grid carbon intensity in g CO2-equivalent per kWh.
G_CO2_PER_KWH: float = 386.0

#: The names that stand for the absence of a name.
#:
#: "unknown" is what a caller writes when it does not know which card a run
#: was on, and it is not a card. The hourly rate is a property of the card,
#: so a stage with one of these names has no rate to apply to its hours.
UNNAMED_GPU_NAMES: frozenset[str] = frozenset(
    {"", "-", "none", "unknown", "n/a", "not named"}
)


def named_gpu(name: str | None) -> str | None:
    """The accelerator's name, or ``None`` when the name is only a placeholder.

    A caller that does not know which card a run was on writes "unknown",
    which is a statement about the operator's knowledge rather than about
    the hardware. Passing that on as a name would price the hours at the
    default rate, and the default rate is the A100 rate: a dollar figure
    nobody measured and nobody quoted, sitting in a table whose other rows
    were all priced on the card the run really used.

    Args:
        name: The name as it was written down, or ``None``.

    Returns:
        The cleaned name, or ``None`` when there is no card behind it.
    """
    if name is None:
        return None
    cleaned = str(name).strip()
    if cleaned.lower() in UNNAMED_GPU_NAMES:
        return None
    return cleaned


@dataclass
class Stopwatch:
    """A monotonic timer for one pipeline stage."""

    stage: str = ""
    start_time: float | None = None
    elapsed_s: float = 0.0

    def start(self) -> Stopwatch:
        self.start_time = time.perf_counter()
        return self

    def stop(self) -> float:
        if self.start_time is None:
            raise RuntimeError("Stopwatch.stop() called before start()")
        self.elapsed_s = time.perf_counter() - self.start_time
        self.start_time = None
        return self.elapsed_s

    @property
    def elapsed(self) -> float:
        """Seconds since the timer was started, without stopping it.

        A stage that reports its progress as it goes needs the elapsed time
        at each report, and stopping the timer to read it would end it.
        """
        if self.start_time is None:
            return self.elapsed_s
        return time.perf_counter() - self.start_time

    def __enter__(self) -> Stopwatch:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        if self.start_time is not None:
            self.stop()


@dataclass
class StageCost:
    """Measured cost of running one pipeline stage."""

    stage: str
    wall_clock_s: float
    n_items: int = 0
    total_tokens: int = 0
    prompt_tokens: int = 0
    peak_gpu_gb: float = 0.0
    audio_seconds: float = 0.0
    gpu_name: str = "unknown"
    gpu_hourly_usd: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.gpu_hourly_usd is None:
            self.gpu_hourly_usd = GPU_HOURLY_USD.get(self.gpu_name, 1.29)

    # -- derived quantities -------------------------------------------------
    @property
    def wall_clock_h(self) -> float:
        return self.wall_clock_s / 3600.0

    @property
    def cost_usd(self) -> float:
        return self.wall_clock_h * float(self.gpu_hourly_usd or 0.0)

    @property
    def throughput_items_per_s(self) -> float:
        return self.n_items / self.wall_clock_s if self.wall_clock_s > 0 else 0.0

    @property
    def realtime_factor(self) -> float:
        """Audio seconds processed per second of wall clock.

        Above 1.0 means the stage ran faster than real time, which is the
        figure that matters for judging whether captioning a whole corpus is
        practical at all.
        """
        return self.audio_seconds / self.wall_clock_s if self.wall_clock_s > 0 else 0.0

    @property
    def tokens_per_s(self) -> float:
        return self.total_tokens / self.wall_clock_s if self.wall_clock_s > 0 else 0.0

    @property
    def kwh(self) -> float:
        """Energy for electricity only, before facility overhead."""
        return 0.39 * self.wall_clock_h

    @property
    def kwh_with_pue(self) -> float:
        return self.kwh * 1.1

    @property
    def cost_electricity_usd(self) -> float:
        return self.kwh_with_pue * USD_PER_KWH

    @property
    def co2_kg(self) -> float:
        return self.kwh_with_pue * G_CO2_PER_KWH / 1000.0

    def per_item(self) -> dict[str, float]:
        n = max(self.n_items, 1)
        return {
            "seconds_per_item": self.wall_clock_s / n,
            "usd_per_item": self.cost_usd / n,
            "co2_kg_per_item": self.co2_kg / n,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.update(
            wall_clock_h=self.wall_clock_h,
            cost_usd=self.cost_usd,
            cost_electricity_usd=self.cost_electricity_usd,
            throughput_items_per_s=self.throughput_items_per_s,
            realtime_factor=self.realtime_factor,
            tokens_per_s=self.tokens_per_s,
            kwh_with_pue=self.kwh_with_pue,
            co2_kg=self.co2_kg,
            per_item=self.per_item(),
        )
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StageCost:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in payload.items() if k in known})

    @classmethod
    def from_measurement(
        cls,
        stage: str,
        wall_clock_s: float,
        *,
        n_items: int = 0,
        total_tokens: int = 0,
        prompt_tokens: int = 0,
        peak_gpu_gb: float = 0.0,
        audio_seconds: float = 0.0,
        gpu_name: str | None = None,
        notes: str = "",
    ) -> StageCost:
        return cls(
            stage=stage,
            wall_clock_s=wall_clock_s,
            n_items=n_items,
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            peak_gpu_gb=peak_gpu_gb,
            audio_seconds=audio_seconds,
            gpu_name=gpu_name or detect_gpu_name(),
            notes=notes,
        )


def detect_gpu_name() -> str:
    """Best-effort accelerator identification for the cost model."""
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.get_device_name(0):
            return torch.cuda.get_device_name(0).replace("NVIDIA ", "").strip()
    except Exception:  # pragma: no cover - torch may be absent
        pass
    if platform.system() == "Darwin":
        return "CPU"
    return "CPU"


def reset_gpu_peak() -> None:
    """Reset the accelerator's peak-memory counter.

    Stages share one process, so without a reset each stage would report the
    high-water mark of everything that ran before it rather than its own.
    """
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # pragma: no cover - torch may be absent
        pass


def peak_gpu_memory_gb() -> float:
    """Peak accelerator memory in GiB since the last reset, or 0.0 without one.

    Reading this after a reset still counts memory that was already resident,
    because the counter resets to the current allocation rather than to zero.
    That is the right answer for a stage that runs against an already-loaded
    model: the model is genuinely occupying that memory while the stage runs.
    """
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024**3)
    except Exception:  # pragma: no cover - torch may be absent
        pass
    return 0.0


def environment_fingerprint() -> dict[str, Any]:
    """Record the software environment alongside every result file.

    Cheap insurance: audio pipelines break on version skew far more often
    than on model changes, and a result without a version stamp cannot be
    reproduced or disputed.
    """
    from importlib.metadata import PackageNotFoundError, version

    packages = [
        "torch",
        "transformers",
        "peft",
        "trl",
        "accelerate",
        "datasets",
        "librosa",
        "soundfile",
        "aac-metrics",
        "bert-score",
        "sentence-transformers",
        "numpy",
        "scipy",
    ]
    installed: dict[str, str | None] = {}
    for package in packages:
        try:
            installed[package] = version(package)
        except PackageNotFoundError:
            installed[package] = None

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": detect_gpu_name(),
        "packages": installed,
    }


def total_cost(stages: Iterable[StageCost]) -> StageCost:
    """Aggregate stage costs into a single total.

    Only additive quantities are summed. Peak VRAM takes a maximum rather than
    a sum, because stages do not run concurrently.
    """
    stages = list(stages)
    if not stages:
        raise ValueError("total_cost() requires at least one stage")

    total = StageCost(
        stage="total",
        wall_clock_s=sum(s.wall_clock_s for s in stages),
        n_items=sum(s.n_items for s in stages),
        total_tokens=sum(s.total_tokens for s in stages),
        prompt_tokens=sum(s.prompt_tokens for s in stages),
        peak_gpu_gb=max(s.peak_gpu_gb for s in stages),
        audio_seconds=sum(s.audio_seconds for s in stages),
        gpu_name=stages[0].gpu_name,
        notes="aggregate of: " + ", ".join(s.stage for s in stages),
    )
    # Cost must use a single rate, so prefer the most expensive stage rate.
    total.gpu_hourly_usd = max(float(s.gpu_hourly_usd or 0.0) for s in stages)
    return total


def summarise_stages(stages: Sequence[StageCost]) -> list[dict[str, Any]]:
    """Render stage costs as a table-ready list of dictionaries."""
    rows = []
    for stage in stages:
        row = {
            "stage": stage.stage,
            "wall_clock_min": stage.wall_clock_s / 60.0,
            "gpu": stage.gpu_name,
            "peak_gpu_gb": round(stage.peak_gpu_gb, 2),
            "n_items": stage.n_items,
            "items_per_s": round(stage.throughput_items_per_s, 3),
            "realtime_factor": round(stage.realtime_factor, 2),
            "cost_usd": round(stage.cost_usd, 4),
            "usd_per_item": round(stage.per_item()["usd_per_item"], 6),
            "tokens_per_s": round(stage.tokens_per_s, 1),
            "co2_kg": round(stage.co2_kg, 4),
        }
        rows.append(row)
    return rows


def save_cost_report(
    path: Path | str,
    stages: Sequence[StageCost],
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a machine-readable cost report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "environment": environment_fingerprint(),
        "usd_per_kwh": USD_PER_KWH,
        "g_co2_per_kwh": G_CO2_PER_KWH,
        "stages": [s.to_dict() for s in stages],
        "summary": summarise_stages(stages),
        "total": total_cost(stages).to_dict() if stages else None,
    }
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def markdown_cost_table(stages: Sequence[StageCost]) -> str:
    """Render the cost table as Markdown for the report."""
    header = (
        "| Stage | Wall clock | GPU | Peak VRAM | Items | Items/s | "
        "Realtime factor | Cost (USD) | USD/item |\n"
        "|---|---:|---|---:|---:|---:|---:|---:|---:|\n"
    )
    rows = []
    for row in summarise_stages(stages):
        rows.append(
            f"| {row['stage']} | {row['wall_clock_min']:.1f} min | {row['gpu']} | "
            f"{row['peak_gpu_gb']:.2f} GB | {row['n_items']:,} | "
            f"{row['items_per_s']:.2f} | {row['realtime_factor']:.1f}x | "
            f"{row['cost_usd']:.4f} | {row['usd_per_item']:.6f} |"
        )
    total = total_cost(stages)
    rows.append(
        f"| **Total** | {total.wall_clock_s / 60:.1f} min | - | "
        f"{total.peak_gpu_gb:.2f} GB | {total.n_items:,} | - | - | "
        f"**{total.cost_usd:.4f}** | - |"
    )
    return header + "\n".join(rows)
