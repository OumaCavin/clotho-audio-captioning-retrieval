"""Batched caption generation with timing and GPU memory accounting.

This module owns the wall-clock measurement for the captioning stage. Because
the report has to state a compute cost per stage, every run records its own
duration, peak VRAM and throughput rather than relying on external profiling.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..analysis.compute_cost import StageCost, Stopwatch
from ..config import CaptionConfig, DataConfig
from ..constants import GEMMA_EXPECTED_SAMPLE_RATE
from ..data.audio import assert_gemma_compatible, load_audio
from ..data.clotho import ClothoSplit

logger = logging.getLogger(__name__)

#: Stripped from the model's output before it is stored or scored.
_LEADING_LABEL = re.compile(
    r"^\s*(?:\d+\s*[.):\-]\s*)?(?:caption|answer|description|response)\s*[:\-]\s*",
    flags=re.IGNORECASE,
)
_LIST_NUMBER = re.compile(r"^\s*(?:\d+\s*[.):\-])\s*")
# Instruction-tuned models frequently wrap answers in typographic quotes, so
# both the ASCII and the Unicode forms have to go. A stray quote character is
# counted as a token by every n-gram metric and depresses the score.
_QUOTES = str.maketrans(
    {
        '"': "",
        "'": "",
        "\u201c": "",  # left double quotation mark
        "\u201d": "",  # right double quotation mark
        "\u2018": "",  # left single quotation mark
        "\u2019": "",  # right single quotation mark
    }
)


@dataclass
class CaptionResult:
    """One generated caption plus the bookkeeping needed for cost analysis."""

    file_name: str
    split: str
    caption: str
    raw_output: str
    #: Number of newly generated tokens, excluding the prompt.
    n_generated_tokens: int
    prompt_tokens: int
    duration_s: float
    audio_duration_s: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CaptionRun:
    """Everything produced by one captioning pass over a split."""

    stage: str
    condition: str
    split: str
    model_id: str
    prompt_id: str
    adapter_path: str | None
    captions: list[CaptionResult] = field(default_factory=list)
    cost: StageCost | None = None
    config: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def to_records(self) -> list[dict]:
        return [c.to_dict() for c in self.captions]

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stage": self.stage,
            "condition": self.condition,
            "split": self.split,
            "model_id": self.model_id,
            "prompt_id": self.prompt_id,
            "adapter_path": self.adapter_path,
            "config": self.config,
            "provenance": self.provenance,
            "cost": self.cost.to_dict() if self.cost else None,
            "captions": self.to_records(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Wrote %d captions to %s", len(self.captions), path)
        return path

    @classmethod
    def load(cls, path: Path | str) -> CaptionRun:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        run = cls(
            stage=payload["stage"],
            condition=payload["condition"],
            split=payload["split"],
            model_id=payload["model_id"],
            prompt_id=payload.get("prompt_id", "default"),
            adapter_path=payload.get("adapter_path"),
            config=payload.get("config", {}),
            provenance=payload.get("provenance", {}),
        )
        run.captions = [CaptionResult(**record) for record in payload.get("captions", [])]
        if payload.get("cost"):
            run.cost = StageCost.from_dict(payload["cost"])
        return run


@contextmanager
def gpu_memory_tracker() -> Iterator[dict]:
    """Record peak GPU memory for the enclosed block, when CUDA is available."""
    tracker: dict = {"peak_gb": 0.0, "available": False}
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            tracker["available"] = True
    except Exception:  # pragma: no cover - CPU-only environments
        torch = None  # type: ignore[assignment]

    try:
        yield tracker
    finally:
        try:
            import torch

            if tracker["available"]:
                tracker["peak_gb"] = torch.cuda.max_memory_allocated() / 1024**3
                tracker["reserved_gb"] = torch.cuda.max_memory_reserved() / 1024**3
        except Exception:  # pragma: no cover
            pass


def clean_caption(text: str) -> str:
    """Normalise raw model output into a bare caption string.

    Instruction-tuned models routinely wrap an answer in a label or a list
    number, especially when a prompt has been fine-tuned with numbered outputs.
    Leaving that in place would penalise every n-gram metric for text the model
    did not intend as part of the caption.
    """
    cleaned = text.strip()
    cleaned = _LEADING_LABEL.sub("", cleaned)
    cleaned = _LIST_NUMBER.sub("", cleaned)
    cleaned = cleaned.strip().translate(_QUOTES)
    # Collapse whitespace and take the first sentence when the model rambled.
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if "." in cleaned:
        cleaned = cleaned.split(".", 1)[0].strip() + "."
    return cleaned


def _resolve_dtype_kwargs(caption_config: CaptionConfig) -> dict:
    """Build generation kwargs shared by every captioning run."""
    kwargs: dict[str, Any] = {
        "max_new_tokens": caption_config.max_new_tokens,
        "do_sample": caption_config.do_sample,
    }
    if caption_config.do_sample:
        kwargs.update(
            temperature=caption_config.temperature,
            top_p=caption_config.top_p,
            top_k=caption_config.top_k,
        )
    if caption_config.num_beams > 1:
        kwargs["num_beams"] = caption_config.num_beams
        kwargs["do_sample"] = False
    return kwargs


def generate_one(
    captioner: Any,
    audio: Any,
    prompt: str,
    **generation_kwargs,
) -> tuple[str, str, int, int]:
    """Caption a single waveform.

    Returns:
        ``(cleaned_caption, raw_output, n_generated_tokens, prompt_tokens)``
    """
    import torch

    inputs = captioner.tokenize(audio, prompt)
    inputs = {k: v.to(captioner.device) for k, v in inputs.items() if hasattr(v, "to")}
    input_len = int(inputs["input_ids"].shape[-1])

    with torch.inference_mode():
        outputs = captioner.model.generate(**inputs, **generation_kwargs)

    new_tokens = outputs[0][input_len:]
    raw = captioner.processor.decode(new_tokens, skip_special_tokens=True)
    return clean_caption(raw), raw, int(new_tokens.shape[-1]), input_len


def _batches(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def caption_split(
    captioner: Any,
    split: ClothoSplit,
    caption_config: CaptionConfig | None = None,
    data_config: DataConfig | None = None,
    *,
    prompt: str | None = None,
    condition: str = "zero_shot",
    stage: str = "captioning",
    limit: int | None = None,
    audio_root: Path | None = None,
) -> CaptionRun:
    """Caption every clip in a split and return a timed, costed run record.

    Audio is loaded lazily one batch at a time. Decoding all 1,045 evaluation
    clips to a float32 array up front would hold roughly 1.2 GiB resident for
    no benefit, since each clip is used exactly once.
    """
    from .prompts import get_prompt

    caption_config = caption_config or CaptionConfig()
    data_config = data_config or DataConfig()
    prompt = prompt or get_prompt(caption_config.prompt_id)
    audio_root = Path(audio_root) if audio_root else None
    audio_dir = audio_root / split.name if audio_root else split.audio_dir
    if audio_dir is None:
        raise ValueError(
            f"Split {split.name!r} has no audio directory. Run scripts/download_clotho.py first."
        )

    items = list(split.items)
    if limit is not None:
        items = items[:limit]

    generation_kwargs = _resolve_dtype_kwargs(caption_config)
    run = CaptionRun(
        stage=stage,
        condition=condition,
        split=split.name,
        model_id=captioner.provenance.get("model_id", "unknown"),
        prompt_id=caption_config.prompt_id,
        adapter_path=captioner.provenance.get("adapter_path"),
        config={
            "max_new_tokens": caption_config.max_new_tokens,
            "do_sample": caption_config.do_sample,
            "num_beams": caption_config.num_beams,
            "batch_size": caption_config.batch_size,
            "seed": caption_config.seed,
        },
        provenance=captioner.provenance,
    )

    import torch

    torch.manual_seed(caption_config.seed)

    stopwatch = Stopwatch()
    stopwatch.start()
    with gpu_memory_tracker() as memory:
        for batch_index, batch in enumerate(_batches(items, caption_config.batch_size)):
            for item in batch:
                path = audio_dir / item.file_name
                audio = load_audio(
                    path,
                    target_sample_rate=data_config.target_sample_rate,
                    mono=data_config.mono,
                    resample_type=data_config.resample_type,
                    max_duration_s=data_config.max_duration_s,
                    truncate_to_max=data_config.truncate_to_max,
                )
                assert_gemma_compatible(audio, data_config.target_sample_rate)

                item_start = time.perf_counter()
                caption, raw, n_new, n_prompt = generate_one(
                    captioner, audio, prompt, **generation_kwargs
                )
                run.captions.append(
                    CaptionResult(
                        file_name=item.file_name,
                        split=split.name,
                        caption=caption,
                        raw_output=raw,
                        n_generated_tokens=n_new,
                        prompt_tokens=n_prompt,
                        duration_s=time.perf_counter() - item_start,
                        audio_duration_s=len(audio) / GEMMA_EXPECTED_SAMPLE_RATE,
                    )
                )
            done = min(batch_index + 1, (len(items) + caption_config.batch_size - 1) // caption_config.batch_size)
            logger.info("Captioned %d/%d clips", min(done * caption_config.batch_size, len(items)), len(items))

    wall_clock = stopwatch.stop()
    run.cost = StageCost.from_measurement(
        stage=stage,
        wall_clock_s=wall_clock,
        n_items=len(run.captions),
        total_tokens=sum(c.n_generated_tokens for c in run.captions),
        prompt_tokens=sum(c.prompt_tokens for c in run.captions),
        peak_gpu_gb=memory.get("peak_gb", 0.0),
        audio_seconds=sum(c.audio_duration_s for c in run.captions),
    )
    logger.info(
        "%s captioning: %.1fs for %d clips (%.2f clips/s)",
        condition,
        wall_clock,
        len(run.captions),
        len(run.captions) / max(wall_clock, 1e-9),
    )
    return run


def generate_captions(
    audio_paths: Sequence[Path],
    captioner: Any,
    prompt: str,
    caption_config: CaptionConfig | None = None,
) -> list[str]:
    """Convenience helper: caption a list of WAV paths directly."""
    caption_config = caption_config or CaptionConfig()
    kwargs = _resolve_dtype_kwargs(caption_config)
    outputs: list[str] = []
    for path in audio_paths:
        audio = load_audio(path, target_sample_rate=GEMMA_EXPECTED_SAMPLE_RATE)
        assert_gemma_compatible(audio, GEMMA_EXPECTED_SAMPLE_RATE)
        caption, _, _, _ = generate_one(captioner, audio, prompt, **kwargs)
        outputs.append(caption)
    return outputs
