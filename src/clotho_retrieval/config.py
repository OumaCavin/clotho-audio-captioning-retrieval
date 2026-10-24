"""Typed configuration objects and YAML loading.

A single frozen dataclass per stage keeps the experiment surface small and
inspectable. Every value that affects a reported number lives here rather than
being a default buried in a function signature, so a run can be reproduced from
the config file alone.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .constants import (
    BERTSCORE_MODEL,
    CLOTHO_SPLIT_SIZES,
    GEMMA_ATTN_IMPLEMENTATION,
    GEMMA_EXPECTED_SAMPLE_RATE,
    GEMMA_MODEL_ID,
    GEMMA_RESAMPLE_TYPE,
    RETRIEVAL_AUDIO_TEXT_MODEL,
    RETRIEVAL_TEXT_ENCODER,
)


@dataclass(frozen=True)
class DataConfig:
    """Clotho location, splits and audio preprocessing."""

    root: Path = Path("data/clotho")
    train_split: str = "development"
    validation_split: str = "validation"
    evaluation_split: str = "evaluation"

    #: Audio target for the Gemma 4 front-end.
    target_sample_rate: int = GEMMA_EXPECTED_SAMPLE_RATE
    mono: bool = True
    #: Fourier resampling matches the front-end's training distribution.
    resample_type: str = GEMMA_RESAMPLE_TYPE
    #: Clotho clips are already 15-30 s so truncation should never trigger;
    #: it is asserted at load time rather than silently applied.
    max_duration_s: float = 30.0
    truncate_to_max: bool = False

    #: Never re-trim: the dataset is already silence-trimmed at -60 dB.
    trim_silence: bool = False
    normalize_loudness: bool = False

    #: Decode to 16 kHz ahead of the model to keep worker memory bounded.
    cache_resampled_audio: bool = True

    def validate(self) -> None:
        for name in (self.train_split, self.validation_split, self.evaluation_split):
            if name not in CLOTHO_SPLIT_SIZES:
                raise ValueError(f"Unknown Clotho split: {name!r}")


@dataclass(frozen=True)
class ModelConfig:
    """Gemma 4 E2B loading and generation settings."""

    model_id: str = GEMMA_MODEL_ID
    dtype: str = "bfloat16"
    device: str = "cuda"
    #: Attention implementation for the text decoder and the vision tower. The
    #: Gemma 4 audio tower has no ``sdpa`` path and is always loaded with
    #: ``eager`` regardless of this value; see
    #: :func:`clotho_retrieval.captioning.model.gemma_attn_implementation`.
    attn_implementation: str = GEMMA_ATTN_IMPLEMENTATION
    #: Load the adapter produced by the fine-tuning stage. Empty means the
    #: base instruction-tuned model, i.e. the zero-shot condition.
    adapter_path: str | None = None
    trust_remote_code: bool = False
    #: Guards against a runaway generation on a malformed prompt.
    max_input_tokens: int = 8192


@dataclass(frozen=True)
class CaptionConfig:
    """Caption generation settings, shared by zero-shot and fine-tuned runs."""

    prompt_id: str = "default"
    max_new_tokens: int = 64
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 64
    #: False makes the zero-shot and fine-tuned captions directly comparable.
    do_sample: bool = False
    batch_size: int = 8
    #: Beam search is deterministic and usually better for short captions.
    num_beams: int = 1
    seed: int = 3407


@dataclass(frozen=True)
class TrainConfig:
    """LoRA fine-tuning settings."""

    output_dir: Path = Path("runs/gemma4-e2b-lora")
    run_name: str = "gemma4-e2b-clotho-lora"

    #: A fractional epoch count is allowed, so this is a float and not an
    #: integer: the trainer takes one and a half passes over the data if
    #: that is what the config asks for.
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    weight_decay: float = 0.001
    optim: str = "adamw_8bit"
    max_grad_norm: float = 0.3

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    #: Text decoder only. The 305M audio encoder and the 150M vision encoder
    #: stay frozen, matching the pre-training recipe.
    tune_audio_encoder: bool = False
    tune_vision_encoder: bool = False
    #: Left unset, PEFT applies its Gemma 4 aware defaults, which reach the
    #: text decoder only. A list of bare names is matched as a suffix against
    #: every module key in the model, so it reaches the towers as well.
    target_modules: tuple[str, ...] | None = None

    max_seq_length: int = 1024
    gradient_checkpointing: bool = True
    #: Mandatory for audio SFT with TRL: without these three the trainer drops
    #: the audio columns and the sample silently trains as text-only.
    remove_unused_columns: bool = False
    skip_prepare_dataset: bool = True

    logging_steps: int = 10
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    save_total_limit: int = 2
    seed: int = 3407


@dataclass(frozen=True)
class RetrievalConfig:
    """Caption index and query evaluation."""

    #: Sentence encoder applied to both generated captions and the human
    #: query captions. Both sides must use the same encoder or the cosine
    #: similarities are meaningless.
    text_encoder: str = RETRIEVAL_TEXT_ENCODER
    #: Dedicated audio-text model, evaluated as the reference ceiling.
    audio_text_model: str = RETRIEVAL_AUDIO_TEXT_MODEL
    batch_size: int = 64
    gallery_split: str = "evaluation"
    #: Per query, one clip is relevant, so AP@K reduces to 1/rank when the
    #: target is in the top K.
    recall_at: tuple[int, ...] = (1, 5, 10)
    map_at: tuple[int, ...] = (10,)
    #: Empty disables the BM25 lexical baseline.
    enable_bm25: bool = True
    #: Normalise embeddings before the dot product.
    normalize_embeddings: bool = True
    #: Report both query-level and file-level ("any of the 5 captions hit")
    #: recall. They differ meaningfully and the file-level number is the one
    #: that describes the system a user experiences.
    report_file_level: bool = True
    #: Seed for the audio-text encoder. The CLAP feature extractor takes a
    #: random ten-second crop out of every clip that is longer than ten
    #: seconds, and every Clotho clip is fifteen to thirty seconds, so the
    #: crop is drawn for every clip in the gallery. Without a seed the
    #: reference row would be a different number every time the stage ran.
    seed: int = 3407


@dataclass(frozen=True)
class MetricsConfig:
    """Captioning metric selection."""

    #: ``aac-metrics`` is the reference implementation maintained by the
    #: Clotho authors and applies one consistent tokenisation convention
    #: across every metric, which is what makes scores comparable to the
    #: published literature.
    use_aac_metrics: bool = True
    compute_bleu: bool = True
    compute_meteor: bool = True
    compute_rouge: bool = True
    compute_cider: bool = True
    compute_spice: bool = True
    compute_spider: bool = True
    #: SPICE shells out to the Stanford Scene Graph Parser and needs a JDK.
    #: See docs/metrics.md for the Java setup; it is skipped with a warning
    #: rather than failing the run when the JVM is absent.
    spice_java_path: str | None = None
    bertscore_model: str = BERTSCORE_MODEL
    #: Raw BERTScore sits in 0.85-0.95 on Clotho for every model because the
    #: captions share vocabulary, so it carries almost no signal unscaled.
    bertscore_rescale_with_baseline: bool = True
    bertscore_batch_size: int = 32
    #: The language of the captions, which is how bert-score finds the
    #: baseline file it rescales against. Without it the rescaled variant
    #: raises rather than scoring, so the metric is silently dropped from
    #: the report.
    bertscore_lang: str = "en"


@dataclass(frozen=True)
class StatsConfig:
    """Confidence interval settings."""

    bootstrap_samples: int = 10_000
    confidence_level: float = 0.95
    seed: int = 3407
    #: Clotho gives 5 correlated captions per clip. Resampling captions
    #: independently understates the variance, so the default resamples
    #: whole clips.
    unit_of_resampling: str = "clip"


@dataclass(frozen=True)
class ComputeConfig:
    """Cost model used to turn measured wall clock into a comparable cost."""

    gpu_name: str = "A100"
    gpu_hourly_usd: float | None = None
    #: Embodied energy for one GPU-hour, used for the CO2 estimate.
    kwh_per_gpu_hour: float = 0.39
    co2_kg_per_kwh: float = 0.386
    # Electricity only. A100 node PUE is about 1.1, so facility overhead is
    # accounted for separately rather than folded into this number.
    include_pue: bool = True
    pue: float = 1.1


@dataclass(frozen=True)
class Config:
    """Top-level experiment configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    caption: CaptionConfig = field(default_factory=CaptionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    stats: StatsConfig = field(default_factory=StatsConfig)
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    output_dir: Path = Path("results")

    def validate(self) -> None:
        self.data.validate()
        if not 0.0 < self.stats.confidence_level < 1.0:
            raise ValueError("stats.confidence_level must be in (0, 1)")
        if self.stats.bootstrap_samples < 200:
            raise ValueError("stats.bootstrap_samples below 200 gives unstable intervals")
        if self.stats.unit_of_resampling not in {"clip", "query"}:
            raise ValueError("stats.unit_of_resampling must be 'clip' or 'query'")

    @property
    def effective_gpu_hourly_usd(self) -> float:
        """Resolve the hourly rate, preferring an explicit override."""
        from .constants import GPU_HOURLY_USD

        if self.compute.gpu_hourly_usd is not None:
            return self.compute.gpu_hourly_usd
        return GPU_HOURLY_USD.get(self.compute.gpu_name, 1.29)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict with Paths stringified, for JSON serialisation."""
        return json_safe(dataclasses.asdict(self))

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")


def json_safe(value: Any) -> Any:
    """Convert a value into something ``json.dumps`` accepts.

    A ``Path`` is the common case. A configuration dataclass declares its
    directories as paths, and copying that dataclass into a JSON document
    with ``dataclasses.asdict`` keeps the path objects as they are, so the
    write fails with ``TypeError: Object of type PosixPath is not JSON
    serializable``. Paths become strings, sets become sorted lists, and
    numpy scalars and arrays become the plain Python values they stand for.

    The numpy case is recognised by shape rather than by import, so this
    module keeps no dependency on numpy: anything with a ``dtype`` and a
    ``tolist`` is converted, and everything else is left alone.
    """
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((json_safe(v) for v in value), key=str)
    tolist = getattr(value, "tolist", None)
    if callable(tolist) and hasattr(value, "dtype"):
        return tolist()
    return value


def _filter_kwargs(cls: type, payload: dict[str, Any]) -> dict[str, Any]:
    """Keep only keys that the dataclass declares.

    Unknown keys are dropped silently so that a config file written for a
    newer version still loads, but the filtering is explicit rather than
    splatting arbitrary keys into the constructor.
    """
    allowed = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in payload.items() if k in allowed}


def _is_path_field(spec: dataclasses.Field) -> bool:
    """Whether a dataclass field is declared as a path.

    ``from __future__ import annotations`` turns every annotation into a
    string, so the declared type is matched by name rather than by identity.
    The name is matched as a whole word, so a field called ``adapter_path`` or
    one declared ``str | None`` is not mistaken for a path.
    """
    annotation = spec.type if isinstance(spec.type, str) else getattr(spec.type, "__name__", "")
    # ``list[Path]`` and ``Path | None`` both name the type once the brackets
    # and the union bar are split off.
    tokens = {
        token.strip()
        for token in annotation.replace("[", " ").replace("]", " ").split("|")
    }
    return bool(tokens & {"Path", "PurePath"})


def _coerce(cls: type, payload: dict[str, Any] | None) -> Any:
    if not payload:
        return cls()
    kwargs = _filter_kwargs(cls, payload)
    # Tuple-typed fields arrive from YAML as lists. ``dataclasses.fields``
    # yields Field objects, so the attribute name is read off the field. The
    # loop variable is named ``spec`` so it does not shadow ``dataclasses.field``.
    for spec in dataclasses.fields(cls):
        if "tuple" in str(spec.type) and isinstance(kwargs.get(spec.name), list):
            kwargs[spec.name] = tuple(kwargs[spec.name])
        # Path-typed fields arrive as strings, because YAML has no path type.
        # Leaving them as strings means the declared type is a lie, and the
        # lie is invisible until something joins the path with another one.
        elif _is_path_field(spec) and isinstance(kwargs.get(spec.name), str):
            kwargs[spec.name] = Path(kwargs[spec.name])
    return cls(**kwargs)


def load_config(path: Path | str | None = None) -> Config:
    """Load a :class:`Config` from YAML, falling back to defaults per section."""
    if path is None:
        return Config()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = Config(
        data=_coerce(DataConfig, raw.get("data")),
        model=_coerce(ModelConfig, raw.get("model")),
        caption=_coerce(CaptionConfig, raw.get("caption")),
        train=_coerce(TrainConfig, raw.get("train")),
        retrieval=_coerce(RetrievalConfig, raw.get("retrieval")),
        metrics=_coerce(MetricsConfig, raw.get("metrics")),
        stats=_coerce(StatsConfig, raw.get("stats")),
        compute=_coerce(ComputeConfig, raw.get("compute")),
        output_dir=Path(raw.get("output_dir", "results")),
    )
    cfg.validate()
    return cfg
