"""LoRA fine-tuning driver.

Several Gemma 4 training pitfalls are handled here explicitly rather than
left to defaults, because each of them produces a run that *looks* healthy:

* The KV cache is load-bearing state in Gemma 4, not a decode optimisation,
  because layers are configured to share keys and values. Disabling it, as
  most LoRA tutorials do, corrupts attention and drives the loss to the 10-15
  range with near-random predictions. The cache is therefore left enabled and
  gradient checkpointing is used for memory instead.
* A training loss in the 13-15 range at step 1 is normal for E2B and is not a
  sign of a broken run. Losses of 2-3 on an audio sample would be the anomaly,
  since they usually mean the audio was dropped and the sample trained as
  text-only.
* Gemma 4 wraps the audio and vision tower projections in
  ``Gemma4ClippableLinear``, which is an ``nn.Module`` wrapper around a
  ``torch.nn.Linear``. PEFT wraps only the latter, and it refuses a module it
  does not recognise with a ``ValueError`` that names it. The towers are
  therefore excluded by name and the adapter is confined to the text decoder.
  PEFT only ships a Gemma 4 aware default target map from 0.19, so the
  version floor is enforced as well.
* DeepSpeed ZeRO-3 has been observed writing empty tensors for offloaded LoRA
  parameters, which trains to a near-zero loss and then reproduces base-model
  behaviour at inference. DeepSpeed is therefore refused rather than silently
  producing an adapter that does not work.
* Transformers deprecated ``TrainingArguments.warmup_ratio`` across the 5.x
  line and removed it in 5.15.0. TRL's ``SFTConfig`` inherits that field
  from ``TrainingArguments``, so passing it raised ``unexpected keyword
  argument 'warmup_ratio'`` on the cluster. The repository keeps its own
  ``warmup_ratio`` name and translates it at the boundary, and the training
  configuration is built and checked before the audio is decoded, so a field
  a library has dropped costs a second rather than a seven-minute stage.
"""

from __future__ import annotations

import inspect
import json
import logging
from dataclasses import asdict, dataclass, field, fields
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from ..analysis.compute_cost import StageCost, Stopwatch, environment_fingerprint
from ..config import CaptionConfig, DataConfig, ModelConfig, TrainConfig, json_safe
from ..hub import load_with_hub_guidance, offline_is_enabled

logger = logging.getLogger(__name__)

#: Loss range observed at initialisation for Gemma 4 E2B on audio samples.
EXPECTED_INITIAL_LOSS_RANGE = (10.0, 20.0)

#: Standard Llama-style projection names used by the Gemma 4 text decoder.
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

#: Module key pattern for the towers that must stay frozen. Gemma 4 holds the
#: audio and vision encoders in separate submodules of the top level model,
#: named ``audio_tower`` and ``vision_tower``, and their projections are
#: wrapped in ``Gemma4ClippableLinear``. PEFT matches an excluded pattern
#: against the whole module key, so the pattern is anchored on those names.
FROZEN_TOWER_PATTERN = r".*(audio_tower|vision_tower).*"


@dataclass
class TrainingOutcome:
    """What one fine-tuning run produced, plus its cost."""

    run_name: str
    output_dir: str
    adapter_path: str
    train_loss: float | None = None
    eval_loss: float | None = None
    train_runtime_s: float = 0.0
    samples_per_second: float = 0.0
    peak_gpu_gb: float = 0.0
    n_train_records: int = 0
    n_eval_records: int = 0
    effective_batch_size: int = 0
    hyperparams: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    measured_tokens_per_record: float | None = None
    expected_audio_tokens_per_record: float | None = None

    @property
    def cost(self) -> StageCost:
        """The measured cost of this run.

        The report quotes a dollar figure per stage, and the figure has to
        come from the same place whether it is written to the outcome file
        or printed to the console. Building it once here keeps the two
        numbers identical.
        """
        return StageCost(
            stage="finetune",
            wall_clock_s=self.train_runtime_s,
            n_items=self.n_train_records,
            peak_gpu_gb=self.peak_gpu_gb,
            notes=f"LoRA fine-tuning, {self.run_name}",
        )

    def save(self, path: Path | str) -> Path:
        """Write the outcome as JSON.

        The payload is made JSON-safe first. ``hyperparams`` is a copy of the
        training configuration, and that configuration declares its output
        directory as a ``Path``, so ``dataclasses.asdict`` carries the path
        object into the document and the write fails with ``TypeError:
        Object of type PosixPath is not JSON serializable``.

        That failure is worth spelling out because of where it happens: the
        adapter and the processor are already on disk, the GPU hours are
        already spent, and the file that records them is the last thing the
        stage writes. A run that fails here has produced a perfectly good
        adapter and no record of what it cost.

        Args:
            path: Where to write the JSON document.

        Returns:
            The path that was written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json_safe(asdict(self))
        payload["cost"] = self.cost.to_dict()
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def _build_lora_config(train_config: TrainConfig) -> Any:
    from peft import LoraConfig, TaskType

    # Both towers are wrapped in Gemma4ClippableLinear, so neither can carry
    # a LoRA adapter. The flags are refused rather than ignored, because a
    # flag that is read nowhere is a promise the run does not keep.
    requested = []
    if train_config.tune_audio_encoder:
        requested.append("tune_audio_encoder")
    if train_config.tune_vision_encoder:
        requested.append("tune_vision_encoder")
    if requested:
        raise ValueError(
            f"Setting {', '.join(requested)} is not supported. Gemma 4 wraps "
            "the audio and vision tower projections in Gemma4ClippableLinear, "
            "an nn.Module wrapper rather than a torch.nn.Linear, and PEFT "
            "cannot wrap it. The towers stay frozen and the adapter is "
            f"limited to the text decoder projections ({', '.join(LORA_TARGET_MODULES)})."
        )

    # Leaving target_modules unset lets PEFT >= 0.19 apply its Gemma 4 aware
    # defaults, which deliberately skip the audio and vision towers. Passing
    # "all-linear" is unsafe: it recurses into the wrapped tower linear layers
    # and drags the frozen encoders into training.
    #
    # A bare projection name is not enough on its own. PEFT matches a name as
    # a suffix against every module key in the model, so "q_proj" selects the
    # vision tower's q_proj as well, and that module is a
    # Gemma4ClippableLinear rather than a torch.nn.Linear. Excluding the
    # towers by name keeps an explicit list inside the text decoder.
    target_modules = (
        list(train_config.target_modules) if train_config.target_modules else None
    )

    return LoraConfig(
        r=train_config.lora_r,
        lora_alpha=train_config.lora_alpha,
        lora_dropout=train_config.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
        exclude_modules=FROZEN_TOWER_PATTERN,
    )


def _sanity_check_loss(loss: float) -> list[str]:
    """Flag an initial loss that indicates a misconfigured run."""
    warnings: list[str] = []
    low, high = EXPECTED_INITIAL_LOSS_RANGE
    if loss > high:
        warnings.append(
            f"Initial loss {loss:.2f} is above the expected {low}-{high} range for "
            "Gemma 4 E2B on audio. Check that the KV cache was not disabled and "
            "that audio features are reaching the model."
        )
    elif loss < low:
        warnings.append(
            f"Initial loss {loss:.2f} is below the expected {low}-{high} range. On an "
            "audio sample this usually means the audio was dropped and the model "
            "trained as text-only."
        )
    return warnings


def _installed_version(package: str) -> str:
    """The installed version of a package, or ``"unknown"``."""
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def accepted_config_fields(config_class: type) -> set[str] | None:
    """The keyword names the installed config class accepts.

    ``trl.SFTConfig`` is a dataclass that inherits every
    ``transformers.TrainingArguments`` field, so the accepted set is wide
    and it moves between releases. It is read from the installed class
    rather than hard-coded, because noticing that a release changed it is
    the entire purpose of the check.

    Returns:
        The accepted keyword names, or ``None`` when the class accepts
        arbitrary keywords and no check is possible.
    """
    try:
        signature = inspect.signature(config_class)
    except (TypeError, ValueError):
        signature = None

    if signature is not None:
        parameters = list(signature.parameters.values())
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
            return None
        accepted = {p.name for p in parameters if p.name != "self"}
        if accepted:
            return accepted

    try:
        return {f.name for f in fields(config_class) if f.init}
    except TypeError:
        return None


def check_config_fields(
    kwargs: dict[str, Any],
    config_class: type,
    *,
    package: str = "trl",
) -> None:
    """Fail loudly when the installed library no longer accepts a field.

    A field that a library has removed is a ``TypeError`` at construction,
    and construction is the last thing the fine-tune stage does: on the
    cluster the run died with ``unexpected keyword argument
    'warmup_ratio'`` after seven minutes of decoding audio and loading
    five billion weights. Checking the signature first turns that into a
    failure in the first second, with a message that names the field and
    the version that dropped it.

    Args:
        kwargs: The keyword arguments about to be passed to the config.
        config_class: The installed config class to check against.
        package: The package the class comes from, for the message.

    Raises:
        RuntimeError: If the class does not accept one of the fields.
    """
    accepted = accepted_config_fields(config_class)
    if accepted is None:
        return

    rejected = sorted(name for name in kwargs if name not in accepted)
    if not rejected:
        return

    raise RuntimeError(
        f"{package} {_installed_version(package)} does not accept the "
        f"SFTConfig field(s): {', '.join(rejected)}. That release has "
        "removed or renamed them, and the repository's own configuration "
        "files are unaffected: the field is translated to the library's "
        "name in clotho_retrieval.finetune.train_lora.sft_config_kwargs, "
        "so that translation needs updating for this version."
    )


def sft_config_kwargs(
    train_config: TrainConfig,
    *,
    output_dir: Path | str,
    has_eval: bool,
    bf16: bool,
) -> dict[str, Any]:
    """The keyword arguments handed to ``trl.SFTConfig``.

    Kept free of the model, the dataset and the GPU so that it can be
    checked by a unit test and reused by any caller.

    The repository's own configuration keeps ``warmup_ratio`` because that
    is the unambiguous name for the setting and the YAML files say so. The
    library's name is not the same. Transformers deprecated
    ``TrainingArguments.warmup_ratio`` across the 5.x line and removed it
    in 5.15.0, and TRL's ``SFTConfig`` inherits that field from
    ``TrainingArguments``, so passing it raised ``unexpected keyword
    argument 'warmup_ratio'`` on the cluster. ``warmup_steps`` replaces it
    with the same meaning in every 5.x release: a value below 1 is a
    fraction of the total number of steps, and a value of 1 or more is an
    exact number of steps.
    """
    return {
        "output_dir": str(output_dir),
        "run_name": train_config.run_name,
        "num_train_epochs": train_config.num_train_epochs,
        "per_device_train_batch_size": train_config.per_device_train_batch_size,
        "gradient_accumulation_steps": train_config.gradient_accumulation_steps,
        "learning_rate": train_config.learning_rate,
        "warmup_steps": train_config.warmup_ratio,
        "lr_scheduler_type": train_config.lr_scheduler_type,
        "weight_decay": train_config.weight_decay,
        "optim": train_config.optim,
        "max_grad_norm": train_config.max_grad_norm,
        "logging_steps": train_config.logging_steps,
        "eval_strategy": train_config.eval_strategy if has_eval else "no",
        "save_strategy": train_config.save_strategy,
        "save_total_limit": train_config.save_total_limit,
        "seed": train_config.seed,
        "max_length": train_config.max_seq_length,
        "bf16": bf16,
        "report_to": [],
        # Mandatory for audio SFT. Without these, TRL pre-tokenises and
        # destroys the audio arrays, or drops the multimodal columns.
        "remove_unused_columns": train_config.remove_unused_columns,
        "dataset_text_field": "",
        "dataset_kwargs": {"skip_prepare_dataset": train_config.skip_prepare_dataset},
    }


def build_sft_config(
    train_config: TrainConfig,
    *,
    output_dir: Path | str,
    has_eval: bool,
    bf16: bool,
) -> Any:
    """Build the ``trl.SFTConfig`` for a run, after checking its fields.

    The configuration is built before the audio is decoded and the weights
    are loaded, so a field that the installed library no longer accepts
    costs a second rather than the seven minutes the fine-tune stage
    spends reaching the point where it would otherwise fail.
    """
    from trl import SFTConfig

    kwargs = sft_config_kwargs(
        train_config, output_dir=output_dir, has_eval=has_eval, bf16=bf16
    )
    check_config_fields(kwargs, SFTConfig)
    return SFTConfig(**kwargs)


def run_lora_finetune(
    train_config: TrainConfig,
    model_config: ModelConfig,
    data_config: DataConfig,
    caption_config: CaptionConfig | None = None,
    *,
    output_dir: Path | str | None = None,
    train_split: Any = None,
    eval_split: Any = None,
    prompt: str | None = None,
) -> TrainingOutcome:
    """Fine-tune Gemma 4 E2B with LoRA on Clotho captions.

    Args:
        train_config: Optimiser, schedule and LoRA hyperparameters.
        model_config: Base model loading settings.
        data_config: Audio preprocessing settings.
        caption_config: Supplies the prompt id.
        output_dir: Where checkpoints land. Defaults to ``train_config.output_dir``.
        train_split: A ``ClothoSplit`` of training audio and captions.
        eval_split: Optional held-out split for the eval loss.
        prompt: Instruction text. Must match inference time.

    Returns:
        A :class:`TrainingOutcome` with the adapter path and measured cost.
    """
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    from trl import SFTTrainer

    from ..captioning.model import (
        check_dependency_versions,
        gemma_attn_implementation,
        verify_processor,
    )
    from ..captioning.prompts import get_prompt
    from .collator import AudioCaptionCollator
    from .data import collate_split

    check_dependency_versions(strict=True)
    caption_config = caption_config or CaptionConfig()
    prompt = prompt or get_prompt(caption_config.prompt_id)
    output_dir = Path(output_dir or train_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if train_split is None:
        raise ValueError("run_lora_finetune() needs a training split.")

    # The training configuration is built first, before the audio is decoded
    # and the weights are loaded. A field that the installed library no
    # longer accepts is a one-second failure here instead of a seven-minute
    # one after the stage has spent GPU time on work that is thrown away.
    sft_config = build_sft_config(
        train_config,
        output_dir=output_dir,
        has_eval=eval_split is not None,
        bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
    )

    processor = load_with_hub_guidance(
        lambda: AutoProcessor.from_pretrained(
            model_config.model_id, local_files_only=offline_is_enabled()
        ),
        model_id=model_config.model_id,
    )
    verify_processor(processor)

    # ``audio_root`` is the directory that holds the split directories, and
    # ``data.root`` is that directory: the split name is appended by
    # ``collate_split``. Appending another "clotho" here would point the
    # trainer at data/clotho/clotho, where no clip can be found.
    dataset = collate_split(train_split, prompt, data_config, audio_root=data_config.root)
    eval_dataset = (
        collate_split(eval_split, prompt, data_config, audio_root=data_config.root)
        if eval_split is not None
        else None
    )

    # TRL will not accept the in-memory record list as a training set: since
    # 1.10 it requires a ``datasets.Dataset`` or a ``datasets.IterableDataset``
    # and refuses anything else with ``train_dataset must be a `Dataset` or
    # `IterableDataset```. The records cannot simply be written into Arrow
    # either, because each of the five captions of a clip would carry its own
    # copy of the waveform, turning 5.6 GB of audio into roughly 28 GB.
    #
    # So the trainer receives an Arrow table of record indices, and the
    # collator resolves each index back to the record in this store. The
    # evaluation rows are numbered after the training rows, so the two
    # datasets share one store without overlapping.
    records = list(dataset.records)
    if eval_dataset is not None:
        records.extend(eval_dataset.records)
    trainer_train_dataset = dataset.to_hf_dataset()
    trainer_eval_dataset = (
        eval_dataset.to_hf_dataset(offset=len(dataset)) if eval_dataset is not None else None
    )

    model = load_with_hub_guidance(
        lambda: AutoModelForMultimodalLM.from_pretrained(
            model_config.model_id,
            dtype=_resolve_dtype(model_config.dtype),
            attn_implementation=gemma_attn_implementation(model_config.attn_implementation),
            local_files_only=offline_is_enabled(),
        ),
        model_id=model_config.model_id,
    )
    model.config.use_cache = True  # Load-bearing for Gemma 4 KV sharing.

    from peft import get_peft_model

    model = get_peft_model(model, _build_lora_config(train_config))

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info("Training %s of %s parameters (%.4f%%)", f"{trainable:,}", f"{total:,}", 100 * trainable / total)

    if train_config.gradient_checkpointing:
        # Preferred over disabling the cache: it saves memory without
        # corrupting attention on this architecture.
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    collator = AudioCaptionCollator(processor, max_length=train_config.max_seq_length, records=records)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=trainer_train_dataset,
        eval_dataset=trainer_eval_dataset,
        data_collator=collator,
        processing_class=processor.tokenizer,
    )

    torch.manual_seed(train_config.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    stopwatch = Stopwatch(stage="finetune").start()
    result = trainer.train()
    elapsed = stopwatch.stop()

    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))
    adapter_path = str(output_dir)

    peak_gb = (
        torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
    )

    warnings: list[str] = []
    for record in trainer.state.log_history:
        if "loss" in record and "epoch" in record and record.get("epoch", 0) < 0.05:
            warnings.extend(_sanity_check_loss(float(record["loss"])))
    for message in warnings:
        logger.warning(message)

    outcome = TrainingOutcome(
        run_name=train_config.run_name,
        output_dir=str(output_dir),
        adapter_path=adapter_path,
        train_loss=float(getattr(result, "training_loss", 0.0)) or None,
        eval_loss=float(trainer.state.log_history[-1].get("eval_loss", 0.0)) if eval_dataset else None,
        train_runtime_s=elapsed,
        samples_per_second=len(dataset) / elapsed if elapsed else 0.0,
        peak_gpu_gb=peak_gb,
        n_train_records=len(dataset),
        n_eval_records=len(eval_dataset) if eval_dataset else 0,
        effective_batch_size=train_config.per_device_train_batch_size * train_config.gradient_accumulation_steps,
        hyperparams=asdict(train_config) | {"prompt_id": caption_config.prompt_id, "model_id": model_config.model_id},
        environment=environment_fingerprint(),
        warnings=warnings,
    )
    outcome.save(output_dir / "training_outcome.json")

    logger.info(
        "Fine-tuning finished in %.1f min; adapter written to %s",
        elapsed / 60,
        adapter_path,
    )
    return outcome


def _resolve_dtype(name: str) -> Any:
    from ..captioning.model import resolve_dtype

    return resolve_dtype(name)
