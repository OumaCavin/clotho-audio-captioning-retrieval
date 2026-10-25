"""LoRA fine-tuning driver.

Several Gemma 4 training pitfalls are handled here explicitly rather than
left to defaults, because each of them produces a run that *looks* healthy:

* The KV cache is load-bearing state in Gemma 4, not a decode optimisation,
  because layers are configured to share keys and values. Disabling it, as
  most LoRA tutorials do, corrupts attention and drives the loss to the 10-15
  range with near-random predictions. The cache is therefore left enabled and
  gradient checkpointing is used for memory instead.
* Whether the audio reached the model is measured rather than inferred from
  the loss. The trainer counts the input tokens it has seen, so the tokens in
  one training record can be divided out of the log and compared against the
  audio span the clip durations imply. A record without its audio holds only
  the prompt and the caption, about a seventh of the size, so the two cases
  cannot be confused. The first cluster run measured 673 tokens per record
  against the 570 audio tokens a 22.8 s Clotho clip implies.
* A training loss in the single digits at step 1 is normal for E2B and is not
  a sign of a broken run. The first cluster run started at 6.74, fell to 1.70
  within one epoch and evaluated at 1.78 after three, because Gemma 4 E2B
  already captions audio well before it is fine-tuned. A loss that stays high
  is the anomaly: a caption cannot be predicted from the prompt alone, so a
  run whose audio never arrived starts near ln(V) and loses *more*, not less.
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
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from ..analysis.compute_cost import (
    StageCost,
    Stopwatch,
    detect_gpu_name,
    environment_fingerprint,
    named_gpu,
)
from ..config import CaptionConfig, DataConfig, ModelConfig, TrainConfig, json_safe
from ..hub import load_with_hub_guidance, offline_is_enabled
from .data import collate_split, estimate_audio_tokens, mean_clip_duration
from .history import LivePlotCallback, parse_trainer_log, write_training_history

logger = logging.getLogger(__name__)

#: Loss above which the first logged step is reported as suspect.
#:
#: The first run on the cluster started at 6.74, fell to 1.70 within one
#: epoch and evaluated at 1.78 after three epochs, so the range assumed
#: before that run was never calibrated against a real one. Only the upper
#: end is a fault: a loss that is too *low* is evidence that the model is
#: already good at the task, which is what an audio-grounded run looks like.
MAX_PLAUSIBLE_INITIAL_LOSS = 20.0

#: Evaluation loss above which the run is reported as having learned nothing.
#:
#: A caption cannot be predicted from the prompt alone, so a run whose audio
#: never arrived settles near ln(V), about 12.5, and a healthy run settles
#: near 1.8. Five sits between the two with room on either side.
MAX_PLAUSIBLE_EVAL_LOSS = 5.0

#: The note a recovered record carries, so a later invocation can tell a
#: record it parsed from a log from one the run itself wrote. Only the
#: former is rewritten when the recovery runs again.
RECOVERY_MARKER = "Recovered from the printed log"

#: Fraction of the expected audio-token span a training record has to carry
#: for the run to count as audio-grounded.
#:
#: A record without its audio holds only the prompt and the caption, which
#: is about a seventh of the size of one that carries the audio, so any
#: threshold between a fifth and nine tenths separates the two cases. Six
#: tenths is used because it also survives a mean clip duration that is
#: overestimated by half.
AUDIO_TOKEN_PRESENCE_RATIO = 0.6

#: Mean clip duration used when the split does not carry its durations.
#:
#: This is the documented mean of the Clotho development split.
DEFAULT_MEAN_CLIP_DURATION_S = 22.8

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
    gpu_name: str = "unknown"
    gpu_hourly_usd: float | None = None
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

        The accelerator is named rather than assumed. A dollar figure is
        only comparable with another one when both were priced on the same
        card, and the run knows which card it was given: the training
        process can ask. Leaving the name out would price these hours at
        the default rate, which is a different rate from the one the
        captioning and retrieval stages were priced at, and the report
        would then be adding dollars that were never comparable.
        """
        return StageCost(
            stage="finetune",
            wall_clock_s=self.train_runtime_s,
            n_items=self.n_train_records,
            peak_gpu_gb=self.peak_gpu_gb,
            gpu_name=self.gpu_name,
            gpu_hourly_usd=self.gpu_hourly_usd,
            notes=f"LoRA fine-tuning, {self.run_name}",
        )

    def save(self, path: Path | str, *, include_cost: bool = True) -> Path:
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
            include_cost: Whether to write the cost block. A run whose
                accelerator is not known has no rate to apply to its hours,
                and a cost with a guessed rate is worse than no cost: the
                report would price the stage at a rate nothing else was
                priced at.

        Returns:
            The path that was written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json_safe(asdict(self))
        if include_cost:
            payload["cost"] = self.cost.to_dict()
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def _read_outcome(path: Path) -> dict[str, Any] | None:
    """The outcome file as it stands, or ``None`` when there is none to read.

    A file that cannot be parsed is treated as no file at all. The recovery
    is there to produce a record, and refusing to overwrite a document it
    cannot read would leave the run with no record rather than with a
    better one.
    """
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        logger.warning("Could not read %s (%s), so it is rebuilt.", path, error)
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _was_recovered(outcome: Mapping[str, Any]) -> bool:
    """True when the record was parsed from a log rather than written by the run."""
    notes = outcome.get("warnings")
    if not isinstance(notes, (list, tuple)):
        return False
    return any(str(note).startswith(RECOVERY_MARKER) for note in notes)


def recover_training_outcome(
    log_path: Path | str,
    output_dir: Path | str,
    *,
    run_name: str,
    gpu_name: str | None = None,
    gpu_hourly_usd: float | None = None,
) -> Path | None:
    """Rebuild the record of a run from the log the run printed.

    A fine-tuning run that was started before the stage wrote its outcome
    leaves no record of what it cost, and the report then says that the
    stage was not measured. The stage printed its own summary when it
    finished, and that summary is enough to rebuild the record: the wall
    clock, the peak memory and the loss are all in it.

    The accelerator is not in the stage's log. The batch script is what
    names the card, so the operator has to say which one the run was on,
    because the dollar figure depends on it and a guessed rate would be a
    figure the report could not stand behind. Without a name the record is
    still written, with the hours in it and no cost, and the report says
    the stage was not priced rather than pricing it at a rate nothing else
    was priced at.

    A run that already has an outcome keeps it. The file the run wrote is
    better evidence than a log parsed after the fact. A record this function
    wrote is not that: it is a record parsed from a log, and re-running the
    recovery with the card now named is how that record is corrected, so a
    recovered record is rewritten rather than kept.

    The card is remembered across invocations. Which machine a run was on is a
    fact about the machine, and once it has been established there is no
    reason for a later invocation to forget it, so a recovery that names no
    card keeps the one the previous recovery found.

    Args:
        log_path: The printed log of the run.
        output_dir: The run directory to write the record into.
        run_name: The name the run is filed under.
        gpu_name: The accelerator the run was on, when it is known. A
            placeholder such as "unknown" means it is not known.
        gpu_hourly_usd: The hourly rate, when it is not the built-in one.

    Returns:
        The path that was written, or ``None`` when the log does not say
        how long the run took.
    """
    output_dir = Path(output_dir)
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    final = parse_trainer_log(text).final

    path = output_dir / "training_outcome.json"
    existing = _read_outcome(path)
    if existing is not None and not _was_recovered(existing):
        logger.info("%s is already there, so the run's own record stands.", path)
        return path

    wall_clock_s = final.get("stage_wall_clock_s") or final.get("train_runtime_s")
    if wall_clock_s is None:
        logger.warning("The log does not say how long the run took.")
        return None

    # A name that only says the card is unknown is not a name, so it is
    # dropped here rather than priced further down. The hours of a stage
    # whose accelerator was never identified are recorded, and the report
    # says the stage was not priced.
    gpu = (
        named_gpu(gpu_name)
        or named_gpu(final.get("gpu_name"))
        or named_gpu((existing or {}).get("gpu_name"))
    )
    notes = [f"{RECOVERY_MARKER} {log_path}, not written by the run."]
    if final.get("stage_wall_clock_s") is None:
        notes.append(
            "The wall clock is the trainer's training loop, so it leaves out the "
            "evaluation passes the accelerator was busy with."
        )
    if gpu is None:
        notes.append(
            "The accelerator was not named, so the hours are recorded without a cost."
        )

    outcome = TrainingOutcome(
        run_name=run_name,
        output_dir=str(output_dir),
        adapter_path=str(output_dir),
        train_loss=final.get("train_loss"),
        eval_loss=final.get("eval_loss"),
        train_runtime_s=float(wall_clock_s),
        samples_per_second=float(final.get("samples_per_second") or 0.0),
        peak_gpu_gb=float(final.get("peak_gpu_gb") or 0.0),
        n_train_records=int(final.get("n_train_records") or 0),
        n_eval_records=int(final.get("n_eval_records") or 0),
        effective_batch_size=int(final.get("effective_batch_size") or 0),
        gpu_name=str(gpu) if gpu else "unknown",
        gpu_hourly_usd=gpu_hourly_usd,
        warnings=notes,
    )
    written = outcome.save(path, include_cost=bool(gpu))
    logger.info(
        "Wrote %s (%.2f h on %s).", written, outcome.train_runtime_s / 3600.0, outcome.gpu_name
    )
    return written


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


def measure_tokens_per_record(
    log_history: Sequence[Mapping[str, Any]],
    n_records: int,
) -> float | None:
    """Tokens in one training record, measured from the trainer's log.

    The trainer counts the unpadded input tokens it has seen and reports
    that count as ``num_tokens``, and it reports ``epoch`` alongside it.
    Both are cumulative, so the ratio of their differences gives the tokens
    in one record. Nothing else has to be known: the batch size, the
    gradient accumulation factor and the logging interval all cancel out,
    which means the measurement survives a change to any of them.

    The first cluster run measured 673 tokens per record. A Clotho clip
    averages 22.8 s, which is 570 audio tokens at 40 ms per token, so the
    records carried the audio. A record without its audio would have held
    only the prompt and the caption, about 95 tokens.

    Args:
        log_history: The trainer's log history.
        n_records: How many records the training set holds.

    Returns:
        The median number of tokens per record, or ``None`` when the log
        does not carry enough information to measure it.
    """
    if n_records <= 0:
        return None

    ratios: list[float] = []
    previous_epoch = 0.0
    previous_tokens = 0.0
    for record in log_history:
        # Only training records carry a loss. The evaluation records are
        # logged under "eval_loss" and would otherwise break the series,
        # because they report the token counter at a moment when no
        # training tokens have been consumed.
        if "loss" not in record or "num_tokens" not in record or "epoch" not in record:
            continue
        try:
            epoch = float(record["epoch"])
            tokens = float(record["num_tokens"])
        except (TypeError, ValueError):
            continue
        token_delta = tokens - previous_tokens
        record_delta = (epoch - previous_epoch) * n_records
        if token_delta > 0 and record_delta > 0:
            ratios.append(token_delta / record_delta)
        previous_epoch = epoch
        previous_tokens = tokens

    if not ratios:
        return None
    return float(statistics.median(ratios))


def check_audio_grounding(
    tokens_per_record: float | None,
    expected_audio_tokens_per_record: float,
    *,
    min_ratio: float = AUDIO_TOKEN_PRESENCE_RATIO,
) -> list[str]:
    """Flag a run whose training records do not carry the audio span.

    The check measures the records and compares them with the span the
    clip durations imply. It does not infer anything from the loss: a
    caption cannot be predicted from the prompt alone, so a run whose audio
    never arrived starts *higher* than one whose audio did, and a loss
    threshold cannot tell the two apart.

    Args:
        tokens_per_record: The measured tokens per record, or ``None``.
        expected_audio_tokens_per_record: The audio tokens one clip implies.
        min_ratio: The fraction of that span a record has to carry.

    Returns:
        The warnings to report. An empty list means the records carry the
        audio.
    """
    if tokens_per_record is None or expected_audio_tokens_per_record <= 0:
        return []
    ratio = tokens_per_record / expected_audio_tokens_per_record
    if ratio >= min_ratio:
        return []
    return [
        f"The training records carry {tokens_per_record:.0f} tokens each, but the "
        f"clips imply about {expected_audio_tokens_per_record:.0f} audio tokens per "
        f"record, which is {ratio:.0%} of the expected span. The audio most likely "
        "never reached the model and the run trained on the text alone."
    ]


def _sanity_check_loss(loss: float) -> list[str]:
    """Flag an initial loss that indicates a misconfigured run.

    Only a loss that is too *high* is reported. The check used to fire on a
    loss below the expected range as well, on the grounds that a low loss
    meant the audio had been dropped. That reasoning runs backwards: a
    caption is unpredictable from the prompt alone, so a run without the
    audio starts near ``ln(V)`` and loses more, not less. The first run on
    the cluster started at 6.74 with the audio present and was reported as
    broken for it.

    Whether the audio arrived is settled by :func:`check_audio_grounding`,
    which measures the training records instead of guessing from the loss.
    """
    warnings: list[str] = []
    if loss > MAX_PLAUSIBLE_INITIAL_LOSS:
        warnings.append(
            f"Initial loss {loss:.2f} is above {MAX_PLAUSIBLE_INITIAL_LOSS:.0f} for "
            "Gemma 4 E2B on audio. Check that the KV cache was not disabled and "
            "that audio features are reaching the model."
        )
    return warnings


def _sanity_check_eval_loss(eval_loss: float | None) -> list[str]:
    """Flag a run that finished without learning anything."""
    if eval_loss is None:
        return []
    if eval_loss <= MAX_PLAUSIBLE_EVAL_LOSS:
        return []
    return [
        f"The evaluation loss settled at {eval_loss:.2f}, above "
        f"{MAX_PLAUSIBLE_EVAL_LOSS:.0f}. A caption cannot be predicted from the "
        "prompt alone, so a run that ends this high most likely never saw the "
        "audio."
    ]


def _mean_clip_duration(split: Any) -> float:
    """The mean clip duration of a split, in seconds.

    The durations are read from the split when it carries them. A split that
    cannot be read falls back to the documented mean rather than failing the
    run: this number feeds a diagnostic, and a diagnostic is not worth
    failing three GPU hours over.
    """
    try:
        return mean_clip_duration(split, default=DEFAULT_MEAN_CLIP_DURATION_S)
    except (AttributeError, TypeError, ValueError):
        logger.warning(
            "The mean clip duration could not be read from the split; assuming %.1f s.",
            DEFAULT_MEAN_CLIP_DURATION_S,
        )
        return DEFAULT_MEAN_CLIP_DURATION_S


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

    # The curve is drawn while the run is going, not only at the end of it.
    # On a cluster with no display the picture on disk is the only way to
    # see the loss move, and a run that is killed by the scheduler leaves
    # its curve behind rather than nothing at all.
    live_plot = LivePlotCallback(output_dir, run_name=train_config.run_name)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=trainer_train_dataset,
        eval_dataset=trainer_eval_dataset,
        data_collator=collator,
        processing_class=processor.tokenizer,
        callbacks=[live_plot],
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

    # The evaluation loss is read from the log rather than from its last
    # entry. The last entry is an evaluation record only when the run ends
    # on one, and a trainer that logs anything after the final evaluation
    # would leave the outcome claiming an evaluation loss of zero.
    eval_loss: float | None = None
    for record in trainer.state.log_history:
        if "eval_loss" in record:
            eval_loss = float(record["eval_loss"])
    if eval_dataset is None:
        eval_loss = None
    warnings.extend(_sanity_check_eval_loss(eval_loss))

    # Whether the audio reached the model is measured, not assumed. The
    # tokens in one training record are divided out of the trainer's log and
    # compared with the audio span the clip durations imply.
    mean_duration_s = _mean_clip_duration(train_split)
    expected_audio_tokens = float(estimate_audio_tokens(1, mean_duration_s))
    tokens_per_record = measure_tokens_per_record(trainer.state.log_history, len(dataset))
    warnings.extend(check_audio_grounding(tokens_per_record, expected_audio_tokens))
    if tokens_per_record is not None:
        logger.info(
            "Audio grounding: %.0f tokens per record, against about %.0f audio tokens "
            "per record implied by a %.1f s mean clip",
            tokens_per_record,
            expected_audio_tokens,
            mean_duration_s,
        )

    for message in warnings:
        logger.warning(message)

    outcome = TrainingOutcome(
        run_name=train_config.run_name,
        output_dir=str(output_dir),
        adapter_path=adapter_path,
        train_loss=float(getattr(result, "training_loss", 0.0)) or None,
        eval_loss=eval_loss,
        train_runtime_s=elapsed,
        samples_per_second=len(dataset) / elapsed if elapsed else 0.0,
        peak_gpu_gb=peak_gb,
        n_train_records=len(dataset),
        n_eval_records=len(eval_dataset) if eval_dataset else 0,
        effective_batch_size=train_config.per_device_train_batch_size * train_config.gradient_accumulation_steps,
        gpu_name=detect_gpu_name(),
        hyperparams=asdict(train_config) | {"prompt_id": caption_config.prompt_id, "model_id": model_config.model_id},
        environment=environment_fingerprint(),
        warnings=warnings,
        measured_tokens_per_record=tokens_per_record,
        expected_audio_tokens_per_record=expected_audio_tokens,
    )
    outcome.save(output_dir / "training_outcome.json")
    # The whole log is written once more at the end, so the persisted
    # history is the trainer's own record rather than the callback's view
    # of it. The callback only sees the events it was told about; the
    # trainer's log is the authoritative list.
    write_training_history(
        trainer.state.log_history,
        output_dir,
        run_name=train_config.run_name,
        final={
            "train_loss": outcome.train_loss,
            "eval_loss": outcome.eval_loss,
            "train_runtime_s": outcome.train_runtime_s,
            "peak_gpu_gb": outcome.peak_gpu_gb,
            "n_train_records": outcome.n_train_records,
            "effective_batch_size": outcome.effective_batch_size,
        },
    )

    logger.info(
        "Fine-tuning finished in %.1f min; adapter written to %s",
        elapsed / 60,
        adapter_path,
    )
    return outcome


def _resolve_dtype(name: str) -> Any:
    from ..captioning.model import resolve_dtype

    return resolve_dtype(name)
