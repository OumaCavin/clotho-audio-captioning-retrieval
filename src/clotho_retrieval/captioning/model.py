"""Loading and verifying the Gemma 4 E2B captioning model.

The audio contract for Gemma 4 is not the same as for Gemma 3n, and the
difference is silent. Gemma 4 takes ``input_features`` (a 128-bin mel
spectrogram) plus ``input_features_mask``; Gemma 3n takes ``input_values``.
Passing the wrong key, or a processor that has lost its feature extractor,
does not raise. It produces plausible-looking sentences that are not grounded
in the audio.

:func:`verify_processor` exists specifically to catch those two failures
before any GPU time is spent, because they are otherwise indistinguishable
from a model that simply captions badly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import ModelConfig
from ..constants import (
    GEMMA_ATTN_IMPLEMENTATION,
    GEMMA_ATTN_SUBCONFIGS,
    GEMMA_AUDIO_ATTN_IMPLEMENTATION,
    GEMMA_AUDIO_INPUT_KEY,
    GEMMA_AUDIO_MASK_KEY,
    GEMMA_EXPECTED_SAMPLE_RATE,
    MAX_SEQUENCE_LENGTH_HINT,
    MIN_PEFT_VERSION,
    MIN_TORCHVISION_VERSION,
    MIN_TRANSFORMERS_VERSION,
    MIN_TRL_VERSION,
)
from ..hub import load_with_hub_guidance, offline_is_enabled

logger = logging.getLogger(__name__)


@dataclass
class Captioner:
    """A loaded Gemma 4 E2B with an optional LoRA adapter attached."""

    model: Any
    processor: Any
    config: ModelConfig
    #: Description of what was actually loaded, written into every result file.
    provenance: dict

    @property
    def device(self) -> str:
        return str(getattr(self.model, "device", self.config.device))

    @property
    def is_finetuned(self) -> bool:
        return bool(self.provenance.get("adapter_path"))

    def tokenize(self, audio: Any, prompt: str) -> dict[str, Any]:
        """Build model inputs for one audio clip and one prompt.

        Returns a dict containing ``input_ids``, ``input_features`` and
        ``input_features_mask``, which is the full set Gemma 4 needs.
        """
        from .prompts import build_messages

        messages = build_messages(audio, prompt)
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        return dict(inputs)

    def generate(self, audio: Any, prompt: str, **generation_kwargs) -> str:
        """Caption one clip, returning plain decoded text."""
        from ..captioning.generate import generate_one

        # ``generate_one`` also reports the raw text, the token counts and
        # the input length. This wrapper is the simple public API and returns
        # the caption alone.
        caption, _, _, _ = generate_one(self, audio, prompt, **generation_kwargs)
        return caption


def _parse_version(raw: str) -> tuple[int, ...]:
    """Best-effort numeric prefix of a version string."""
    parts: list[int] = []
    for chunk in raw.split("."):
        digits = ""
        for character in chunk:
            if character.isdigit():
                digits += character
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts or (0,))


def check_dependency_versions(strict: bool = True) -> dict[str, tuple[int, ...]]:
    """Verify that the installed modelling stack clears the version floors.

    The floors are not cosmetic:

    * ``transformers >= 5.5.2`` adds Gemma 4 support, fixes a ``use_cache=False``
      bug that corrupts attention for this architecture (the KV cache is
      load-bearing state for Gemma 4's KV sharing, not just a decode-time
      optimisation), and removes a spurious ``mm_token_type_ids`` requirement
      that fires on every training step.
    * ``peft >= 0.19.0`` ships Gemma 4 aware default LoRA target modules,
      which match the text decoder by name and leave the towers alone. Older
      releases have no such map and raise on ``Gemma4ClippableLinear``, the
      wrapper Gemma 4 puts around every tower projection. PEFT consults
      ``exclude_modules`` before it checks a module's type, so the towers can
      be excluded by name, but the default map is the version that knows
      where the text decoder lives.
    * ``trl >= 1.4.0`` adds chunked cross-entropy, which matters because E2B's
      per-layer embedding tables dominate memory for a model billed as 2B.
    * ``torchvision >= 0.22.1`` is not a modelling dependency, but it is a
      hard one. The Gemma 4 processor imports ``torchvision.transforms.v2``
      at module level, so ``AutoProcessor.from_pretrained`` cannot build a
      processor without it. transformers reports that as a failure to import
      the processor, one level above the package that is actually missing, so
      the floor is what turns it into a sentence about torchvision.

    Returns:
        A mapping of package name to parsed installed version.
    """
    from importlib.metadata import PackageNotFoundError, version

    floors = {
        "transformers": MIN_TRANSFORMERS_VERSION,
        "peft": MIN_PEFT_VERSION,
        "trl": MIN_TRL_VERSION,
        "torchvision": MIN_TORCHVISION_VERSION,
    }
    found: dict[str, tuple[int, ...]] = {}
    problems: list[str] = []

    for package, floor in floors.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            problems.append(f"{package} is not installed (need >= {floor})")
            continue
        found[package] = _parse_version(installed)
        if found[package] < _parse_version(floor):
            problems.append(f"{package}=={installed} is below the required {floor}")

    if problems:
        message = (
            "Unsupported modelling stack:\n  - "
            + "\n  - ".join(problems)
            + "\nFix with: pip install -U "
            + " ".join(f'"{p}>={v}"' for p, v in floors.items())
        )
        if strict:
            raise RuntimeError(message)
        logger.warning(message)

    return found


def verify_processor(processor: Any) -> dict:
    """Check that the loaded processor can actually encode audio.

    A saved-and-reloaded processor can lose its ``feature_extractor`` block.
    When that happens ``processor.feature_extractor`` is ``None`` and audio is
    dropped silently: the model runs as a text-only model and still emits a
    fluent, confident description. This has bitten several published Gemma 4
    conversions, so it is worth an explicit assertion.
    """
    feature_extractor = getattr(processor, "feature_extractor", None)
    if feature_extractor is None:
        raise RuntimeError(
            "The processor has no feature_extractor, so audio would be dropped "
            "silently and the model would caption from text alone. This happens "
            "when processor.save_pretrained() strips the feature_extractor block "
            "from processor_config.json. Reload the processor from the original "
            "model id rather than from a locally saved copy."
        )

    sample_rate = int(getattr(feature_extractor, "sampling_rate", 0))
    if sample_rate != GEMMA_EXPECTED_SAMPLE_RATE:
        raise RuntimeError(
            f"Feature extractor expects {sample_rate} Hz but Gemma 4 E2B is trained "
            f"on {GEMMA_EXPECTED_SAMPLE_RATE} Hz audio."
        )

    return {
        "feature_extractor": type(feature_extractor).__name__,
        "sampling_rate": sample_rate,
        "feature_size": int(getattr(feature_extractor, "feature_size", 0)),
        "audio_input_key": GEMMA_AUDIO_INPUT_KEY,
        "audio_mask_key": GEMMA_AUDIO_MASK_KEY,
    }


def resolve_dtype(name: str) -> Any:
    """Map a dtype name to a torch dtype.

    ``float16`` is offered but warned against: Gemma 4 sets an attention logit
    floor of ``-1e9``, which overflows the fp16 maximum of 65504 and raises
    ``value cannot be converted to type c10::Half without overflow``. That
    failure lands specifically on T4-class cards.
    """
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "auto": "auto",
    }
    if name not in mapping:
        raise ValueError(f"Unknown dtype {name!r}. Choose from {sorted(mapping)}")
    if name in {"float16", "fp16"}:
        logger.warning(
            "float16 can overflow on Gemma 4 (attention logit floor -1e9 exceeds "
            "the fp16 maximum). Prefer bfloat16, or float32 on T4."
        )
    return mapping[name]


def gemma_attn_implementation(
    attn_implementation: str = GEMMA_ATTN_IMPLEMENTATION,
) -> dict[str, str]:
    """Return the per-submodel attention implementation mapping for Gemma 4.

    Gemma 4 is not one attention implementation, it is three of them, and they
    do not have the same options. The text decoder and the vision tower both
    support ``sdpa``. The audio tower does not: upstream implements its chunked
    local attention by hand and sets ``_supports_sdpa = False`` on
    ``Gemma4AudioModel``, so asking the whole model for ``sdpa`` fails while
    the audio tower is being built::

        ValueError: Gemma4AudioModel does not support an attention
        implementation through torch.nn.functional.scaled_dot_product_attention
        yet.

    ``transformers`` can dispatch one implementation per submodel, but only if
    it is handed a mapping rather than a string. The mapping is keyed by
    sub-config name, and the empty key names the model itself.

    Args:
        attn_implementation: The implementation to use for the parts of the
            model that support more than one. The audio tower ignores it.

    Returns:
        A mapping suitable for the ``attn_implementation`` argument of
        ``from_pretrained``.
    """
    mapping = {"": attn_implementation}
    for sub_config in GEMMA_ATTN_SUBCONFIGS:
        mapping[sub_config] = attn_implementation
    # The audio tower is the exception, and it is the whole reason this
    # function exists rather than a bare string.
    mapping["audio_config"] = GEMMA_AUDIO_ATTN_IMPLEMENTATION
    return mapping


def load_captioner(
    config: ModelConfig,
    *,
    strict_versions: bool = True,
) -> Captioner:
    """Load Gemma 4 E2B, optionally with a LoRA adapter, and verify it.

    ``AutoModelForMultimodalLM`` is the documented class for audio on the E2B
    and E4B tiers. The 31B dense and 26B-A4B mixture-of-experts sizes are text
    and image only, so "Gemma 4 supports audio" is a size-specific claim.
    """
    check_dependency_versions(strict=strict_versions)

    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    dtype = resolve_dtype(config.dtype)
    attn = gemma_attn_implementation(config.attn_implementation)
    logger.info(
        "Loading %s (dtype=%s, attn=%s, audio_attn=%s)",
        config.model_id,
        config.dtype,
        config.attn_implementation,
        attn["audio_config"],
    )

    processor = load_with_hub_guidance(
        lambda: AutoProcessor.from_pretrained(
            config.model_id,
            trust_remote_code=config.trust_remote_code,
            local_files_only=offline_is_enabled(),
        ),
        model_id=config.model_id,
    )
    processor_info = verify_processor(processor)

    model = load_with_hub_guidance(
        lambda: AutoModelForMultimodalLM.from_pretrained(
            config.model_id,
            dtype=dtype,
            device_map="auto" if config.device == "cuda" else None,
            attn_implementation=attn,
            trust_remote_code=config.trust_remote_code,
            local_files_only=offline_is_enabled(),
        ),
        model_id=config.model_id,
    )

    provenance: dict = {
        "model_id": config.model_id,
        "dtype": config.dtype,
        "attn_implementation": config.attn_implementation,
        # The mapping actually handed to transformers, because the audio tower
        # never uses the configured implementation.
        "attn_implementation_per_submodel": dict(attn),
        "processor": processor_info,
        "adapter_path": None,
        "torch_version": torch.__version__,
        "transformers_version": _installed_version("transformers"),
        "peft_version": _installed_version("peft"),
        "max_sequence_length_hint": MAX_SEQUENCE_LENGTH_HINT,
    }

    if config.adapter_path:
        from peft import PeftModel

        adapter = str(Path(config.adapter_path))
        logger.info("Attaching LoRA adapter from %s", adapter)
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
        provenance["adapter_path"] = adapter
        # Merging is required before serving: vLLM and SGLang reject Gemma 4
        # adapters at runtime, so the adapter has to be folded into the base
        # weights rather than applied dynamically.

    model.eval()
    provenance["n_parameters"] = int(sum(p.numel() for p in model.parameters()))
    provenance["n_parameters_b"] = provenance["n_parameters"] / 1e9

    return Captioner(model=model, processor=processor, config=config, provenance=provenance)


def _installed_version(package: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return None
