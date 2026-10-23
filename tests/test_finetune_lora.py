"""Tests for the LoRA adapter configuration.

The fine-tune stage on the cluster died with ``ValueError: Target module
Gemma4ClippableLinear(...) is not supported``. Gemma 4 wraps every audio and
vision tower projection in ``Gemma4ClippableLinear``, an ``nn.Module``
wrapper around a ``torch.nn.Linear``, and PEFT only knows how to wrap the
latter. The adapter configuration used to name the projection layers
directly, and PEFT matches a bare name as a suffix against every module key
in the model, so ``q_proj`` reached the vision tower as well.

These tests pin the three decisions that keep the adapter inside the text
decoder: the target modules are left for PEFT to resolve, the towers are
excluded by name, and asking for a tower to be tuned is refused rather than
silently ignored.
"""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path

import pytest

from clotho_retrieval.config import TrainConfig

ROOT = Path(__file__).resolve().parents[1]

#: The module keys of the layers that must stay frozen, in the form PEFT
#: compares against. The shapes are the ones the cluster reported.
TOWER_KEYS = (
    "model.vision_tower.encoder.layers.0.self_attn.q_proj",
    "model.vision_tower.encoder.layers.0.mlp.gate_proj",
    "model.audio_tower.layers.0.self_attn.v_proj",
    "model.audio_tower.layers.0.feed_forward.ffw_layer_1",
)

#: The module keys of the layers that carry the adapter.
DECODER_KEYS = (
    "model.language_model.layers.0.self_attn.q_proj",
    "model.language_model.layers.0.self_attn.v_proj",
    "model.language_model.layers.0.mlp.gate_proj",
)


class _RecordedLoraConfig:
    """Stands in for ``peft.LoraConfig`` and records what it was given."""

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


@pytest.fixture
def recorded_adapter(monkeypatch: pytest.MonkeyPatch) -> _RecordedLoraConfig:
    """Make ``peft`` importable and capture the configuration it is handed.

    The trainer imports PEFT inside the function, so putting a stub in
    ``sys.modules`` is enough to exercise the real code path without
    pulling in torch.
    """
    module = types.ModuleType("peft")
    module.LoraConfig = _RecordedLoraConfig
    module.TaskType = types.SimpleNamespace(CAUSAL_LM="CAUSAL_LM")
    monkeypatch.setitem(sys.modules, "peft", module)
    return _RecordedLoraConfig()


def _build(train_config: TrainConfig) -> _RecordedLoraConfig:
    from clotho_retrieval.finetune.train_lora import _build_lora_config

    return _build_lora_config(train_config)


def test_the_target_modules_are_left_for_peft_to_resolve(
    recorded_adapter: _RecordedLoraConfig,
) -> None:
    """An unset list stays unset.

    PEFT only consults its Gemma 4 aware default map, which matches the text
    decoder and nothing else, when the configuration names no targets at all.
    """
    config = _build(TrainConfig())

    assert config.kwargs["target_modules"] is None


def test_an_explicit_list_of_target_modules_is_passed_on(
    recorded_adapter: _RecordedLoraConfig,
) -> None:
    """A list the operator wrote down is honoured."""
    config = _build(TrainConfig(target_modules=("q_proj", "v_proj")))

    assert config.kwargs["target_modules"] == ["q_proj", "v_proj"]


def test_the_towers_are_excluded_from_the_adapter(
    recorded_adapter: _RecordedLoraConfig,
) -> None:
    """Every tower module key is excluded, and no decoder key is."""
    config = _build(TrainConfig())
    pattern = config.kwargs["exclude_modules"]

    for key in TOWER_KEYS:
        assert re.fullmatch(pattern, key), key
    for key in DECODER_KEYS:
        assert not re.fullmatch(pattern, key), key


def test_a_projection_name_on_its_own_would_reach_the_towers() -> None:
    """The reason the towers are excluded by name.

    PEFT matches a target name as a suffix of the module key, so ``q_proj``
    selects the vision tower's ``q_proj`` as well as the decoder's. The
    exclusion is what keeps it out of the adapter.
    """
    for name in ("q_proj", "v_proj", "gate_proj"):
        matched = [key for key in TOWER_KEYS if key.endswith(f".{name}")]
        assert matched, name


def test_tuning_the_audio_encoder_is_refused(
    recorded_adapter: _RecordedLoraConfig,
) -> None:
    """The flag is refused instead of being read nowhere."""
    with pytest.raises(ValueError, match="tune_audio_encoder"):
        _build(TrainConfig(tune_audio_encoder=True))


def test_tuning_the_vision_encoder_is_refused(
    recorded_adapter: _RecordedLoraConfig,
) -> None:
    """The vision tower is wrapped the same way, so the same answer applies."""
    with pytest.raises(ValueError, match="tune_vision_encoder"):
        _build(TrainConfig(tune_vision_encoder=True))


def test_the_shipped_configs_leave_the_target_modules_unset() -> None:
    """The configs that ship with the repository take the default path."""
    from clotho_retrieval.config import load_config

    for name in ("default.yaml", "finetune.yaml"):
        config = load_config(ROOT / "configs" / name)
        assert config.train.target_modules is None, name
        assert config.train.tune_audio_encoder is False, name
        assert config.train.tune_vision_encoder is False, name
