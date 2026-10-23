"""Tests for the training configuration handed to ``trl.SFTConfig``.

The fine-tune stage on the cluster died with::

    TypeError: SFTConfig.__init__() got an unexpected keyword argument
    'warmup_ratio'

The cause was dependency drift rather than a mistake in this repository.
Transformers deprecated ``TrainingArguments.warmup_ratio`` across the 5.x
line and removed the field in 5.15.0. TRL's ``SFTConfig`` inherits every
``TrainingArguments`` field, so the field disappeared from it too, and
``transformers>=5.5.2`` has no upper bound, so the cluster installed a
release that no longer had it.

Two things made the failure expensive rather than obvious:

* the configuration was built at the very end of the stage, after seven
  minutes of decoding every clip and loading five billion weights, and
* nothing in the test suite ever handed a keyword argument to
  ``SFTConfig``, so the field surface was never checked.

These tests pin the three things that prevent a repeat:

* the repository keeps its own ``warmup_ratio`` name and translates it at
  the boundary, so the YAML files and the recorded hyperparameters stay
  readable,
* every field is checked against the installed library before the
  configuration is built, so a field that has been dropped fails in the
  first second with a message that names it, and
* the configuration is built before the expensive work rather than after
  it.
"""

from __future__ import annotations

import dataclasses
import inspect
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from clotho_retrieval.config import TrainConfig
from clotho_retrieval.finetune.train_lora import (
    accepted_config_fields,
    build_sft_config,
    check_config_fields,
    run_lora_finetune,
    sft_config_kwargs,
)

ROOT = Path(__file__).resolve().parents[1]


def _kwargs(
    train_config: TrainConfig | None = None,
    *,
    has_eval: bool = True,
) -> dict[str, Any]:
    """The keyword arguments the repository hands to ``trl.SFTConfig``."""
    return sft_config_kwargs(
        train_config or TrainConfig(),
        output_dir="runs/test",
        has_eval=has_eval,
        bf16=False,
    )


def _config_class_with_fields(names: list[str]) -> type:
    """A dataclass that declares exactly the given field names.

    It stands in for ``trl.SFTConfig`` without needing torch, and it can be
    given a deliberately short field surface, which is how the removal of a
    single field is simulated.
    """
    spec = [(name, object, None) for name in names]
    return dataclasses.make_dataclass("SFTConfig", spec)


# --------------------------------------------------------------------------
# The field that transformers removed.
# --------------------------------------------------------------------------


def test_the_warmup_setting_is_not_passed_under_the_removed_name() -> None:
    """``warmup_ratio`` is the name transformers removed.

    Passing it raises ``TypeError: SFTConfig.__init__() got an unexpected
    keyword argument 'warmup_ratio'``, which is how the fine-tune stage
    died on the cluster.
    """
    kwargs = _kwargs()

    assert "warmup_ratio" not in kwargs


def test_the_warmup_setting_reaches_the_library_under_its_current_name() -> None:
    """``warmup_steps`` carries the same value with the same meaning.

    Transformers reads a value below 1 as a fraction of the total number of
    training steps, so the schedule is unchanged by the rename.
    """
    kwargs = _kwargs(TrainConfig(warmup_ratio=0.03))

    assert kwargs["warmup_steps"] == 0.03


def test_the_repository_keeps_its_own_name_for_the_setting() -> None:
    """The translation happens at the boundary, not in the configuration.

    The YAML files that the operator edits say ``warmup_ratio``, and the
    recorded hyperparameters say the same, because that is the unambiguous
    name for it.
    """
    from clotho_retrieval.config import load_config

    for name in ("default.yaml", "finetune.yaml"):
        config = load_config(ROOT / "configs" / name)
        assert config.train.warmup_ratio == 0.03, name


def test_the_removed_field_is_caught_by_the_check() -> None:
    """The check rejects a field the library no longer declares.

    The field surface here is the one transformers 5.15 and later have:
    ``warmup_steps`` is present and ``warmup_ratio`` is gone.
    """
    kwargs = _kwargs()
    modern = _config_class_with_fields(sorted(kwargs))

    check_config_fields(kwargs, modern)

    with pytest.raises(RuntimeError, match="warmup_ratio"):
        check_config_fields({**kwargs, "warmup_ratio": 0.03}, modern)


# --------------------------------------------------------------------------
# The preflight check.
# --------------------------------------------------------------------------


def test_the_check_names_the_field_it_rejected() -> None:
    """The message says which field failed, not just that something did."""
    kwargs = _kwargs()
    narrow = _config_class_with_fields(["output_dir", "learning_rate"])

    with pytest.raises(RuntimeError) as error:
        check_config_fields(kwargs, narrow)

    message = str(error.value)
    assert "warmup_steps" in message
    assert "trl" in message


def test_the_check_passes_a_field_surface_that_accepts_everything() -> None:
    """Nothing is raised when every field is accepted."""

    class _Permissive:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    accepted = accepted_config_fields(_Permissive)

    assert accepted is None
    check_config_fields(_kwargs(), _Permissive)


def test_the_check_reads_the_installed_field_surface() -> None:
    """The surface is read from the class, not from a hard-coded list."""
    narrow = _config_class_with_fields(["output_dir", "learning_rate"])

    accepted = accepted_config_fields(narrow)

    assert accepted == {"output_dir", "learning_rate"}


def test_the_configuration_is_not_built_when_a_field_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failure happens before the object is constructed.

    Without the preflight this would be a ``TypeError`` from the
    constructor, and the stage would only find out after it had decoded
    every clip and loaded the model.
    """
    kwargs = _kwargs()
    module = types.ModuleType("trl")
    module.SFTConfig = _config_class_with_fields(
        [name for name in sorted(kwargs) if name != "warmup_steps"]
    )
    monkeypatch.setitem(sys.modules, "trl", module)

    with pytest.raises(RuntimeError, match="warmup_steps"):
        build_sft_config(
            TrainConfig(), output_dir="runs/test", has_eval=True, bf16=False
        )


def test_the_configuration_is_built_when_every_field_is_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A supported field surface produces a usable configuration."""
    kwargs = _kwargs()
    module = types.ModuleType("trl")
    module.SFTConfig = _config_class_with_fields(sorted(kwargs))
    monkeypatch.setitem(sys.modules, "trl", module)

    config = build_sft_config(
        TrainConfig(), output_dir="runs/test", has_eval=True, bf16=False
    )

    assert config.warmup_steps == 0.03
    assert config.output_dir == "runs/test"


def test_the_installed_library_accepts_every_field_we_pass() -> None:
    """The check against the real library, on a machine that has it.

    This is the test that matters on the cluster: it puts the real
    ``trl.SFTConfig`` signature against the real keyword arguments. It is
    skipped where the GPU extra is not installed.
    """
    trl = pytest.importorskip(
        "trl", reason="trl is installed with the GPU extra, not with the dev extra"
    )

    check_config_fields(_kwargs(), trl.SFTConfig)


# --------------------------------------------------------------------------
# The rest of the configuration.
# --------------------------------------------------------------------------


def test_the_evaluation_strategy_follows_the_presence_of_a_validation_split() -> None:
    """Without a validation split the trainer is told not to evaluate."""
    assert _kwargs(has_eval=True)["eval_strategy"] == "epoch"
    assert _kwargs(has_eval=False)["eval_strategy"] == "no"


def test_the_audio_safety_flags_are_passed_on() -> None:
    """Three settings have to survive for the audio to reach the model.

    Without them TRL pre-tokenises the dataset and destroys the audio
    arrays, or drops the multimodal columns, and the sample trains as
    text-only without saying so.
    """
    kwargs = _kwargs()

    assert kwargs["remove_unused_columns"] is False
    assert kwargs["dataset_kwargs"]["skip_prepare_dataset"] is True
    assert kwargs["dataset_text_field"] == ""


def test_the_output_directory_is_passed_as_a_string() -> None:
    """TRL stores the path, and a Path object in there is a surprise."""
    kwargs = sft_config_kwargs(
        TrainConfig(), output_dir=Path("runs/test"), has_eval=True, bf16=False
    )

    assert kwargs["output_dir"] == "runs/test"
    assert isinstance(kwargs["output_dir"], str)


# --------------------------------------------------------------------------
# The order of the work.
# --------------------------------------------------------------------------


def test_the_configuration_is_built_before_the_audio_is_decoded() -> None:
    """A field the library has dropped must cost a second, not a stage.

    The fine-tune stage decodes every clip and loads five billion weights
    before it reaches the trainer. Building the configuration first turns
    the cluster's seven-minute failure into a one-second one, so the order
    is part of the fix and is worth pinning.
    """
    source = inspect.getsource(run_lora_finetune)
    config_at = source.find("build_sft_config(")
    decode_at = source.find("collate_split(")
    weights_at = source.find("from_pretrained(")

    assert config_at != -1, "run_lora_finetune no longer builds the configuration"
    assert decode_at != -1, "run_lora_finetune no longer decodes the audio"
    assert weights_at != -1, "run_lora_finetune no longer loads the model"
    assert config_at < decode_at, (
        "the configuration is built after the audio is decoded, so a field the "
        "library has dropped still costs the whole decode"
    )
    assert config_at < weights_at, (
        "the configuration is built after the weights are loaded, so a field "
        "the library has dropped still costs the whole load"
    )
