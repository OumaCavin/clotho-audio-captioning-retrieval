"""Tests for the retrieval encoders.

The audio-text encoder is the reference ceiling that the report compares the
caption pipeline against, so the one thing worth testing about it is that the
model it loads ends up where it was asked to go, and in evaluation mode. A
model left in training mode averages its batch statistics instead of its
weights, which embeds the audio differently and moves the ceiling without
anyone noticing.

The stand-ins here stand in for the weights, which cannot be downloaded in a
test, and not for the model itself: the module that gets moved and switched
to evaluation mode is a real one.
"""

from __future__ import annotations

import pytest

from clotho_retrieval.retrieval.encoders import AudioTextEncoder, move_to_device


def test_the_model_is_switched_to_evaluation_mode() -> None:
    torch = pytest.importorskip("torch")
    module = torch.nn.Linear(2, 2)
    assert module.training is True

    moved = move_to_device(module, "cpu")

    assert moved.training is False


def test_naming_a_device_puts_the_model_on_it() -> None:
    torch = pytest.importorskip("torch")
    module = torch.nn.Linear(2, 2)

    moved = move_to_device(module, "cpu")

    assert next(moved.parameters()).device.type == "cpu"


def test_naming_no_device_leaves_the_model_where_it_was() -> None:
    torch = pytest.importorskip("torch")
    module = torch.nn.Linear(2, 2)

    moved = move_to_device(module, None)

    assert next(moved.parameters()).device.type == "cpu"
    assert moved.training is False


def test_the_encoder_loads_its_model_ready_to_encode(monkeypatch: pytest.MonkeyPatch) -> None:
    """The wiring, not only the helper: the encoder's own model is ready."""
    torch = pytest.importorskip("torch")
    import transformers

    class _StandInWeights:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> torch.nn.Linear:
            return torch.nn.Linear(2, 2)

    class _StandInProcessor:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> object:
            return object()

    monkeypatch.setattr(transformers, "ClapModel", _StandInWeights)
    monkeypatch.setattr(transformers, "ClapProcessor", _StandInProcessor)
    monkeypatch.setattr(
        "clotho_retrieval.retrieval.encoders.load_with_hub_guidance",
        lambda loader, *, model_id: loader(),
    )

    encoder = AudioTextEncoder("laion/clap-htsat-unfused")
    encoder.load()

    assert encoder._model.training is False
