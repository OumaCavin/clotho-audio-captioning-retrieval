"""Tests for the BERTScore tokenizer clamp.

``bert-score`` truncates to the tokenizer's own ``model_max_length`` when it
encodes a caption. On transformers 5 a checkpoint whose configuration names no
limit of its own is handed a placeholder of about 10**30, which does not fit
the 32-bit length the tokenizer backend takes. The score then dies with
"OverflowError: int too big to convert" before a single caption is scored, and
the run reports BERTScore as missing for a reason that has nothing to do with
the captions.

The clamp gives the tokenizer a length it can hold. It changes no number: a
Clotho caption is one sentence, far below the limit, so nothing is truncated
either way and only the encoder starts running.
"""

from __future__ import annotations

import importlib
import types

import pytest

from clotho_retrieval.metrics.bertscore_compat import (
    DEFAULT_MAX_LENGTH,
    PLACEHOLDER_MAX_LENGTH,
    clamp_model_max_length,
    clamped_tokenizer_factory,
    clamped_tokenizer_max_length,
    tokenizer_module,
)


class _Tokenizer:
    """A tokenizer with a length, or with the placeholder one."""

    def __init__(self, model_max_length: int) -> None:
        self.model_max_length = model_max_length


def test_the_placeholder_length_is_replaced_with_one_the_backend_can_take() -> None:
    """This is the failure the clamp exists for."""
    tokenizer = _Tokenizer(PLACEHOLDER_MAX_LENGTH + 1)
    assert clamp_model_max_length(tokenizer) == DEFAULT_MAX_LENGTH
    assert tokenizer.model_max_length == DEFAULT_MAX_LENGTH


def test_a_real_length_is_left_alone() -> None:
    """A length somebody chose is not this module's to change."""
    tokenizer = _Tokenizer(1024)
    assert clamp_model_max_length(tokenizer) == 1024
    assert tokenizer.model_max_length == 1024


def test_a_tokenizer_without_a_length_is_given_one() -> None:
    """A missing attribute is a missing length, and is treated as one."""
    tokenizer = types.SimpleNamespace()
    assert clamp_model_max_length(tokenizer) == DEFAULT_MAX_LENGTH
    assert tokenizer.model_max_length == DEFAULT_MAX_LENGTH


def test_the_factory_passes_its_arguments_through() -> None:
    """bert-score calls its factory with a model type and a flag."""
    seen: dict[str, object] = {}

    def factory(model_type: str, use_fast: bool = False) -> _Tokenizer:
        seen["model_type"] = model_type
        seen["use_fast"] = use_fast
        return _Tokenizer(10**30)

    build = clamped_tokenizer_factory(factory)
    tokenizer = build("microsoft/deberta-xlarge-mnli", True)
    assert seen == {"model_type": "microsoft/deberta-xlarge-mnli", "use_fast": True}
    assert tokenizer.model_max_length == DEFAULT_MAX_LENGTH


def test_the_patch_clamps_the_tokenizer_it_builds() -> None:
    """The wrapper is what bert-score ends up calling."""
    module = types.ModuleType("bert_score.scorer")
    module.get_tokenizer = lambda model_type, use_fast=False: _Tokenizer(10**30)
    with clamped_tokenizer_max_length(module):
        tokenizer = module.get_tokenizer("microsoft/deberta-xlarge-mnli")
    assert tokenizer.model_max_length == DEFAULT_MAX_LENGTH


def test_the_original_factory_is_put_back() -> None:
    """The patch must not leak into the rest of the run."""

    def factory(model_type: str, use_fast: bool = False) -> _Tokenizer:
        return _Tokenizer(512)

    module = types.ModuleType("bert_score.scorer")
    module.get_tokenizer = factory

    with clamped_tokenizer_max_length(module):
        module.get_tokenizer("m")

    assert module.get_tokenizer is factory


def test_the_factory_is_restored_even_when_the_score_fails() -> None:
    """A score that raised leaves the module as it was found."""

    def factory(model_type: str, use_fast: bool = False) -> _Tokenizer:
        return _Tokenizer(512)

    module = types.ModuleType("bert_score.scorer")
    module.get_tokenizer = factory

    with pytest.raises(RuntimeError):
        with clamped_tokenizer_max_length(module):
            raise RuntimeError("the score failed")

    assert module.get_tokenizer is factory


def test_a_missing_module_is_tolerated() -> None:
    """A stub of the package has no scorer module, and that is not an error."""
    with clamped_tokenizer_max_length(None) as length:
        assert length is None


def test_the_scorer_module_is_found_on_the_package() -> None:
    """bert-score builds its tokenizer in the scorer module."""
    package = types.ModuleType("bert_score")
    scorer = types.ModuleType("bert_score.scorer")
    package.scorer = scorer
    assert tokenizer_module(package) is scorer


def test_a_package_without_a_scorer_module_is_tolerated(monkeypatch) -> None:
    """The import is a fallback, and its failure is not an error."""

    def missing(name: str, *args: object, **kwargs: object) -> None:
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    package = types.ModuleType("bert_score")
    assert tokenizer_module(package) is None
