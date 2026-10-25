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

Where the clamp has to be installed is the substance of the tests below.
``bert-score`` takes one copy of its tokenizer factory per module, and the
score reads the copy that belongs to it, so a clamp on any other copy leaves
the overflow standing.
"""

from __future__ import annotations

import sys
import types

import pytest

from clotho_retrieval.metrics.bertscore_compat import (
    DEFAULT_MAX_LENGTH,
    PLACEHOLDER_MAX_LENGTH,
    clamp_model_max_length,
    clamped_tokenizer_factory,
    clamped_tokenizer_max_length,
    tokenizer_namespaces,
)

#: The length transformers 5 hands a tokenizer whose configuration names no
#: limit of its own.
PLACEHOLDER_LENGTH = 10**30


class _Tokenizer:
    """A tokenizer with a length, or with the placeholder one."""

    def __init__(self, model_max_length: int) -> None:
        self.model_max_length = model_max_length


def _placeholder_factory(model_type: str, use_fast: bool = False) -> _Tokenizer:
    """A factory that builds a tokenizer with the placeholder length."""
    return _Tokenizer(PLACEHOLDER_LENGTH)


def _stub_package(monkeypatch: pytest.MonkeyPatch, *, register: bool = True) -> types.ModuleType:
    """A stand-in for ``bert-score`` that copies its factory the real way.

    The real package begins each of its modules with ``from .utils import
    get_tokenizer``, so every module holds a copy of the factory in its own
    namespace and looks that copy up. The stub is built the same way, and the
    score function is compiled into a module's dictionary so that its
    ``__globals__`` really is that namespace. The package holds a copy of its
    own as well, the way the real one does when it star-imports its scorer
    module.

    Args:
        monkeypatch: The fixture that undoes the registration.
        register: Whether to put the stub in ``sys.modules``. An unregistered
            stub can only be found through the namespace of the function that
            runs, which is the point of the tests that leave it out.

    Returns:
        The stub package.
    """
    utils = types.ModuleType("stub_bert_score.utils")
    utils.get_tokenizer = _placeholder_factory

    score_module = types.ModuleType("stub_bert_score.score")
    # The copy the score reads, taken at import time the way the real
    # package takes it.
    score_module.__dict__["get_tokenizer"] = utils.get_tokenizer
    source = (
        "def score(cands, refs, model_type=None):\n"
        "    return get_tokenizer(model_type).model_max_length\n"
    )
    exec(compile(source, "<stub_bert_score.score>", "exec"), score_module.__dict__)

    scorer_module = types.ModuleType("stub_bert_score.scorer")
    scorer_module.get_tokenizer = utils.get_tokenizer

    package = types.ModuleType("stub_bert_score")
    package.utils = utils
    package.scorer = scorer_module
    package.score = score_module.score
    package.get_tokenizer = utils.get_tokenizer

    if register:
        monkeypatch.setitem(sys.modules, "stub_bert_score", package)
        monkeypatch.setitem(sys.modules, "stub_bert_score.utils", utils)
        monkeypatch.setitem(sys.modules, "stub_bert_score.score", score_module)
        monkeypatch.setitem(sys.modules, "stub_bert_score.scorer", scorer_module)
    return package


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
        return _Tokenizer(PLACEHOLDER_LENGTH)

    build = clamped_tokenizer_factory(factory)
    tokenizer = build("microsoft/deberta-xlarge-mnli", True)
    assert seen == {"model_type": "microsoft/deberta-xlarge-mnli", "use_fast": True}
    assert tokenizer.model_max_length == DEFAULT_MAX_LENGTH


def test_the_clamp_reaches_the_copy_of_the_factory_that_the_score_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The copy that matters is the one the running function looks up.

    bert-score takes one copy of its tokenizer factory per module, and the
    score reads the copy in its own namespace. A clamp installed on any other
    copy leaves this one alone, which is how a run ended up with an overflow
    that a clamp was supposed to have removed.
    """
    package = _stub_package(monkeypatch)

    with clamped_tokenizer_max_length(package) as length:
        assert length == DEFAULT_MAX_LENGTH
        assert package.score(["a caption"], [["a reference"]], model_type="m") == (
            DEFAULT_MAX_LENGTH
        )


def test_the_clamp_reaches_every_copy_in_the_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other entry points of the package are covered too."""
    package = _stub_package(monkeypatch)

    with clamped_tokenizer_max_length(package):
        assert package.utils.get_tokenizer("m").model_max_length == DEFAULT_MAX_LENGTH
        assert package.scorer.get_tokenizer("m").model_max_length == DEFAULT_MAX_LENGTH


def test_the_copy_in_the_namespace_of_the_running_function_is_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The function carries the namespace it was defined in.

    A package that is not in ``sys.modules`` cannot be searched by name, so
    the namespace of the function that runs is the only way to find the copy
    that the score reads. That is the copy the whole clamp is for.
    """
    package = _stub_package(monkeypatch, register=False)

    with clamped_tokenizer_max_length(package) as length:
        assert length == DEFAULT_MAX_LENGTH
        assert package.score(["a caption"], [["a reference"]], model_type="m") == (
            DEFAULT_MAX_LENGTH
        )


def test_the_copy_the_package_holds_of_its_own_is_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The package holds a copy of the factory of its own, and it is patched."""
    package = _stub_package(monkeypatch, register=False)

    with clamped_tokenizer_max_length(package):
        assert package.get_tokenizer("m").model_max_length == DEFAULT_MAX_LENGTH


def test_a_clamp_on_one_copy_alone_does_not_reach_the_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The defect the clamp had, kept so that it does not come back.

    This is what the previous version of the module did: it patched the
    scorer module and stopped there. The score kept reading its own copy,
    and the placeholder reached the tokenizer backend all the same.
    """
    package = _stub_package(monkeypatch)
    package.scorer.get_tokenizer = clamped_tokenizer_factory(package.scorer.get_tokenizer)

    assert package.score(["a caption"], [["a reference"]], model_type="m") == (
        PLACEHOLDER_LENGTH
    )


def test_every_copy_is_put_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """The patch must not leak into the rest of the run."""
    package = _stub_package(monkeypatch)
    before = [namespace["get_tokenizer"] for namespace in tokenizer_namespaces(package)]
    assert before, "the stub package holds at least one copy of the factory"

    with clamped_tokenizer_max_length(package):
        assert all(
            namespace["get_tokenizer"] is not original
            for namespace, original in zip(
                tokenizer_namespaces(package), before, strict=True
            )
        )

    after = [namespace["get_tokenizer"] for namespace in tokenizer_namespaces(package)]
    assert after == before


def test_the_factory_is_restored_even_when_the_score_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A score that raised leaves the package as it was found."""
    package = _stub_package(monkeypatch)
    before = [namespace["get_tokenizer"] for namespace in tokenizer_namespaces(package)]

    with pytest.raises(RuntimeError):
        with clamped_tokenizer_max_length(package):
            raise RuntimeError("the score failed")

    after = [namespace["get_tokenizer"] for namespace in tokenizer_namespaces(package)]
    assert after == before


def test_a_missing_package_is_tolerated() -> None:
    """A stub of the package has no factory to patch, and that is not an error."""
    with clamped_tokenizer_max_length(None) as length:
        assert length is None


def test_the_real_package_is_patched_where_its_score_looks() -> None:
    """The real package is patched in the namespace its score reads."""
    bert_score = pytest.importorskip("bert_score")
    score_module = sys.modules["bert_score.score"]

    assert score_module.__dict__ in tokenizer_namespaces(bert_score)

    original = score_module.get_tokenizer
    with clamped_tokenizer_max_length(bert_score) as length:
        assert length == DEFAULT_MAX_LENGTH
        assert score_module.get_tokenizer is not original

    assert score_module.get_tokenizer is original
