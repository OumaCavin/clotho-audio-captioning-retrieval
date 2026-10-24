"""Let BERTScore run on the transformers version the cluster has.

``bert-score`` truncates to the tokenizer's own ``model_max_length`` when it
encodes a caption. A tokenizer whose configuration does not name a maximum
length is handed the placeholder ``VERY_LARGE_INTEGER``, which is about
10**30, and transformers 5 passes that number down to the Rust tokenizer
backend. The backend takes a length as a 32-bit unsigned integer, so the
placeholder does not fit, and the score dies with::

    OverflowError: int too big to convert

before a single caption is scored. The failure looks like a missing package
and is not one: the version of ``bert-score`` that is installed is the one
PyPI has had since 2023, and the upstream project has not released a fix.

Nothing about the metric changes when the placeholder is replaced with a
length the model can actually hold. A Clotho caption and each of its five
references are one sentence each, far below the limit, so no caption is
truncated either way; what changes is that the encoder runs at all. The
clamp is therefore made on the tokenizer, which is where the placeholder
lives, and it is applied by wrapping the factory ``bert-score`` uses to build
its tokenizer. The wrapper is put back when the score is done, so nothing
leaks into the rest of the run.

The length that replaces the placeholder is the one the model can hold. The
checkpoint this project scores with, ``microsoft/deberta-xlarge-mnli``, reads
512 tokens, and a caption is nowhere near that, so the clamp is a change to
the run's plumbing and not to its numbers.

Author: Cavin Otieno <cavin.otieno012@gmail.com>
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

#: The length a tokenizer is given when it has no usable one of its own.
#:
#: The checkpoint this project scores with reads 512 tokens, and a Clotho
#: caption is a sentence, so no caption is truncated at this length.
DEFAULT_MAX_LENGTH = 512

#: The largest value a maximum length can have and still be a real one.
#:
#: Transformers gives a tokenizer without a configured limit the placeholder
#: ``VERY_LARGE_INTEGER``, which is about 10**30. Any limit at or above this
#: is a placeholder rather than a length the backend can take, so it is the
#: value that tells the two apart.
PLACEHOLDER_MAX_LENGTH = 10**9


def clamp_model_max_length(
    tokenizer: Any, max_length: int = DEFAULT_MAX_LENGTH
) -> int:
    """Give a tokenizer a maximum length it can actually use.

    A tokenizer that already has a real limit keeps it: the clamp is there for
    the placeholder, and a length that somebody chose is not this module's to
    change.

    Args:
        tokenizer: The tokenizer to inspect and, if it needs it, to correct.
        max_length: The length to use in place of the placeholder.

    Returns:
        The maximum length in force afterwards.
    """
    current = getattr(tokenizer, "model_max_length", None)
    if isinstance(current, int) and 0 < current < PLACEHOLDER_MAX_LENGTH:
        return current
    tokenizer.model_max_length = max_length
    return max_length


def clamped_tokenizer_factory(
    factory: Callable[..., Any], max_length: int = DEFAULT_MAX_LENGTH
) -> Callable[..., Any]:
    """Wrap a tokenizer factory so the tokenizer it returns has a usable limit.

    The wrapper takes the same arguments as the factory it wraps and returns
    the same tokenizer, with one change: its maximum length is a length the
    tokenizer backend can take.
    """

    def build(model_type: str, use_fast: bool = False) -> Any:
        tokenizer = factory(model_type, use_fast)
        clamp_model_max_length(tokenizer, max_length)
        return tokenizer

    return build


@contextmanager
def clamped_tokenizer_max_length(
    module: Any, max_length: int = DEFAULT_MAX_LENGTH
) -> Iterator[int | None]:
    """Give ``bert-score``'s tokenizer a usable maximum length while it scores.

    The module patched is the one that builds the tokenizer, which is where
    ``bert-score`` looks it up, so the patched factory is the one that is
    used. The original is put back when the block is left, whether the score
    worked or not.

    Args:
        module: The module that holds the tokenizer factory. ``None`` is
            accepted and means there is nothing to patch, which is the case
            when ``bert-score`` is a stub.
        max_length: The length to use in place of the placeholder.

    Yields:
        The length in force, or ``None`` when nothing was patched.
    """
    if module is None or not hasattr(module, "get_tokenizer"):
        yield None
        return
    original = module.get_tokenizer
    module.get_tokenizer = clamped_tokenizer_factory(original, max_length)
    try:
        yield max_length
    finally:
        module.get_tokenizer = original


def tokenizer_module(bert_score: Any) -> Any | None:
    """The module that builds ``bert-score``'s tokenizer, if there is one.

    ``bert-score`` builds its tokenizer in its scorer module and looks the
    factory up there, so that is the module that has to be patched. A stub of
    the package, which is what the tests use, has no such module, and then
    there is nothing to patch.
    """
    scorer = getattr(bert_score, "scorer", None)
    if scorer is not None:
        return scorer
    try:
        return importlib.import_module("bert_score.scorer")
    except Exception as exc:  # pragma: no cover - depends on the install
        logger.debug("bert-score's scorer module is unavailable (%s).", exc)
        return None


def describe_max_length(tokenizer: Any) -> str:
    """A tokeniser's maximum length as a string, for the run's record."""
    current = getattr(tokenizer, "model_max_length", None)
    return str(current)


__all__ = [
    "DEFAULT_MAX_LENGTH",
    "PLACEHOLDER_MAX_LENGTH",
    "clamp_model_max_length",
    "clamped_tokenizer_factory",
    "clamped_tokenizer_max_length",
    "describe_max_length",
    "tokenizer_module",
]
