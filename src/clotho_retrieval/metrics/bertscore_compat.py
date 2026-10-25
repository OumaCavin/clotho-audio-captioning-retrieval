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
its tokenizer.

Where the factory has to be wrapped is the part that is easy to get wrong.
``bert-score`` copies its factory into each module that uses it, with a
``from .utils import get_tokenizer`` at import time::

    bert_score/utils.py    def get_tokenizer(model_type, use_fast=False): ...
    bert_score/score.py    from .utils import get_tokenizer
                           def score(...):
                               tokenizer = get_tokenizer(model_type, use_fast)
    bert_score/scorer.py   from .utils import get_tokenizer
                           class BERTScorer:
                               def __init__(...):
                                   self._tokenizer = get_tokenizer(...)

Each copy is a separate name in its own namespace, and a function looks its
copy up in its own namespace. Replacing the factory in one of those
namespaces therefore does nothing for the others, so a clamp installed on
``bert_score.scorer`` leaves ``bert_score.score`` untouched, and
``bert_score.score`` is the function this project calls.

The namespace that matters is the one belonging to the function that runs,
and a function carries that namespace with it in ``__globals__``. The search
therefore starts there. The rest of the package is patched as well, so that
the other entry points are covered too. Every patch is put back when the
score is done, whether it worked or not, so nothing leaks into the rest of
the run.

The length that replaces the placeholder is the one the model can hold. The
checkpoint this project scores with, ``microsoft/deberta-xlarge-mnli``, reads
512 tokens, and a caption is nowhere near that, so the clamp is a change to
the run's plumbing and not to its numbers.

A second thing changed with transformers 5, and it only shows up once the
overflow is gone. Transformers 5 removed ``build_inputs_with_special_tokens``
from the base tokenizer and from most of the models that inherited it.
``bert-score`` calls that method for a sentence that is empty::

    if sent == "":
        return tokenizer.build_inputs_with_special_tokens([])

An empty sentence is a real case here. The captioning model returns nothing at
all for a few clips of the evaluation split: twenty-seven of them zero-shot
and twenty-two of them fine-tuned. Without the method the score dies on the
first of those with::

    AttributeError: DebertaTokenizer has no attribute build_inputs_with_special_tokens

The method is put back rather than worked around, and it is put back with the
behaviour it had in transformers 4, where the DeBERTa tokenizer returned the
classification token, the ids and the separator. The ids are read from the
live tokenizer, so they are the ones the model itself uses, and the empty
caption encodes to the same two ids the tokenizer gives any other empty
sentence. An empty caption is a caption that says nothing, and the metric is
supposed to say so.

Author: Cavin Otieno <cavin.otieno012@gmail.com>
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import ModuleType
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


def restore_special_token_builder(tokenizer: Any) -> bool:
    """Put back the method transformers 5 removed from the tokenizers.

    Transformers 5 dropped ``build_inputs_with_special_tokens`` from the base
    tokenizer and from most of the models that inherited it.
    ``bert-score`` calls it for a sentence that is empty, and an empty caption
    is a real case here: the captioning model returns nothing at all for a
    few clips of the evaluation split.

    The behaviour is restored rather than invented. In transformers 4 the
    DeBERTa tokenizer returned the classification token, the ids and the
    separator, and that is what this returns, built from the live tokenizer so
    that the ids are the ones the model itself uses.

    A tokenizer that still has the method is left alone, and so is one that
    has no classification token and no separator: those models added nothing
    to the ids in transformers 4 either, and they add nothing here.

    Args:
        tokenizer: The tokenizer to inspect and, if it needs it, to correct.

    Returns:
        Whether the method was missing and has been put back.
    """
    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        return False

    def build_inputs_with_special_tokens(
        token_ids_0: list[int], token_ids_1: list[int] | None = None
    ) -> list[int]:
        cls = getattr(tokenizer, "cls_token_id", None)
        sep = getattr(tokenizer, "sep_token_id", None)
        if cls is None or sep is None:
            if token_ids_1 is None:
                return list(token_ids_0)
            return list(token_ids_0) + list(token_ids_1)
        if token_ids_1 is None:
            return [cls, *token_ids_0, sep]
        return [cls, *token_ids_0, sep, *token_ids_1, sep]

    tokenizer.build_inputs_with_special_tokens = build_inputs_with_special_tokens
    return True


def prepare_tokenizer(tokenizer: Any, max_length: int = DEFAULT_MAX_LENGTH) -> Any:
    """Make a tokenizer usable by the version of transformers in use.

    Two things are corrected. The maximum length is one the tokenizer backend
    can take, and the method transformers 5 removed is put back.

    Args:
        tokenizer: The tokenizer to prepare.
        max_length: The length to use in place of the placeholder.

    Returns:
        The same tokenizer, prepared.
    """
    clamp_model_max_length(tokenizer, max_length)
    restore_special_token_builder(tokenizer)
    return tokenizer


def prepared_tokenizer_factory(
    factory: Callable[..., Any], max_length: int = DEFAULT_MAX_LENGTH
) -> Callable[..., Any]:
    """Wrap a tokenizer factory so the tokenizer it returns works here.

    The wrapper takes the same arguments as the factory it wraps and returns
    the same tokenizer, with two changes: its maximum length is a length the
    tokenizer backend can take, and the method transformers 5 removed is put
    back.
    """

    def build(model_type: str, use_fast: bool = False, **kwargs: Any) -> Any:
        tokenizer = factory(model_type, use_fast, **kwargs)
        prepare_tokenizer(tokenizer, max_length)
        return tokenizer

    return build


def tokenizer_namespaces(bert_score: Any) -> list[dict[str, Any]]:
    """Every namespace that holds a copy of ``bert-score``'s tokenizer factory.

    A copy of the factory is a name in a namespace, and the code that runs
    looks its copy up in its own namespace. Patching one namespace leaves
    the others alone, so all of them are found here and patched together.

    The search starts at the callable the package exposes, because a function
    carries the namespace it was defined in and that is the copy the running
    code will read. The modules the package is made of are added afterwards,
    which covers the other entry points and any copy taken at import time.

    Args:
        bert_score: The ``bert-score`` package, or one of its modules.

    Returns:
        The namespaces that hold a copy of the factory, without duplicates.
    """
    namespaces: list[dict[str, Any]] = []
    seen: set[int] = set()

    def add(namespace: Any) -> None:
        if not isinstance(namespace, dict) or id(namespace) in seen:
            return
        seen.add(id(namespace))
        if "get_tokenizer" in namespace:
            namespaces.append(namespace)

    # The namespace of the callable that runs. This is the copy of the
    # factory that the score actually reads.
    for attribute in ("score", "get_score"):
        target = getattr(bert_score, attribute, None)
        add(getattr(target, "__globals__", None))
        if isinstance(target, type):
            # A class reads its copy of the factory from the namespace it
            # was defined in, which is where its initialiser lives.
            add(getattr(vars(target).get("__init__"), "__globals__", None))

    # The modules the package is made of, so that the copies taken at import
    # time are covered as well.
    root = getattr(bert_score, "__name__", None)
    if isinstance(root, str):
        top = root.split(".")[0]
        package = sys.modules.get(top)
        if package is not None and (
            package is bert_score or root.startswith(f"{top}.")
        ):
            for name, module in list(sys.modules.items()):
                if name == top or name.startswith(f"{top}."):
                    add(vars(module))

    # The package's own namespace.
    if isinstance(bert_score, ModuleType):
        add(vars(bert_score))

    return namespaces


@contextmanager
def prepare_bert_score_tokenizer(
    bert_score: Any, max_length: int = DEFAULT_MAX_LENGTH
) -> Iterator[int | None]:
    """Make ``bert-score``'s tokenizer work while it scores.

    Every namespace that holds a copy of the tokenizer factory is wrapped, so
    that the copy the running score reads is one of them. The wrapper gives
    the tokenizer a maximum length the backend can take and puts back the
    method transformers 5 removed. The originals are put back when the block
    is left, whether the score worked or not.

    Args:
        bert_score: The ``bert-score`` package. ``None`` is accepted and means
            there is nothing to patch, which is the case when ``bert-score``
            is a stub.
        max_length: The length to use in place of the placeholder.

    Yields:
        The length in force, or ``None`` when nothing was patched.
    """
    namespaces = tokenizer_namespaces(bert_score)
    patched: list[tuple[dict[str, Any], Any]] = []
    try:
        for namespace in namespaces:
            original = namespace["get_tokenizer"]
            namespace["get_tokenizer"] = prepared_tokenizer_factory(original, max_length)
            patched.append((namespace, original))
        yield max_length if patched else None
    finally:
        for namespace, original in patched:
            namespace["get_tokenizer"] = original


def describe_max_length(tokenizer: Any) -> str:
    """A tokeniser's maximum length as a string, for the run's record."""
    current = getattr(tokenizer, "model_max_length", None)
    return str(current)


__all__ = [
    "DEFAULT_MAX_LENGTH",
    "PLACEHOLDER_MAX_LENGTH",
    "clamp_model_max_length",
    "describe_max_length",
    "prepare_bert_score_tokenizer",
    "prepare_tokenizer",
    "prepared_tokenizer_factory",
    "restore_special_token_builder",
    "tokenizer_namespaces",
]
