"""Tests for the attention implementation of the parts of Gemma 4.

Gemma 4 is not one attention implementation, it is three of them, and they do
not have the same options. The text decoder and the vision tower both support
``sdpa``. The audio tower does not, and asking for it anyway is not a warning
but a hard failure. Job 57908 died on it twenty-two seconds into the captioning
stage, with every checkpoint already in the cache, all 8,089 WAV files on disk
and a GPU waiting::

    ValueError: Gemma4AudioModel does not support an attention implementation
    through torch.nn.functional.scaled_dot_product_attention yet. Please
    request the support for this architecture:
    https://github.com/huggingface/transformers/issues/28005.

The traceback names ``modeling_gemma4.py`` and the model id, so it reads as a
broken checkpoint. It is neither. The audio tower implements its chunked local
attention by hand, and upstream says so by setting ``_supports_sdpa = False``
on ``Gemma4AudioModel`` with the comment "The chunked local attention is only
implemented in eager". Eager is what the audio tower uses by default, so
forcing the whole model to ``sdpa`` is the anomaly rather than the safe
choice.

The remedy is to ask for one implementation per submodel instead of one for
the whole model. ``transformers`` supports that, but only when it is handed a
mapping rather than a string, and the mapping is keyed by sub-config name.
These tests check that the mapping is built correctly, that it is what reaches
``from_pretrained``, and that the upstream constraint it works around is still
there.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "clotho_retrieval"
CAPTIONING_MODEL = PACKAGE / "captioning" / "model.py"
FINETUNE_MODEL = PACKAGE / "finetune" / "train_lora.py"

#: The sub-config names that transformers dispatches an attention
#: implementation by. The empty string names the model itself.
MODEL_KEY = ""
TEXT_KEY = "text_config"
VISION_KEY = "vision_config"
AUDIO_KEY = "audio_config"

#: The name of the helper that builds the mapping.
BUILDER = "gemma_attn_implementation"


# --------------------------------------------------------------------------
# The mapping itself
# --------------------------------------------------------------------------


def test_the_mapping_sends_the_audio_tower_to_eager() -> None:
    """The audio tower never gets the configured implementation.

    It cannot use it. This is the whole reason the mapping exists.
    """
    from clotho_retrieval.captioning.model import gemma_attn_implementation
    from clotho_retrieval.constants import GEMMA_AUDIO_ATTN_IMPLEMENTATION

    mapping = gemma_attn_implementation("sdpa")
    assert mapping[AUDIO_KEY] == GEMMA_AUDIO_ATTN_IMPLEMENTATION == "eager"


def test_the_mapping_keeps_sdpa_for_the_text_and_vision_towers() -> None:
    """The parts that do support sdpa still get it.

    Sending the whole model to eager would work, but it would slow down the
    35 decoder layers to fix a tower that has two.
    """
    from clotho_retrieval.captioning.model import gemma_attn_implementation

    mapping = gemma_attn_implementation("sdpa")
    assert mapping[MODEL_KEY] == "sdpa"
    assert mapping[TEXT_KEY] == "sdpa"
    assert mapping[VISION_KEY] == "sdpa"


def test_the_mapping_names_the_model_and_every_sub_config() -> None:
    """The mapping has a key for the model and for each of its submodels.

    A key that is missing is not a fallback to the requested implementation.
    transformers keeps whatever the sub-config already had, which for a fresh
    config is nothing at all, and the submodel then resolves its own
    implementation on its own terms.
    """
    from clotho_retrieval.captioning.model import gemma_attn_implementation
    from clotho_retrieval.constants import GEMMA_ATTN_SUBCONFIGS

    mapping = gemma_attn_implementation("sdpa")
    assert set(mapping) == {MODEL_KEY, *GEMMA_ATTN_SUBCONFIGS}
    assert set(GEMMA_ATTN_SUBCONFIGS) == {TEXT_KEY, VISION_KEY, AUDIO_KEY}


def test_an_explicit_eager_request_reaches_every_part() -> None:
    """A caller who asks for eager everywhere gets eager everywhere.

    The audio tower is the only part that cannot choose, so the rule is that
    it ignores the request rather than overruling it.
    """
    from clotho_retrieval.captioning.model import gemma_attn_implementation

    mapping = gemma_attn_implementation("eager")
    assert set(mapping.values()) == {"eager"}


def test_the_configured_implementation_is_the_one_the_config_names() -> None:
    """The default configuration asks for sdpa, which is what the mapping builds."""
    from clotho_retrieval.captioning.model import gemma_attn_implementation
    from clotho_retrieval.config import ModelConfig
    from clotho_retrieval.constants import GEMMA_ATTN_IMPLEMENTATION

    config = ModelConfig()
    assert config.attn_implementation == GEMMA_ATTN_IMPLEMENTATION == "sdpa"
    assert gemma_attn_implementation(config.attn_implementation)[TEXT_KEY] == "sdpa"


# --------------------------------------------------------------------------
# The upstream constraint the mapping works around
# --------------------------------------------------------------------------


def test_the_audio_tower_has_no_sdpa_path_upstream() -> None:
    """The audio tower must still refuse sdpa, or the mapping is obsolete.

    This fails when a transformers release adds an sdpa path to the audio
    tower. That is worth a failure rather than a silent pass: the mapping can
    then be dropped, and the audio tower can run faster.
    """
    pytest.importorskip("transformers")
    from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel

    assert Gemma4AudioModel._supports_sdpa is False, (
        "Gemma4AudioModel now supports sdpa, so the eager override in "
        f"{BUILDER}() is no longer needed"
    )


def test_the_mapping_names_the_sub_configs_transformers_uses() -> None:
    """The keys have to be the sub-config names of the installed transformers.

    A renamed sub-config would leave the audio tower to resolve its own
    implementation, which happens to be the same answer today and is not
    something to rely on.
    """
    pytest.importorskip("transformers")
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config

    from clotho_retrieval.constants import GEMMA_ATTN_SUBCONFIGS

    assert set(GEMMA_ATTN_SUBCONFIGS) == set(Gemma4Config.sub_configs_defaults)


# --------------------------------------------------------------------------
# The model itself
# --------------------------------------------------------------------------


def _tiny_config():
    """A Gemma 4 small enough to build inside a test."""
    from transformers import Gemma4Config
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4AudioConfig,
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )

    return Gemma4Config(
        text_config=Gemma4TextConfig(
            vocab_size=128,
            hidden_size=64,
            head_dim=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=128,
            hidden_size_per_layer_input=16,
            vocab_size_per_layer_input=128,
            layer_types=["full_attention", "full_attention"],
        ),
        vision_config=Gemma4VisionConfig(
            hidden_size=32,
            head_dim=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            intermediate_size=64,
            position_embedding_size=64,
        ),
        audio_config=Gemma4AudioConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            output_proj_dims=64,
            subsampling_conv_channels=[8, 4],
        ),
    )


@pytest.fixture
def tiny_config():
    """A tiny Gemma 4 configuration, or a skip when this release wants other fields.

    The fixture is per test, because the tests set the attention
    implementation on the configuration and that must not leak from one test
    into the next.
    """
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    try:
        return _tiny_config()
    except TypeError as error:  # pragma: no cover - depends on the release
        pytest.skip(f"this transformers release wants other fields: {error}")


def test_asking_the_whole_model_for_sdpa_fails(tiny_config) -> None:
    """The failure this project is fixing, reproduced.

    Without this test the mapping is just a mapping, and a reader cannot tell
    whether it is needed.
    """
    from transformers import Gemma4ForConditionalGeneration

    tiny_config._attn_implementation = "sdpa"
    with pytest.raises(ValueError, match="Gemma4AudioModel does not support"):
        Gemma4ForConditionalGeneration(tiny_config)


def test_the_mapping_builds_a_gemma4_with_eager_audio_attention(tiny_config) -> None:
    """The mapping builds the model, and the audio tower ends up on eager."""
    from transformers import Gemma4ForConditionalGeneration

    from clotho_retrieval.captioning.model import gemma_attn_implementation

    tiny_config._attn_implementation = gemma_attn_implementation("sdpa")
    model = Gemma4ForConditionalGeneration(tiny_config)

    assert model.model.audio_tower.config._attn_implementation == "eager"
    assert model.model.language_model.config._attn_implementation == "sdpa"
    assert model.model.vision_tower.config._attn_implementation == "sdpa"


def test_from_pretrained_accepts_the_mapping(tiny_config, tmp_path: Path) -> None:
    """The mapping survives the route the project actually takes.

    ``from_pretrained`` is where the keyword is consumed, and it is not the
    same code path as building a model from a configuration.
    """
    from transformers import AutoModelForMultimodalLM, Gemma4ForConditionalGeneration

    from clotho_retrieval.captioning.model import gemma_attn_implementation

    checkpoint = tmp_path / "tiny-gemma4"
    Gemma4ForConditionalGeneration(tiny_config).save_pretrained(checkpoint)

    model = AutoModelForMultimodalLM.from_pretrained(
        checkpoint,
        attn_implementation=gemma_attn_implementation("sdpa"),
    )
    assert model.model.audio_tower.config._attn_implementation == "eager"
    assert model.model.language_model.config._attn_implementation == "sdpa"


def test_from_pretrained_still_fails_on_a_bare_sdpa(tiny_config, tmp_path: Path) -> None:
    """The bare string is what job 57908 passed, and it is what fails."""
    from transformers import AutoModelForMultimodalLM, Gemma4ForConditionalGeneration

    checkpoint = tmp_path / "tiny-gemma4-bare"
    Gemma4ForConditionalGeneration(tiny_config).save_pretrained(checkpoint)

    with pytest.raises(ValueError, match="Gemma4AudioModel does not support"):
        AutoModelForMultimodalLM.from_pretrained(checkpoint, attn_implementation="sdpa")


# --------------------------------------------------------------------------
# The call sites
# --------------------------------------------------------------------------


def _follow(value: ast.expr | None, assignments: dict[str, ast.expr]) -> ast.expr | None:
    """Follow a name to the expression it stands for.

    The captioning loader builds the mapping once and hands the name on, so
    the argument of the load is not the call that built it.
    """
    seen: set[str] = set()
    while isinstance(value, ast.Name) and value.id not in seen:
        seen.add(value.id)
        value = assignments.get(value.id)
    return value


def _attention_arguments(function: ast.FunctionDef) -> list[tuple[bool, ast.expr | None]]:
    """The attention argument of every model load in a function.

    Each entry says whether the load named an attention implementation at
    all, and what it named. A load that says nothing is left alone: only the
    Gemma 4 loads are constrained.
    """
    assignments: dict[str, ast.expr] = {}
    found: list[tuple[bool, ast.expr | None]] = []

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # A nested function has a scope of its own.
                continue
            if isinstance(child, ast.Assign):
                for target in child.targets:
                    if isinstance(target, ast.Name):
                        assignments[target.id] = child.value
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                if child.func.attr == "from_pretrained":
                    named = False
                    value: ast.expr | None = None
                    for keyword in child.keywords:
                        if keyword.arg == "attn_implementation":
                            named = True
                            value = keyword.value
                    found.append((named, _follow(value, assignments)))
            visit(child)

    visit(function)
    return found


def _is_the_mapping(value: ast.expr | None) -> bool:
    """Whether a value is a call to the mapping builder."""
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == BUILDER
    )


def _function(path: Path, name: str) -> ast.FunctionDef:
    """One function of a module, by name."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} is not defined in {path}")


def test_the_captioning_loader_asks_for_the_mapping() -> None:
    """The loader that job 57908 died in must ask for the mapping.

    Reading the call site is not a substitute for reading the behaviour, but
    this loader cannot be run without ten gigabytes of weights, so the call
    is checked directly and its behaviour is checked separately, below.
    """
    arguments = _attention_arguments(_function(CAPTIONING_MODEL, "load_captioner"))
    named = [value for present, value in arguments if present]
    assert named, "the captioning loader no longer names an attention implementation"
    for value in named:
        assert _is_the_mapping(value), (
            "the captioning loader asks for one attention implementation for the "
            "whole of Gemma 4, which fails while the audio tower is built because "
            "the audio tower has no sdpa path"
        )


def test_the_finetune_loader_asks_for_the_mapping() -> None:
    """The fine-tuning loader has the same problem and the same remedy."""
    arguments = _attention_arguments(_function(FINETUNE_MODEL, "run_lora_finetune"))
    named = [value for present, value in arguments if present]
    assert named, "the fine-tuning loader no longer names an attention implementation"
    for value in named:
        assert _is_the_mapping(value), (
            "the fine-tuning loader asks for one attention implementation for the "
            "whole of Gemma 4, which fails while the audio tower is built"
        )


def test_no_loader_in_the_package_asks_for_one_implementation() -> None:
    """No model load in the package may name a single implementation.

    This is the sweep that catches a third load site added later. The other
    models the project loads are not Gemma 4 and name nothing at all, which
    is allowed.
    """
    offenders: list[str] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for present, value in _attention_arguments(node):
                if not present:
                    continue
                if not _is_the_mapping(value):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.name}")
    assert not offenders, (
        "these model loads ask for one attention implementation for the whole of "
        "Gemma 4, which fails while the audio tower is built: "
        f"{sorted(set(offenders))}"
    )


def test_the_captioning_loader_hands_the_mapping_to_transformers(monkeypatch) -> None:
    """What the loader actually passes, checked by running the loader.

    The call site is read above because the loader needs the real weights.
    Here the loader is run against a stand-in, which is enough to see the
    keyword that reaches ``from_pretrained``.
    """
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from clotho_retrieval.captioning.model import load_captioner
    from clotho_retrieval.config import ModelConfig

    captured: dict = {}

    class _FakeFeatureExtractor:
        sampling_rate = 16_000
        feature_size = 128

    class _FakeProcessor:
        feature_extractor = _FakeFeatureExtractor()

    class _FakeModel:
        def eval(self):
            return self

        def parameters(self):
            return []

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            captured.update(kwargs)
            return _FakeModel()

    class _FakeAutoProcessor:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            return _FakeProcessor()

    monkeypatch.setattr(transformers, "AutoModelForMultimodalLM", _FakeAutoModel)
    monkeypatch.setattr(transformers, "AutoProcessor", _FakeAutoProcessor)

    captioner = load_captioner(
        ModelConfig(model_id="fake/gemma-4-E2B-it"),
        strict_versions=False,
    )

    passed = captured.get("attn_implementation")
    assert isinstance(passed, dict), (
        "the captioning loader passed a single attention implementation rather "
        f"than the per-submodel mapping: {passed!r}"
    )
    assert passed[AUDIO_KEY] == "eager"
    assert passed[TEXT_KEY] == "sdpa"
    assert captioner.provenance["attn_implementation_per_submodel"] == passed
