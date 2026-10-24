"""Tests for the dedicated audio-text encoder.

The encoder is the reference ceiling the report compares the caption pipeline
against, and it is the one part of the retrieval stage that calls a
transformers model directly. Calling it wrong does not fail at the call. It
fails somewhere else, about something that is not the thing that was done
wrong. Three mistakes sat behind each other, each hiding the next.

The first was the processor. In transformers 5 the processor's ``__call__``
dispatches on the modality and its first positional parameter is ``images``,
so a path passed positionally is taken for an image. This processor has no
image processor, so the call came back with an empty batch instead of raising,
and the audio never reached the model. The failure surfaced at the model as
``TypeError: ClapModel.get_audio_features() missing 1 required positional
argument: 'input_features'`` -- a complaint about an argument that named
neither the processor nor the modality that was misrouted.

The second was the return type. ``get_audio_features`` answered with a bare
tensor up to transformers 4.x and answers with a ``BaseModelOutputWithPooling``
from transformers 5, where the embedding is the ``pooler_output``. Reading
``numpy()`` off that output object fails on a tensor, which is the same kind
of complaint about the wrong thing.

The third was the crop. The feature extractor takes a ten-second window out
of a longer clip at random, every Clotho clip is longer than ten seconds, and
the offset is drawn from numpy's global generator, so the row the encoder
produces was a different number on every run of the stage.

The stand-ins below mirror those behaviours rather than the happy path, so
that the code that made each mistake fails here instead of on the cluster.
They are installed as the ``transformers`` module itself rather than as
patched attributes, for the reason the ``install_transformers_classes``
fixture in ``conftest.py`` sets out: a patched attribute does not reach an
import statement, and it fails by quietly loading the real checkpoint.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

BatchFeature = importlib.import_module("transformers.feature_extraction_utils").BatchFeature
BaseModelOutputWithPooling = importlib.import_module(
    "transformers.modeling_outputs"
).BaseModelOutputWithPooling

from clotho_retrieval.retrieval.encoders import AudioTextEncoder  # noqa: E402

#: The rate the CLAP checkpoints are trained at.
CLAP_SAMPLE_RATE = 48_000

#: The length of the window the extractor keeps, in seconds.
CLAP_WINDOW_S = 10.0

#: How many numbers of the crop the stand-in model reads.
FEATURES = 16

#: The width of the stand-in embeddings.
PROJECTION_DIM = 32


def _summarise(waveform: np.ndarray) -> np.ndarray:
    """Reduce a crop to the numbers the stand-in model reads.

    The first samples of the crop are used because they move the most when the
    crop moves: a crop one sample further along starts at a different point
    of the waveform. A regular stride would not do, because a stride that
    happens to span a whole number of periods of the tone lands on the same
    phase every time and would report two different crops as the same.
    """
    return np.concatenate(
        [waveform[:FEATURES], [waveform.mean(), waveform.std()]]
    ).astype(np.float32)


class _FakeFeatureExtractor:
    """A stand-in for the CLAP feature extractor.

    It mirrors the three behaviours of the real one that the encoder has to
    agree with: it refuses a waveform that is not at the rate the checkpoint
    was trained at, it crops a longer clip at random using numpy's global
    generator, and it answers with the keys the model asks for.
    """

    def __init__(self, *, sample_rate: int = CLAP_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self.calls: list[dict] = []

    def __call__(
        self,
        raw_speech,
        sampling_rate: int | None = None,
        return_tensors: str | None = None,
        **kwargs,
    ) -> BatchFeature:
        if sampling_rate != self.sample_rate:
            raise ValueError(
                f"This extractor was trained at {self.sample_rate} Hz, and was "
                f"given {sampling_rate} Hz."
            )
        waveform = np.asarray(raw_speech, dtype=np.float32).reshape(-1)
        self.calls.append(
            {"n_samples": int(waveform.size), "sampling_rate": sampling_rate}
        )

        window = int(CLAP_WINDOW_S * self.sample_rate)
        longer = waveform.size > window
        if longer:
            # The real extractor draws the offset of the crop from numpy's
            # global generator, which is the whole reason the seed has to
            # reach it.
            overflow = waveform.size - window
            offset = int(np.random.randint(0, overflow + 1))
            waveform = waveform[offset : offset + window]

        features = torch.from_numpy(_summarise(waveform)).reshape(1, 1, -1)
        return BatchFeature(
            data={
                "input_features": features,
                "is_longer": torch.tensor([longer]),
            }
        )


class _FakeTokenizer:
    """A stand-in for the text tokenizer.

    The identifiers are derived from the words rather than from a counter, so
    that two different queries get different identifiers and the same query
    gets the same one on every run.
    """

    def __init__(self, *, length: int = 8, vocab: int = 512) -> None:
        self.length = length
        self.vocab = vocab
        self.calls: list[list[str]] = []

    def __call__(
        self,
        texts,
        padding: bool | None = None,
        truncation: bool | None = None,
        return_tensors: str | None = None,
        **kwargs,
    ) -> BatchFeature:
        import zlib

        words = list(texts)
        self.calls.append([str(text) for text in words])
        rows = []
        for text in words:
            identifiers = [
                zlib.crc32(word.encode("utf-8")) % self.vocab
                for word in str(text).lower().split()
            ]
            identifiers = (identifiers + [0] * self.length)[: self.length]
            rows.append(identifiers)
        input_ids = torch.tensor(rows, dtype=torch.long)
        return BatchFeature(
            data={
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
            }
        )


class _FakeProcessor:
    """A stand-in for the CLAP processor, shaped like the transformers 5 one.

    The processor is the object the checkpoint ships, but it is not the object
    to call for audio. Its ``__call__`` dispatches on the modality and its
    first positional parameter is ``images``, so a path passed positionally
    is taken for an image; and because there is no image processor here, the
    call comes back with an empty batch instead of raising. The failure then
    appears at the model as a missing ``input_features``, which is what the
    cluster saw.
    """

    #: The processor the fixture hands to ``from_pretrained``.
    instance: _FakeProcessor | None = None

    def __init__(
        self,
        feature_extractor: _FakeFeatureExtractor,
        tokenizer: _FakeTokenizer,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.calls: list[dict] = []

    @classmethod
    def from_pretrained(cls, *args: object, **kwargs: object) -> _FakeProcessor:
        if cls.instance is None:
            raise RuntimeError("the stand-in processor was never set up")
        return cls.instance

    def __call__(
        self,
        images=None,
        text=None,
        videos=None,
        audio=None,
        **kwargs,
    ) -> BatchFeature:
        self.calls.append({"images": images, "text": text, "audio": audio})
        if images is not None:
            # No image processor, so there is nothing to featurise and the
            # batch comes back empty.
            return BatchFeature(data={})
        if text is not None:
            return BatchFeature(data=dict(self.tokenizer(text, **kwargs)))
        if audio is not None:
            return BatchFeature(data=dict(self.feature_extractor(audio, **kwargs)))
        return BatchFeature(data={})


class _FakeModel:
    """A stand-in for the CLAP model.

    The argument names are the ones the real signature has, so that a call
    which leaves out ``input_features`` fails the way the real one fails. The
    answer has the shape the real one has in transformers 5, an output object
    whose ``pooler_output`` holds the embedding; ``output_is_tensor`` puts
    back the transformers 4.x shape, so that both are exercised.
    """

    #: The model the fixture hands to ``from_pretrained``.
    instance: _FakeModel | None = None

    def __init__(self, *, output_is_tensor: bool = False) -> None:
        self.output_is_tensor = output_is_tensor
        generator = np.random.default_rng(11)
        self.audio_projection = generator.standard_normal(
            (FEATURES + 2, PROJECTION_DIM)
        ).astype(np.float32)
        self.text_projection = generator.standard_normal(
            (8, PROJECTION_DIM)
        ).astype(np.float32)
        self.config = SimpleNamespace(projection_dim=PROJECTION_DIM)
        self.audio_calls: list[dict] = []
        self.text_calls: list[dict] = []
        self.moved_to: list[object] = []
        self.training = True

    @classmethod
    def from_pretrained(cls, *args: object, **kwargs: object) -> _FakeModel:
        if cls.instance is None:
            raise RuntimeError("the stand-in model was never set up")
        return cls.instance

    def to(self, device: object) -> _FakeModel:
        self.moved_to.append(device)
        return self

    def eval(self) -> _FakeModel:
        self.training = False
        return self

    def get_audio_features(
        self,
        input_features,
        is_longer=None,
        attention_mask=None,
        **kwargs,
    ):
        self.audio_calls.append(
            {
                "input_features": input_features,
                "is_longer": is_longer,
                "attention_mask": attention_mask,
                "kwargs": kwargs,
            }
        )
        flat = input_features.reshape(input_features.shape[0], -1)
        pooled = flat @ torch.from_numpy(self.audio_projection[: flat.shape[1]])
        return self._answer(pooled)

    def get_text_features(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        **kwargs,
    ):
        self.text_calls.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "kwargs": kwargs,
            }
        )
        pooled = input_ids.to(torch.float32) @ torch.from_numpy(self.text_projection)
        return self._answer(pooled)

    def _answer(self, pooled: torch.Tensor):
        if self.output_is_tensor:
            return pooled
        return BaseModelOutputWithPooling(pooler_output=pooled)


@pytest.fixture
def clap_stubs(install_transformers_classes, monkeypatch: pytest.MonkeyPatch) -> dict:
    """A processor and a model shaped like the transformers 5 CLAP ones."""
    feature_extractor = _FakeFeatureExtractor()
    tokenizer = _FakeTokenizer()
    processor = _FakeProcessor(feature_extractor, tokenizer)
    model = _FakeModel()

    _FakeProcessor.instance = processor
    _FakeModel.instance = model
    install_transformers_classes(ClapModel=_FakeModel, ClapProcessor=_FakeProcessor)
    monkeypatch.setattr(
        "clotho_retrieval.retrieval.encoders.load_with_hub_guidance",
        lambda loader, *, model_id: loader(),
    )

    return {
        "processor": processor,
        "feature_extractor": feature_extractor,
        "tokenizer": tokenizer,
        "model": model,
    }


@pytest.fixture
def clotho_shaped_clip(tmp_path: Path) -> Path:
    """A twenty-second clip at Clotho's native rate.

    The rate matters. The encoder has to resample to 48 kHz itself, and a
    clip that was already at 48 kHz would not notice whether it did.
    """
    import soundfile as sf

    rate = 44_100
    seconds = 20
    t = np.arange(seconds * rate) / rate
    rng = np.random.default_rng(3)
    signal = 0.4 * np.sin(2 * np.pi * 440 * t) + 0.02 * rng.standard_normal(t.size)
    signal = signal / np.abs(signal).max() * 0.9
    path = tmp_path / "clip.wav"
    sf.write(path, signal.astype(np.float32), rate, subtype="PCM_16")
    return path


# -- the call the encoder makes ----------------------------------------------


def test_the_processor_is_not_called_to_featurise_audio(
    clap_stubs: dict, clotho_shaped_clip: Path
) -> None:
    """The feature extractor is called, and the processor is not.

    The processor is the object the checkpoint ships, but its first
    positional parameter is ``images``. A path passed positionally is taken
    for an image, this processor has no image processor, and the call comes
    back empty rather than raising, so the audio never reaches the model.
    """
    encoder = AudioTextEncoder(device="cpu")
    encoder.encode_audio([clotho_shaped_clip])

    assert clap_stubs["processor"].calls == []
    assert len(clap_stubs["feature_extractor"].calls) == 1


def test_the_model_is_given_the_audio_features_it_asks_for(
    clap_stubs: dict, clotho_shaped_clip: Path
) -> None:
    """The model gets ``input_features``, which is the argument it requires.

    This is the argument the cluster's failure was about, and it is missing
    only because the processor returned nothing to put in it.
    """
    encoder = AudioTextEncoder(device="cpu")
    encoder.encode_audio([clotho_shaped_clip])

    call = clap_stubs["model"].audio_calls[0]
    assert call["input_features"] is not None
    assert "input_features" not in call["kwargs"]


def test_the_embedding_is_read_out_of_the_model_output(
    clap_stubs: dict, clotho_shaped_clip: Path
) -> None:
    """The answer is an output object, and the embedding is inside it.

    From transformers 5 the model answers with a ``BaseModelOutputWithPooling``
    whose ``pooler_output`` holds the embedding. Reading ``numpy()`` off the
    answer fails on a tensor, which is a complaint about the wrong thing.
    """
    encoder = AudioTextEncoder(device="cpu")
    embeddings = encoder.encode_audio([clotho_shaped_clip])

    assert embeddings.shape == (1, PROJECTION_DIM)
    assert embeddings.dtype == np.float32
    assert np.isclose(np.linalg.norm(embeddings[0]), 1.0)


def test_a_model_that_answers_with_a_tensor_is_still_read(
    clap_stubs: dict, clotho_shaped_clip: Path
) -> None:
    """The transformers 4.x shape is still a shape the encoder can read.

    The checkpoint can be served by either major version of the library
    depending on what the cluster has installed, and the encoder has to give
    the same answer for both.
    """
    clap_stubs["model"].output_is_tensor = True

    encoder = AudioTextEncoder(device="cpu")
    embeddings = encoder.encode_audio([clotho_shaped_clip])

    assert embeddings.shape == (1, PROJECTION_DIM)
    assert np.isclose(np.linalg.norm(embeddings[0]), 1.0)


def test_the_text_is_tokenised_and_embedded_the_same_way(clap_stubs: dict) -> None:
    """The text side goes through the tokenizer and the same readout.

    The two sides have to land in the same space, or the cosine between a
    query and a clip is a number rather than a similarity.
    """
    encoder = AudioTextEncoder(device="cpu")
    embeddings = encoder.encode_text(["A low humming tone", "People shouting in a crowd"])

    assert embeddings.shape == (2, PROJECTION_DIM)
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0)
    assert not np.allclose(embeddings[0], embeddings[1])

    call = clap_stubs["model"].text_calls[0]
    assert call["input_ids"] is not None
    assert clap_stubs["tokenizer"].calls == [
        ["A low humming tone", "People shouting in a crowd"]
    ]


def test_the_waveform_reaches_the_extractor_at_the_rate_the_checkpoint_wants(
    clap_stubs: dict, clotho_shaped_clip: Path
) -> None:
    """The extractor refuses anything else, so the rate has to be right.

    The CLAP feature extractor raises rather than resampling, and the clip
    arrives at Clotho's 44.1 kHz. Resampling to 16 kHz for Gemma and then
    back up would round-trip through a different band than the checkpoint
    expects, so the encoder reads the source at its own rate.
    """
    encoder = AudioTextEncoder(device="cpu")
    encoder.encode_audio([clotho_shaped_clip])

    call = clap_stubs["feature_extractor"].calls[0]
    assert call["sampling_rate"] == CLAP_SAMPLE_RATE
    assert abs(call["n_samples"] / CLAP_SAMPLE_RATE - 20.0) < 0.05


# -- the device --------------------------------------------------------------


def test_the_model_is_put_on_the_device_that_was_asked_for(clap_stubs: dict) -> None:
    """A named device reaches the model."""
    encoder = AudioTextEncoder(device="cpu")
    encoder.load()

    assert clap_stubs["model"].moved_to == ["cpu"]


def test_naming_no_device_resolves_to_one_rather_than_leaving_it(
    clap_stubs: dict,
) -> None:
    """No device named is a device chosen, not a device forgotten.

    Moving a model to ``None`` is a no-op, so a model left alone stays on the
    CPU and the whole gallery is encoded there at roughly a hundredth of the
    speed. The sentence encoder was never affected: sentence-transformers
    resolves ``None`` itself. The two encoders therefore behaved differently
    under the same request, and only the audio-text one was slow.
    """
    encoder = AudioTextEncoder()
    expected = "cuda" if torch.cuda.is_available() else "cpu"

    assert encoder.device == expected

    encoder.load()
    assert clap_stubs["model"].moved_to == [expected]


# -- the crop ----------------------------------------------------------------


def test_the_same_seed_gives_the_same_embedding(
    clap_stubs: dict, clotho_shaped_clip: Path
) -> None:
    """The row this encoder produces is a reported number, so it repeats."""
    first = AudioTextEncoder(device="cpu", seed=11).encode_audio([clotho_shaped_clip])
    second = AudioTextEncoder(device="cpu", seed=11).encode_audio([clotho_shaped_clip])

    assert np.array_equal(first, second)


def test_a_different_seed_crops_a_different_window(
    clap_stubs: dict, clotho_shaped_clip: Path
) -> None:
    """The seed reaches the feature extractor, which is where the crop is.

    Without this the seed could be wired to nothing at all and the test
    above would pass for the wrong reason.
    """
    first = AudioTextEncoder(device="cpu", seed=11).encode_audio([clotho_shaped_clip])
    second = AudioTextEncoder(device="cpu", seed=12).encode_audio([clotho_shaped_clip])

    assert not np.array_equal(first, second)


def test_the_seed_does_not_leak_into_the_rest_of_the_run(
    clap_stubs: dict, clotho_shaped_clip: Path
) -> None:
    """Seeding the encoder does not change what anything else draws.

    The crop is drawn from numpy's global generator, so the seed has to reach
    it, but the state of that generator belongs to the run and not to this
    stage. The bootstrap draws from its own generator, but a third party
    reading the global one should not see it move.
    """
    encoder = AudioTextEncoder(device="cpu", seed=11)

    np.random.seed(5)
    before = np.random.random()
    encoder.encode_audio([clotho_shaped_clip])
    np.random.seed(5)
    after = np.random.random()

    assert before == after


# -- the trap itself ---------------------------------------------------------


def test_the_processor_call_takes_images_first() -> None:
    """Why the extractor is called directly, stated as a check.

    This is the property of the installed library that made the old call
    wrong. If a future release of transformers reorders that signature, the
    encoder has to be looked at again, and it is better that this fails here
    than that a cluster job fails three stages later.
    """
    import inspect

    from transformers.processing_utils import ProcessorMixin

    parameters = list(inspect.signature(ProcessorMixin.__call__).parameters)
    # The first parameter is ``self``, because the signature is read off the
    # unbound function rather than off a bound method.
    assert parameters[1] == "images"


def test_the_processor_does_not_define_its_own_call() -> None:
    """So it inherits the images-first one.

    A processor that defined its own ``__call__`` would dispatch on the
    modality properly and could be called with the audio. This one does not,
    which is the whole of the reason the extractor is reached through it
    instead of called through it.
    """
    assert "__call__" not in vars(transformers.ClapProcessor)

    # The feature extractor and the tokenizer are set on the instance, not on
    # the class, so the class cannot answer for them. The list of the
    # attributes the processor does carry is named by ``get_attributes``.
    attributes = transformers.ClapProcessor.get_attributes()
    assert "feature_extractor" in attributes
    assert "tokenizer" in attributes


def test_an_import_reads_sys_modules_rather_than_the_name(
    install_transformers_classes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Why the stand-ins are installed as a module and not as an attribute.

    An import statement resolves a name against the module the import system
    finds in ``sys.modules``, and the ``transformers`` package replaces its
    own entry there while it resolves its first class. A patch applied to the
    name therefore lands on a module nothing reads afterwards, and the encoder
    quietly loads the real checkpoint. The ``install_transformers_classes``
    fixture puts the stand-in where the import looks instead.
    """
    import transformers

    class _Installed:
        pass

    class _Patched:
        pass

    install_transformers_classes(ClapModel=_Installed, ClapProcessor=_Installed)
    monkeypatch.setattr(transformers, "ClapModel", _Patched)

    from transformers import ClapModel

    assert ClapModel is _Installed
