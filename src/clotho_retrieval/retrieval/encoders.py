"""Text and audio-text encoders used by the retrieval stage.

Two encoders serve different purposes:

``SentenceEncoder``
    Embeds both the generated captions and the human query captions into the
    same space. Both sides must use the *same* encoder; scoring captions with
    one model and queries with another produces meaningless similarities.

``AudioTextEncoder``
    A dedicated audio-text model used as the reference ceiling. It sees the
    waveform directly, so it skips the caption bottleneck entirely and shows
    how much information the captioning step loses. This is the number the
    report compares against, since the research question is precisely how far
    a caption-based pipeline on a small generalist model can get.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np

from ..analysis.compute_cost import StageCost, Stopwatch
from ..constants import (
    GEMMA_EXPECTED_SAMPLE_RATE,
    RETRIEVAL_AUDIO_TEXT_MODEL,
    RETRIEVAL_AUDIO_TEXT_SAMPLE_RATE,
    RETRIEVAL_TEXT_ENCODER,
)
from ..data.audio import load_audio
from ..hub import load_with_hub_guidance, offline_is_enabled, offline_only_kwargs

logger = logging.getLogger(__name__)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise rows so a dot product becomes a cosine similarity."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # A zero embedding would otherwise produce NaN similarities, which sort
    # unpredictably and silently corrupt every metric downstream.
    norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / norms


def move_to_device(model: Any, device: str | None) -> Any:
    """Move a model onto a device and switch it to evaluation mode.

    Transformers decorates ``PreTrainedModel.to`` with ``functools.wraps``,
    and the decorator leaves the method typed as the decorator's own
    signature rather than the signature it wraps. A type checker therefore
    reads ``model.to("cuda")`` as a call whose first argument must be a
    model, and reports ``Argument 1 to "__call__" of "_Wrapped" has
    incompatible type "str"``. The call is correct; the annotation is not,
    and the annotation belongs to the library rather than to this
    repository. Passing the model through a parameter typed ``Any`` keeps
    the type checker out of a signature that is not ours to fix.

    A device of ``None`` leaves the model on the device it was loaded on,
    which is what the callers mean when they name no device.
    """
    return model.to(device).eval()


def _pooler_output(features: Any) -> Any:
    """The embedding inside a model output.

    ``ClapModel.get_audio_features`` returned a plain tensor up to
    transformers 4.x and returns a ``BaseModelOutputWithPooling`` from
    transformers 5, where the vector is the ``pooler_output`` of the output.
    Both are accepted here, so the same code runs on either.

    The difference is the kind that fails late and says nothing useful: a
    tensor has no ``pooler_output`` attribute at all, so the old call to
    ``.numpy()`` on the returned object raised ``AttributeError`` about a
    tensor rather than about a model that had changed its return type.
    """
    if hasattr(features, "pooler_output"):
        return features.pooler_output
    return features


@contextmanager
def _seeded_numpy(seed: int) -> Iterator[None]:
    """Run a block with numpy's global generator seeded, then put it back.

    The CLAP feature extractor draws its random ten-second crop from numpy's
    global generator rather than from one of its own, so seeding that
    generator is the only way to make the crop reproducible. The state is
    restored afterwards, so that seeding the encoder does not change what
    anything else in the run draws.
    """
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


class SentenceEncoder:
    """Symmetric sentence embedder for captions and queries."""

    def __init__(
        self,
        model_name: str = RETRIEVAL_TEXT_ENCODER,
        *,
        device: str | None = None,
        batch_size: int = 64,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self._model: Any = None
        self._device = device

    def load(self) -> SentenceEncoder:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading sentence encoder %s", self.model_name)
            self._model = load_with_hub_guidance(
                lambda: SentenceTransformer(
                    self.model_name,
                    device=self._device,
                    **offline_only_kwargs(SentenceTransformer),
                ),
                model_id=self.model_name,
            )
        return self

    @property
    def dimension(self) -> int:
        self.load()
        return int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str], *, show_progress: bool = False) -> np.ndarray:
        """Embed a list of strings into an ``(n, d)`` float32 matrix."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        self.load()
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=show_progress,
        )
        return np.asarray(vectors, dtype=np.float32)

    def close(self) -> None:
        self._model = None


class AudioTextEncoder:
    """Dedicated audio-text retrieval model, used as the reference ceiling.

    Defaults to a CLAP-style checkpoint, which is the standard reference
    point in the Clotho literature. This model embeds raw audio directly and
    never sees a caption, so it upper-bounds what any captioning pipeline
    could achieve if the caption lost no information at all.
    """

    def __init__(
        self,
        model_name: str = RETRIEVAL_AUDIO_TEXT_MODEL,
        *,
        device: str | None = None,
        sample_rate: int = RETRIEVAL_AUDIO_TEXT_SAMPLE_RATE,
        seed: int = 3407,
    ) -> None:
        self.model_name = model_name
        self._device = device
        self._resolved_device: str | None = None
        # CLAP checkpoints are trained at 48 kHz. Resampling Clotho to 16 kHz
        # for Gemma and then to 48 kHz for CLAP would round-trip through a
        # different band than the checkpoint expects, so this encoder reads
        # the source WAVs directly at their native rate.
        self.sample_rate = sample_rate
        # The feature extractor crops a random ten-second window out of every
        # clip that is longer than ten seconds, and every Clotho clip is
        # fifteen to thirty seconds, so every clip is cropped. The seed makes
        # the crop the same one every time the stage runs, which matters
        # because the row it produces is a reported number.
        self.seed = seed
        self._model: Any = None
        self._processor: Any = None

    @property
    def device(self) -> str:
        """The device the model and its inputs are put on.

        A device of ``None`` is resolved rather than left implicit. Moving a
        model to ``None`` is a no-op, so a model left alone stays on the CPU,
        and the whole gallery was encoded there at roughly a hundredth of the
        speed. The sentence encoder was not affected: sentence-transformers
        resolves a device of ``None`` itself and picks the GPU. The two
        encoders in this module therefore behaved differently under the same
        request, and only the audio-text one was slow.
        """
        if self._resolved_device is None:
            self._resolved_device = self._device or self._default_device()
        return self._resolved_device

    @staticmethod
    def _default_device() -> str:
        """The device to use when none was named: the GPU if there is one."""
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def feature_extractor(self) -> Any:
        """The audio feature extractor, reached through the processor.

        The processor is the object the checkpoint ships, but it is not the
        object to call for audio. In transformers 5 the processor's
        ``__call__`` dispatches on the modality and its first positional
        parameter is ``images``: a path passed positionally is taken for an
        image, and because this processor has no image processor the call
        returns an empty batch of inputs instead of raising. The failure
        surfaced further downstream, where the audio features should have
        been, as a complaint about a missing argument that named neither the
        processor nor the modality.

        The feature extractor is called directly instead, which is also what
        the library's own example for this model does.
        """
        extractor = getattr(self._processor, "feature_extractor", None)
        if extractor is None:
            raise RuntimeError(
                "The audio-text processor does not expose a feature extractor, "
                "so there is no way to featurise audio with it."
            )
        return extractor

    @property
    def tokenizer(self) -> Any:
        """The text tokenizer, reached through the processor."""
        tokenizer = getattr(self._processor, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError(
                "The audio-text processor does not expose a tokenizer, so there "
                "is no way to embed text with it."
            )
        return tokenizer

    def load(self) -> AudioTextEncoder:
        if self._model is None:
            from transformers import ClapModel, ClapProcessor

            logger.info("Loading audio-text encoder %s", self.model_name)
            self._processor = load_with_hub_guidance(
                lambda: ClapProcessor.from_pretrained(
                    self.model_name, local_files_only=offline_is_enabled()
                ),
                model_id=self.model_name,
            )
            self._model = load_with_hub_guidance(
                lambda: move_to_device(
                    ClapModel.from_pretrained(
                        self.model_name, local_files_only=offline_is_enabled()
                    ),
                    self.device,
                ),
                model_id=self.model_name,
            )
        return self

    def encode_audio(self, audio_paths: Sequence[Any], *, show_progress: bool = False) -> np.ndarray:
        """Embed audio files into an ``(n, d)`` float32 matrix."""
        if not len(audio_paths):
            return np.zeros((0, self.dimension), dtype=np.float32)
        self.load()

        import torch

        extractor = self.feature_extractor
        device = self.device
        vectors = []
        # The crop is drawn from numpy's global generator, so the whole loop
        # runs with that generator seeded. Seeding it once, rather than per
        # clip, is what makes the gallery reproducible: the clips are drawn in
        # a fixed order, so the same seed gives the same crop for each.
        with _seeded_numpy(self.seed):
            for path in audio_paths:
                waveform = load_audio(path, target_sample_rate=self.sample_rate)
                inputs = extractor(
                    waveform,
                    sampling_rate=self.sample_rate,
                    return_tensors="pt",
                )
                inputs = {key: value.to(device) for key, value in inputs.items()}
                with torch.no_grad():
                    features = self._model.get_audio_features(**inputs)
                vector = _pooler_output(features).detach().cpu().numpy()
                vectors.append(l2_normalize(vector)[0])

        matrix = np.stack(vectors).astype(np.float32)
        return l2_normalize(matrix)

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        """Embed query strings using the same model."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        self.load()

        import torch

        inputs = self.tokenizer(
            list(texts), padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            features = self._model.get_text_features(**inputs)
        vectors = _pooler_output(features).detach().cpu().numpy().astype(np.float32)
        return l2_normalize(vectors)

    @property
    def dimension(self) -> int:
        self.load()
        return int(self._model.config.projection_dim)

    def close(self) -> None:
        self._model = None
        self._processor = None


def get_sentence_encoder(config: Any) -> SentenceEncoder:
    """Build a :class:`SentenceEncoder` from a ``RetrievalConfig``."""
    return SentenceEncoder(
        config.text_encoder,
        batch_size=config.batch_size,
        normalize=config.normalize_embeddings,
    )


def get_audio_text_encoder(config: Any) -> AudioTextEncoder:
    """Build an :class:`AudioTextEncoder` from a ``RetrievalConfig``."""
    return AudioTextEncoder(
        config.audio_text_model,
        sample_rate=RETRIEVAL_AUDIO_TEXT_SAMPLE_RATE,
        seed=config.seed,
    )


def encode_with_cost(
    encode_fn: Any,
    items: Sequence[Any],
    *,
    stage: str,
    gpu_name: str | None = None,
    show_progress: bool = False,
) -> tuple[np.ndarray, StageCost]:
    """Run an encoder over items and return embeddings plus a timed cost."""
    stopwatch = Stopwatch(stage=stage).start()
    embeddings = encode_fn(items, show_progress=show_progress)
    elapsed = stopwatch.stop()
    cost = StageCost.from_measurement(
        stage=stage,
        wall_clock_s=elapsed,
        n_items=len(items),
        gpu_name=gpu_name,
        notes=f"embedding with {stage}",
    )
    return embeddings, cost


def resample_for_reference_encoder(
    audio: np.ndarray, source_rate: int, target_rate: int = GEMMA_EXPECTED_SAMPLE_RATE
) -> np.ndarray:
    """Resample audio for an encoder that expects a different rate."""
    if source_rate == target_rate:
        return audio
    import librosa

    return librosa.resample(audio, orig_sr=source_rate, target_sr=target_rate, res_type="scipy")
