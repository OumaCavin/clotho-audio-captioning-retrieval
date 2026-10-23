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
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..analysis.compute_cost import StageCost, Stopwatch
from ..constants import (
    GEMMA_EXPECTED_SAMPLE_RATE,
    RETRIEVAL_AUDIO_TEXT_MODEL,
    RETRIEVAL_TEXT_ENCODER,
)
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
        sample_rate: int = 48_000,
    ) -> None:
        self.model_name = model_name
        self._device = device
        # CLAP checkpoints are trained at 48 kHz. Resampling Clotho to 16 kHz
        # for Gemma and then to 48 kHz for CLAP would round-trip through a
        # different band than the checkpoint expects, so this encoder reads
        # the source WAVs directly at their native rate.
        self.sample_rate = sample_rate
        self._model: Any = None
        self._processor: Any = None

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
                    self._device,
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

        vectors = []
        for path in audio_paths:
            inputs = self._processor(
                str(path), sampling_rate=self.sample_rate, return_tensors="pt"
            )
            with torch.no_grad():
                features = self._model.get_audio_features(**inputs)
            vectors.append(l2_normalize(features.numpy())[0])

        matrix = np.stack(vectors).astype(np.float32)
        return l2_normalize(matrix)

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        """Embed query strings using the same model."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        self.load()

        import torch

        inputs = self._processor(
            text=list(texts), padding=True, truncation=True, return_tensors="pt"
        ).to(self._device)
        with torch.no_grad():
            features = self._model.get_text_features(**inputs)
        return l2_normalize(features.cpu().numpy().astype(np.float32))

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
    return AudioTextEncoder(config.audio_text_model)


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
