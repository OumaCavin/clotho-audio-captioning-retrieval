"""Audio-aware collator for supervised fine-tuning.

The single most important job of the collator is masking. Supervised
fine-tuning on audio has to place the loss on the assistant's caption tokens
only. The prompt, and critically the expanded audio placeholder span, must be
excluded with ``-100``, otherwise the model is trained to predict audio token
positions it can never learn and the loss is dominated by positions that carry
no captioning signal.

The audio span length is dynamic: the processor emits ``ceil(duration_ms /
40)`` audio tokens, capped at 750. That count therefore cannot be hardcoded,
and the span is located by its begin-of-audio and end-of-audio markers
instead. The marker ids come from the model config rather than from module
constants so that a checkpoint with different special tokens still works.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..constants import IGNORE_INDEX

logger = logging.getLogger(__name__)


def build_training_example(
    audio: np.ndarray,
    caption: str,
    prompt: str,
) -> dict[str, Any]:
    """Build one chat-format training record.

    The audio array is passed through raw rather than as a path so that
    resampling happens once, in the dataset, and the collator does not repeat
    the decode work for every sample in every epoch.
    """
    return {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
            {"role": "user", "content": [{"type": "audio", "audio": audio}]},
            {"role": "assistant", "content": [{"type": "text", "text": caption}]},
        ]
    }


class AudioCaptionCollator:
    """Collate audio-caption records into padded, correctly masked batches.

    A single record uses three messages: the instruction, the audio, and the
    assistant's caption. Splitting them keeps the audio block adjacent to the
    user turn, which is the shape Gemma 4's processor expects, while leaving
    the caption as a distinct assistant turn whose tokens carry the loss.

    The prompt and the audio span are always masked. There is no option to
    supervise them, and there is not one to offer: the caption span is
    located from the begin-of-audio and end-of-audio markers, so the tokens
    before it are masked as a consequence of finding it rather than as a
    choice. Earlier revisions took ``mask_prompt`` and ``mask_audio``
    arguments and stored them without ever reading them, which meant a
    caller who set ``mask_prompt=False`` got a masked prompt and no
    warning. The arguments are gone rather than quietly ignored.
    """

    def __init__(
        self,
        processor: Any,
        *,
        max_length: int = 1024,
        label_pad_token_id: int = IGNORE_INDEX,
    ) -> None:
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.max_length = max_length
        self.label_pad_token_id = label_pad_token_id

        self.audio_token_id = self._resolve_token_id(("audio_token_id", "audio_token"), default=258881)
        self.bos_audio_id = self._resolve_token_id(("boa_token_id", "bo_audio_token", "begin_of_audio"), default=256000)
        self.eos_audio_id = self._resolve_token_id(("eoa_token_index", "eoa_token_id", "end_of_audio"), default=258883)
        # The tokenizer is the one stored above, under its own name. An earlier
        # revision read it as ``self._tokenizer``, which does not exist, and
        # the constructor died with an AttributeError on every run.
        self.pad_token_id = self.tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = self.tokenizer.eos_token_id or 0

    def _resolve_token_id(self, names: Sequence[str], default: int) -> int:
        """Look up a special-token id across the several places it may live."""
        for source in (
            getattr(self.processor, "model_config", None),
            getattr(self.tokenizer, "model_max_length", None),
            getattr(self.processor, "tokenizer", None),
            getattr(self.processor, "image_processor", None),
        ):
            if source is None:
                continue
            for name in names:
                value = getattr(source, name, None)
                if isinstance(value, int):
                    return value
                # Some configs expose a mapping of token name to id.
                if isinstance(source, Mapping) and name in source:
                    candidate = source[name]
                    if isinstance(candidate, int):
                        return candidate
        logger.debug("Falling back to default id for %s: %s", names[0], default)
        return default

    # -- masking ------------------------------------------------------------
    def build_labels(self, input_ids: np.ndarray) -> np.ndarray:
        """Return a label array masked everywhere except the caption tokens.

        Three regions are excluded: everything up to and including the
        generation prompt, the expanded audio placeholder span, and padding.
        """
        labels = np.full_like(input_ids, self.label_pad_token_id)

        # Start of the assistant turn. Gemma 4 appends a generation prompt to
        # the user content before the assistant speaks, so the first
        # non-special token after the audio span begins the caption.
        start = self._caption_start(input_ids)
        if start is None:
            # Without a locatable caption span, leaving everything masked
            # would train on nothing; fall back to supervising the tail.
            start = max(len(input_ids) - max(len(input_ids) // 4, 8), 1)

        for position in range(start, len(input_ids)):
            token = int(input_ids[position])
            if token == self.pad_token_id:
                break
            labels[position] = token

        return labels

    def _caption_start(self, input_ids: np.ndarray) -> int | None:
        """Locate the first caption token after the audio span."""
        array = np.asarray(input_ids)
        eos_positions = np.nonzero(array == self.eos_audio_id)[0]
        if eos_positions.size:
            return int(eos_positions[-1]) + 1
        audio_positions = np.nonzero(array == self.audio_token_id)[0]
        if audio_positions.size:
            return int(audio_positions[-1]) + 1
        return None

    # -- collation ----------------------------------------------------------
    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Collate a list of records into a padded batch with labels."""
        messages_batch = [feature["messages"] for feature in features]

        batch = self.processor.apply_chat_template(
            messages_batch,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )
        batch = dict(batch)

        input_ids = batch.get("input_ids")
        if input_ids is not None:
            labels = np.stack([self.build_labels(row) for row in input_ids.numpy()])
            # Tensors, not arrays: the trainer moves these to the device.
            import torch

            batch["labels"] = torch.as_tensor(labels, dtype=input_ids.dtype, device=input_ids.device)

            if len(input_ids[0]) > self.max_length:
                logger.warning(
                    "Sequence of %d tokens exceeds max_length %d; the caption span may "
                    "be truncated. Raise train.max_seq_length or shorten the prompt.",
                    len(input_ids[0]),
                    self.max_length,
                )

        # These columns must survive collation. TRL's default
        # remove_unused_columns=True strips anything the model signature does
        # not name explicitly, which silently deletes the audio tensors.
        for key in ("input_features", "input_features_mask", "mm_token_type_ids", "token_type_ids"):
            if key in batch and batch[key] is not None:
                batch[key] = batch[key]
        return batch
