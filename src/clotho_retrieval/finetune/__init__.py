"""LoRA supervised fine-tuning of Gemma 4 E2B for audio captioning."""

from .collator import RECORD_INDEX_COLUMN, AudioCaptionCollator, build_training_example
from .data import AudioCaptionDataset, collate_split
from .train_lora import TrainingOutcome, run_lora_finetune

__all__ = [
    "RECORD_INDEX_COLUMN",
    "AudioCaptionCollator",
    "AudioCaptionDataset",
    "TrainingOutcome",
    "build_training_example",
    "collate_split",
    "run_lora_finetune",
]
