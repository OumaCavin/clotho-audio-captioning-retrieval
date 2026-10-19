"""Captioning prompts.

The prompt wording matters more than it looks. Gemma 4 E2B is instruction
tuned but not audio-caption tuned, and its audio evaluation in the published
material covers speech recognition and audio scene classification only. There
are no published Clotho or AudioCaps captioning numbers for this model, so
there is no prior to fall back on and the prompt has to be written to match the
statistical shape of the target captions.

Clotho captions average about 11 words, describe a recording rather than
narrate an event, and avoid first-person or speculative language. Prompts
therefore ask for a single plain descriptive sentence and explicitly rule out
the narration and hedging styles that instruction tuning tends to produce.
"""

from __future__ import annotations

from ..constants import CLOTHO_SPLIT_SIZES

#: The default prompt, tuned to the Clotho caption distribution.
DEFAULT_PROMPT = (
    "Describe this audio recording in one plain sentence, as an audio captioning "
    "dataset would. Describe the sounds that are actually present: the source of "
    "each sound, the setting, and the surrounding ambience. Do not speculate about "
    "anything you cannot hear, do not narrate a story, and do not use words such as "
    "possibly, maybe, likely or you can hear. Use roughly ten to twenty words."
)

PROMPTS: dict[str, str] = {
    "default": DEFAULT_PROMPT,
    # A shorter variant, useful as a prompt-sensitivity check. If retrieval
    # scores move a lot between these two, the pipeline is riding on prompt
    # phrasing more than on audio understanding, which the report calls out.
    "concise": (
        "Write a single sentence describing this audio clip. Name the sound sources "
        "and the setting. No speculation, no narrative."
    ),
    # Matches the maximum caption length in Clotho, which is 21 words.
    "detailed": (
        "Describe this audio recording in one descriptive sentence of at most twenty "
        "words. Cover the sound sources you hear, the environment they occur in, and "
        "any notable background ambience. Report only what is audible."
    ),
    # Asks for several captions in one pass, which gives the retrieval stage a
    # richer index per clip at a fraction of the decode cost.
    "multi": (
        "Write three different one-sentence captions for this audio clip, each a "
        "different number of words, each describing only what is audible. Number them "
        "1, 2, 3."
    ),
    # For LoRA training. Deliberately phrased identically at train and inference
    # time, since a train/serve prompt mismatch is a common and silent cause of
    # disappointing fine-tuned retrieval scores.
    "finetune": DEFAULT_PROMPT,
}


def get_prompt(prompt_id: str = "default") -> str:
    """Look up a prompt by id, falling back to the default."""
    if prompt_id not in PROMPTS:
        raise KeyError(
            f"Unknown prompt id {prompt_id!r}. Available: {sorted(PROMPTS)}"
        )
    return PROMPTS[prompt_id]


def build_messages(audio: object, prompt: str) -> list[dict]:
    """Build a chat message list with the audio block.

    Audio comes *after* text in the content list, which is the order the Gemma
    4 processor expects; images come before text in the same convention.
    Never hand-write an ``<|audio|>`` placeholder into the text, because the
    processor inserts it and a manual one produces duplicate tokens.
    """
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "audio", "audio": audio},
            ],
        }
    ]


def split_statistics() -> str:
    """A one-line reminder of the caption targets, for report text."""
    total = sum(CLOTHO_SPLIT_SIZES.values())
    captions = total * 5
    return (
        f"Clotho v2.1 contains {total:,} clips with {captions:,} human captions "
        f"(5 per clip), released at 44.1 kHz with clip lengths of 15-30 s."
    )
