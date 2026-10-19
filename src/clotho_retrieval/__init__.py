"""Text-to-audio retrieval on Clotho v2.1 via audio captioning with Gemma 4 E2B.

The package is organised as a set of independent stages so that each one can be
run, timed and costed separately:

``data``
    Download and parse Clotho v2.1, and turn its 44.1 kHz WAV files into the
    16 kHz mono waveform that Gemma 4 E2B expects.
``captioning``
    Zero-shot and fine-tuned audio captioning with ``google/gemma-4-E2B-it``.
``finetune``
    LoRA supervised fine-tuning of the captioning model.
``retrieval``
    Turn generated captions into a searchable index and evaluate text queries
    against it, with a dedicated audio-text model as the reference ceiling.
``metrics``
    Audio captioning metrics and audio retrieval metrics with bootstrap
    confidence intervals.
``analysis``
    Per-stage compute accounting and systematic retrieval failure analysis.

Author: Cavin Otieno <cavin.otieno012@gmail.com>
"""

__version__ = "0.1.0"

__all__ = ["__version__", "AUTHOR", "CONTACT"]

AUTHOR = "Cavin Otieno"
CONTACT = "cavin.otieno012@gmail.com"
