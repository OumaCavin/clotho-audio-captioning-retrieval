"""Dataset, model and audio constants.

Everything here is a documented, externally verifiable fact rather than a
tunable, so it lives in one place instead of being scattered through the code.
Each value carries the reason it exists, because several of them look like
magic numbers until you know what breaks when you change them.
"""

from __future__ import annotations

from typing import Final

# --------------------------------------------------------------------------
# Clotho v2.1
# --------------------------------------------------------------------------
# Clotho v2.1 is distributed open access from Zenodo by Tampere University
# (the authors' institution). It is NOT distributed by the LDC; there is no
# LDC2021S12 release and every ldc.upenn.edu Clotho URL returns HTTP 404.
# This matters for reproducibility: no account or click-through licence is
# required, and the archives can be fetched resumably.
CLOTHO_ZENODO_RECORD: Final[str] = "4783391"
CLOTHO_DOI: Final[str] = "10.5281/zenodo.4783391"
CLOTHO_URL_TEMPLATE: Final[str] = (
    "https://zenodo.org/records/{record}/files/{filename}?download=1"
)

# Use the `?download=1` form rather than the `/api/records/<id>/files/<f>/content`
# form. The API endpoint silently ignores the start offset of a Range header
# (always serving from byte 0), which breaks resumable downloads.
CLOTHO_FILES: Final[dict[str, dict[str, str]]] = {
    "development": {
        "captions": "clotho_captions_development.csv",
        "metadata": "clotho_metadata_development.csv",
        "audio": "clotho_audio_development.7z",
    },
    "validation": {
        "captions": "clotho_captions_validation.csv",
        "metadata": "clotho_metadata_validation.csv",
        "audio": "clotho_audio_validation.7z",
    },
    "evaluation": {
        "captions": "clotho_captions_evaluation.csv",
        "metadata": "clotho_metadata_evaluation.csv",
        "audio": "clotho_audio_evaluation.7z",
    },
}

# Expected MD5 checksums, used to fail loudly on a truncated download.
CLOTHO_MD5: Final[dict[str, str]] = {
    "clotho_captions_development.csv": "d4090b39ce9f2491908eebf4d5b09bae",
    "clotho_captions_validation.csv": "5879e023032b22a2c930aaa0528bead4",
    "clotho_captions_evaluation.csv": "1b16b9e57cf7bdb7f13a13802aeb57e2",
    "clotho_metadata_development.csv": "170d20935ecfdf161ce1bb154118cda5",
    "clotho_metadata_validation.csv": "2e010427c56b1ce6008b0f03f41048ce",
    "clotho_metadata_evaluation.csv": "13946f054d4e1bf48079813aac61bf77",
    "clotho_audio_development.7z": "c8b05bc7acdb13895bb3c6a29608667e",
    "clotho_audio_validation.7z": "7dba730be08bada48bd15dc4e668df59",
    "clotho_audio_evaluation.7z": "4569624ccadf96223f19cb59fe4f849f",
}

CLOTHO_SPLITS: Final[tuple[str, ...]] = ("development", "validation", "evaluation")

#: Number of independent human captions written for every Clotho clip.
CAPTIONS_PER_CLIP: Final[int] = 5

#: Caption CSV column order, verbatim from the released files.
CAPTION_COLUMNS: Final[tuple[str, ...]] = tuple(f"caption_{i}" for i in range(1, 6))

#: Native audio format of the released WAV files.
CLOTHO_SAMPLE_RATE: Final[int] = 44_100

#: The dataset authors already trimmed leading and trailing silence at -60 dB
#: and tapered the segment edges with a 512-point Hamming window. Applying a
#: second VAD or trim pass shortens clips further and misaligns them with
#: ``start_end_samples``, so this pipeline deliberately does not do that.
CLOTHO_ALREADY_TRIMMED: Final[bool] = True

#: ``start_end_samples`` is empty for roughly 30% of rows, which means "no
#: segment is known for this Freesound original" -- not "zero-length". Treat
#: those durations as missing rather than as 0.0 s.
CLOTHO_EMPTY_START_END: Final[str] = ""

#: The development and validation metadata CSVs are not valid UTF-8: a single
#: Latin-1 0xC1 byte appears inside a Freesound URL for a user whose name
#: contains a non-ASCII character. latin-1 is a strict superset of ASCII and
#: decodes those bytes without raising.
CLOTHO_CSV_ENCODING: Final[str] = "latin-1"

#: Split sizes as released (verified by counting rows and archive entries).
CLOTHO_SPLIT_SIZES: Final[dict[str, int]] = {
    "development": 3_839,
    "validation": 1_045,
    "evaluation": 1_045,
}

#: Released clips run from 15.00 s to just under 30 s. The 29.99 s ceiling is
#: the signature of the duration discretisation applied by the dataset authors.
CLOTHO_MIN_DURATION_S: Final[float] = 15.0
CLOTHO_MAX_DURATION_S: Final[float] = 30.0

# --------------------------------------------------------------------------
# Gemma 4 E2B audio contract
# --------------------------------------------------------------------------
GEMMA_MODEL_ID: Final[str] = "google/gemma-4-E2B-it"
GEMMA_BASE_MODEL_ID: Final[str] = "google/gemma-4-E2B"

#: The processor calls the mel spectrogram ``input_features`` and its mask
#: ``input_features_mask``. This is not the same convention as Gemma 3n, which
#: uses ``input_values``. Passing the wrong key produces silently degraded
#: output rather than an exception, so the names are centralised here.
GEMMA_AUDIO_INPUT_KEY: Final[str] = "input_features"
GEMMA_AUDIO_MASK_KEY: Final[str] = "input_features_mask"

#: Audio the Gemma 4 processor accepts.
GEMMA_EXPECTED_SAMPLE_RATE: Final[int] = 16_000
GEMMA_EXPECTED_CHANNELS: Final[int] = 1
GEMMA_MAX_DURATION_S: Final[float] = 30.0

#: One audio token per 40 ms, which is why a 30 s clip is exactly 750 tokens
#: and matches the shipped ``audio_seq_length``.
GEMMA_MS_PER_AUDIO_TOKEN: Final[int] = 40
GEMMA_AUDIO_TOKENS_PER_SECOND: Final[float] = 1000.0 / GEMMA_MS_PER_AUDIO_TOKEN

#: Hard version floors. See the comments in pyproject.toml for what each one
#: actually fixes, because installing a version that is merely "recent" is not
#: sufficient for correct fine-tuning.
MIN_TRANSFORMERS_VERSION: Final[str] = "5.5.2"
MIN_PEFT_VERSION: Final[str] = "0.19.0"
MIN_TRL_VERSION: Final[str] = "1.4.0"

#: torchvision is not a modelling dependency, but it is a hard one. The Gemma 4
#: processor imports ``torchvision.transforms.v2`` at module level, so
#: ``AutoProcessor.from_pretrained`` cannot build a processor without it, and
#: transformers reports that as a failure to import the processor rather than
#: as the missing package it actually is. Every torchvision release pins its
#: torch exactly, and 0.22.1 is the release that pairs with torch 2.7.1.
MIN_TORCHVISION_VERSION: Final[str] = "0.22.1"

#: Attention implementation used for the Gemma 4 text decoder and vision
#: tower. ``sdpa`` is the only implementation with first-party Gemma 4 coverage
#: for those two parts. It is *not* usable for the audio tower; see
#: :data:`GEMMA_AUDIO_ATTN_IMPLEMENTATION`.
GEMMA_ATTN_IMPLEMENTATION: Final[str] = "sdpa"

#: Attention implementation forced onto the Gemma 4 audio tower.
#:
#: The audio tower has no ``sdpa`` path. Upstream implements its chunked local
#: attention by hand -- it never calls
#: ``torch.nn.functional.scaled_dot_product_attention`` -- and says so directly
#: by setting ``_supports_sdpa = False`` on ``Gemma4AudioModel`` with the
#: comment "The chunked local attention is only implemented in eager". Asking
#: the whole model for ``sdpa`` therefore fails while the audio tower is being
#: built, long before a single weight is loaded or a second of GPU time is
#: spent. Eager is the only implementation the audio tower supports.
GEMMA_AUDIO_ATTN_IMPLEMENTATION: Final[str] = "eager"

#: The sub-config names that ``transformers`` uses to dispatch an attention
#: implementation per submodel. The empty string names the model itself.
GEMMA_ATTN_SUBCONFIGS: Final[tuple[str, ...]] = (
    "text_config",
    "vision_config",
    "audio_config",
)

#: Resampling method passed to librosa. The Gemma 4 audio front-end is trained
#: on Fourier-method resampling; default (soxr_hq) resampling measurably
#: degrades caption quality.
GEMMA_RESAMPLE_TYPE: Final[str] = "scipy"

#: The amplitude range the Gemma 4 audio front-end accepts. It is also the
#: range a 16-bit PCM file decodes into, so it is the range the model was
#: trained on.
AUDIO_FULL_SCALE: Final[float] = 1.0

#: The highest peak a *decoded file* may have before it is treated as a
#: broken decode rather than as a loud recording.
#:
#: The ceiling is on the file and never on a resampled waveform. A resampler
#: reconstructs a bandlimited signal, and the reconstruction rings, so the
#: resampled peak of a waveform that never leaves [-1, 1] can be well past
#: it: measured on the released Clotho audio, 44.1 kHz to 16 kHz reaches
#: 1.368 under scipy and 1.432 under soxr_hq, and a synthetic full-scale
#: white signal reaches 1.763. A ceiling on the resampled peak cannot tell a
#: resampling artefact from a decoding bug, because the two overlap.
#:
#: The two classic decoding bugs are separated from a loud recording here
#: instead. Samples that were never divided by 32768 decode to 32767, and
#: samples divided by 2**14 rather than 2**15 decode to exactly 2.0. Both
#: are at or above this ceiling, and a released recording is not: every
#: released Clotho file is 16-bit PCM, bounded at 0.99997 by construction.
AUDIO_DECODE_CEILING: Final[float] = 2.0

#: The soundfile subtypes that hold integer samples. soundfile scales them
#: into [-1, 1] when it decodes them, so a file with one of these subtypes
#: cannot decode past full scale however it is read. A peak above full scale
#: in one of them means the samples were never scaled, which is a broken
#: decode and is raised rather than clipped.
INTEGER_AUDIO_SUBTYPES: Final[tuple[str, ...]] = (
    "PCM_S8",
    "PCM_U8",
    "PCM_16",
    "PCM_24",
    "PCM_32",
)

#: Slack allowed on top of the documented clip ceiling before a clip is
#: treated as a decoding problem rather than as a released one.
#:
#: The limit is applied to the sample count *after* resampling, and a
#: resampler does not return exactly the number of samples the ratio implies.
#: A released clip of 30.00002 s at 44.1 kHz becomes 480,001 samples at
#: 16 kHz: one sample past the limit. The message that comes out of that
#: reads "is 30.00s, above the 30.0s limit", because the duration is
#: rounded to two decimals, so it names a cause one level below where it
#: points.
#:
#: The model truncates the waveform at exactly 480,000 samples anyway, its
#: own feature extractor is built with ``max_length=480_000`` and
#: ``truncation=True``, so a clip a fraction over the ceiling is cut to the
#: ceiling and used. Only a clip that is genuinely longer than any Clotho
#: clip is a decoding problem, and the released ones stop at 30 s.
AUDIO_DURATION_TOLERANCE_S: Final[float] = 0.1

#: E2B supports a 128K context, but a 30 s clip costs only 750 audio tokens
#: plus a short instruction, so a captioning batch needs far less. This bound
#: exists to stop a malformed prompt allocating an unbounded sequence.
MAX_SEQUENCE_LENGTH_HINT: Final[int] = 8192

#: E2B stores 2.3B effective parameters but 5.1B on disk, because each of the
#: 35 decoder layers carries its own embedding lookup tables. Sizing hardware
#: from the "2B" label understates the footprint substantially; Google reports
#: 11.4 GB for bf16 inference including roughly 20% overhead.
GEMMA_E2B_TOTAL_PARAMS_B: Final[float] = 5.1
GEMMA_E2B_EFFECTIVE_PARAMS_B: Final[float] = 2.3

#: Floats at these positions are never predicted by the language model.
IGNORE_INDEX: Final[int] = -100

# --------------------------------------------------------------------------
# The models the pipeline loads from the Hugging Face Hub
# --------------------------------------------------------------------------
#
# Every one of these has to be fetched on a node that can reach the Hub,
# because the compute nodes of the KENET CHUI cluster have no route out to
# the internet. They live here rather than being written out at each use
# site, because the list of what has to be fetched and the list of what the
# code actually loads have to be the same list.

#: The sentence encoder applied to both the generated captions and the human
#: query captions. Both sides must use the same encoder or the cosine
#: similarities are meaningless.
RETRIEVAL_TEXT_ENCODER: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"

#: The dedicated audio-text model used as the reference ceiling for the
#: retrieval stage. It embeds the waveform directly and never sees a caption.
RETRIEVAL_AUDIO_TEXT_MODEL: Final[str] = "laion/clap-htsat-unfused"

#: The rate the dedicated audio-text checkpoints are trained at.
#:
#: The CLAP feature extractor refuses a waveform at any other rate rather than
#: resampling it, so the encoder resamples Clotho's 44.1 kHz itself before
#: handing the audio over. Resampling to 16 kHz for Gemma and then back up to
#: 48 kHz would round-trip through a different band than the checkpoint
#: expects, so the encoder reads the source WAVs directly at their native rate.
RETRIEVAL_AUDIO_TEXT_SAMPLE_RATE: Final[int] = 48_000

#: The name the dedicated audio-text evaluation is recorded under.
#:
#: The report reserves a row for this system, and the name the evaluation
#: writes and the name the report reads have to be the same name. They were not:
#: the evaluation wrote ``clap_clap-htsat-unfused`` while the report looked for
#: ``clap_dense``. The row the reader was promised stayed empty, the numbers
#: appeared under a second name, and the report stated the system had not been
#: run when it had. One constant, used by both sides, is what stops the two
#: names from drifting apart again.
CLAP_SYSTEM_NAME: Final[str] = "clap_dense"

#: The checkpoint BERTScore scores with. Raw BERTScore sits in 0.85-0.95 on
#: Clotho for every model, so the report rescales it against the baseline.
BERTSCORE_MODEL: Final[str] = "microsoft/deberta-xlarge-mnli"

# --------------------------------------------------------------------------
# Retrieval evaluation protocol
# --------------------------------------------------------------------------
#: "Protocol B": the 5 human captions of every clip in a split are treated as
#: 5 independent queries, and the gallery is that same split. This is the
#: in-split academic convention (arXiv:2211.06687, Table 3) rather than the
#: DCASE challenger protocol, which uses a disjoint 1,000-clip gallery with a
#: single caption per clip. Scores from the two protocols are not comparable,
#: so the report always names which one produced a number.
RETRIEVAL_PROTOCOL: Final[str] = "in_split_5_captions"
DEFAULT_GALLERY_SPLIT: Final[str] = "evaluation"

#: Reference numbers from the published literature, quoted so that the report
#: can state how large the gap to dedicated audio-text retrieval actually is.
#: All are text-to-audio on the Clotho evaluation split under Protocol B.
PUBLISHED_REFERENCE_R_AT_1: Final[float] = 0.17
PUBLISHED_REFERENCE_R_AT_5: Final[float] = 0.41
PUBLISHED_REFERENCE_R_AT_10: Final[float] = 0.54
PUBLISHED_REFERENCE_MAP_AT_10: Final[float] = 0.21

# --------------------------------------------------------------------------
# Compute pricing
# --------------------------------------------------------------------------
#: On-demand USD per GPU-hour, used only to turn measured wall clock into a
#: comparable cost figure. Override per run in the config.
GPU_HOURLY_USD: Final[dict[str, float]] = {
    "T4": 0.35,
    "L4": 0.50,
    "A10G": 0.30,
    "A100": 1.29,
    "A100-80GB": 1.29,
    "L40S": 0.98,
    "H100": 2.49,
    "V100": 0.80,
    "CPU": 0.05,
}

#: Reference figure for the dedicated-retrieval comparison, from the CLAP paper
#: (arXiv:2211.06687, Table 3). Kept as a constant so the report can render
#: the gap without hardcoding numbers in prose.
CLAP_REFERENCE_R_AT: Final[dict[str, float]] = {"R@1": 0.167, "R@5": 0.411, "R@10": 0.541}
