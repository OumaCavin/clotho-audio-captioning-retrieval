# The dataset: Clotho v2.1

## Where it comes from

Clotho v2.1 is distributed **open access from Zenodo by Tampere University**
(record 4783391, DOI 10.5281/zenodo.4783391). It is *not* distributed by the
Linguistic Data Consortium: there is no LDC2021S12 release, and every
`ldc.upenn.edu` Clotho URL returns HTTP 404. This matters for reproducibility,
because no account or click-through licence is required and the archives can be
fetched resumably.

```bash
python scripts/download_clotho.py --splits evaluation
python scripts/download_clotho.py --metadata-only --splits evaluation   # CSVs only, ~1 MB
python scripts/download_clotho.py --check-only                          # can this host reach Zenodo?
```

The downloader verifies MD5 checksums and fails loudly on a truncated transfer.
It uses the `?download=1` URL form rather than the `/api/records/.../content`
form, because the API endpoint silently ignores the start offset of a `Range`
header and always serves from byte 0, which breaks resumption.

`--check-only` downloads nothing. It reports whether Zenodo can be reached
from the host it runs on, and says why when it cannot: a name that does not
resolve and a connection that is refused have different causes and different
remedies. It exits with status 3 when the host cannot reach Zenodo, which is
distinct from 1 so that a shell script can tell the two apart. The KENET CHUI
compute nodes have no route out to the internet and the login node does, so
the check is what tells the two apart before a seven-gigabyte transfer is
started. See [Running on the KENET CHUI cluster](chui.md#the-dataset-and-the-route-out).

## Splits

| Split | Clips | Captions each |
|---|---|---|
| `development` | 3,839 | 5 |
| `validation` | 1,045 | 5 |
| `evaluation` | 1,045 | 5 |

Fine-tuning uses `development`. Every reported number uses `evaluation`.

## Six properties of the released files that break naive loaders

These are all verified against the actual archives, and each has a test in
`tests/test_clotho_parsing.py`.

**1. The metadata CSVs are not valid UTF-8.** A single Latin-1 `0xC1` byte appears
inside a Freesound URL for a user whose name contains a non-ASCII character.
Reading as UTF-8 either raises or silently mangles filenames. They are decoded as
`latin-1`, which is a strict superset of ASCII. The files also mix CRLF and LF
line endings.

**2. Filenames contain commas, quotes and leading spaces.** Combined with the
encoding issue above, a naive `split(",")` produces wrong filenames that still
look plausible. The loader uses a real CSV parser and strips nothing: a leading
space is part of the name.

**3. The caption CSV is wide, not long.**

```
file_name,caption_1,caption_2,caption_3,caption_4,caption_5
```

Five caption columns per row, not five rows per file.

**4. Audio is laid out flat.** Clips live at `<split>/<file>.wav`, not in
per-category subdirectories.

**5. `start_end_samples` is empty for roughly 30% of rows.** That means "no
segment is known for this Freesound original", not "zero-length". Those durations
are treated as missing rather than as 0.0 s. Reading them as zero would silently
drop a third of the metadata.

**6. The audio is already silence-trimmed.** The dataset authors trimmed leading
and trailing silence at -60 dB and tapered segment edges with a 512-point Hamming
window. Applying a second VAD or trim pass shortens clips further and misaligns
them with `start_end_samples`. This pipeline deliberately does not do that.

## Audio characteristics

| Property | Value |
|---|---|
| Native sample rate | 44,100 Hz (mono) |
| Duration range | 15.00 s to just under 30.0 s |
| Mean duration | 22.8 s |
| Trimming | already applied by the dataset authors |

The 29.99 s ceiling is the signature of the duration discretisation the authors
applied, not a hard limit of the format.

### What the Gemma 4 audio front-end needs

| Property | Clotho | Gemma 4 requirement | Action |
|---|---|---|---|
| Sample rate | 44,100 Hz | 16,000 Hz | resample |
| Channels | mono | mono | none |
| Amplitude | PCM 16-bit | float32 in [-1, 1] | convert |
| Duration | 15-30 s | at most 30 s | none; at the limit |

Resampling uses the `scipy` Fourier method, not the default `soxr_hq`. The Gemma
4 audio front-end is trained on Fourier-method resampling, and the high-quality
Sinc variant measurably degrades caption quality.

A 30 s clip costs exactly 750 audio tokens, because one token is 40 ms. That
matches the model's shipped `audio_seq_length` and is why clips sit exactly at the
limit rather than above it.

## Protocol B

The retrieval protocol is the largest reproducibility hazard in this dataset,
so it is stated explicitly and recorded in every result file.

**Protocol B** (the in-split academic convention, arXiv:2211.06687 Table 3): the
gallery is a whole split (1,045 clips) and all five human captions of every clip
in that split become queries. That is 5,225 queries over 1,045 clips.

**Protocol A** (the DCASE challenger convention): a disjoint 1,000-clip gallery
with a single caption per clip.

Scores from the two are **not comparable**. A system can move by a factor of five
purely by choosing the gallery. Every result file carries its protocol string and
split so this cannot happen silently.

The `scripts/run_retrieval_eval.py` output records `protocol` and `split`
alongside the numbers for exactly this reason.

## Loader API

```python
from clotho_retrieval.data.clotho import load_split

split = load_split("data/clotho", "evaluation", require_audio=True)
split.file_names        # every clip id, in file order
split.items             # ClothoItem objects with .file_name and .captions
split.audio_dir         # <root>/evaluation
split.name              # "evaluation"
```

`require_audio=True` is the default for anything that will read waveforms. Pass
`require_audio=False` to inspect captions from a metadata-only download.