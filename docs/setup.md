# Setup

Two ways to run this: a Colab GPU runtime (the notebook does everything for
you), or a local environment. On the KENET CHUI cluster there is a third route,
described in [`chui.md`](chui.md), with a `setup_chui.sh` that builds the
environment in scratch and a Slurm script that runs the pipeline.

## Colab

Open `notebooks/clotho_audio_captioning_retrieval.ipynb` and set the runtime to a
GPU accelerator (`Runtime > Change runtime type > T4` at minimum). The notebook
installs dependencies, mounts Google Drive, clones the repository and runs the
pipeline in order.

Set `FAST_MODE = True` in the first code cell for a roughly 40-minute subset
rehearsal. Set it to `False` for the real run, which is a multi-hour job. The
report is written from the full run.

Everything is written under Google Drive so a disconnect costs one stage rather
than the whole run. If Drive is unavailable the notebook falls back to the local
Colab filesystem, which still works within a single session.

## Local

```bash
git clone https://github.com/OumaCavin/clotho-audio-captioning-retrieval.git
cd clotho-audio-captioning-retrieval
python -m venv .venv && source .venv/bin/activate
pip install -e ".[gpu,retrieval,dev]"
pip install "bert-score>=0.3.13" "nltk>=3.8.1"
pip install --no-deps "aac-metrics>=0.5.5" "msclap~=1.3.3"
pip install "pythonwrench>=0.4.3,<0.5.0" "torchmetrics>=0.11.4" \
            "torchlibrosa>=0.1.0,<0.2.0" "scikit-learn>=1.3.1"
```

The extras are split so the CPU-only parts stay installable without a GPU
toolchain: metrics, retrieval scoring, statistics and plots have no GPU
dependency, and the test suite runs without one.

### The `metrics` extra is installed by hand, on purpose

`pip install -e ".[gpu,retrieval,metrics,dev]"` does not work, and the
failure is silent. The `metrics` extra pulls in `aac-metrics`, which
depends on `msclap`, and `msclap` declares `transformers<5.0.0`. The
resolver honours that pin and downgrades `transformers` below the
`5.5.2` floor that Gemma 4 requires, so the install succeeds and the
model then fails to load. The two metric packages are therefore installed
with `--no-deps`, and their genuine runtime dependencies are named
explicitly on the last line.

The pin is a metadata restriction only. `msclap` itself imports just
`AutoModel`, `AutoTokenizer` and `GPT2LMHeadModel`, all of which are
present in `transformers` 5, so the code runs; only the declared
dependency is out of date. `pip check` reports that one conflict
afterwards, and it is expected.

### The `pythonwrench` range is not the one `aac-metrics` declares

This is the second conflict in the same dependency chain, and unlike the
`msclap` one it is not silence: it stops the install.

`aac-metrics` 0.6.0 declares `pythonwrench>=0.3.0,<0.4.0`. PyPI has since
**yanked every release in that range** (0.1.0 through 0.4.2, all with
the reason "Python max version was not specified"). A yanked release is
still downloadable by URL, but pip refuses to select it, so the
declared range now matches nothing and the install fails with:

```
ERROR: Ignored the following yanked versions: 0.1.0, 0.2.0, 0.3.0, 0.4.0, 0.4.1, 0.4.2
ERROR: Could not find a version that satisfies the requirement pythonwrench<0.4.0,>=0.3.0
ERROR: No matching distribution found for pythonwrench<0.4.0,>=0.3.0
```

So the range is widened by hand to `>=0.4.3,<0.5.0`. `0.4.3` is the
oldest release that is still installable, and the ceiling stays below
`0.5.0` because `aac-metrics` was written against the 0.4 line and this
project needs nothing newer. Every installable release from `0.4.3`
onwards provides all seven top-level names that `aac-metrics` uses
(`str_to_bool`, `str_to_optional_str`, `setup_logging_verbose`,
`flat_list_of_list`, `unflat_list_of_list`, `warn_once`,
`isinstance_generic`) plus `pythonwrench.semver.Version`, so the floor
is a yank boundary rather than an API boundary.

When a pin of this kind breaks again, check what the range resolves to
before changing anything:

```bash
python -m pip index versions pythonwrench
```

`setup_chui.sh` does exactly the above, in the same order.

### The version floors are requirements, not suggestions

```
transformers >= 5.5.2
peft         >= 0.19.0
trl          >= 1.4.0
```

| Floor | What installing below it actually breaks |
|---|---|
| `transformers >= 5.5.2` | No Gemma 4 support. Also fixes the `use_cache=False` KV-cache corruption bug and a spurious `mm_token_type_ids` requirement during training. |
| `peft >= 0.19.0` | Older releases raise on `Gemma4ClippableLinear` and lack the Gemma 4 aware default target modules. |
| `trl >= 1.4.0` | Chunked cross-entropy, which matters given E2B's large per-layer embedding tables. |

`check_dependency_versions()` raises at the start of a run if any of these is
unsatisfied, because a version that is merely "recent" is not sufficient for
correct fine-tuning.

## Hardware

| Stage | Minimum | Comfortable |
|---|---|---|
| Inference (captioning) | T4, 16 GB | A100, 40 GB |
| LoRA fine-tuning | T4, 16 GB | A100, 40 GB |
| Retrieval and metrics | CPU is fine | - |

E2B stores 5.1B parameters on disk despite the "2B effective" label, because
each of the 35 decoder layers carries its own embedding lookup tables. Sizing
hardware from the 2B figure understates the footprint substantially; Google
reports about 11.4 GB for bf16 inference including roughly 20% overhead.

`bfloat16` is used on every GPU. `fp16` has too narrow a range and overflows on a
T4 during fine-tuning.

## Verifying the install

```bash
python -c "from clotho_retrieval.constants import MIN_TRANSFORMERS_VERSION; print(MIN_TRANSFORMERS_VERSION)"
python scripts/download_clotho.py --metadata-only --splits evaluation
python -m pytest tests/ -q
```

The test suite needs no GPU and no dataset: it exercises the Clotho parsers
against the quirks of the real files, audio resampling, rank tie-breaking, the
cluster bootstrap, the failure categories and the figure renderers. A green suite
means the parts that fail quietly are covered; it does not mean the model
downloads.

## Common failures

| Symptom | Cause | Fix |
|---|---|---|
| Captions unrelated to the audio, training loss near 2-3 | `processor.save_pretrained()` strips the feature extractor, so audio tokens are dropped | `verify_processor()` raises at load; do not reload a saved processor |
| Generated captions ignore the clip entirely | `SFTTrainer` drops the audio columns | `remove_unused_columns: false` plus the initial-loss sanity check |
| Corrupted attention during training | `use_cache=False` with gradient checkpointing | leave `use_cache` at `True` |
| PEFT raises on `Gemma4ClippableLinear` | trying to tune the audio encoder | `tune_audio_encoder: false`; leave `target_modules` unset |
| LoRA save is unusable after training | DeepSpeed ZeRO-3 scatters the adapter shards | do not use ZeRO-3 here |
| Scores look plausible but the gallery is wrong | Protocol A numbers quoted as Protocol B | the protocol string is recorded in every result file |

The last one produces no error at all. It is the reason every result file carries
its protocol and split.