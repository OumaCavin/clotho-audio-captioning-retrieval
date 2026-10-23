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
dependency is out of date.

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

### `pip check` reports three conflicts, and all three are accounted for

With the install past, `pip check` reports three lines. They are not three
variants of the same problem, and treating them as one is what made the
setup script's own check wrong for months: it looked for the word
`msclap` anywhere in the output, so it accepted the `librosa` and
`pythonwrench` lines as well, and then announced that the only reported
conflict was the deliberate `msclap` pin. The reader was shown three
conflicts and told there were none.

| Reported | What it actually is |
|---|---|
| `msclap` wants `transformers<5.0.0` | deliberate, and harmless: the three names `msclap` uses are all present in transformers 5 |
| `msclap` wants `librosa<0.11.0` | stale metadata: msclap 1.3.4 never imports `librosa`, its audio path uses `torchlibrosa` |
| `aac-metrics` wants `pythonwrench<0.4.0` | the range above, which PyPI has emptied, so the declaration selects nothing |

None of that can be settled from the metadata, because the metadata is
exactly what is in dispute. Only an import settles it, which is why
`scripts/verify_environment.py` exists. It classifies every line
`pip check` prints, accepts those three with the reason each one is
harmless, and fails on any line that is not on the list. It then imports
the metric stack and checks, by name, the exact symbols the metric stage
uses: the seven `pythonwrench` names and `pythonwrench.semver.Version`
that `aac-metrics` calls, the three `transformers` names that `msclap`
calls, and `msclap.CLAP` itself, which `aac-metrics` imports at module
level. A new release of either package that drops one of those names
fails the check instead of failing later, in the middle of a metric run.

```bash
python scripts/verify_environment.py
```

The script prints the resolved version of every distribution that
matters, so the report says which versions pip actually chose rather
than leaving the reader to ask. `--skip-imports` restricts it to the
classification alone.

### pyarrow 26 cannot be imported under numpy 1

The install keeps `numpy` on the 1.x line and caps `pyarrow` below
`26.0.0`. The reason is not obvious, and it is the one dependency problem
in this project that no tool reports.

pyarrow 26.0.0 added a check to `pyarrow/lib.pyx`:

```python
# fmt: off
# Initialize NumPy C API only if numpy was able to be imported
if np is not None:
    if int(np.__version__.partition('.')[0]) < 2:
        raise ImportError(
            f"pyarrow requires NumPy 2.0 or newer, found {np.__version__}"
        )
    arrow_init_numpy()
# fmt: on
```

The requirement lives in the compiled module, not in the package metadata.
pyarrow from 18.1.0 onwards declares no numpy requirement at all, so pip
installs the pair without a word, `pip check` says nothing about it, and
the failure appears only when something imports pyarrow:

```
ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4
```

pyarrow 25.0.1 is the newest release that imports under numpy 1.x, and it
satisfies the `pyarrow>=24.0.0` that `datasets` 5.1.0 asks for, so the
cap costs nothing.

numpy stays on the 1.x line because every package in the stack accepts it.
`datasets`, `transformers`, `sentence-transformers`, `scikit-learn`,
`librosa`, `numba`, `pandas` and `scipy` all declare support for numpy 1,
and `msclap` declares `numpy<2.0.0` outright. Moving the whole scientific
stack to numpy 2 would change the numbers the scores come from, to fix a
problem that one transitive package can be capped out of.

`scripts/verify_environment.py` checks the pair by version, so the
combination is reported with its cause instead of surfacing as an
`ImportError` from the middle of a metric run.

### The Gemma 4 processor imports `torchvision`

`torchvision` is not a modelling dependency of this project, but the Gemma 4
processor imports it at module level:

```python
from torchvision.transforms.v2 import functional as tvF
```

The import is unconditional, so `AutoProcessor.from_pretrained` cannot
resolve `Gemma4Processor` without it, and the captioning stage dies in its
first seconds. `transformers` reports the failure one level above the cause:

```
ModuleNotFoundError: No module named 'torchvision'
...
Could not import module 'Gemma4Processor'. Are this object's requirements defined correctly?
```

The error names the processor rather than the package, and it arrives inside a
job that has already passed its preflight, so it reads as a broken model
rather than as a missing dependency.

Every `torchvision` release pins its `torch` exactly, so the two are
installed together: `torchvision 0.22.1` is the release that pairs with
`torch 2.7.1`. The `gpu` extra declares the pair, `setup_chui.sh` installs
both from the same CUDA index, `scripts/verify_environment.py` imports the
Gemma 4 processor by name, and `check_dependency_versions()` reports a
missing `torchvision` before the model is loaded rather than during it.

### Gemma 4's three parts do not all support the same attention

Gemma 4 is not one attention implementation, it is three of them. The text
decoder and the vision tower support `sdpa`. The audio tower does not, and
upstream says so by setting `_supports_sdpa = False` on `Gemma4AudioModel`,
with the comment that the chunked local attention is only implemented in
eager.

Asking the whole model for `sdpa` therefore fails while the audio tower is
being built, before a single weight is loaded:

```
ValueError: Gemma4AudioModel does not support an attention implementation through
torch.nn.functional.scaled_dot_product_attention yet.
```

The error names the architecture rather than the configuration that caused it,
so it reads as a broken checkpoint rather than as a setting. The loaders ask
for one implementation per submodel instead: `sdpa` for the text decoder and
the vision tower, `eager` for the audio tower.

`attn_implementation` in the configuration file sets the implementation for the
parts that support more than one. The audio tower ignores it, because it
supports nothing else.

### The audio contract includes the amplitude range, and resampling breaks it

The Gemma 4 front-end expects 16 kHz mono float32 in [-1, 1]. Clotho is
released as 16-bit PCM at 44.1 kHz, so every clip is resampled on the way in,
and resampling does not preserve the amplitude range of its input.

A resampler reconstructs a *bandlimited* signal, and the reconstruction of a
signal with a discontinuity rings. That ringing is proportional to the size of
the jump rather than to the peak of the clip, and a recording contains many
jumps, so their ringing adds up. The released clip `driveaway.wav` has a
decoded peak of exactly 1.000000 and comes out of the 44.1 kHz to 16 kHz
conversion at 1.368; a full-scale white signal reaches 1.763.

The file is never responsible for a peak above 1.0 that appears after
resampling. A 16-bit PCM sample is an integer in [-32768, 32767] and
`soundfile` divides it by 32768, so the largest value any 16-bit file can
decode to is 0.99997.

Changing the resampler does not avoid it either. `scipy`, `fft`, `soxr_hq`,
`soxr_vhq` and `polyphase` all overshoot, and `soxr` overshoots slightly more
than `scipy`.

`load_audio()` therefore brings the waveform back into range before handing
it over. It **clips** rather than rescales: a clip touches only the samples
that the ringing pushed out of range and leaves the level of the recording
alone, whereas a rescale would multiply the whole waveform. Each clip is
logged when this happens, and `summarize_split_audio()` reports how many
reached full scale, so an audit of a run can see it.

**Nothing is raised for a resampled peak.** A resampled peak is the
resampler's doing and says nothing about the file it came from, and no
ceiling on it can work: the released material produces peaks up to 1.368 and
a synthetic full-scale signal reaches 1.763, so the two ranges overlap.

The ceiling is on the **decoded file**, checked before the resampler touches
it, and it is keyed on the file's sample subtype rather than on a guessed
number. A file with an integer subtype (`PCM_16` and the rest) is scaled
into [-1, 1] by `soundfile`, so a peak above 1.0 in one of them means the
samples were never scaled, and that is raised. A floating-point file has no
such guarantee: a recording mastered above full scale is clipped, and a peak
at or above `AUDIO_DECODE_CEILING = 2.0` means the samples were never divided
by 32768, which is raised. Both are genuine decoding bugs, and clipping them
would hide the fault.

`scripts/audit_audio_range.py` measures the range of whatever audio is on
disk, so the numbers behind these rules can be re-checked rather than
assumed:

```bash
python scripts/audit_audio_range.py --root data/clotho --split evaluation
```

### The version floors are requirements, not suggestions

```
transformers >= 5.5.2
peft         >= 0.19.0
trl          >= 1.4.0
torchvision  >= 0.22.1
```

| Floor | What installing below it actually breaks |
|---|---|
| `transformers >= 5.5.2` | No Gemma 4 support. Also fixes the `use_cache=False` KV-cache corruption bug and a spurious `mm_token_type_ids` requirement during training. |
| `peft >= 0.19.0` | Older releases raise on `Gemma4ClippableLinear` and lack the Gemma 4 aware default target modules. |
| `trl >= 1.4.0` | Chunked cross-entropy, which matters given E2B's large per-layer embedding tables. |
| `torchvision >= 0.22.1` | The Gemma 4 processor imports `torchvision.transforms.v2` at module level, so no processor can be built at all. |

`check_dependency_versions()` raises at the start of a run if any of these is
unsatisfied, because a version that is merely "recent" is not sufficient for
correct fine-tuning.

### The floors are floors, not pins

Nothing in the repository caps a version from above. `transformers>=5.5.2`
means "5.5.2 or newer", not "5.5.2, and stop there", and the cluster is
expected to install whatever release is current. That is a deliberate choice:
a cap would freeze the environment at a version chosen for the sake of one
field, and would then have to be raised every time a release removed
something else.

The cost of that choice is that a release can remove a field the repository
uses. Transformers did exactly that with `TrainingArguments.warmup_ratio`,
which it deprecated across the 5.x line and removed in 5.15.0, and the
fine-tune stage died on the cluster with `unexpected keyword argument
'warmup_ratio'`.

Two things keep that from happening again. The repository's own
configuration keeps the name that says what the setting is, and translates it
to the library's name at the boundary, so the YAML files do not have to
change when a library does. And the training configuration is checked against
the installed `trl.SFTConfig` before it is built, so a field that a release
has dropped fails in the first second with a message that names the field,
the library and the installed version.

The same choice has since cost a job for the same reason. TRL 1.10.0 added a
type check to `SFTTrainer` that refuses anything which is not a
`datasets.Dataset` or a `datasets.IterableDataset`, and the cluster installed
a release with that check:

```
TypeError: `train_dataset` must be a `Dataset` or `IterableDataset`, got `AudioCaptionDataset`.
```

The repository's records are an in-memory list, because each of the five
captions of a clip carries its own reference to the waveform and Arrow would
copy it every time: the development split is about 5.6 GB of audio once, and
roughly 28 GB if every caption carries its own copy. The trainer is therefore
handed an Arrow table of record indices, and the collator resolves each index
back to the record in the in-memory store. The records stay out of Arrow and
the trainer gets the type it asks for.

A release can also add a requirement rather than remove a field. TRL 1.16
counts the tokens of every batch to report a throughput figure, and refuses a
batch that carries neither an attention mask nor position ids:

```
ValueError: Expected 'attention_mask' or 'position_ids' in inputs.
```

The collator now guarantees an attention mask on every batch. It builds one
from the padding id when the processor does not supply it, and refuses to
guess when the padding token and the end-of-sequence token are the same id,
because such a mask would hide real end-of-sequence tokens.

Both are covered by `tests/test_finetune_dataset_contract.py`, which fits a
real `SFTTrainer` to the dataset the repository builds and runs an epoch on
it. A test that used a stand-in for the trainer could not have caught either.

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
python scripts/verify_environment.py
python -c "from clotho_retrieval.constants import MIN_TRANSFORMERS_VERSION; print(MIN_TRANSFORMERS_VERSION)"
python scripts/download_clotho.py --metadata-only --splits evaluation
python -m pytest tests/ -q
python -m mypy src scripts
```

The first command is the one that matters most after an install. It
classifies the `pip check` conflicts, fails on any that is not one of the
three accounted for, checks that the installed numpy and pyarrow can be
used together, and then imports the metric stack and checks the names it
uses. Everything after it checks a different thing: the second is the
version floor, the third is that the released CSVs parse, the fourth is the
suite and the fifth is the type check.

The test suite needs no GPU and no dataset: it exercises the Clotho parsers
against the quirks of the real files, audio resampling, rank tie-breaking, the
cluster bootstrap, the failure categories and the figure renderers. A green suite
means the parts that fail quietly are covered; it does not mean the model
downloads.

The type check earns its place. It had already reported the collator's
missing attribute, on the exact line, before the cluster job that died on
that attribute was submitted, and it had reported the three attributes the
fine-tune summary asked for and the outcome object did not have. Both were
dismissed as pre-existing noise, because the check was not one of the
gates. It is one now.

## Common failures

| Symptom | Cause | Fix |
|---|---|---|
| Captions unrelated to the audio, training loss near 2-3 | `processor.save_pretrained()` strips the feature extractor, so audio tokens are dropped | `verify_processor()` raises at load; do not reload a saved processor |
| Generated captions ignore the clip entirely | `SFTTrainer` drops the audio columns | `remove_unused_columns: false` plus the initial-loss sanity check |
| Corrupted attention during training | `use_cache=False` with gradient checkpointing | leave `use_cache` at `True` |
| PEFT raises on `Gemma4ClippableLinear` | the adapter named the projection layers directly, and PEFT matches a bare name as a suffix against every module key, so `q_proj` also reached the vision tower | the adapter leaves `target_modules` unset, which lets PEFT apply its Gemma 4 aware defaults, and the towers are excluded by name |
| `ValueError: Setting tune_audio_encoder is not supported` | Gemma 4 wraps every tower projection in `Gemma4ClippableLinear`, an `nn.Module` wrapper that PEFT cannot wrap | the towers stay frozen; leave `tune_audio_encoder` and `tune_vision_encoder` false |
| LoRA save is unusable after training | DeepSpeed ZeRO-3 scatters the adapter shards | do not use ZeRO-3 here |
| `ValueError: Waveform peak is 1.101; expected values in [-1, 1]` when the captioning stage starts | resampling rings at every discontinuity and pushes the peak past full scale; a 16-bit file cannot exceed 0.99997, so the overshoot is the resampler's | `load_audio()` clips it back into range and logs it |
| `ValueError: ... has a peak of 1.368, past the 1.25 that resampling can explain` | this message was wrong. It came from a ceiling on the *resampled* peak, and the released clip it named has a decoded peak of exactly 1.000000 | the ceiling now sits on the decoded file and is keyed on the sample subtype; the resampled waveform is clipped and never raised |
| `ValueError: ... decoded to a peak of ..., but a PCM_16 file cannot exceed full scale` | the file's samples were never divided by their scale factor | a genuine decoding bug, raised on purpose; check the file and the decoder rather than clipping it |
| `TypeError: unsupported operand type(s) for /: 'str' and 'str'` when the fine-tune stage starts | YAML has no path type, so a path-typed config field arrived as a string and the trainer joined it with `/` | the loader coerces every path-typed field, so `data.root` is loaded as a `Path` |
| The fine-tune stage ends at once, with no loss and no steps | the audio root pointed at a directory that does not exist, so every clip was skipped and the trainer fitted an empty dataset | `collate_split` raises `FileNotFoundError` rather than building a dataset with nothing in it |
| `AttributeError: 'AudioCaptionCollator' object has no attribute '_tokenizer'` when the fine-tune stage starts | the constructor stored the tokenizer as `self.tokenizer` and then read it back as `self._tokenizer`, and the collator had no test at all | the constructor reads the attribute it stores, and `tests/test_finetune_collator.py` covers the constructor, the marker lookup and the masking |
| `AttributeError: 'TrainingOutcome' object has no attribute 'final_loss'` after the fine-tune has trained | the summary asked the outcome for `final_loss`, `wall_clock_s` and `cost_usd`, none of which it has, so the crash landed after the training had finished and the adapter was already written | the summary reads `train_loss` and the outcome's own `cost`; the test uses a real outcome object, because a stand-in only knows the names its author thought of |
| `TypeError: SFTConfig.__init__() got an unexpected keyword argument 'warmup_ratio'` when the fine-tune stage starts | transformers deprecated `TrainingArguments.warmup_ratio` across the 5.x line and removed it in 5.15.0. TRL's `SFTConfig` inherits every `TrainingArguments` field, so it went with it, and the floor has no upper bound | the repository keeps `warmup_ratio` in its own configuration and translates it to `warmup_steps` at the boundary; every field is checked against the installed `SFTConfig` before the configuration is built, so a field a release has dropped fails in a second rather than at the end of the stage |
| ``TypeError: `train_dataset` must be a `Dataset` or `IterableDataset`, got `AudioCaptionDataset`.`` when the fine-tune stage starts | TRL 1.10.0 added a blanket type check to `SFTTrainer`, and the floor is `trl >= 1.4.0` with no upper bound, so the cluster installed a release that refuses a plain in-memory list of records | the trainer is handed an Arrow table of record indices and the collator resolves each index back to the record in the in-memory store, so the audio is never copied into Arrow once per caption |
| ``ValueError: Expected 'attention_mask' or 'position_ids' in inputs.`` when the fine-tune stage starts | TRL 1.16 counts the tokens of every batch to report a throughput figure and refuses a batch that carries neither an attention mask nor position ids | the collator guarantees an attention mask on every batch, and refuses to guess one when the padding token and the end-of-sequence token are the same id, because that mask would hide real tokens |
| Scores look plausible but the gallery is wrong | Protocol A numbers quoted as Protocol B | the protocol string is recorded in every result file |

The last one produces no error at all. It is the reason every result file carries
its protocol and split.