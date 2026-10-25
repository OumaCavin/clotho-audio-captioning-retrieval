# Text-to-audio retrieval built on audio captioning with Gemma 4 E2B

How close can a caption-based pipeline get to dedicated audio-text retrieval,
when the captioner is a small generalist vision-language model fine-tuned on a
few thousand audio-caption pairs?

The experiment: Gemma 4 E2B captions every clip in the Clotho v2.1 evaluation
split. Those generated captions become the gallery. A written query is one of the
five human captions of a clip, and the system retrieves that clip from 1,044
distractors. The whole pipeline runs twice, with and without a LoRA adapter, and
the two arms differ in nothing but the weights.

| | |
|---|---|
| Dataset | Clotho v2.1, 1,045 evaluation clips, 5 human captions each |
| Model | `google/gemma-4-E2B-it` (2.3B effective params, audio + vision + text) |
| Query set | 5,225 human captions over a 1,045-clip gallery |
| Conditions | zero-shot vs LoRA fine-tuned on the development split |
| Intervals | percentile cluster bootstrap, resampling **clips**, paired for the contrast |

**Authors:** Cavin Otieno, Gayanukaa

---

## What is here

```
configs/              three run configurations: default, zeroshot, finetune
scripts/              one entry point per stage
src/                  the library: data, captioning, finetuning, retrieval, metrics, analysis
notebooks/            the end-to-end Colab notebook
docs/                 setup, dataset and metrics notes
reports/              the report
tests/                the suite that covers the parts that fail quietly
setup_chui.sh         one-time setup on the KENET CHUI cluster
run_pipeline_chui.sh  the eight stages as a resumable Slurm job
```

| Document | What it covers |
|---|---|
| [`reports/report.md`](reports/report.md) | The report: method, results with confidence intervals, compute cost per stage, failure analysis |
| [`docs/setup.md`](docs/setup.md) | Installing, hardware sizing, the version floors that are requirements, and the silent failure modes |
| [`docs/datasets.md`](docs/datasets.md) | Where Clotho comes from, and the six properties of the released files that break naive loaders |
| [`docs/metrics.md`](docs/metrics.md) | Retrieval and captioning metrics, the resampling unit, and why mAP@10 is not R@10 |
| [`docs/chui.md`](docs/chui.md) | Running the pipeline on the KENET CHUI Slurm cluster: the setup script, the batch job, and the dependency conflict that breaks a plain install |

---

## Running it

### On the KENET CHUI cluster

```bash
git clone https://github.com/OumaCavin/clotho-audio-captioning-retrieval.git
cd clotho-audio-captioning-retrieval
chmod +x setup_chui.sh run_pipeline_chui.sh
./setup_chui.sh          # builds the environment in scratch
sbatch run_pipeline_chui.sh
```

`setup_chui.sh` creates a dedicated conda environment on the scratch
filesystem, installs the dependency stack, and points every cache at
scratch **before the first download**. That ordering is the whole point:
the home directory of a CHUI account has a quota of a few hundred
megabytes, and the CUDA stack is about three gigabytes, so an install
whose caches land at home dies part way through with
`OSError: [Errno 122] Disk quota exceeded`.

When the stack is installed, the script verifies it rather than
assuming it. `pip check` reports three dependency conflicts, and each one
is classified separately with the reason it is harmless; anything else
fails the install. The script also checks that the installed numpy and
pyarrow can be used together, because pyarrow 26 refuses numpy 1 from
inside its compiled module and no package metadata says so. It then
imports the metric stack and checks the exact names it uses, because a
declaration that cannot be satisfied says nothing about whether the code
runs. It imports the Gemma 4 processing module by name as well, because
the processor pulls in `torchvision` at module level and a missing
torchvision otherwise shows up as a processor that will not import,
nineteen seconds into a job whose preflight has already passed.

`run_pipeline_chui.sh` runs the eight stages as a resumable Slurm job. It
asks for the `gpulong` partition, which allows four days; `gpu1` allows
only one, and a job that asks it for two is killed before the fine-tune
finishes. The log prints the wall clock the job was given next to the one
the partition allows, so a clamped request is visible rather than a
surprise. It checks the environment before it allocates a GPU, so a
half-installed environment fails in a second instead of after a 7 GiB
download.

The job does not call `conda activate`. That command is a shell function,
and a batch job has not loaded it, so a job that called it died in its
first second with `conda: command not found` and then with `python:
command not found`. The environment's `bin` directory goes on `PATH`
instead, which is the part of the activation that matters, and it works in
every shell. `chui_env.sh`, which the setup script writes, does the same
for a shell you drive by hand.

If an install does fail on the quota, clear the cache and re-run. The
script is safe to re-run: the conda environment is reused and the stages
that already have an output are skipped.

```bash
rm -rf ~/.cache/pip ~/.conda/pkgs
./setup_chui.sh
```

See [`docs/chui.md`](docs/chui.md) for the full manual, the partition
table and the troubleshooting notes.

The model weights can also be brought to the cluster by hand, when they have
been downloaded somewhere else. The files to upload and the layout they have
to end up in are listed in [`docs/chui.md`](docs/chui.md) under "Bringing the
weights in by hand", and the arrangement is made by

```bash
python scripts/install_model_cache.py --model-id google/gemma-4-E2B-it \
    --source <the folder holding the downloaded files>
```

Give each model a folder of its own: the file names are not unique across
models, and a folder holding the files of two of them cannot say which is
which. The cache root is accepted as a source folder too, in which case the
files are moved into the snapshot rather than left loose where the loader
cannot find them.

Install the upload **before** fetching the rest. `fetch_model.py` skips a
model that is already in the cache, so the ten gigabytes of Gemma are
transferred once rather than twice, and the uploaded folder is read rather
than left sitting there. The setup script does not install an upload: its
ninth step calls `fetch_model.py`, which downloads from the Hub.

```bash
cd ~/clotho_retrieval_workspace
source ~/scratch/clotho_retrieval/chui_env.sh

# 1. lay the cache out around the weights that were uploaded
python scripts/install_model_cache.py \
  --model-id google/gemma-4-E2B-it \
  --source ~/scratch/clotho_retrieval/models/gemma-4-E2B-it \
  --revision 3e22461f65e89153144f8adb70e3b8c2cc9845a7 \
  --cache-dir "$HUGGINGFACE_HUB_CACHE"

# 2. fetch the checkpoints that are still missing
python scripts/fetch_model.py

# 3. check the cache, then submit
python scripts/fetch_model.py --cached
sbatch run_pipeline_chui.sh
```

The full order, and the reason each step comes where it does, is in
[`docs/chui.md`](docs/chui.md) under "The order of the steps".

### Colab

Open `notebooks/clotho_audio_captioning_retrieval.ipynb`, set a GPU runtime, and
run top to bottom. Set `FAST_MODE = True` in the first cell for a roughly
40-minute subset rehearsal before committing GPU hours.

Every stage writes its artefact before the next begins, so a disconnect costs
one stage rather than the whole run.

### Locally

```bash
pip install -e ".[gpu,retrieval,dev]"
pip install "bert-score>=0.3.13" "nltk>=3.8.1"
pip install --no-deps "aac-metrics>=0.5.5" "msclap~=1.3.3"
pip install "pythonwrench>=0.4.3,<0.5.0" "torchmetrics>=0.11.4" \
            "torchlibrosa>=0.1.0,<0.2.0" "scikit-learn>=1.3.1"

python scripts/download_clotho.py
python scripts/run_captioning.py  --config configs/zeroshot.yaml --condition zero_shot
python scripts/run_finetune.py    --config configs/finetune.yaml
python scripts/run_captioning.py  --config configs/finetune.yaml --condition fine_tuned
python scripts/run_retrieval_eval.py --conditions zero_shot fine_tuned --with-clap
python scripts/run_failure_analysis.py --condition zero_shot
python scripts/make_report.py
```

`make_report.py` turns the run into the report: it draws every figure, writes
the numbers each figure was drawn from next to it, fills the report's measured
tables from the same artefacts, and then checks the result. The tables have to
match the artefacts and every panel the report shows has to be on disk, and
either check failing exits non-zero, so a report that does not add up is not
committed by accident. `--check` runs the same two checks without writing
anything.

The script also refuses a rebuild that would take measurements away. It never
invents a number, so it writes `not measured` for whatever it cannot find in
the artefacts, and a report rebuilt from a directory that holds only part of a
run would replace its retrieval intervals, its compute cost and its failure
analysis with cells that report nothing. The report is left alone instead, and
`--force` writes it anyway for the case where the smaller set is what is
wanted.

### Recovering the training curve from a printed log

The trainer prints every record it logs, so a log file holds the whole history
of a run even when the run predates the code that persists the curve. That
history can be recovered from the log without repeating any GPU work:

```bash
python scripts/recover_training_history.py \
    --log ~/scratch/clotho_retrieval/logs/stage_finetune.log \
    --out runs/gemma4-e2b-lora \
    --run-name gemma4-e2b-clotho-lora \
    --gpu-name L40S
```

It writes `training_history.json`, the curve `training_history.png` and the
numbers the picture was drawn from into `data/training_history.json`.

The stage log is not in the repository. The batch script keeps one per stage
under the scratch root, at `${SCRATCH_ROOT}/logs/stage_<stage>.log`, and
truncates it when the stage runs, so the log of the run that produced the
adapter is the only copy of that run and it is gone for good once the
fine-tune stage runs again. Copy it somewhere else before that happens.

`--gpu-name` is the accelerator the run was on. Without it the hours are
recorded and the cost is left out, because a dollar figure priced at a rate
nothing else was priced at is not one the report can stand behind.

The trainer does not log the step, so the step is recovered from the progress
bar printed immediately before each record. Where no bar is available the
scale falls back to the epoch, and then to the ordinal of the record, and the
history says which source it used. The figure labels its horizontal axis to
match, so a curve whose axis counts log events is never labelled "Step".

Do **not** install the `metrics` extra. `aac-metrics` depends on `msclap`,
and `msclap` pins `transformers<5.0.0`, which is below the floor Gemma 4
needs. Installing the extra normally silently downgrades `transformers`
and breaks the model, so the two metric packages are installed with
`--no-deps` and their real runtime dependencies are named by hand. The
`msclap` pin is a metadata restriction only: `msclap` itself uses just
`AutoModel`, `AutoTokenizer` and `GPT2LMHeadModel`, all of which survive
in `transformers` 5.

`torchvision` arrives with the `gpu` extra and needs no separate command.
It is not a modelling dependency, but the Gemma 4 processor imports
`torchvision.transforms.v2` at module level, so `AutoProcessor` cannot
build a processor without it. Every torchvision release pins its torch
exactly, so the two are declared together and the range is the patch line
that pairs with the torch in use.

The `pythonwrench` range is the one place the version cannot simply be
copied from `aac-metrics`. `aac-metrics` 0.6.0 declares
`pythonwrench>=0.3.0,<0.4.0`, and PyPI has since yanked every release in
that range, so the declared range now selects nothing and pip reports
`No matching distribution found`. `0.4.3` is the oldest release that is
still installable, and the ceiling stays below `0.5.0` because
`aac-metrics` was written against the 0.4 line.

After any install, check it:

```bash
python scripts/verify_environment.py
```

`pip check` reports three conflicts afterwards. It classifies each one
separately, accepts the three that are accounted for with the reason each
is harmless, and fails on anything else. It then checks that the installed
numpy and pyarrow can be used together, and imports the metric stack and
checks the names it uses, which is the part that actually settles whether
the deliberately broken declarations matter.

Clotho is open access from Zenodo (record 4783391). No account, no licence
click-through, about 7 GiB.

---

## Three things worth knowing before you read a number

**The protocol decides the score.** Protocol B uses the whole split as the
gallery and all five captions as queries. Protocol A (DCASE) uses a disjoint
1,000-clip gallery. A system can move by a factor of five purely by choosing the
gallery. Every result file records its protocol and split.

**The queries are correlated.** Five captions describe the same clip, so the
5,225 queries are not 5,225 independent draws. Intervals here are a cluster
bootstrap that resamples whole clips; resampling queries individually gives
intervals roughly twice as narrow as the data supports.

**Raw BERTScore is meaningless on Clotho.** It sits between 0.85 and 0.95 for
every model because all captions share vocabulary. Only the rescaled form
separates two systems.

---

## The parts that fail quietly

This setup has several documented failure modes that raise no error. Each is
caught by an assertion rather than left to produce a plausible wrong number:

| Symptom | Cause | Where it is caught |
|---|---|---|
| Captions unrelated to the audio, training loss near 2-3 | `processor.save_pretrained()` strips the feature extractor, so audio tokens are dropped | `verify_processor()` raises at load |
| Generated captions ignore the clip entirely | `SFTTrainer` drops the audio columns | `remove_unused_columns: false`, plus the initial-loss sanity check |
| Corrupted attention during training | `use_cache=False` with gradient checkpointing | set explicitly in the trainer |
| LoRA save unusable | DeepSpeed ZeRO-3 scatters the adapter shards | documented; do not use ZeRO-3 here |
| Gemma 4 will not load after a clean install | `msclap` pins `transformers<5.0.0`, so the `metrics` extra downgrades it below the floor | the metric packages are installed with `--no-deps`; `check_dependency_versions()` raises |
| `No matching distribution found for pythonwrench` during setup | every release in `aac-metrics`' own `>=0.3.0,<0.4.0` range has been yanked from PyPI, so the range selects nothing | the pin is moved to `>=0.4.3,<0.5.0`, the oldest range that still resolves |
| `ModuleNotFoundError: No module named 'torchvision'` when the captioning stage starts | the Gemma 4 processor imports `torchvision.transforms.v2` at module level, so `AutoProcessor` cannot build a processor without it, and transformers reports the failure one level above the cause | the `gpu` extra declares it next to `torch`, the setup script installs it from the same CUDA index, and `check_dependency_versions()` floors it |
| `ValueError: Gemma4AudioModel does not support an attention implementation through torch.nn.functional.scaled_dot_product_attention yet` when the captioning stage starts | the Gemma 4 audio tower implements its chunked local attention by hand and upstream sets `_supports_sdpa = False` on `Gemma4AudioModel`, so asking the whole model for `sdpa` fails while the audio tower is built | the loaders ask for one implementation per submodel: `sdpa` for the text decoder and the vision tower, `eager` for the audio tower |
| `ValueError: Waveform peak is 1.101; expected values in [-1, 1]` when the captioning stage starts | resampling from 44.1 kHz to 16 kHz rings at every discontinuity in the clip, and the ringing pushes the peak past full scale. A 16-bit PCM file cannot exceed 0.99997, so the overshoot is the resampler's, not the recording's | the loader clips the overshoot back into range, which touches only the samples that were pushed out of it, and logs it |
| `ValueError: ... has a peak of 1.368, past the 1.25 that resampling can explain` | this message was wrong. It came from a ceiling on the *resampled* peak, and the released clip it named has a decoded peak of exactly 1.000000. The ringing of many discontinuities in a real recording adds up, so released material reaches 1.368 and a full-scale white signal reaches 1.763 | the ceiling now sits on the decoded file and is keyed on the sample subtype; the resampled waveform is clipped and never raised |
| `ValueError: ... decoded to a peak of ..., but a PCM_16 file cannot exceed full scale` | the file's samples were never divided by their scale factor | a genuine decoding bug, raised on purpose; check the file and the decoder rather than clipping it |
| The setup script reports one conflict while `pip check` printed three | the old check looked for the word `msclap` anywhere in the output, so it accepted every conflict in that family and then named only one | every line is classified separately, each known conflict carries its reason, and an unknown one fails the install |
| `ModuleNotFoundError: No module named 'clotho_retrieval.data'` after a fresh clone | a `.gitignore` pattern with no leading slash matches at any depth, so `data/` excluded `src/clotho_retrieval/data/` | the directory patterns are anchored with `/`, and `tests/test_repository_layout.py` fails if a source module is untracked |
| `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4` | pyarrow 26.0.0 refuses numpy 1.x from inside its compiled module, and the requirement is not in its metadata, so nothing installs it differently | pyarrow is capped below 26.0.0 in the constraints, and the pair is checked by version before the metric stack is imported |
| fp16 overflow on a T4 | narrow range | `bfloat16` on every GPU |
| A path-typed config field behaves like a string | YAML has no path type, so `data.root` arrived as `"data/clotho"` while the dataclass declared `Path`. Every consumer that wrapped it in `Path(...)` hid the mismatch until one call site joined it | the loader coerces every path-typed field, and the round trip is pinned by a test |
| The fine-tune stage trains on an empty dataset and reports no loss | the audio root pointed one level too deep, so every clip was skipped and the trainer fitted nothing | `collate_split` raises `FileNotFoundError` when the resolved audio directory is missing |
| The fine-tune stage dies with `ValueError: Target module Gemma4ClippableLinear(...) is not supported` | the adapter named the projection layers directly. PEFT matches a bare name as a suffix against every module key in the model, so `q_proj` also selected the vision tower's `q_proj`, and Gemma 4 wraps every tower projection in a module PEFT cannot wrap | the adapter leaves `target_modules` unset, so PEFT applies its Gemma 4 aware defaults, and the towers are excluded by name |
| The fine-tune stage dies with `AttributeError: 'AudioCaptionCollator' object has no attribute '_tokenizer'` | the constructor stored the tokenizer as `self.tokenizer` and then read it back as `self._tokenizer`, and the collator had no test at all | the constructor reads the attribute it stores; `tests/test_finetune_collator.py` now covers the constructor, the marker lookup and the masking |
| The fine-tune stage trains, then dies printing the summary | the script asked the outcome for `final_loss`, `wall_clock_s` and `cost_usd`, none of which it has, so the crash came after the training had finished | the summary reads `train_loss` and the outcome's own `cost`; the test uses a real outcome object instead of a stand-in for one |
| The fine-tune stage dies with `TypeError: SFTConfig.__init__() got an unexpected keyword argument 'warmup_ratio'` | transformers deprecated `TrainingArguments.warmup_ratio` across the 5.x line and removed it in 5.15.0. TRL's `SFTConfig` inherits that field, so it went with it, and the floor is `transformers >= 5.5.2` with no upper bound, so a newer release was installed | the repository keeps its own `warmup_ratio` name and translates it to `warmup_steps` at the boundary, and every field is checked against the installed `SFTConfig` before the configuration is built, so a field a release has dropped fails in a second rather than at the end of the stage |
| The fine-tune stage dies with ``TypeError: `train_dataset` must be a `Dataset` or `IterableDataset`, got `AudioCaptionDataset`.`` | TRL 1.10.0 added a blanket type check to `SFTTrainer`, and the floor is `trl >= 1.4.0` with no upper bound, so the cluster installed a release that refuses a plain in-memory list of records. The records cannot go into Arrow instead, because each of the five captions of a clip would carry its own copy of the waveform | the trainer is handed an Arrow table of record indices, and the collator resolves each index back to the record in the in-memory store, so the audio is never copied into Arrow. `tests/test_finetune_dataset_contract.py` fits a real `SFTTrainer` to the dataset the repository builds |
| The fine-tune stage dies with ``ValueError: Expected 'attention_mask' or 'position_ids' in inputs.`` | TRL 1.16 counts the tokens of every batch to report a throughput figure, and refuses a batch that carries neither, so a processor that does not emit a mask stops the run at the first step | the collator guarantees an attention mask on every batch, and refuses to guess one when the padding token and the end-of-sequence token are the same id, because that mask would hide real tokens |
| Scores look plausible, gallery is wrong | Protocol A numbers quoted as Protocol B | protocol string recorded in every result file |

---

## Tests

```bash
python -m pytest tests/ -q
python -m ruff check src tests scripts
python -m mypy src scripts
```

No GPU and no dataset required. The suite covers the parts that fail without
raising: the Clotho parsers against the quirks of the real files, audio
resampling, rank tie-breaking, the cluster bootstrap, the failure categories and
the figure renderers.

The type check is a gate for the same reason the suite is. It had already
reported the collator's missing attribute, on the exact line, before the
cluster job that died on it was submitted. See `CONTRIBUTING.md`.

Two of the files are about the repository rather than the pipeline, and both
exist because something failed quietly:

| File | What it pins |
|---|---|
| `tests/test_repository_layout.py` | every source module is tracked by git, no directory pattern is unanchored, and the committed tree imports |
| `tests/test_environment_verification.py` | the three known dependency conflicts are the only ones accepted, each carries a reason, and the metric stack's names are checked |

---

## Status

The code, protocol and analysis are complete. The measured tables in the report
are marked *pending GPU run*, because the development environment had no
accelerator. Published reference figures are given alongside them so the scale is
not in doubt. No number is estimated or filled in by hand.

## License

MIT. See [LICENSE](LICENSE).