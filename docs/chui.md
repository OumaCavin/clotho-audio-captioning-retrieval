# Running on the KENET CHUI cluster

CHUI is the Slurm cluster at `https://hpc.kenet.or.ke`, reached as
`controller-icolo.kenet.or.ke`. This page is the operating manual for running
this project there. `setup_chui.sh` builds the environment and
`run_pipeline_chui.sh` runs the pipeline.

## The cluster in one paragraph

Each node has 96 cores, 355 GB of RAM and two NVIDIA L40S cards with 48 GB
each. The partitions, with the wall clock each one allows:

| Partition | Wall clock | Use |
|---|---|---|
| `test` | 1 hour | smoke tests |
| `debug` | 30 minutes | debugging |
| `gpu1` | 1 day | short GPU jobs |
| `normal` | 1 day | the default |
| `gpulong` | 4 days | the pipeline |
| `cpulong` | 8 days | long CPU jobs |

The cluster asks that **nothing large is stored in the home directory**: the
home directory holds the git checkout, and the scratch filesystem holds the
dataset, the model weights, the conda environment, the logs and the results.
`setup_chui.sh` enforces that by putting symlinks in the checkout and
pointing every cache into scratch.

That request is not advisory. The home directory of an account has a quota
of a few hundred megabytes, and the CUDA stack alone is about three
gigabytes. Any tool that downloads something by default puts it at home
unless it is told otherwise, so the redirections have to be in place
*before* the first download and not after it. See
[Disk space and the home quota](#disk-space-and-the-home-quota).

The login node has no GPU driver. Anything that needs a GPU has to go
through `srun` or a batch job, and that includes checking the install.

## Quick start

```bash
# on the login node
git clone https://github.com/OumaCavin/clotho-audio-captioning-retrieval.git
cd clotho-audio-captioning-retrieval
chmod +x setup_chui.sh run_pipeline_chui.sh
./setup_chui.sh

# submit the pipeline
sbatch run_pipeline_chui.sh

# watch it
squeue -u $USER
tail -f ~/scratch/clotho_retrieval/logs/pipeline_<jobid>.out
```

The `.out` file is the summary log, and it carries the traceback of a failed
stage, so one paste is enough to diagnose a failure. Each stage also keeps
its own log under `~/scratch/clotho_retrieval/logs/stage_<name>.log`.

`setup_chui.sh` takes a few minutes. It creates the conda environment, which
is the slow part, and it fetches the 7 GiB dataset and the model weights **on
the login node**, where the route out to the internet is. The batch job then
runs the eight stages and finds the audio and the weights already in place.
See [The dataset and the route out](#the-dataset-and-the-route-out) and
[The model weights and the route out](#the-model-weights-and-the-route-out).

If the environment is already built, or if the weights were downloaded
elsewhere and uploaded to the cluster, the setup script is not the way in.
The order of the steps in that case is in
[The order of the steps](#the-order-of-the-steps).

## What the setup script does

| Step | What it does |
|---|---|
| 0 | Points every cache at scratch, before anything is downloaded |
| 1 | Checks that Slurm is present, lists the partitions and reports the free space of each filesystem |
| 2 | Creates the scratch directory tree |
| 3 | Finds the repository and links `data`, `results`, `runs`, `figures` and `logs` into scratch |
| 4 | Creates the `clotho_retrieval` conda environment under scratch with Python 3.12 |
| 5 | Installs the dependency stack, caps pyarrow below the release that refuses numpy 1, classifies the dependency conflicts, proves the metric stack imports and proves the Gemma 4 processor can be built |
| 6 | Finds a Java runtime the metric library accepts, installs one if the node has none, and fetches the PTB tokenizer, the METEOR jar and the SPICE parser |
| 7 | Writes `chui_env.sh`, which redirects every cache into scratch, puts the environment's `bin` directory on `PATH` and carries the proxy settings of the login node and the Java runtime |
| 8 | Verifies the install on a compute node through `srun` |
| 9 | Fetches the Clotho v2.1 dataset, about 7 GiB, on the node the script runs on, and checks that the captions parse |
| 10 | Fetches the model weights, about 14 GB, from the Hub on the node the script runs on; it does not install an upload |
| 11 | Runs the test suite and the linter, then prints the usage banner |

Useful flags:

```bash
./setup_chui.sh --recreate       # rebuild the conda environment from scratch
./setup_chui.sh --no-audio       # fetch only the metadata, leave the 7 GiB of audio
./setup_chui.sh --no-weights     # leave the model weights, they are fetched by hand
./setup_chui.sh --skip-gpu-check # skip the compute-node verification
./setup_chui.sh --no-tests       # skip the test suite
```

`--with-data` is still accepted and means the same as the default, which is to
fetch the audio. `--no-audio` is the opposite. `--with-weights` and
`--no-weights` do the same for the model weights.

Every path is overridable, so the script is not tied to one account layout:

```bash
SCRATCH_ROOT=/scratch/lustre/users/$USER/clotho \
CONDA_ENV_NAME=my_env \
VERIFY_PARTITION=gpulong \
./setup_chui.sh
```

## The layout on disk

```
~/clotho-audio-captioning-retrieval/     the checkout, a few hundred kB
  data ->   ~/scratch/clotho_retrieval/data
  results -> ~/scratch/clotho_retrieval/results
  runs ->    ~/scratch/clotho_retrieval/runs
  figures -> ~/scratch/clotho_retrieval/figures
  logs ->    ~/scratch/clotho_retrieval/logs

~/scratch/clotho_retrieval/
  conda_local/envs/clotho_retrieval/    the conda environment
  conda_local/pkgs/                     the conda package cache
  data/clotho/                          Clotho v2.1, about 7 GiB
  results/zeroshot/                     the zero-shot captions and metrics
  results/zeroshot/checkpoints/         the captions of a zero-shot run in progress
  results/finetuned/                    the fine-tuned captions and metrics
  results/finetuned/checkpoints/        the captions of a fine-tuned run in progress
  results/retrieval_summary.json        the numbers the report quotes
  runs/gemma4-e2b-lora/                 the LoRA adapter and the training outcome
  figures/                              the scratch figures, the default output of make_figures.py
  logs/                                 the Slurm logs
  logs/stage_<name>.log                 the output of one stage, kept on its own
  cache/                                Hugging Face, torch, matplotlib, CoreNLP
  tmp/                                  TMPDIR
  chui_env.sh                           the environment file
```

The configs use relative paths on purpose, so the same checkout runs on
Colab, on a laptop and on the cluster. The symlinks are what move those
relative paths onto scratch. Every one of them is already listed in
`.gitignore`, so the working tree stays clean.

## Disk space and the home quota

The home directory of a CHUI account is small, and the failure it produces
is a slow one. The install of the CUDA stack pulls about three gigabytes of
wheels, and pip writes every one of them into its cache before unpacking it.
If that cache is at home, the install fills the home quota part way through
the download of the last wheel and stops with

```
ERROR: Could not install packages due to an OSError: [Errno 122] Disk quota exceeded
```

which reads like a broken mirror and is not one. Everything that was
downloaded before that point is still at home, taking up the space that was
left, so a second attempt fails sooner.

Three things prevent it, and all three have to be in place *before* the
first download:

| What | Where it goes |
|---|---|
| the pip wheel cache | `PIP_CACHE_DIR` -> `~/scratch/clotho_retrieval/cache/pip` |
| the conda package cache | `CONDA_PKGS_DIRS` -> `~/scratch/clotho_retrieval/conda_local/pkgs` |
| the temporary download directory | `TMPDIR` -> `~/scratch/clotho_retrieval/tmp` |

`setup_chui.sh` exports all three in its step 0, and it also passes
`--no-cache-dir` to every pip call, so the wheels are unpacked and then
discarded instead of being kept a second time. That saves about three
gigabytes of scratch as well, at the cost of re-downloading the wheels if
the install is repeated.

The script prints the free space of the home filesystem and of scratch
before the install and again after it, removes a stale pip or conda cache
left at home by an earlier run, and if an install still fails it says which
filesystem to look at.

Roughly what the whole run needs on scratch:

| Item | Size |
|---|---|
| the conda environment | 5 GB |
| the model weights | about 14 GB |
| the Clotho audio | 7 GB |
| the captions, the metrics and the figures | under 1 GB |

To check it by hand:

```bash
df -h ~ ~/scratch
du -sh ~/scratch/clotho_retrieval/*
```

To recover from a quota failure without re-running everything:

```bash
rm -rf ~/.cache/pip ~/.conda/pkgs
./setup_chui.sh
```

The setup script is safe to re-run. The conda environment is reused, and the
stages of the pipeline that already have an output are skipped.

## The dataset and the route out

The compute nodes of this cluster have no route out to the internet. The login
node does. A batch job that tried to download the Clotho audio died four
seconds into its first stage with

```
socket.gaierror: [Errno -2] Name or service not known
urllib3.exceptions.NameResolutionError: HTTPSConnection(host='zenodo.org', port=443):
    Failed to resolve 'zenodo.org'
```

which names neither the node that failed nor the node that would have worked.
The traceback underneath it is forty lines long, so the one part that matters
is buried.

The dataset is therefore fetched on the login node, by `setup_chui.sh`, and the
job finds it in place. The transfer resumes, so a partial download is not
lost, and the job skips the download once the audio is there.

### The probe

`scripts/download_clotho.py --check-only` asks whether Zenodo can be reached
from the node it runs on, and it answers with the reason rather than with a
yes or a no:

```bash
python scripts/download_clotho.py --check-only
# the name zenodo.org could not be resolved (-2, Name or service not known)
```

It resolves the name separately from the connection, because the two have
different causes and different remedies. A name that does not resolve means
the node has no DNS at all. A name that resolves and a connection that is
refused means the node resolves but has no route out. Any HTTP status below
500 counts as reachable, because a server that dislikes the method has still
answered, and the network path is what the probe is about.

The exit status is **3**, which is distinct from 1 on purpose: a wrapper can
tell "the network is the problem" from "the download ran and something else
went wrong".

### What the job does when it cannot reach Zenodo

The `dataset` stage probes first and fails with an instruction rather than a
traceback:

```
[pipeline] ERROR: dataset: Zenodo cannot be reached from node hpc-icolo-12.
[pipeline] ERROR: dataset: the login node has the route out, so fetch the dataset there:
[pipeline] ERROR: dataset:   cd /home/couma/clotho_retrieval_workspace
[pipeline] ERROR: dataset:   source /home/couma/scratch/clotho_retrieval/chui_env.sh
[pipeline] ERROR: dataset:   python scripts/download_clotho.py --root /home/couma/scratch/clotho_retrieval/data/clotho
```

The stage checks all three splits before it decides to download anything. The
fine-tune trains on the development split and evaluates on the validation
split after every epoch, and the captioning stages use the evaluation split,
so a check that looked at two of the three would pass with the validation
audio missing and fail hours into the run.

### The proxy

If the login node reaches the internet through a proxy, the compute nodes need
the same proxy. The only place that knows what it is set to is the shell of the
login node, so `setup_chui.sh` writes the proxy variables of the node it runs
on into `chui_env.sh`, and the job sources that file. A variable that is not
set is not written out, because an empty proxy reads like a configuration and
is not one.

## The dependency conflict, and why the install is not one pip command

`pip install -e ".[gpu,retrieval,metrics,dev]"` does not work here, and it
fails in a way that is worth understanding rather than working around
blindly.

`aac-metrics` is the reference implementation of the Clotho captioning
metrics, and it depends on `msclap`. `msclap` declares
`transformers<5.0.0,>=4.34.0`. This project needs `transformers>=5.5.2`,
because that is the release that added Gemma 4 support and fixed the
`use_cache=False` KV-cache corruption bug. The two requirements are
incompatible, and a plain install silently resolves the conflict in favour of
the older pin, which produces an environment where the model cannot be
loaded at all.

`setup_chui.sh` therefore installs `aac-metrics` and `msclap` with
`--no-deps` and then installs their genuine runtime requirements by hand.
The restriction is only a metadata pin: `msclap` itself uses just
`AutoModel`, `AutoTokenizer` and `GPT2LMHeadModel` from transformers, and
all three are still there in transformers 5.

A constraints file, written to `~/scratch/clotho_retrieval/constraints.txt`,
keeps every pip call from replacing the CUDA build of torch with the default
PyPI one, and keeps numpy on the 1.x line that the older audio stack expects.
It also caps pyarrow below 26.0.0. pyarrow 26 refuses to import under
numpy 1 from inside its compiled module, and the requirement is not in its
package metadata, so pip installs the pair happily, `pip check` says
nothing about it, and the failure appears only when something imports
pyarrow. pyarrow 25.0.1 is the newest release that imports under numpy 1,
and it satisfies the `pyarrow>=24.0.0` that `datasets` 5.1.0 asks for.

`pip check` reports three conflicts afterwards, not one. The `msclap`
`transformers` pin is deliberate; the `msclap` `librosa` pin is stale
metadata that is never exercised, because msclap's audio path uses
`torchlibrosa`; and the `aac-metrics` `pythonwrench` range names releases
that PyPI has yanked, so it selects nothing. The setup script runs
`scripts/verify_environment.py`, which classifies each line separately,
accepts those three with the reason each one is harmless, fails on
anything else, checks that the installed numpy and pyarrow can be used
together, and then imports the metric stack to prove the resolved
versions actually work.

That last part is the point. The conflicts are statements about
declarations, and the declarations are what is in dispute, so metadata
cannot settle whether they are harmless. An import can. The script
checks the seven `pythonwrench` names and `pythonwrench.semver.Version`
that `aac-metrics` uses, the three `transformers` names that `msclap`
uses, and `msclap.CLAP`, which `aac-metrics` imports at module level.

The previous version of this check looked for the word `msclap` anywhere
in the `pip check` output and reported the result as "the only reported
conflict is the deliberate msclap transformers pin". It printed three
conflicts and then said there was one, which is a worse failure than
having no check at all.

## The processor needs `torchvision`, and the error does not say so

Job 57903 passed the preflight, found all four checkpoints in the cache and
found all 8,089 WAV files, and then died in the captioning stage nineteen
seconds in:

```
ModuleNotFoundError: No module named 'torchvision'
...
Could not import module 'Gemma4Processor'. Are this object's requirements defined correctly?
```

The message names the processor and not the package, because that is where the
import fails. The Gemma 4 processor imports the image processor, and the image
processor imports `torchvision.transforms.v2` at module level:

```python
from torchvision.transforms.v2 import functional as tvF
```

The import is unconditional, so `AutoProcessor.from_pretrained` cannot resolve
`Gemma4Processor` without torchvision. `torchvision` is not a modelling
dependency of this project and it was not declared in the `gpu` extra, so the
install completed cleanly and the failure arrived inside a job whose preflight
had already passed. It reads as a broken model rather than as a missing
package.

`torchvision` is installed from the same PyTorch index as `torch` and
`torchaudio`, in the same pip call, because every torchvision release pins its
torch exactly: 0.22.1 is the release that pairs with torch 2.7.1, and the
wheels have to be the ones that were built against each other. The index
carries numpy and pillow as well, so torchvision's own dependencies resolve
from it too and no second index is needed.

The failure is now reported in four places instead of one:

| Where | What it does |
|---|---|
| the `gpu` extra in `pyproject.toml` | declares `torchvision>=0.22.1,<0.22.99` next to `torch` |
| `setup_chui.sh` | installs it from the PyTorch index, with torch and torchaudio, and then checks that torch still has the CUDA build it asked for |
| `scripts/verify_environment.py` | imports the Gemma 4 processing module by name, so a missing torchvision is named as a missing torchvision rather than as a processor that will not import |
| `check_dependency_versions()` | floors it, so a run that reaches the captioning stage without it fails before the model is loaded |

### Repairing an environment that was built before this

An environment built by an earlier version of the setup script has no
torchvision in it. Rebuilding the environment is not necessary, because the
package is the only thing that is missing. On the login node:

```bash
cd ~/clotho_retrieval_workspace
source ~/scratch/clotho_retrieval/chui_env.sh

pip install --no-cache-dir "torchvision==0.22.1" \
  --index-url https://download.pytorch.org/whl/cu126

python -c "import torchvision; print(torchvision.__version__)"
python -c "import torch; print(torch.__version__)"

sbatch run_pipeline_chui.sh
```

`--no-cache-dir` is what the setup script uses, because the pip cache would
otherwise land in the home directory and fill its quota. The install goes to
the same index the setup script uses, so torch is not replaced by the default
PyPI build; the last command has to still read `2.7.1+cu126`. The installed
torch `2.7.1+cu126` satisfies the `torch==2.7.1` that torchvision declares,
because a version without a local label ignores the local label of the
candidate, so pip leaves torch alone.

`pip install -e ".[gpu,retrieval,dev]"` is the alternative, and it installs the
same wheel. The explicit `pip install` above is the shorter path, because it
does not resolve the whole stack again and cannot move anything else.

## The audio tower has no `sdpa`, and asking for it is a hard failure

Job 57908 passed the preflight, found all four checkpoints in the cache and
found all 8,089 WAV files, and then died in the captioning stage twenty-two
seconds in:

```
ValueError: Gemma4AudioModel does not support an attention implementation through
torch.nn.functional.scaled_dot_product_attention yet. Please request the support
for this architecture: https://github.com/huggingface/transformers/issues/28005.
```

The traceback names `modeling_gemma4.py` and the model id, so it reads as a
broken checkpoint. It is neither, and nothing is wrong with the cache.

Gemma 4 is not one attention implementation, it is three of them. The text
decoder and the vision tower both support `sdpa`. The audio tower does not:
upstream implements its chunked local attention by hand, never calling
`scaled_dot_product_attention`, and says so directly by setting
`_supports_sdpa = False` on `Gemma4AudioModel` with the comment

> The chunked local attention is only implemented in eager

So eager is what the audio tower uses anyway, and asking the whole model for
`sdpa` is the anomaly rather than the safe choice. `transformers` only papers
over this when nothing was requested at all: an explicit request for `sdpa`
raises, and the default falls back to eager silently.

The remedy is to ask for one implementation per submodel, which `transformers`
supports when `attn_implementation` is a mapping rather than a string.
`gemma_attn_implementation()` in `src/clotho_retrieval/captioning/model.py`
builds that mapping:

| Part | Implementation |
|---|---|
| the model itself | `sdpa` |
| the text decoder | `sdpa` |
| the vision tower | `sdpa` |
| the audio tower | `eager` |

Both loaders use it: the captioning loader in `captioning/model.py` and the
fine-tuning loader in `finetune/train_lora.py`. The mapping is written into the
provenance of every result file, so a caption run records which implementation
each part of the model actually ran with.

Nothing has to be reinstalled and nothing has to be downloaded again. The
weights, the dataset and the environment are all in place; only the code
changed:

```bash
cd ~/clotho_retrieval_workspace
git pull origin main
source ~/scratch/clotho_retrieval/chui_env.sh
sbatch run_pipeline_chui.sh
```

## The resampler overshoots, and a clip that is not damaged still fails

Job 57912 got further than the last one: the attention fix worked, the model
loaded, all 1,951 weight shards arrived, and the captioning stage ran for
eighty-six seconds before dying on the first clip:

```
ValueError: Waveform peak is 1.101; expected values in [-1, 1].
```

The message names a peak, so it reads like a damaged file. The file is
innocent, and the arithmetic is the reason.

Clotho is released as 16-bit PCM at 44.1 kHz and the Gemma 4 front-end wants
16 kHz, so every clip is resampled on the way in. A resampler reconstructs a
*bandlimited* signal, and the reconstruction of a signal with a discontinuity
rings. That ringing is proportional to the size of the **jump**, not to the
peak of the clip, and a recording has many jumps rather than one.

The first fix clipped the waveform and let the run continue. Job 57928 then
got 160 clips in and died on the 161st:

```
ValueError: data/clotho/evaluation/driveaway.wav has a peak of 1.368, past
the 1.25 that resampling can explain. The samples were probably never divided
by 32768.
```

That diagnosis was wrong. The file is a perfectly ordinary released clip and
the number was the resampler's, as it had been for every other clip.

### The ceiling that was wrong, and why

The old code raised on a resampled peak above 1.25 and justified it with a
measured ceiling of 1.192: the ringing of a reconstruction filter is bounded
by the largest jump a signal bounded in [-1, 1] can contain, which is 2.0, and
2.0 multiplied by the filter's overshoot lands near 1.192.

The bound is right about **one jump in an otherwise clean signal** and wrong
about a recording, because the ringing of a real clip is the sum of the
ringing of every discontinuity in it. The measurement that produced 1.192
tested clean shapes -- a tone, a click, a step, a square wave -- and a
recording is none of those. Sweeping signals that are bounded in [-1, 1] but
are not clean gives a much higher envelope:

| Signal | Peak after resampling |
|---|---|
| random ±1, i.e. full-scale white | 1.7633 |
| random uniform in [-1, 1] | 1.2747 |
| a full-scale square wave | 1.1923 |
| a full-scale step | 1.1568 |
| a full-scale impulse | 0.3628 |

And the released audio itself:

| File | Decoded peak | Peak after resampling |
|---|---|---|
| `driveaway.wav` | 1.000000 | 1.368388 |
| `driveaway.wav`, resampled with `soxr_hq` | 1.000000 | 1.431643 |

`driveaway.wav` is `PCM_16`, 44.1 kHz, mono, 930,887 frames. Its samples never
leave [-1, 1]; the peak of the file is exactly 1.000000, because the release
is clipped at full scale. The 1.368 is the resampler's, and `soxr_hq` makes
it worse rather than better.

**No ceiling on the resampled peak can tell a resampling artefact from a
decoding bug, because the two overlap.** A limit of 1.25 sits inside the
range that ordinary released material produces, so it fires on innocent files
and the message it produces names a fault that is not there.

The real run says the same thing from the other side. The 49 clips that job
57928 measured before it reached `driveaway.wav` had resampled peaks from
1.0009 to 1.2463, with a median of 1.0680. The old limit was 0.004 above the
largest of them. It was not a limit with room to spare; it was a limit that
had not been reached yet.

### The fix

The ceiling moves. It now sits on the **decoded file**, before the resampler
touches it, and it is keyed on the file's sample subtype rather than on a
guessed number.

A file with an integer subtype (`PCM_S8`, `PCM_U8`, `PCM_16`, `PCM_24`,
`PCM_32`) is scaled into [-1, 1] by `soundfile` when it is decoded, so it
cannot decode past full scale however it is read. A peak above 1.0 in one of
them means the samples were never scaled, which is a broken decode, and it is
raised rather than clipped. This check needs no guessed number at all: the
subtype is the proof.

A floating-point file has no such guarantee. It may hold a recording mastered
above full scale, which is clipped, or raw integers that were never scaled,
which is a broken decode. The two are separated by
`AUDIO_DECODE_CEILING = 2.0`, which sits above any recording and at or below
the smallest peak either classic bug produces: samples that were never divided
by 32768 decode to 32767, and samples divided by 2**14 rather than 2**15
decode to exactly 2.0.

**After the resampling, nothing is raised.** A resampled peak is the
resampler's doing and says nothing about the file it came from, so it is
clipped and logged, and the log says which of the two it was:

```
Clipping data/clotho/evaluation/driveaway.wav back to full scale: the
resampler pushed the peak to 1.3684.
```

The correction applied to the waveform is still a **clip** rather than a
rescale. A rescale would move the level of the clip, and the level is part of
what distinguishes one recording from another. A clip touches only the handful
of samples the ringing pushed out of range and leaves the rest bit for bit
unchanged.

`assert_gemma_compatible()` keeps its teeth. The loader now guarantees the
range, so the check is a backstop for audio that reaches the model by another
route, and it still rejects an out-of-range waveform rather than trusting the
loader.

### Measuring the range instead of assuming it

Every number above came from a measurement, and the measurement is a script in
the repository, so the numbers can be re-checked against whatever audio is on
disk:

```bash
python scripts/audit_audio_range.py --root data/clotho --split evaluation
python scripts/audit_audio_range.py --audio-dir data/clotho/evaluation \
    --json reports/audio_range_evaluation.json
```

It reports the decoded peak and the resampled peak of every file separately,
the subtype counts, how many files sit above each of 1.0, 1.25, 1.5 and 2.0
on each of the two measures, and the worst offenders by name. The two
distributions are kept apart deliberately: they are different quantities, and
conflating them is what produced the wrong diagnosis in the first place.

Nothing has to be reinstalled and nothing has to be downloaded again:

```bash
cd ~/clotho_retrieval_workspace
git pull origin main
source ~/scratch/clotho_retrieval/chui_env.sh
sbatch run_pipeline_chui.sh
```

### The other edge of the same resampling

The ceiling on a clip's length is applied to the sample count *after* the
resampling, and a resampler does not return exactly the number of samples the
ratio implies. A released clip of 30.00002 s at 44.1 kHz becomes 480,001
samples at 16 kHz: one sample past the limit of 480,000. The message that
comes out of that reads "is 30.00s, above the 30.0s limit", because the
duration is rounded to two decimals, so it names a cause one level below
where it points.

The first length that overshoots is 1,323,001 samples at 44.1 kHz, and the
overshoot is one sample wide, so a thousand-clip run would fail on a clip
that is not damaged.

The loader now allows `AUDIO_DURATION_TOLERANCE_S = 0.1` of slack above the
ceiling, cuts such a clip to the ceiling, and logs it. The model truncates
the waveform at exactly that limit anyway -- its own feature extractor is
built with `max_length=480_000` and `truncation=True` -- so cutting it here
changes nothing the model would not have done itself. A clip that is further
past the ceiling than the tolerance allows is still a decoding problem and
is still raised.

## A path in the config file is a string until the loader says otherwise

Job 57929 finished the captioning stage -- all 1,045 clips, resumed from the
160 that job 57928 had managed -- and then died in the fine-tune stage on a
line that joins two paths:

```
  File "/home/couma/clotho_retrieval_workspace/src/clotho_retrieval/finetune/train_lora.py", line 185, in run_lora_finetune
    dataset = collate_split(train_split, prompt, data_config, audio_root=data_config.root / "clotho")
                                                                         ~~~~~~~~~~~~~~~~~^~~~~~~~~~
TypeError: unsupported operand type(s) for /: 'str' and 'str'
```

The message points at the wrong thing. The trainer is doing the only sensible
thing -- joining a directory with a subdirectory -- and the string it is
joining is the *declared* type of a field that is supposed to be a path.

### YAML has no path type

`DataConfig.root` is declared as a path:

```python
@dataclass(frozen=True)
class DataConfig:
    root: Path = Path("data/clotho")
```

and the config the job read says:

```yaml
data:
  root: data/clotho
```

YAML has no path type, so the loader received the string `"data/clotho"` and
handed the string straight through. `_coerce()` knew that a tuple-typed field
has to be built from a YAML list -- `recall_at: [1, 5, 10]` is a list in the
file and a tuple in the dataclass -- and knew nothing about paths.

It was not only one field. `train.output_dir` and the top-level
`output_dir` were strings as well. The top-level one was coerced explicitly,
so the omission read as an oversight in a single place rather than as a rule
that had never been written down.

Every other consumer of `data.root` wrapped it in `Path(...)` before using
it, which is why the string survived so long. The trainer was the one call
site that joined a path without the wrapper.

### The bug the crash was hiding

The line that crashed also appended `"clotho"` to the root, and that was
wrong in a second, quieter way.

`data.root` is the directory that **holds** the split directories:

```
data/clotho/development/*.wav
data/clotho/validation/*.wav
data/clotho/evaluation/*.wav
```

`collate_split` appends the split name itself:

```python
audio_dir = Path(audio_root) / split.name if audio_root else split.audio_dir
```

so the root it wants is `data/clotho`, and joining `"clotho"` onto it would
have produced `data/clotho/clotho`, a directory that does not exist. That is
the quiet kind of failure: the dataset builder skipped every clip whose file
was missing, so the trainer would have fitted an **empty dataset** and written
a report about a run that never happened.

### The fix

The loader now coerces every path-typed field, on the same rule it already
used for tuples:

```python
elif _is_path_field(spec) and isinstance(kwargs.get(spec.name), str):
    kwargs[spec.name] = Path(kwargs[spec.name])
```

The declared type is matched by name, because `from __future__ import
annotations` turns every annotation into a string, and it is matched as a
whole word, so a field called `adapter_path` that is declared `str | None` is
not mistaken for a path.

The trainer now passes the root it means:

```python
dataset = collate_split(train_split, prompt, data_config, audio_root=data_config.root)
```

and the dataset builder refuses to build an empty dataset:

```python
if not audio_dir.is_dir():
    raise FileNotFoundError(
        f"Audio directory {audio_dir} does not exist. Run scripts/download_clotho.py first."
    )
```

A saved config is still YAML, so it still writes strings and still reads back
as paths. The round trip is unchanged, because the field that changed is the
one that was wrong.

Two more places were lying about their types in the same way and are fixed
with it. `TrainConfig.num_train_epochs` was declared `int` and defaulted to
`3.0`, which contradicted both the config file and the trainer. The eval loss
was read through `eval_dataset and ...`, so the type of the expression was the
dataset or a float, and the cast to `float` was not sound.

Nothing has to be reinstalled and nothing has to be downloaded again:

```bash
cd ~/clotho_retrieval_workspace
git pull origin main
source ~/scratch/clotho_retrieval/chui_env.sh
sbatch run_pipeline_chui.sh
```

The captioning stage is already on disk, so the job resumes from it and runs
the stages that are missing.

## The towers have the same projection names as the decoder

Job 57933 got further than any job before it. The dataset was built -- 3,839
development clips, 1,045 validation clips, 5,225 training records from five
captions each -- the weights loaded, and the resampler clipped the ringing
clips exactly as it should. Then the run died while the adapter was being
attached:

```
  File "/home/couma/clotho_retrieval_workspace/src/clotho_retrieval/finetune/train_lora.py", line 209, in run_lora_finetune
    model = get_peft_model(model, _build_lora_config(train_config))
...
ValueError: Target module Gemma4ClippableLinear(
  (linear): Linear(in_features=768, out_features=768, bias=False)
) is not supported. Currently, only the following modules are supported: `torch.nn.Linear`, `torch.nn.Embedding`, `torch.nn.Conv1d`, `torch.nn.Conv2d`, `torch.nn.Conv3d`, `transformers.pytorch_utils.Conv1D`, `torch.nn.MultiheadAttention.`.
```

The adapter configuration named seven projection layers:

```python
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
```

### A name is a suffix, not a layer

PEFT matches a target name against every module key in the model, and the
match is a suffix match:

```python
target_module_found = any(key.endswith(f".{target_key}") for target_key in config.target_modules)
```

So `q_proj` does not mean "the decoder's q_proj". It means every module whose
key ends in `.q_proj`, and Gemma 4 has three of them: the audio tower's
attention, the vision tower's attention and the text decoder's attention. The
decoder's `Gemma4TextAttention` holds a plain `nn.Linear`:

```python
self.q_proj = nn.Linear(...)
```

and the vision tower's `Gemma4VisionAttention` holds something else:

```python
self.q_proj = Gemma4ClippableLinear(config, config.hidden_size, config.num_attention_heads * config.head_dim)
```

### Why the towers are a different kind of module

`Gemma4ClippableLinear` is a wrapper, not a linear layer:

```python
class Gemma4ClippableLinear(nn.Module):
    def __init__(self, config, in_features: int, out_features: int) -> None:
        super().__init__()
        self.use_clipped_linears = config.use_clipped_linears
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_clipped_linears:
            hidden_states = torch.clamp(hidden_states, self.input_min, self.input_max)
        hidden_states = self.linear(hidden_states)
        if self.use_clipped_linears:
            hidden_states = torch.clamp(hidden_states, self.output_min, self.output_max)
        return hidden_states
```

Gemma 4 clamps the tower activations to the bounds the checkpoint carries for
each layer, and the wrapper is where that clamping happens. PEFT's
`dispatch_default` accepts `nn.Linear`, `nn.Embedding`, the convolutions,
`Conv1D` and `MultiheadAttention`, and a wrapper matches none of them, so it
refuses the module and names it in the error.

The `768` in the message is the giveaway. The vision tower's hidden size is
768, twelve heads of sixty-four dimensions, and its `o_proj` is
`Linear(768, 768)`. The audio tower's default is 1024. The module PEFT
complained about was never in the decoder at all.

### The fix

The comment above the adapter configuration already said what should happen:

```python
# Leaving target_modules unset lets PEFT >= 0.19 apply its Gemma 4 aware
# defaults, which deliberately skip the audio and vision towers.
```

and the code below it did the opposite. PEFT consults its default map only
when the configuration names no targets at all:

```python
if peft_config.target_modules is None:
    target_modules = self.target_module_mapping.get(model_config["model_type"])
```

For `gemma4` that map holds a single regular expression:

```python
"gemma4": r".*language_model\..*\.(q_proj|v_proj)",
```

It matches the decoder and nothing else, because the decoder is the only part
of Gemma 4 whose keys contain `language_model`.

The adapter configuration now leaves the field alone when the operator has not
set it, and excludes the towers by name so that an explicit list stays inside
the decoder as well:

```python
target_modules = (
    list(train_config.target_modules) if train_config.target_modules else None
)

return LoraConfig(
    r=train_config.lora_r,
    lora_alpha=train_config.lora_alpha,
    lora_dropout=train_config.lora_dropout,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=target_modules,
    exclude_modules=FROZEN_TOWER_PATTERN,
)
```

PEFT asks about `exclude_modules` before it looks at the type of a module, so
an excluded tower is never offered to the wrapper.

### The flag that was never read

`train.tune_audio_encoder` was in both config files and in the dataclass, and
nothing in the repository read it. Setting it to true promised an adapted
audio encoder and delivered a frozen one, silently. The towers cannot be
adapted at all, for the reason above, so the flag is now refused:

```
ValueError: Setting tune_audio_encoder is not supported. Gemma 4 wraps the
audio and vision tower projections in Gemma4ClippableLinear, an nn.Module
wrapper rather than a torch.nn.Linear, and PEFT cannot wrap it. The towers
stay frozen and the adapter is limited to the text decoder projections
(q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj).
```

`train.tune_vision_encoder` was the same, and is refused in the same way.

## The attribute that was never there

The fine-tune stage died in the collator's constructor:

```
AttributeError: 'AudioCaptionCollator' object has no attribute '_tokenizer'
```

The constructor stored the tokenizer as `self.tokenizer` and then read it
back as `self._tokenizer`, one line apart. The type checker had reported it
before the job was submitted:

```
error: "AudioCaptionCollator" object has no attribute "_tokenizer"; maybe "tokenizer"?
```

The report was on screen and was treated as pre-existing noise, because the
type check was a dev dependency rather than one of the gates. The collator
had no test at all, so nothing else had an opinion either.

The type check is a gate now, along with the lint and the suite:

```bash
cd ~/clotho_retrieval_workspace
python -m pytest tests/ -q
python -m ruff check src tests scripts
python -m mypy src scripts
```

All three are clean on the current tree, and the collator has a test file
that covers its constructor, its marker lookup and its masking.

### The second crash, waiting behind the first

The fine-tune script printed its summary from the outcome object:

```python
print(f"Final training loss: {outcome.final_loss:.4f}")
print(f"Wall clock:          {outcome.wall_clock_s / 3600:.2f} h")
print(f"Estimated GPU cost:  ${outcome.cost_usd:.2f}")
```

None of `final_loss`, `wall_clock_s` and `cost_usd` exists on the outcome.
The stage would have trained for hours, written the adapter, and then died
while printing its summary, which would have stopped the five stages that
follow it. The names it does have are `train_loss`, `train_runtime_s` and
`peak_gpu_gb`, and the cost is now a property of the outcome so that the
figure in the file and the figure on the console cannot drift apart.

The test for the script used a hand-written stand-in for the outcome object,
carrying exactly the three names that do not exist, so the test passed while
the script would have died. The test now builds a real `TrainingOutcome`.
A stand-in only knows what its author thought of, which is why it hides the
mismatch it was standing in for.

## The field that the library removed

The next job got much further. The collator was fixed, the model loaded, the
adapter was wrapped around the text decoder, and then the stage died:

```
TypeError: SFTConfig.__init__() got an unexpected keyword argument 'warmup_ratio'
```

Nothing in the repository was wrong this time. Transformers deprecated
`TrainingArguments.warmup_ratio` across the 5.x line and removed the field in
5.15.0:

| transformers | `TrainingArguments.warmup_ratio` |
|---|---|
| 5.5.2 to 5.14.1 | present, deprecated |
| 5.15.0 and later | removed |

TRL's `SFTConfig` inherits every `TrainingArguments` field, so the field went
with it. The repository's floor is `transformers >= 5.5.2` with no upper
bound, on purpose, so the cluster installed a release that no longer had the
field.

Two things made the failure expensive rather than obvious:

* the training configuration was built at the very end of the stage, after
  the 3,839 development clips and the 1,045 validation clips had been
  decoded into 19,195 and 5,225 training records, and the 1,951 weight
  tensors had been loaded, so the crash cost seven minutes, and
* no test in the repository ever handed a keyword argument to `SFTConfig`, so
  nothing had an opinion about which fields the installed library accepted.

The fix keeps the repository's own name for the setting and translates it at
the boundary:

```python
"warmup_steps": train_config.warmup_ratio,
```

`warmup_steps` carries the same meaning in every 5.x release: a value below 1
is a fraction of the total number of training steps, and a value of 1 or more
is an exact number of steps. The YAML files still say `warmup_ratio`,
because that is the unambiguous name for it and it is what the recorded
hyperparameters say.

The configuration is also built before the expensive work now:

```python
sft_config = build_sft_config(
    train_config,
    output_dir=output_dir,
    has_eval=eval_split is not None,
    bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
)
```

and `build_sft_config` compares every keyword argument against the installed
`trl.SFTConfig` signature before it constructs anything. A field that a
release has dropped fails in the first second, with a message that names the
field, the library and the installed version, instead of after seven minutes
of GPU time.

`tests/test_finetune_config.py` covers it: the removed name is not passed,
the current name carries the same value, the check rejects a field the
library does not declare, and the configuration is built before the audio is
decoded.

### Nothing has to be reinstalled

```bash
cd ~/clotho_retrieval_workspace
git pull origin main
source ~/scratch/clotho_retrieval/chui_env.sh
sbatch run_pipeline_chui.sh
```

The dataset and the zero-shot captions are already on disk, so the job
skips those two stages. The fine-tune stage runs again, because the crash
happened before the adapter was written and
`runs/gemma4-e2b-lora/adapter_config.json` is not there.

Nothing has to be reinstalled for that one either. The fix is in the
repository's own code, and the transformers release the cluster already has
is the one the code now works with.

## The dataset the trainer would not accept

The next job got further still. The configuration was built, the 3,839
development clips and the 1,045 validation clips were decoded into 19,195 and
5,225 training records, the 1,951 weight tensors were loaded, the adapter was
wrapped around the text decoder, and then the stage died:

```
TypeError: `train_dataset` must be a `Dataset` or `IterableDataset`, got `AudioCaptionDataset`.
```

Nothing in the repository was wrong this time either. TRL added the check in
1.10.0:

| trl | `SFTTrainer` and the training set |
|---|---|
| 1.9.x and earlier | anything with a length was accepted |
| 1.10.0 and later | a `datasets.Dataset` or a `datasets.IterableDataset`, and nothing else |

The repository's floor is `trl >= 1.4.0` with no upper bound, on purpose, so
the cluster installed a release with the check, and the trainer refused the
in-memory list of records the repository builds.

The obvious fix, writing the records into Arrow, does not work here. Each of
the five captions of a clip carries its own reference to the waveform, and
Arrow copies what it stores: the development split is about 5.6 GB of audio
once, and roughly 28 GB if every caption carries its own copy.

Three designs were tried against the real trainer before one was chosen, and
two of them died in ways that a reading of the source would not have shown:

| Design | What happened |
|---|---|
| a `datasets.IterableDataset` subclass | it died at the first epoch with `AttributeError: ... has no attribute '_epoch'`, because the library sets that attribute in its own constructor |
| `Dataset.from_generator` | it materialised the records into Arrow, which is the 28 GB problem again |
| an Arrow table of record indices, with the collator resolving the index | it constructed, shuffled, counted its steps correctly and trained |

The third one is what the repository does now. The trainer is handed an Arrow
table of record indices:

```python
trainer_train_dataset = dataset.to_hf_dataset()
trainer_eval_dataset = (
    eval_dataset.to_hf_dataset(offset=len(dataset)) if eval_dataset is not None else None
)
```

and the collator resolves each index back to the record in the in-memory
store:

```python
def _resolve(self, feature: Mapping[str, Any]) -> Mapping[str, Any]:
    if "messages" in feature:
        return feature
    index = feature.get(RECORD_INDEX_COLUMN)
    ...
    return self.records[int(index)]
```

The evaluation rows are numbered after the training rows, so the two datasets
share one store without overlapping.

### The second failure, hiding behind the first

Behind the type check there was a second one, and it would have cost the
seven minutes the first one did. TRL 1.16 counts the tokens of every batch to
report a throughput figure, and refuses a batch that carries neither an
attention mask nor position ids:

```
ValueError: Expected 'attention_mask' or 'position_ids' in inputs.
```

Gemma 4's processor emits the mask, so this only fires for a processor that
does not. The collator now guarantees the mask on every batch. It builds one
from the padding id when the processor does not supply it, and refuses to
guess when the padding token and the end-of-sequence token are the same id,
because such a mask would hide real end-of-sequence tokens and the run would
fail later with a loss that never moves.

### What the test looks like

`tests/test_finetune_dataset_contract.py` fits a real `SFTTrainer` to the
dataset the repository builds and runs an epoch on it, with a tiny model
standing in for Gemma 4. A stand-in for the trainer could not have caught
either failure: the type check and the token count both live in the library.

The test fails with the exact message the cluster produced when the fix is
reverted:

```
TypeError: `train_dataset` must be a `Dataset` or `IterableDataset`, got `AudioCaptionDataset`.
```

### Nothing has to be reinstalled

```bash
cd ~/clotho_retrieval_workspace
git pull origin main
source ~/scratch/clotho_retrieval/chui_env.sh
sbatch run_pipeline_chui.sh
```

The dataset and the zero-shot captions are already on disk, so the job skips
those two stages. The fine-tune stage runs again, because the crash happened
before the adapter was written and
`runs/gemma4-e2b-lora/adapter_config.json` is not there.

Nothing has to be reinstalled for that one either. The fix is in the
repository's own code, and the TRL release the cluster already has is the one
the code now works with.

## The run that finished, and the record it could not write

Job 57954 was the first fine-tune that ran to the end. The numbers are in
`~/scratch/clotho_retrieval/logs/stage_finetune.log`:

| | |
|---|---|
| training records | 19,195 (3,839 clips × 5 captions) |
| validation records | 5,225 (1,045 clips × 5 captions) |
| steps | 3,600 (3 epochs) |
| wall clock | 1.048 × 10⁴ s (2 h 54 m 42 s) |
| throughput | 5.494 records per second |
| training loss | 1.83 |
| evaluation loss | 1.779 |
| mean token accuracy | 0.2635 → 0.62 |

The adapter was written. The processor was written. The evaluation had run. And
then the stage died on its last line:

```
File "src/clotho_retrieval/finetune/train_lora.py", line 114, in save
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
TypeError: Object of type PosixPath is not JSON serializable
```

### Why it happened

The payload carries a copy of the training configuration, and that
configuration declares its output directory as a `Path`:

```python
@dataclass
class TrainConfig:
    ...
    output_dir: Path = Path("runs/gemma4-e2b-lora")
```

`dataclasses.asdict` copies the path object as it is, and `json.dumps` refuses
it. The repository already knew how to make a configuration JSON-safe — the
config loader has had a helper for it since it was written — but the outcome
file did not use it.

The failure is in the worst possible place. The file that says what the run
cost is the last thing the stage writes, so a run that fails here has produced
a perfectly good adapter and no record of itself.

### The second failure, hiding behind the first

The pipeline would have skipped the stage for ever. The fine-tune stage
skipped on `runs/gemma4-e2b-lora/adapter_config.json`, and the adapter *was*
there, because it is written before the outcome. The next submission would
have printed `finetune: skipping` and carried straight on to the captioning
stage, and `training_outcome.json` would never have existed at all.

The stage now skips on the outcome file, which is the last thing it writes:

```bash
FINETUNE_MARKER="runs/gemma4-e2b-lora/training_outcome.json"
```

### The fix

The helper in `config.py` became public, and it was extended to cover the
values a configuration can hold besides a path: a set becomes a sorted list,
and a numpy scalar or array becomes the plain Python value it stands for. The
outcome file uses it, and so does the configuration's own `to_dict`.

```python
def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    ...
```

`tests/test_finetune_outcome.py` builds an outcome the way the stage builds
it, from a real `TrainConfig`, and writes it. The test fails with the exact
message the cluster produced when the fix is reverted, and it checks the whole
document recursively, so a new `Path`-typed field cannot reintroduce the same
crash in the same place three GPU hours later.

### The warning that was wrong

Five times in the same log:

```
WARNING: Initial loss 6.74 is below the expected 10.0-20.0 range. On an
audio sample this usually means the audio was dropped and the model trained
as text-only.
```

The warning was wrong, and it was wrong in a way that would have been fatal to
the project. Every number in the report depends on the fine-tuned captions
being grounded in the audio. If the warning were right, the adapter would have
been worthless and the whole run would have had to be repeated with a
different collator.

The reasoning runs backwards. A caption cannot be predicted from the prompt
alone, so a run whose audio never arrived starts **higher** than one whose
audio did: near `ln(V)`, about 12.5, rather than 6.7. A loss below the range
is evidence that the model is already good at the task, which is exactly what
an audio-grounded run looks like on a model that already captions audio well.

The loss check now reports only a loss that is too **high**, and whether the
audio arrived is settled by a measurement instead.

### How the audio is measured

The trainer counts the input tokens it has seen and reports that count as
`num_tokens`, alongside the cumulative `epoch`. Both are cumulative, so the
ratio of their differences gives the tokens in one training record. Nothing
else has to be known: the batch size, the gradient accumulation factor and the
logging interval all cancel out, so the measurement survives a change to any
of them.

A Clotho clip averages 22.8 s, which is 570 audio tokens at 40 ms per token,
and the prompt and the caption add about a hundred more. A record without its
audio would hold about 96.

| | tokens per record | against the 570 the clips imply |
|---|---|---|
| job 57954 | 673 | 118 % |
| the same run without its audio | 96 | 17 % |

The two cases differ by a factor of seven, so no threshold can confuse them.
The check runs at the end of the stage, writes its verdict into the outcome
file, and prints one line into the log:

```
INFO: Audio grounding: 673 tokens per record, against about 570 audio tokens
per record implied by a 22.8 s mean clip
```

A run whose records fall below 60 % of the expected span is reported, because
that is a run that trained on the text alone.

### The 16,359 warnings

The same log holds 16,359 copies of this:

```
WARNING: Kwargs passed to `processor.__call__` have to be in `processor_kwargs`
dict, not in `**kwargs`
```

One per collator call, which is 14,400 training micro-batches plus 1,962
evaluation batches. Transformers moves a stray keyword into the processor
arguments and warns while it does so, so the batch was never wrong; the log
was simply unreadable, because the warning was longer than the training curve.

The padding now travels the route the library asks for:

```python
batch = self.processor.apply_chat_template(
    messages_batch,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    processor_kwargs={"padding": True},
)
```

The processor receives exactly what it received before. The warning does not
appear at all.

### Nothing has to be reinstalled

```bash
cd ~/clotho_retrieval_workspace
git pull origin main
source ~/scratch/clotho_retrieval/chui_env.sh
sbatch run_pipeline_chui.sh
```

The dataset and the zero-shot captions are already on disk, so the job skips
those two stages. **The fine-tune stage runs again**, and it has to: the
adapter on disk is good, but the record of the run was never written, and the
report quotes that record. The stage costs about three GPU hours.

The next run writes `runs/gemma4-e2b-lora/training_outcome.json`, and from
then on the stage skips on it.

## The stages

`run_pipeline_chui.sh` runs these in order. Each one is skipped when its
output is already on disk, so the job can be resubmitted after a wall-clock
kill and it will carry on from where it stopped.

| Stage | Command | Output |
|---|---|---|
| `dataset` | `scripts/download_clotho.py` | `data/clotho/` |
| `caption_zero` | `scripts/run_captioning.py --config configs/zeroshot.yaml --condition zero_shot` | `results/zeroshot/captions_zero_shot_evaluation.json` |
| `finetune` | `scripts/run_finetune.py --config configs/finetune.yaml` | `runs/gemma4-e2b-lora/training_outcome.json` |
| `caption_ft` | `scripts/run_captioning.py --config configs/finetune.yaml --condition fine_tuned` | `results/finetuned/captions_fine_tuned_evaluation.json` |
| `score` | `clotho-retrieval score` | `results/caption_metrics_*.json` |
| `retrieve` | `scripts/run_retrieval_eval.py` | `results/retrieval_summary.json` |
| `failures` | `scripts/run_failure_analysis.py` | `results/failures_*.json` |
| `figures` | `scripts/make_figures.py` | `reports/figures/*.png` |

The `figures` stage writes into `reports/figures/`, which is inside the repository
rather than in scratch, because that is where the report reads its panels from
and the only place the PNGs are tracked. The scratch `figures/` directory is
where `scripts/make_figures.py` writes when it is called without `--out`.

The run becomes the report with one command, which draws the figures, fills the
measured tables from the same artefacts, and then checks that the two agree:

```bash
python scripts/make_report.py --results results results/zeroshot results/finetuned
```

The check is the point. The tables in the report have to match the artefacts
and every panel the report shows has to be on disk, and either failing exits
non-zero, so a report that does not add up is not committed by accident.
`--check` runs the same two checks without writing anything.

The command also refuses a rebuild that would take measurements away. It never
invents a number, so it writes `not measured` for whatever it cannot find, and
a rebuild pointed at a directory holding only part of a run would replace the
intervals, the cost and the failure shares with cells that report nothing.
That is a silent loss of the deliverable, so the report is left alone and the
command says which tables would have lost what. `--force` writes it anyway for
the case where the smaller set is what is wanted.

The two captioning stages write into different directories, one per config,
so the caption files are passed explicitly to the later stages rather than
being guessed from the config. The retrieval stage puts **both** conditions
into one process on purpose: the zero-shot versus fine-tuned contrast is a
paired bootstrap over clips, and a paired test needs both caption sets in the
same run.

The `dataset` stage is the odd one out. It is the only stage that needs the
internet, and the compute nodes do not have a route out to it, so it skips
itself when the audio is already on disk and otherwise fails with an
instruction rather than a traceback. It is described in
[The dataset and the route out](#the-dataset-and-the-route-out). The model
weights are the other thing that comes from the internet, and they are handled
the same way: see
[The model weights and the route out](#the-model-weights-and-the-route-out).

### Running a subset

```bash
STAGES="caption_zero score" sbatch run_pipeline_chui.sh
```

### A short rehearsal

```bash
LIMIT=50 sbatch run_pipeline_chui.sh
```

This captions and trains on 50 clips. It exercises every code path in a few
minutes and is the right way to check that the environment works before
committing a 48-hour job. The retrieval numbers from a limited run are not
meaningful, because the gallery is the full split.

### Resubmitting after a timeout

```bash
AUTO_RESUBMIT=1 sbatch run_pipeline_chui.sh
```

The job resubmits itself while the run is incomplete, up to `MAX_RESUBMITS`
times, and every completed stage is skipped on the next attempt.

### The audio-text reference row

```bash
WITH_CLAP=1 STAGES="retrieve" sbatch run_pipeline_chui.sh
```

The report reserves a row for the dedicated audio-text model,
`laion/clap-htsat-unfused`. It embeds the waveform directly and never sees a
caption, so it is the reference point the caption-based rows are read against:
it bounds what a caption pipeline could reach if the caption were lossless.
The row says `not run` unless the model was measured, so a run that wants the
comparison asks for it explicitly with `WITH_CLAP=1`. It is off by default,
because it reads the audio gallery rather than the captions and is the one
part of the retrieval stage that needs the audio-text checkpoint on the
machine.

Two things are worth knowing about it. It does not depend on the condition,
so it is measured once per run rather than once per arm: the gallery is
encoded once and the stage is billed once for the same number. The report
therefore shows one row for it, not a row under each arm.

If the run asks for the model and the evaluation already on disk does not
hold it, the retrieval stage runs again rather than rebuilding the summary
from an evaluation that is missing the row. `FORCE=1` is therefore not needed
to fill the row.

### The stage logs

Slurm sends the two streams of a job to two files: stdout to
`pipeline_<jobid>.out` and stderr to `pipeline_<jobid>.err`. The pipeline's
own progress lines go to the first, and a Python traceback goes to the
second. A summary log pasted on its own therefore says that a stage failed
without saying why, and the reason has to be fetched from a second file
before the failure can be acted on. That is one extra round trip for every
failure, and the failures are the ones that cost the most.

Each stage now runs through a helper that tees its combined output into two
places: the summary log, and a file of its own under
`~/scratch/clotho_retrieval/logs/`. The traceback of a stage therefore
appears in the summary log itself, immediately above the line that says the
stage failed, and the error file keeps the status the stage exited with
together with the last twenty-five lines of the stage log.

```bash
# the old way: the traceback is in a second file
tail -n 60 ~/scratch/clotho_retrieval/logs/pipeline_57927.err

# the new way: the summary log carries it, and the stage keeps its own
tail -n 60 ~/scratch/clotho_retrieval/logs/stage_caption_zero.log
```

The summary log answers both questions on its own now: what happened, and
why.

### A captioning run resumes where it stopped

The captioning stage is 1,045 clips of GPU work, and it failed several times
while this project was being built. Before the checkpoint existed, every one
of those failures threw away the clips that had already been captioned and
made the next attempt start again at the first clip.

The stage now writes the captions it has produced to a checkpoint file after
every batch:

```
results/zeroshot/checkpoints/captions_zero_shot_evaluation.json
results/finetuned/checkpoints/captions_fine_tuned_evaluation.json
```

A run that finds a checkpoint whose settings match its own resumes from it
and captions only the clips that are missing. A checkpoint written under
different settings -- a different prompt, a different model, a different
split -- is ignored and every clip is captioned again, because the captions
in it answer a different question.

The checkpoint is written to a temporary name and moved into place, so a run
that is killed during the write cannot leave a file that looks complete and
is not. A checkpoint that cannot be read is ignored rather than trusted: a
caption set with a hole in it would be scored against a gallery that is
smaller than the split, and the retrieval numbers would then be measured
against the wrong number of clips.

The checkpoint sits in a directory of its own rather than next to the final
artefact, because the figures stage collects the caption files with a glob
over the output directory and a half-finished run must not be mistaken for a
finished one.

The cost of the stage accounts for the earlier attempts. A run that was
started twice spent the time of both attempts on the accelerator, and a cost
table that only counted the last one would understate it.

## Resources

The default request is one L40S, 16 CPUs and 64 GB of memory for 48 hours
on the `gpulong` partition.

`gpulong` is the partition the pipeline asks for, and the reason is the wall
clock. `gpu1` allows one day and `gpulong` allows four, and the fine-tuning
stage is the long one: three epochs over the 3,839 development clips, each
with five reference captions. A job that asks for two days on `gpu1` is not
admitted, or is admitted with a clamped limit and killed before the
fine-tune finishes. The job log states both numbers on its first lines, so
a clamped request is visible immediately:

```
[pipeline] partition gpulong allows 4-00:01:00; this job was given 2-00:00:00
```

The limit the job was given is read from `scontrol show job`, because that
is the limit Slurm will enforce; the directive in the script is the
fallback for the case where `scontrol` cannot be reached from inside the
job. A request that is larger than the partition allows is a warning in
the log, because Slurm either refuses such a request or clamps it, and a
job that is killed at the limit leaves an incomplete run that has to be
resubmitted.

One GPU is enough. The node has two L40S cards, but a second one does not
help: the fine-tuning stage is single-device, and the captioning stage is
bounded by the model, not by the data loader. A second card is useful for
running a second job on the same node.

The memory request is for the host, not for the card. `jobmem` reports what a
running job actually needed, which is the number to trust when the request
is too small.

To use the full four days of the partition:

```bash
sbatch --time=4-00:00:00 run_pipeline_chui.sh
```

## The Java runtime and the metric jars

Three of the captioning metrics are Java programs: METEOR and SPICE shell out
to Java, and so does the Stanford PTB tokeniser that the published Clotho
captioning numbers were produced with. Without a usable JVM the captioning
stage still runs, but it scores on whitespace tokenisation, which is not the
convention the literature used, and METEOR and SPICE are recorded as skipped
with the reason.

A missing SPICE score is visible in the results file, whereas a silently
substituted SPIDEr-FL score is a different quantity on a different scale. The
skipped outcome is the right one, and it is the one the run falls back to.

### Which runtime counts as usable

`aac-metrics` refuses a JVM whose major version is outside 8 to 13, because
the Stanford Scene Graph Parser that SPICE uses fails on a newer one. It knows
both version schemes, the `1.8` one of Java 8 and the `11` one of every
release after it, so it can make that judgement on its own.

`setup_chui.sh` does not define a second version of that rule. It calls
`scripts/resolve_java.py`, which asks the library through the library's own
check, and the script and the metric stage therefore cannot disagree about
what a usable runtime is. Both of them go through
`clotho_retrieval.metrics.java_runtime`, which is the one place the rule
lives.

The library's own module is reached even when the library as a whole cannot
be imported. Its package init pulls in torch, transformers,
sentence_transformers and msclap, and one of those failing is a problem for
the captioning scores but not for the question of which Java runtime is
usable, so the module that holds the answer is loaded from the installed file
when the package import fails.

The candidates are tried in this order:

1. the executable named by `AAC_METRICS_JAVA_PATH`, so an operator who has
   loaded a Java module keeps it;
2. `java` on `PATH`;
3. `bin/java` in the conda environment that the setup script created.

The resolver prints the path of the first candidate the library accepts on
the first line and the JDK home it belongs to on the second. Its exit status
is zero when a runtime was found, one when none was, and two when the metric
library could not be imported and so nothing could be decided.

### What the setup script does

On a node with no Java at all, the setup script installs one into the conda
environment:

```bash
conda install -y -p "${CONDA_ENV_PATH}" -c conda-forge "openjdk>=8,<14"
```

The range is the metric library's own, not a preference. It is a constraint of
the metric in the same way the `transformers` floor is a constraint of Gemma 4.
A runtime that was already found is never installed over, because the node's
administrator may have installed one the library is happy with.

The three jars are then fetched into `AAC_METRICS_CACHE_PATH`, which
`chui_env.sh` points at scratch, so a few hundred megabytes stay off the home
filesystem:

| Used by | Path under `AAC_METRICS_CACHE_PATH` |
|---|---|
| the PTB tokeniser | `aac-metrics/stanford_nlp/stanford-corenlp-3.4.1.jar` |
| METEOR | `aac-metrics/meteor/meteor-1.5.jar` |
| SPICE | `aac-metrics/spice/spice-1.0.jar` |

They are fetched one at a time, so a download that fails costs the metric it
belongs to and not the other two. That is the same rule the metric stage
follows when it calls the metrics one at a time.

The FENSE, BERTScore and CLAP model downloads are turned off. Those are
gigabytes of weights for metrics this project does not report, and the compute
nodes have no route out to the internet to fetch them later.

The runtime that was found is written into `chui_env.sh` as
`AAC_METRICS_JAVA_PATH` and `JAVA_HOME`, so the batch job scores the captions
on the same tokenisation the setup reported.

### When the automatic install does not work

The conda-forge channel is not always reachable from a login node. If the
setup script reports that it could not install a runtime, load one by hand
and re-run the setup script, which will then find it and carry it into the
job:

```bash
module load applications/eng/java/...
which java
export AAC_METRICS_JAVA_PATH=$(which java)
./setup_chui.sh
```

The resolver tries `AAC_METRICS_JAVA_PATH` first, so the runtime the operator
named is the one the job uses.

## The model weights and the route out

The pipeline loads four checkpoints from the Hugging Face Hub, and the compute
nodes cannot reach it. The second stage of the pipeline died on them in job
57815, after four minutes of retries:

```
httpcore2.ConnectError: [Errno -2] Name or service not known
huggingface_hub.errors.LocalEntryNotFoundError: Cannot find the requested files
    in the local cache and outgoing traffic has been disabled.
```

The four minutes are the worst of it. `transformers` does not fail fast: it
retries five times for each of the six configuration files it looks for, and
only then raises an error whose message names neither the node that failed nor
the node that would have worked. The traceback is then the only thing in the
log, and the one line of it that matters is buried in the middle.

| Checkpoint | Used by |
|---|---|
| `google/gemma-4-E2B-it` | the captioning stages and the fine-tune |
| `sentence-transformers/all-MiniLM-L6-v2` | the retrieval text encoder, on both sides |
| `laion/clap-htsat-unfused` | the audio-text reference ceiling |
| `microsoft/deberta-xlarge-mnli` | BERTScore |

The weights are therefore fetched on the login node, by `setup_chui.sh`, into
the Hugging Face cache on scratch that the compute node reads, and the job
loads them from there. The transfer resumes, so an interrupted fetch is not
lost.

The list of what to fetch is read from the configurations rather than written
out, so a config that names a different checkpoint is fetched and not the one
that happens to be the default. The three pipeline configurations name the
same four models between them, and the union of the three is fetched.

### The order of the steps

The weights reach the cache in one of two ways: fetched from the Hub by
`scripts/fetch_model.py`, or uploaded from somewhere else and laid out by
`scripts/install_model_cache.py`. Which way is used does not change the order
of the steps, and the order matters:

1. **Put the weights in the cache.** Either fetch them or install an upload.
   The fetch skips whatever is already in the cache, so a checkpoint that was
   installed by hand is not downloaded a second time.
2. **Fetch or install the rest.** The three configurations name four
   checkpoints between them, so a fetch covers all four.
3. **Check the cache**, on the login node, before the job is submitted:
   `python scripts/fetch_model.py --cached`. The exit status is **4** while
   anything is missing.
4. **Submit the job.**

`setup_chui.sh` does the first two of these for the weights. It does **not**
install an upload: its ninth step calls `scripts/fetch_model.py`, which
downloads from the Hub. A reader whose environment is already built does not
need to run it again, and running it after an upload without installing that
upload first downloads the same gigabytes a second time and leaves the
uploaded folder unused.

When the environment is already built and the weights have been uploaded, the
whole sequence is:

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

Step 1 comes before step 2 because of what the fetch does with a model it
finds already in the cache: it prints `cached` and moves on. Installed first,
the ten gigabytes of Gemma are transferred once. Fetched first, they are
transferred twice, and the uploaded folder is never read.

`python scripts/fetch_model.py` with no arguments reads `configs/default.yaml`,
which names all four checkpoints. The setup script passes the three
configurations explicitly instead, and the union of them is fetched; the two
agree here.

### The probe and the cache check

```bash
# can this node reach the Hub at all?
python scripts/fetch_model.py --check-only
# huggingface.co is reachable

# what is in the local cache, without touching the network?
python scripts/fetch_model.py --cached
#   cached    google/gemma-4-E2B-it  (the captioning and fine-tuning model)
#   MISSING   laion/clap-htsat-unfused  (the audio-text reference encoder)
```

The exit status is **3** when the Hub cannot be reached and **4** when the
weights are not in the local cache, both distinct from 1, so a wrapper can
tell the network from a failed download and an empty cache from a failed
check.

The cache check is per file, not per model. A snapshot directory that is not
empty can still be missing the chat template or the tokenizer, and the job
would then load the model and fail at the first generated caption, which is a
much worse place to find out.

### Bringing the weights in by hand

The weights can also be downloaded somewhere else and uploaded to the cluster.
This is the path to take when the transfer through the login node is not
wanted, or when the files have already been fetched.

**Which files to upload.** For each checkpoint, the files the loader reads.
The Hub also keeps the same tensors in other runtimes, and those copies are
several gigabytes that nothing in this pipeline reads.

| Checkpoint | Commit | Files to upload | Size |
|---|---|---|---|
| `google/gemma-4-E2B-it` | `3e22461f65e89153144f8adb70e3b8c2cc9845a7` | `config.json`, `generation_config.json`, `chat_template.jinja`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `model.safetensors` | 10.3 GB |
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | `config.json`, `config_sentence_transformers.json`, `modules.json`, `sentence_bert_config.json`, `special_tokens_map.json`, `1_Pooling/config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, `model.safetensors` | 92 MB |
| `laion/clap-htsat-unfused` | `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a` | `config.json`, `preprocessor_config.json`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `pytorch_model.bin` | 618 MB |
| `microsoft/deberta-xlarge-mnli` | `5b07a9086c1dbb79981ff7b05b4d1ad83b3af51c` | `config.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `bpe_encoder.bin`, `pytorch_model.bin` | 3.0 GB |

That is about **14 GB** in total, of which Gemma is 10.3 GB. None of the four
is gated, so no Hub account is needed to download them.

`chat_template.jinja` is not optional. The captioning code applies it to
build the prompt, so a cache that holds the weights but not the template
loads the model and then fails at the first generated caption.

The `1_Pooling/config.json` of the sentence encoder is a file in a
subdirectory, and it has to arrive at that same relative path.

**Give each model a folder of its own.** The file names are not unique across
models: all four checkpoints here have a `config.json`, and three of them have
a `tokenizer.json`. A folder holding the files of two models cannot say which
is which, so the one uploaded last would be installed as both.

**Where to put them.** Upload each checkpoint into a folder of its own, on
scratch, and let the installer lay the cache out:

```bash
# on the login node, once the folders are on scratch
cd ~/clotho_retrieval_workspace
source ~/scratch/clotho_retrieval/chui_env.sh

python scripts/install_model_cache.py \
  --model-id google/gemma-4-E2B-it \
  --source ~/scratch/clotho_retrieval/models/gemma-4-E2B-it \
  --revision 3e22461f65e89153144f8adb70e3b8c2cc9845a7 \
  --cache-dir "$HUGGINGFACE_HUB_CACHE"
```

The `models` directory is one of the ones the setup script creates, so it is
there after `./setup_chui.sh`; the folder named after the model inside it is
the one to create for each upload.

`--cache-dir` is optional; without it the cache is the one `chui_env.sh`
points at, which is the one the job reads. `--revision` is optional too: the
installer takes the commit from a `revision.txt` in the folder, and otherwise
asks the Hub. `--link-mode` is `hardlink` by default, so the ten gigabytes
are linked rather than copied; a link that cannot cross a filesystem falls
back to a copy on its own.

The installer then asks the Hub client whether the cache it just built can be
loaded, and prints what is missing if it cannot. The exit status is **5** when
the cache is incomplete, and `--strict` makes it refuse to install at all
when a file the model needs is absent from the source folder.

**The layout it produces.** The Hub cache is not a folder of model files. It
is a directory per repository, a reference file naming the revision, and a
snapshot directory whose name has to be that same string:

```
$HUGGINGFACE_HUB_CACHE/
└── models--google--gemma-4-E2B-it/
    ├── refs/main                        the commit, and nothing else
    └── snapshots/3e22461f65e89153144f8adb70e3b8c2cc9845a7/
        ├── config.json
        ├── chat_template.jinja
        ├── model.safetensors
        └── ...
```

Two details decide whether the load works, and both were found by asking the
library rather than by reading about it:

- the reference file is read **verbatim**, so a trailing newline becomes part
  of the revision name and names a directory that does not exist. `echo` into
  it breaks the cache; the installer writes it without one;
- the snapshot directory name and the reference have to be the same string. A
  short commit in one and a long one in the other is not found at all.

Either mistake produces the same error as an empty cache, four minutes into
the job, which points at the network rather than at the layout.

**If the upload lands on the cache root.** The cache root is
`$HUGGINGFACE_HUB_CACHE`, which on this cluster is
`/home/couma/scratch/clotho_retrieval/cache/huggingface/hub`. That is the
right place to put the weights and the wrong place to leave them: the loader
looks for a model under `models--<repository>/`, so a file sitting loose in
the cache root is not found at all. The installer accepts the cache root as
the source folder, and in that case

- the files are **moved** into the snapshot rather than linked, so one name
  does not end up standing for two things. A link would mean that a later
  upload overwriting the loose file rewrote the installed model as well;
- only the files this model reads are taken, so the files of another model are
  left where they are, and the tool names them;
- the models already installed are not read back in as if they were the
  download, so a second run does not copy the cache into itself.

Running the installer twice is safe: the second run finds nothing left to
install, finds the cache already complete, and exits cleanly.

```bash
# the upload landed on the cache root itself
python scripts/install_model_cache.py \
  --model-id google/gemma-4-E2B-it \
  --source "$HUGGINGFACE_HUB_CACHE" \
  --revision 3e22461f65e89153144f8adb70e3b8c2cc9845a7
```

### What the job does when the weights are missing

The preflight checks the cache before any stage runs, so the job says so in
its first second rather than four minutes into the captioning stage, and it
says which node would have worked:

```
[pipeline] ERROR: the model weights are not in /home/couma/scratch/clotho_retrieval/cache/huggingface/hub
[pipeline] ERROR: the compute nodes of this cluster have no route out to the internet, so
[pipeline] ERROR: the weights have to be fetched on the login node before the job is
[pipeline] ERROR: submitted:
[pipeline] ERROR:   cd /home/couma/clotho_retrieval_workspace
[pipeline] ERROR:   source /home/couma/scratch/clotho_retrieval/chui_env.sh
[pipeline] ERROR:   python scripts/fetch_model.py
```

The job also runs with `HF_HUB_OFFLINE=1`, so a load that reaches for the Hub
fails immediately instead of retrying. The setting is left overridable, so the
same script can be run by hand on the login node, where the download is
possible.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `sbatch` fails with "Unable to open file .../logs/pipeline_1.out" | the log directory does not exist yet | run `./setup_chui.sh`, or `mkdir -p ~/scratch/clotho_retrieval/logs` |
| `OSError: [Errno 122] Disk quota exceeded` during the install | a cache was written to the home directory | `rm -rf ~/.cache/pip ~/.conda/pkgs` and re-run `./setup_chui.sh`; the script now points the pip and conda caches at scratch before the first download |
| `CUDA available: False` in the job log | the job landed on a node without a GPU | check the partition, `gpulong` and `gpu1` are the GPU ones |
| `nvidia-smi: command not found` | the login node has no driver | use `srun` or a batch job |
| `No module named torch` in the job | the environment was not activated | check that `CONDA_ENV_PATH` points at the scratch environment |
| `conda: command not found` | `conda activate` is a shell function, and a batch job or a non-interactive shell has not loaded it | nothing to do: the job puts the environment on `PATH` itself, and `chui_env.sh` does the same for a shell you drive by hand |
| The job stops with "the environment is not ready" | the install did not finish | the preflight checks torch, transformers and the package before any stage runs; re-run `./setup_chui.sh` |
| The job is killed before the fine-tune ends | the wall clock of the partition is shorter than the request | `gpulong` allows four days, `gpu1` only one; the job log prints the limit the job was given and the limit the partition allows |
| `FileNotFoundError: No LoRA adapter` | the fine-tune stage has not finished | check `runs/gemma4-e2b-lora/adapter_config.json` |
| `transformers` below 5.5.2 in the job | the environment was built by hand | re-run `./setup_chui.sh --recreate` |
| `ModuleNotFoundError: No module named 'torchvision'` in the job log | the Gemma 4 processor imports `torchvision.transforms.v2` at module level, so `AutoProcessor` cannot build a processor without it, and transformers reports the failure one level above the cause | install it on the login node: `pip install --no-cache-dir "torchvision==0.22.1" --index-url https://download.pytorch.org/whl/cu126`; the setup script now installs it with torch and torchaudio, and the environment verifier names it |
| `Could not import module 'Gemma4Processor'` in the job log | the same failure, named the way transformers reports it | the same fix; `scripts/verify_environment.py` imports the processor by name, so a setup run reports the missing package rather than the processor |
| The setup stops at "the environment did not pass scripts/verify_environment.py" | a dependency conflict that is not one of the three known ones, a name the metric stack needs is missing, or a numpy and pyarrow that cannot be used together | the report names the line, the name or the pair; a new conflict means a new release changed a declaration, so look at it before accepting it |
| METEOR and SPICE are recorded as skipped in the caption metrics file | no Java runtime the metric library accepts was found, or the jars were not fetched | re-run `./setup_chui.sh`; the skipped entries are in the results file, so nothing is silently wrong |
| The setup script says "conda could not install a Java runtime" | the conda-forge channel was not reachable from the login node | load a Java module by hand, export `AAC_METRICS_JAVA_PATH=$(which java)` and re-run the setup script; the resolver tries that variable first |
| The setup script says "the metric suite could not be imported, so no runtime was judged" | `aac-metrics` is not installed in the environment | re-run the install step, or check that `AAC_METRICS_CACHE_PATH` is the one the environment reads |
| The score stage fails with a message about `aac-metrics-download` | the jars are not in the cache the job reads | fetch them on the login node: `./setup_chui.sh`, which writes them under `AAC_METRICS_CACHE_PATH` |
| `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4` | pyarrow 26.0.0 refuses numpy 1 from inside its compiled module, and it says so in no metadata, so nothing warns about it at install time | the install caps pyarrow below 26.0.0; re-run `./setup_chui.sh`, and the report names the pair if it is still wrong |
| The job dies with "Device or resource busy" | the shared-memory allocator on a shared node | `chui_env.sh` sets `TORCH_LOADER_SHM_DISABLE=1`; make sure it is sourced |
| The download stalls at 0 bytes | the transfer was interrupted | Zenodo honours range requests, so re-running resumes rather than restarting |
| `Failed to resolve 'zenodo.org'` in the job log | the compute nodes have no route out to the internet, and the login node does | fetch the dataset on the login node: `./setup_chui.sh`, or `python scripts/download_clotho.py --root ~/scratch/clotho_retrieval/data/clotho`, then submit the job again |
| The job stops with "Zenodo cannot be reached from node" | the same, caught by the probe before the transfer starts | the log names the node and the command to run on the login node; the transfer resumes, so a partial download is not lost |
| The setup script stops with "Zenodo cannot be reached from this node" | the setup script was run on a compute node, or the login node needs a proxy | run it on the login node; if the login node cannot reach Zenodo either, set the proxy variables in your shell and run it again, so that they are carried into `chui_env.sh` |
| `Name or service not known` for `huggingface.co` in the job log | the compute nodes have no route out to the internet, and the login node does | fetch the weights on the login node: `python scripts/fetch_model.py`, then submit the job again |
| The job stops with "the model weights are not in" | the weights were never fetched, or they were fetched into a cache the job does not read | fetch them on the login node with `python scripts/fetch_model.py`; the cache has to be the one `chui_env.sh` points at |
| The weights were uploaded but the job still says they are not in | the upload was left in a folder and never installed into the cache | install it with `scripts/install_model_cache.py --source <the folder>`, then run `python scripts/fetch_model.py --cached` to confirm |
| The setup script downloaded the weights again after they were uploaded | the setup script's ninth step calls `scripts/fetch_model.py`, which downloads from the Hub and does not install an upload | install the upload first with `scripts/install_model_cache.py`, then run `python scripts/fetch_model.py`; the fetch skips what is already in the cache |
| `LocalEntryNotFoundError` in the job log | the same, caught by the loader rather than by the preflight | the message now names the model and the command to run on the login node; the job also runs with `HF_HUB_OFFLINE=1`, so it fails in a second rather than after four minutes of retries |
| The setup script stops with "The Hugging Face Hub cannot be reached from this node" | the setup script was run on a compute node, or the login node needs a proxy | run it on the login node; the probe distinguishes a name that does not resolve from a connection that is refused |
| The installer exits with status 5 | a file the model needs is not in the source folder | the message names the file; upload it and run the installer again |
| `LocalEntryNotFoundError` after installing the weights by hand | the reference file and the snapshot directory name do not agree, or the reference file has a trailing newline, so it names a directory that does not exist | install with `scripts/install_model_cache.py`, which writes both from the same string; if the cache was made by hand, write the reference with `printf` and not with `echo` |
| `FileNotFoundError` for a WAV file in the fine-tune stage | the validation audio is missing, and the dataset stage only checked two splits | fetch the whole dataset on the login node; the stage now checks all three splits |
| `ValueError: Waveform peak is 1.101; expected values in [-1, 1]` in the captioning stage | the resampler rings at a discontinuity and pushes the waveform past full scale; a 16-bit file cannot exceed 0.99997, so the overshoot is the resampler's | fixed in the loader, which clips the overshoot back into range and logs it; pull the current code and resubmit |
| `ValueError: ... has a peak of 1.368, past the 1.25 that resampling can explain` | this message was wrong. It came from a ceiling on the *resampled* peak, and the released `driveaway.wav` it named has a decoded peak of exactly 1.000000. A resampler can push a file that never left [-1, 1] to 1.368, and a full-scale white signal reaches 1.763, so no ceiling on the resampled peak can work | the ceiling now sits on the decoded file and is keyed on the sample subtype; the resampled waveform is clipped and never raised. Pull the current code and resubmit |
| `ValueError: ... decoded to a peak of ..., but a PCM_16 file cannot exceed full scale` | the file's samples were never divided by their scale factor | this one is a genuine decoding bug and is raised on purpose; check the file and the decoder rather than clipping it |
| `ValueError: ... has a peak of ..., past the 2.0 a released recording can reach` | a floating-point file whose samples were never divided by 32768, so the file is not a recording at all | this one is a genuine decoding bug and is raised on purpose; check the file and the decoder rather than clipping it |
| `ValueError: ... is 30.00s, above the 30.0s limit` | the limit is applied after resampling, and a resampler does not return exactly the number of samples the ratio implies, so a released clip can land one sample past it | fixed in the loader, which allows `AUDIO_DURATION_TOLERANCE_S` of slack and cuts such a clip to the ceiling, which is where the model truncates it anyway; pull the current code and resubmit |
| `TypeError: unsupported operand type(s) for /: 'str' and 'str'` in the fine-tune stage | YAML has no path type, so a path-typed config field arrived as a string, and the trainer joined it with `/` | the loader now coerces every path-typed field; pull the current code and resubmit |
| `FileNotFoundError: Audio directory ... does not exist` in the fine-tune stage | the audio root does not hold the split directories | `data.root` must be the directory that contains `development/`, `validation/` and `evaluation/`; the trainer is now given that directory directly |
| The fine-tune stage ends at once, with no loss and no steps | the audio root pointed one level too deep, so every clip was skipped and the trainer fitted an empty dataset | `collate_split` now raises `FileNotFoundError` rather than building a dataset with nothing in it |
| `ValueError: Target module Gemma4ClippableLinear(...) is not supported` in the fine-tune stage | the adapter named the projection layers directly, and PEFT matches a bare name as a suffix against every module key in the model, so `q_proj` also reached the vision tower, whose projections are wrapped in a module PEFT cannot wrap | the adapter leaves `target_modules` unset, which lets PEFT apply its Gemma 4 aware defaults, and the towers are excluded by name; pull the current code and resubmit |
| `ValueError: Setting tune_audio_encoder is not supported` | Gemma 4 wraps every tower projection in `Gemma4ClippableLinear`, an `nn.Module` wrapper that PEFT cannot wrap | the towers stay frozen; leave `tune_audio_encoder` and `tune_vision_encoder` false |
| `AttributeError: 'AudioCaptionCollator' object has no attribute '_tokenizer'` in the fine-tune stage | the constructor stored the tokenizer as `self.tokenizer` and then read it back as `self._tokenizer`, and the collator had no test at all | fixed: the constructor reads the attribute it stores, and `tests/test_finetune_collator.py` covers it; pull the current code and resubmit |
| `AttributeError: 'TrainingOutcome' object has no attribute 'final_loss'` in the fine-tune stage | the summary asked the outcome for three names it does not have, so the crash landed after the training had finished and the adapter was already written | fixed: the summary reads `train_loss` and the outcome's own `cost`; pull the current code and resubmit |
| ``TypeError: `train_dataset` must be a `Dataset` or `IterableDataset`, got `AudioCaptionDataset`.`` in the fine-tune stage | TRL 1.10.0 added a type check to `SFTTrainer`, and the floor is `trl >= 1.4.0` with no upper bound, so the cluster installed a release that refuses a plain in-memory list of records | fixed: the trainer is handed an Arrow table of record indices and the collator resolves each index back to the record in the in-memory store, so the audio is never copied into Arrow; pull the current code and resubmit |
| ``ValueError: Expected 'attention_mask' or 'position_ids' in inputs.`` in the fine-tune stage | TRL 1.16 counts the tokens of every batch to report a throughput figure and refuses a batch that carries neither an attention mask nor position ids | fixed: the collator guarantees an attention mask on every batch, and refuses to guess one when the padding token and the end-of-sequence token are the same id; pull the current code and resubmit |
| ``TypeError: Object of type PosixPath is not JSON serializable`` at the end of the fine-tune stage | the outcome file carries a copy of the training configuration, and that configuration declares its output directory as a `Path`; the record of the run is the last thing the stage writes, so the crash landed after the adapter was saved and the GPU hours were spent | fixed: the outcome is made JSON-safe before it is written; the stage now skips on the outcome file rather than on the adapter, so the run is repeated and the record exists; pull the current code and resubmit |
| `Initial loss 6.74 is below the expected 10.0-20.0 range ... the audio was dropped` in the fine-tune stage | this warning was wrong, and it reasoned backwards: a caption cannot be predicted from the prompt alone, so a run whose audio never arrived starts *higher*, near `ln(V)`, not lower. The first real run was reported as broken five times for a loss that is what an audio-grounded run looks like | fixed: the loss check reports only a loss that is too high, and whether the audio arrived is measured from the trainer's token counts. The first real run carried 673 tokens per record against the 570 the clip durations imply, so the audio was there |
| The log is 16,359 warnings long | transformers warns once per call when a processor argument is passed as a plain keyword rather than inside `processor_kwargs` | fixed: the padding travels inside `processor_kwargs`; the processor receives exactly what it received before and the warning does not appear |
| The summary log says a stage FAILED but not why | Slurm sends stdout and stderr to two files, and the traceback was only in the second one | fixed: the summary log now carries the traceback, and each stage keeps its own log under `~/scratch/clotho_retrieval/logs/stage_<name>.log`; for an older job, `tail -n 60 ~/scratch/clotho_retrieval/logs/pipeline_<jobid>.err` |
| A captioning run started again at the first clip | the stage saved nothing until the end, so a failure near the end of 1,045 clips threw away all of it | fixed: the stage writes a checkpoint after every batch and resumes from it; a checkpoint under different settings is ignored rather than reused |
| Out of disk on scratch | the dataset, the weights and the results all live there | `du -sh ~/scratch/clotho_retrieval/*` |

## Working by hand

```bash
source ~/scratch/clotho_retrieval/chui_env.sh
cd ~/clotho_retrieval_workspace

# an interactive GPU session
srun --partition=gpulong --gres=gpu:1 --cpus-per-task=16 --mem=64G \
     --time=02:00:00 --pty bash -i

# inside it
python scripts/run_captioning.py --config configs/zeroshot.yaml --condition zero_shot --limit 20
python -m clotho_retrieval.cli check
```

Sourcing `chui_env.sh` is all the setup there is. The file puts the
environment's `bin` directory at the front of `PATH`, which is what
`conda activate` does, and that is the only part of it a script needs.

The reason it is done that way is that `conda activate` is a shell
function, not a program. It is defined when conda's `activate` script is
sourced, and a non-interactive shell never sources it. A batch job that
called `conda activate` died in its first second with `conda: command not
found`, and then with `python: command not found`, because the
environment's `bin` directory was never on `PATH` at all. A `PATH` entry
works in every shell: an interactive one, a batch one, and the `srun` of
the compute node check.

`clotho_retrieval.cli check` prints the environment fingerprint, the installed
modelling versions and which Clotho files are present. It needs no GPU and
no dataset, so it is the fastest way to confirm an environment is sane.
