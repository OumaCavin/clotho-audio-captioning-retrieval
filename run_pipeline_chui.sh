#!/usr/bin/env bash
#
# Run the whole Clotho retrieval pipeline on the KENET CHUI cluster.
#
# The stages run in order, and every stage is skipped when its output is
# already there. That makes the script safe to resubmit: a job that hit the
# wall clock can be started again and it will pick up where it stopped.
#
# Stages:
#   dataset        download Clotho v2.1 if the audio is not there yet
#   caption_zero   caption the evaluation split with the base model
#   finetune       LoRA fine-tune Gemma 4 E2B
#   caption_ft     caption the evaluation split with the adapter attached
#   score          captioning metrics for both conditions
#   retrieve       retrieval evaluation and the paired comparison
#   failures       failure analysis for both conditions
#   figures        render the report figures
#
# Usage:
#   sbatch run_pipeline_chui.sh
#   STAGES="caption_zero score" sbatch run_pipeline_chui.sh
#   LIMIT=50 sbatch run_pipeline_chui.sh
#   WITH_CLAP=1 STAGES="retrieve" sbatch run_pipeline_chui.sh
#
# Environment variables:
#   STAGES         space separated list of stages to run (default: all)
#   LIMIT          caption and train on this many clips only (smoke test)
#   FORCE          set to 1 to redo stages whose output already exists
#   AUTO_RESUBMIT  set to 1 to resubmit the job if the run is incomplete
#   MAX_RESUBMITS  how many times to resubmit (default 3)
#   WITH_CLAP      set to 1 to also measure the dedicated audio-text model
#                  (default 0)
#
# The GPU partitions of this cluster have different wall clock limits: gpu1
# allows one day, gpulong four days and cpulong eight. The pipeline needs up
# to two days, so it asks for gpulong. A job that requests more time than its
# partition allows is not admitted, and a job admitted with a clamped limit
# is killed before the fine-tune finishes.
#
# The output paths below are absolute, so the job can be submitted from any
# directory. The directory has to exist before the job starts, because Slurm
# opens the log file before it runs the script; setup_chui.sh creates it.
#SBATCH --job-name=clotho-pipeline
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/couma/scratch/clotho_retrieval/logs/pipeline_%j.out
#SBATCH --error=/home/couma/scratch/clotho_retrieval/logs/pipeline_%j.err
#SBATCH --open-mode=append
#SBATCH --mail-type=END,FAIL,TIME_LIMIT
#SBATCH --mail-user=cavin.otieno@students.uonbi.ac.ke

set -uo pipefail

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
SCRATCH_ROOT="${SCRATCH_ROOT:-${HOME}/scratch/clotho_retrieval}"
CONDA_ENV_PATH="${CONDA_ENV_PATH:-${SCRATCH_ROOT}/conda_local/envs/clotho_retrieval}"
ENV_FILE="${ENV_FILE:-${SCRATCH_ROOT}/chui_env.sh}"

# The Clotho data directory. It is relative on purpose: the checkout links
# data/ to the scratch filesystem, and the configs use the same relative
# path, so the downloader and the loaders can never disagree about where the
# dataset is. The absolute scratch path is what the login node is told to
# write to, and the two are the same directory through the link.
CLOTHO_ROOT="${CLOTHO_ROOT:-data/clotho}"

ALL_STAGES="dataset caption_zero finetune caption_ft score retrieve failures figures"
STAGES="${STAGES:-${ALL_STAGES}}"
LIMIT="${LIMIT:-}"
FORCE="${FORCE:-0}"
AUTO_RESUBMIT="${AUTO_RESUBMIT:-0}"
MAX_RESUBMITS="${MAX_RESUBMITS:-3}"

# Whether the retrieval stage also measures the dedicated audio-text model.
#
# The report reserves a row for that system, because it is the reference point
# the caption-based rows are read against: it embeds the waveform directly and
# never sees a caption, so it bounds what a caption pipeline can reach. The
# row is empty unless this is set to 1, because the model reads the audio
# gallery rather than the captions and is the one part of the stage that needs
# the audio-text checkpoint to be on the cluster.
#
# It is measured once per run, not once per condition: it does not depend on
# the condition, so measuring it twice would encode the whole gallery twice
# and bill the stage twice for the same number.
WITH_CLAP="${WITH_CLAP:-0}"

if [ -f "${ENV_FILE}" ]; then
  # shellcheck disable=SC1090
  . "${ENV_FILE}"
fi

# The job runs offline.
#
# The compute nodes of this cluster have no route out to the internet, so a
# load that reaches for the Hub retries five times for each of the six
# configuration files it looks for, which takes about four minutes, and
# then fails with a message that names neither the node that failed nor the
# one that would have worked. Offline mode makes the load read the cache
# and nothing else, so a missing checkpoint is reported in a second and the
# cache check in the preflight has already named the checkpoint.
#
# The setting is left overridable so that the script can also be run by hand
# on the login node, where the download is possible.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export SCRATCH_ROOT
export PYTHONPATH="${SCRIPT_PATH%/run_pipeline_chui.sh}/src${PYTHONPATH:+:${PYTHONPATH}}"

REPO_DIR="${CLOTHO_REPO_DIR:-${SCRIPT_PATH%/run_pipeline_chui.sh}}"
cd "${REPO_DIR}" || exit 1

# Artefact paths. These match what the configs and the scripts write.
CAPTIONS_ZERO="results/zeroshot/captions_zero_shot_evaluation.json"
CAPTIONS_FT="results/finetuned/captions_fine_tuned_evaluation.json"
ADAPTER_MARKER="runs/gemma4-e2b-lora/adapter_config.json"
FINETUNE_MARKER="runs/gemma4-e2b-lora/training_outcome.json"
SUMMARY="results/retrieval_summary.json"
RETRIEVAL_ZERO="results/retrieval_zero_shot_evaluation.json"
RETRIEVAL_FT="results/retrieval_fine_tuned_evaluation.json"
CAPTION_METRICS_ZERO="results/caption_metrics_zero_shot_evaluation.json"
CAPTION_METRICS_FT="results/caption_metrics_fine_tuned_evaluation.json"
FAILURES_ZERO="results/failures_gemma4_e2b_zero_shot_dense.json"
FAILURES_FT="results/failures_gemma4_e2b_fine_tuned_dense.json"
# The report reads its figures from reports/figures/, and that is the one place
# the PNGs are tracked. Writing them to the top-level figures/ instead left the
# report with panels that resolved to nothing, because that directory is
# scratch and is not committed.
FIGURES_DIR="reports/figures"

FAILED_STAGES=""
COMPLETED_STAGES=""

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

log()  { printf '%s [pipeline] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
fail() { printf '%s [pipeline] ERROR: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >&2; }

stage_requested() {
  case " ${STAGES} " in
    *" $1 "*) return 0 ;;
    *) return 1 ;;
  esac
}

# A stage is skipped when its output exists, unless FORCE is set.
should_skip() {
  local artefact="$1"
  if [ "${FORCE}" = "1" ]; then
    return 1
  fi
  [ -e "${artefact}" ]
}

# Whether a saved evaluation still describes the captions it was computed
# from.
#
# "The file exists" is not enough. An evaluation older than its captions
# describes the previous captions, and reusing it would report the previous
# run's numbers under the current run's name, which is worse than not having
# a number at all.
evaluation_is_current() {
  local captions="$1" evaluations="$2"
  [ -e "${evaluations}" ] || return 1
  if [ -e "${captions}" ] && [ "${captions}" -nt "${evaluations}" ]; then
    return 1
  fi
  return 0
}

# Whether a failure report still describes the retrieval it was computed from.
#
# The report is derived from the retrieval evaluation and the captions, so a
# report older than either of them describes a run that is no longer on disk.
# The stage is then run again rather than left to describe the wrong ranks,
# and the report that is already there is kept when it is still the truth.
failure_report_is_current() {
  local report="$1" evaluation="$2" captions="$3"
  [ -e "${report}" ] || return 1
  [ -e "${evaluation}" ] || return 1
  if [ "${evaluation}" -nt "${report}" ]; then
    return 1
  fi
  if [ -e "${captions}" ] && [ "${captions}" -nt "${report}" ]; then
    return 1
  fi
  return 0
}

mark_done() { COMPLETED_STAGES="${COMPLETED_STAGES} $1"; }
mark_failed() { FAILED_STAGES="${FAILED_STAGES} $1"; }

# Whether a saved retrieval evaluation already holds the dedicated audio-text
# system.
#
# "The evaluation is on disk" is not the same as "the evaluation holds every
# system the report has a row for". A stage that skips because its output
# exists cannot notice that its output is missing a row the reader was
# promised, so the check is made here: when the dedicated audio-text model was
# asked for and the saved evaluation does not hold it, the evaluation is
# re-run rather than reused.
#
# The name the system is recorded under is read from the package, so the
# script and the report cannot disagree about it. The literal is the
# fallback for the case where the package cannot be imported, which is the
# only case where the answer does not matter much anyway.
clap_system_name() {
  python -c 'from clotho_retrieval.constants import CLAP_SYSTEM_NAME; print(CLAP_SYSTEM_NAME)' \
    2>/dev/null || printf '%s\n' "clap_dense"
}

evaluation_has_clap() {
  local evaluations="$1"
  local system
  [ -e "${evaluations}" ] || return 1
  system="$(clap_system_name)"
  python -c '
import json, sys
path, system = sys.argv[1], sys.argv[2]
try:
    payload = json.loads(open(path, encoding="utf-8").read())
except (OSError, ValueError):
    raise SystemExit(1)
raise SystemExit(0 if system in (payload.get("ranks") or {}) else 1)
' "${evaluations}" "${system}" 2>/dev/null
}

# Run a stage and keep everything it printed.
#
# The stage functions write their progress to stdout and their failures to
# stderr, and Slurm sends those to two different files. A summary log that
# is pasted on its own then says that a stage failed without saying why,
# and the reason has to be fetched from a second file before the failure
# can be acted on.
#
# The output of the stage is therefore teed into the summary log and into a
# file of its own, and the tail of that file is echoed when the stage
# fails. One pasted file then answers both questions: what happened, and
# why.
#
# The status of the stage is read from PIPESTATUS rather than from the
# pipeline, because tee succeeds even when the stage does not.
run_stage() {
  local stage="$1"
  local stage_log="${SCRATCH_ROOT}/logs/stage_${stage}.log"
  local status=0

  mkdir -p "${SCRATCH_ROOT}/logs"
  : > "${stage_log}"
  log "stage ${stage}: running, its output is kept in ${stage_log}"
  "stage_${stage}" 2>&1 | tee -a "${stage_log}"
  status="${PIPESTATUS[0]}"
  if [ "${status}" -ne 0 ]; then
    fail "stage ${stage} exited with status ${status}"
    fail "the last lines of ${stage_log}:"
    tail -n 25 "${stage_log}" 2>/dev/null | while IFS= read -r line; do
      fail "  ${line}"
    done
  fi
  return "${status}"
}

# Whether the Clotho audio is already on disk.
#
# All three splits are needed, not two. The fine-tune stage trains on the
# development split and evaluates on the validation split after every epoch,
# and the captioning stages use the evaluation split. A check that only
# looked at the development and evaluation directories would pass with the
# validation audio missing, and the fine-tune stage would then fail hours
# into the run.
#
# A split counts as present when its directory holds at least a hundred WAV
# files. The threshold is not a claim about the split size, which is 1,045
# or 3,839 clips: it is there to tell a finished extraction from an
# interrupted one, which is the failure that actually happens.
clotho_audio_is_present() {
  local split count
  for split in development validation evaluation; do
    if [ ! -d "${CLOTHO_ROOT}/${split}" ]; then
      log "dataset: ${split} has no directory under ${CLOTHO_ROOT}, so its audio is not there"
      return 1
    fi
    count="$(find "${CLOTHO_ROOT}/${split}" -maxdepth 1 -name '*.wav' 2>/dev/null | wc -l)"
    if [ "${count}" -lt 100 ]; then
      log "dataset: ${split} has only ${count} wav files, which is not a complete extraction"
      return 1
    fi
  done
  return 0
}

# The free space of each filesystem. The job downloads the dataset, the model
# weights and the captions, so it is worth knowing up front how much room
# there is on each side.
report_space() {
  df -h "${HOME}" 2>/dev/null | tail -n 1 | \
    awk '{printf "    %-8s %-26s %8s used of %8s, %8s free (%s)\n", "home", $1, $3, $2, $4, $5}'
  df -h "${SCRATCH_ROOT}" 2>/dev/null | tail -n 1 | \
    awk '{printf "    %-8s %-26s %8s used of %8s, %8s free (%s)\n", "scratch", $1, $3, $2, $4, $5}'
}

# A Slurm wall clock is written D-HH:MM:SS when it is a day or more and
# HH:MM:SS when it is not, and MM:SS when it is under an hour. It is turned
# into minutes so that the limit the job was given and the limit its
# partition allows can be compared with each other.
time_to_minutes() {
  printf '%s\n' "$1" | awk '{
    clock = $0
    days = 0
    if (index(clock, "-") > 0) {
      split(clock, parts, "-")
      days = parts[1]
      clock = parts[2]
    }
    count = split(clock, parts, ":")
    if (count == 3) { h = parts[1]; m = parts[2]; s = parts[3] }
    else if (count == 2) { h = 0; m = parts[1]; s = parts[2] }
    else { h = 0; m = 0; s = parts[1] }
    printf "%d\n", days * 1440 + h * 60 + m + int((s + 59) / 60)
  }'
}

# The environment's bin directory goes on PATH, once.
#
# A conda environment is activated by putting its bin directory at the front
# of PATH. That is all `conda activate` does, and it is the part that a
# script needs, so the script does it directly. `conda activate` itself
# needs the conda shell function, which a non-interactive shell does not
# have.
put_environment_on_path() {
  case ":${PATH}:" in
    *":${CONDA_ENV_PATH}/bin:"*) ;;
    *) export PATH="${CONDA_ENV_PATH}/bin:${PATH}" ;;
  esac
  export CONDA_PREFIX="${CONDA_ENV_PATH}"
}

# The model weights are checked before the first stage, because a job that
# discovers the weights are missing discovers it four minutes into the
# captioning stage, after the retry storm that a missing cache causes.
#
# The check touches no network: a compute node cannot ask the Hub anything,
# and the answer it can give is the one that matters, which is whether the
# cache on scratch holds the checkpoints the stages are about to load.
check_model_cache() {
  local status=0
  python scripts/fetch_model.py --cached \
    --config configs/default.yaml \
    --config configs/zeroshot.yaml \
    --config configs/finetune.yaml || status=$?
  if [ "${status}" -eq 4 ]; then
    fail "the model weights are not in ${HUGGINGFACE_HUB_CACHE:-the Hugging Face cache}"
    fail "the compute nodes of this cluster have no route out to the internet, so"
    fail "the weights have to be fetched on the login node before the job is"
    fail "submitted:"
    fail "  cd ${REPO_DIR}"
    fail "  source ${ENV_FILE}"
    fail "  python scripts/fetch_model.py"
    fail "The transfer resumes, and the job finds the weights once they are there."
    return 1
  fi
  if [ "${status}" -ne 0 ]; then
    fail "the model cache check failed with exit status ${status}"
    return 1
  fi
  return 0
}

# The environment is checked before any stage runs. An environment that was
# left half installed by a failed setup is the failure mode that costs the
# most: the job starts, allocates a GPU, downloads the dataset and the model
# weights, and only then discovers that torch is not there. The check takes
# a second and saves the whole allocation.
preflight() {
  local problems=0

  if ! python -c "import torch" >/dev/null 2>&1; then
    fail "torch is not installed in ${CONDA_ENV_PATH}"
    problems=1
  else
    log "torch $(python -c 'import torch; print(torch.__version__)')"
  fi

  if ! python -c "import transformers" >/dev/null 2>&1; then
    fail "transformers is not installed in ${CONDA_ENV_PATH}"
    problems=1
  else
    log "transformers $(python -c 'import transformers; print(transformers.__version__)')"
  fi

  if ! python -c "import clotho_retrieval" >/dev/null 2>&1; then
    fail "the project package is not importable; check PYTHONPATH"
    problems=1
  fi

  if [ "${problems}" -ne 0 ]; then
    fail "the environment is not ready. Run ./setup_chui.sh, then submit the job again."
    exit 1
  fi

  # The weights are checked once the environment is known to be sound,
  # because a check that runs against a broken interpreter says nothing.
  check_model_cache || exit 1
}

# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------

log "job ${SLURM_JOB_ID:-none} on node ${SLURM_NODELIST:-none}, partition ${SLURM_JOB_PARTITION:-none}"
log "stages requested: ${STAGES}"
log "repository: ${REPO_DIR}"
log "scratch root: ${SCRATCH_ROOT}"

# The wall clock the partition allows and the wall clock the job was given
# are worth comparing explicitly. A request that is larger than the
# partition allows is either refused or clamped, and a job that is killed
# at the limit leaves an incomplete run that has to be resubmitted.
#
# The limit the job was given is read from scontrol, because that is the
# limit Slurm will enforce. The limit this script asked for is read from its
# own directive, and it is the one the partition is compared against.
REQUESTED_TIME="$(sed -n 's/^#SBATCH --time=\(.*\)$/\1/p' "${SCRIPT_PATH}" | head -n 1)"
GIVEN_TIME="${REQUESTED_TIME}"
if command -v scontrol >/dev/null 2>&1 && [ -n "${SLURM_JOB_ID:-}" ]; then
  REPORTED_TIME="$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null \
    | sed -n 's/.*TimeLimit=\([^ ]*\).*/\1/p')"
  if [ -n "${REPORTED_TIME}" ]; then
    GIVEN_TIME="${REPORTED_TIME}"
  fi
fi
if [ -n "${SLURM_JOB_PARTITION:-}" ] && command -v scontrol >/dev/null 2>&1; then
  MAXTIME="$(scontrol show partition "${SLURM_JOB_PARTITION}" 2>/dev/null \
    | sed -n 's/.*MaxTime=\([^ ]*\).*/\1/p')"
  if [ -n "${MAXTIME}" ]; then
    log "partition ${SLURM_JOB_PARTITION} allows ${MAXTIME}; this job was given ${GIVEN_TIME:-unknown}"
    if [ -n "${REQUESTED_TIME}" ]; then
      ALLOWED_MINUTES="$(time_to_minutes "${MAXTIME}")"
      REQUESTED_MINUTES="$(time_to_minutes "${REQUESTED_TIME}")"
      # A partition with no limit of its own is written UNLIMITED, and that
      # is not a number of minutes. Nothing is clamped there, so there is
      # nothing to compare.
      if [ "${ALLOWED_MINUTES}" -gt 0 ] && [ "${REQUESTED_MINUTES}" -gt "${ALLOWED_MINUTES}" ]; then
        log "WARNING: the job asked for ${REQUESTED_TIME} while the partition allows ${MAXTIME}."
        log "WARNING: Slurm refuses such a request or clamps it, and a job that is killed at the"
        log "WARNING: limit leaves an incomplete run behind, so lower --time or ask for a longer"
        log "WARNING: partition."
      fi
    fi
  fi
fi

if [ -f "${ENV_FILE}" ]; then
  log "sourced ${ENV_FILE}"
else
  log "WARNING: ${ENV_FILE} not found, run ./setup_chui.sh first"
fi

# The environment is put on PATH rather than activated with `conda activate`.
#
# A Slurm job runs a non-interactive shell, and the conda shell function is
# not loaded there. `conda activate` in that shell fails with "conda: command
# not found", and the job then dies with "python: command not found" as
# well, because the environment's bin directory was never on PATH and the
# preflight finds no torch. Putting the bin directory on PATH is the part
# of the activation that matters, and it works in every shell.
if [ -d "${CONDA_ENV_PATH}/bin" ]; then
  put_environment_on_path
  log "environment: ${CONDA_ENV_PATH}"
else
  fail "no conda environment at ${CONDA_ENV_PATH}; run ./setup_chui.sh first"
  exit 1
fi

log "python: $(command -v python 2>/dev/null) $(python --version 2>&1)"

if command -v nvidia-smi >/dev/null 2>&1; then
  log "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ' ')"
else
  log "WARNING: nvidia-smi is not available on this node"
fi

mkdir -p "${SCRATCH_ROOT}/logs" "${TMPDIR:-${SCRATCH_ROOT}/tmp}"

log "free space:"
report_space

preflight

# --------------------------------------------------------------------------
# Stage functions
# --------------------------------------------------------------------------

stage_dataset() {
  log "dataset: checking for the Clotho audio"
  if clotho_audio_is_present; then
    local n
    n="$(find "${CLOTHO_ROOT}" -name '*.wav' 2>/dev/null | wc -l)"
    log "dataset: ${n} wav files already present, skipping"
    return 0
  fi

  # The compute nodes of this cluster do not always have a route out to the
  # internet, and the login node does. The check below costs a second and
  # says which of the two it is, so the job fails with an instruction
  # instead of a urllib3 traceback that names neither the host nor the
  # remedy.
  log "dataset: checking that Zenodo can be reached from this node"
  local status=0
  python scripts/download_clotho.py --root "${CLOTHO_ROOT}" --check-only || status=$?
  if [ "${status}" -eq 3 ]; then
    fail "dataset: Zenodo cannot be reached from node ${SLURM_NODELIST:-this node}."
    fail "dataset: the login node has the route out, so fetch the dataset there:"
    fail "dataset:   cd ${REPO_DIR}"
    fail "dataset:   source ${ENV_FILE}"
    fail "dataset:   python scripts/download_clotho.py --root ${SCRATCH_ROOT}/data/clotho"
    fail "dataset: and submit the job again. The transfer resumes, and the job"
    fail "dataset: skips the download once the audio is in place."
    return 1
  fi

  log "dataset: downloading Clotho v2.1, about 7 GiB"
  python scripts/download_clotho.py --root "${CLOTHO_ROOT}"
}

stage_caption_zero() {
  if should_skip "${CAPTIONS_ZERO}"; then
    log "caption_zero: ${CAPTIONS_ZERO} exists, skipping"
    return 0
  fi
  log "caption_zero: captioning the evaluation split with the base model"
  if [ -n "${LIMIT}" ]; then
    python scripts/run_captioning.py --config configs/zeroshot.yaml --condition zero_shot --limit "${LIMIT}"
  else
    python scripts/run_captioning.py --config configs/zeroshot.yaml --condition zero_shot
  fi
}

stage_finetune() {
  # The stage is complete when the outcome file is there, not when the
  # adapter is. The adapter is written first and the outcome last, so an
  # adapter on its own means a run that died after the training and before
  # it could record what the training cost. The outcome file is what the
  # report reads for the fine-tuning cost, and it is what says the GPU hours
  # were spent. Skipping on the adapter would leave the report with the
  # zero-shot condition and no fine-tuned one, with nothing in the log to
  # explain why.
  if should_skip "${FINETUNE_MARKER}"; then
    log "finetune: ${FINETUNE_MARKER} exists, skipping"
    return 0
  fi
  log "finetune: LoRA fine-tuning Gemma 4 E2B"
  if [ -n "${LIMIT}" ]; then
    python scripts/run_finetune.py --config configs/finetune.yaml --limit "${LIMIT}"
  else
    python scripts/run_finetune.py --config configs/finetune.yaml
  fi
}

stage_caption_ft() {
  if should_skip "${CAPTIONS_FT}"; then
    log "caption_ft: ${CAPTIONS_FT} exists, skipping"
    return 0
  fi
  if [ ! -e "${ADAPTER_MARKER}" ]; then
    fail "caption_ft: no adapter at ${ADAPTER_MARKER}, the fine-tune stage did not finish"
    return 1
  fi
  log "caption_ft: captioning the evaluation split with the adapter attached"
  if [ -n "${LIMIT}" ]; then
    python scripts/run_captioning.py --config configs/finetune.yaml --condition fine_tuned --limit "${LIMIT}"
  else
    python scripts/run_captioning.py --config configs/finetune.yaml --condition fine_tuned
  fi
}

stage_score() {
  log "score: captioning metrics for both conditions"
  # The caption file is passed explicitly because the two conditions live in
  # different output directories, one per config.
  #
  # The exit status is collected rather than swallowed. The captioning scores
  # are half of what the report claims, and a run that scores one condition
  # and fails on the other has to say so. A stage that reported success while
  # its metric had failed is how a whole job came back with an empty error
  # file and half a deliverable missing.
  local status=0
  if [ -e "${CAPTIONS_ZERO}" ]; then
    python -m clotho_retrieval.cli --config configs/default.yaml score \
      --condition zero_shot --captions "${CAPTIONS_ZERO}" || status=1
  fi
  if [ -e "${CAPTIONS_FT}" ]; then
    python -m clotho_retrieval.cli --config configs/default.yaml score \
      --condition fine_tuned --captions "${CAPTIONS_FT}" || status=1
  fi
  if [ "${status}" -ne 0 ]; then
    fail "score: the captioning metrics failed for at least one condition"
  fi
  return "${status}"
}

stage_retrieve() {
  # The retrieval stage produces two things. The evaluations are the per-query
  # ranks of every query under every system, and they need the encoder and the
  # whole gallery. The summary is derived from those ranks and costs a
  # bootstrap instead of a forward pass.
  #
  # The stage therefore checks the evaluations and not the summary. A stage
  # that skips because its own output exists keeps whatever the last run
  # wrote, written by whatever code ran then, and the figures read the
  # summary: that is how a summary written before the bootstrap histograms
  # existed survived a later run of the figures stage, which then had no
  # histograms to draw.
  local conditions=()
  local caption_args=()
  if [ -e "${CAPTIONS_ZERO}" ] && [ -e "${CAPTIONS_FT}" ]; then
    conditions=(zero_shot fine_tuned)
    caption_args=(--captions "${CAPTIONS_ZERO}" "${CAPTIONS_FT}")
  elif [ -e "${CAPTIONS_ZERO}" ]; then
    conditions=(zero_shot)
    caption_args=(--captions "${CAPTIONS_ZERO}")
  elif [ -e "${CAPTIONS_FT}" ]; then
    conditions=(fine_tuned)
    caption_args=(--captions "${CAPTIONS_FT}")
  else
    fail "retrieve: no caption files to evaluate"
    return 1
  fi

  # An evaluation that is older than the captions it was computed from does
  # not describe them any more, and reusing it would report the previous
  # run's numbers.
  local current=1
  if [ "${FORCE}" = "1" ]; then
    current=0
  fi
  for condition in "${conditions[@]}"; do
    case "${condition}" in
      zero_shot)
        evaluation_is_current "${CAPTIONS_ZERO}" "${RETRIEVAL_ZERO}" || current=0
        ;;
      fine_tuned)
        evaluation_is_current "${CAPTIONS_FT}" "${RETRIEVAL_FT}" || current=0
        ;;
    esac
  done

  # The dedicated audio-text model is asked for explicitly, so an evaluation
  # that does not hold it is not the evaluation that was asked for, whatever
  # its timestamps say. The stage is then run again instead of rebuilding a
  # summary from an evaluation that is missing the row the reader was
  # promised.
  local clap_args=()
  if [ "${WITH_CLAP}" = "1" ]; then
    clap_args=(--with-clap)
    if [ "${current}" -eq 1 ]; then
      for condition in "${conditions[@]}"; do
        case "${condition}" in
          zero_shot)
            evaluation_has_clap "${RETRIEVAL_ZERO}" || current=0
            ;;
          fine_tuned)
            evaluation_has_clap "${RETRIEVAL_FT}" || current=0
            ;;
        esac
      done
      if [ "${current}" -eq 0 ]; then
        log "retrieve: the saved evaluation has no dedicated audio-text system, so the stage runs again"
      fi
    fi
  fi

  if [ "${current}" -eq 1 ]; then
    log "retrieve: the evaluations are on disk, rebuilding the summary from them"
    python scripts/rebuild_retrieval_summary.py --config configs/default.yaml \
      --conditions "${conditions[@]}"
    return $?
  fi

  log "retrieve: evaluating ${conditions[*]} and the paired comparison"
  # Both conditions go into one run, because the zero-shot versus fine-tuned
  # contrast is a paired bootstrap over clips and needs both caption sets in
  # the same process.
  python scripts/run_retrieval_eval.py --config configs/default.yaml \
    --conditions "${conditions[@]}" "${caption_args[@]}" ${clap_args[@]+"${clap_args[@]}"}
}

stage_failures() {
  log "failures: categorising the retrieval failures"
  local status=0
  local conditions=()
  if [ -e "${CAPTIONS_ZERO}" ]; then
    conditions+=(zero_shot)
  fi
  if [ -e "${CAPTIONS_FT}" ]; then
    conditions+=(fine_tuned)
  fi
  if [ "${#conditions[@]}" -eq 0 ]; then
    fail "failures: there are no captions to analyse"
    return 1
  fi
  for condition in "${conditions[@]}"; do
    local report evaluation captions
    case "${condition}" in
      zero_shot)
        report="${FAILURES_ZERO}"
        evaluation="${RETRIEVAL_ZERO}"
        captions="${CAPTIONS_ZERO}"
        ;;
      fine_tuned)
        report="${FAILURES_FT}"
        evaluation="${RETRIEVAL_FT}"
        captions="${CAPTIONS_FT}"
        ;;
    esac
    if failure_report_is_current "${report}" "${evaluation}" "${captions}"; then
      log "failures: ${report} is on disk and describes the current retrieval, skipping ${condition}"
      continue
    fi
    python scripts/run_failure_analysis.py --config configs/default.yaml \
      --condition "${condition}" --captions "${captions}" || status=1
  done
  if [ "${status}" -ne 0 ]; then
    fail "failures: the failure analysis failed for at least one condition"
  fi
  return "${status}"
}

stage_figures() {
  log "figures: rendering the report figures"
  # The figures come from the JSON on disk, so this stage never needs a GPU.
  # The script skips a panel whose input is missing and exits non-zero only
  # when it could not render anything at all, which is what this stage
  # reports.
  python scripts/make_figures.py \
    --results results results/zeroshot results/finetuned \
    --out "${FIGURES_DIR}"
}

# --------------------------------------------------------------------------
# Run the stages
# --------------------------------------------------------------------------

for stage in ${ALL_STAGES}; do
  if ! stage_requested "${stage}"; then
    log "stage ${stage}: not requested, skipping"
    continue
  fi
  log "stage ${stage}: starting"
  if run_stage "${stage}"; then
    mark_done "${stage}"
    log "stage ${stage}: done"
  else
    mark_failed "${stage}"
    log "stage ${stage}: FAILED"
  fi
  if [ -n "${FAILED_STAGES}" ]; then
    fail "stopping after the failure of:${FAILED_STAGES}"
    break
  fi
done

# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

log "completed:${COMPLETED_STAGES}"
if [ -n "${FAILED_STAGES}" ]; then
  fail "failed:${FAILED_STAGES}"
fi

log "artefacts:"
for artefact in "${CAPTIONS_ZERO}" "${CAPTIONS_FT}" "${ADAPTER_MARKER}" "${FINETUNE_MARKER}" "${SUMMARY}" \
                 "${RETRIEVAL_ZERO}" "${RETRIEVAL_FT}" \
                 "${CAPTION_METRICS_ZERO}" "${CAPTION_METRICS_FT}" \
                 "${FAILURES_ZERO}" "${FAILURES_FT}"; do
  if [ -e "${artefact}" ]; then
    log "  present  ${artefact}"
  else
    log "  missing  ${artefact}"
  fi
done

# The report is the point of the run, so say plainly whether it can be
# written from what is on disk.
#
# The captioning scores are checked as well as the retrieval ones. A report
# that carries the retrieval table and no captioning table is half a
# deliverable, and the reader of the log has to be told which half is
# missing rather than being left to notice an absent row.
MISSING_ARTEFACTS=""
for artefact in "${CAPTIONS_ZERO}" "${CAPTIONS_FT}" "${SUMMARY}" \
                 "${CAPTION_METRICS_ZERO}" "${CAPTION_METRICS_FT}"; do
  if [ ! -e "${artefact}" ]; then
    MISSING_ARTEFACTS="${MISSING_ARTEFACTS} ${artefact}"
  fi
done

if [ -z "${MISSING_ARTEFACTS}" ]; then
  log "both conditions are evaluated and scored, the report tables can be written from results/retrieval_summary.json"
else
  log "the report is not complete, these are still missing:${MISSING_ARTEFACTS}"
fi

# --------------------------------------------------------------------------
# Optional resubmission
# --------------------------------------------------------------------------

if [ "${AUTO_RESUBMIT}" = "1" ] && [ -z "${FAILED_STAGES}" ]; then
  RESUBMIT_COUNT_FILE="${SCRATCH_ROOT}/logs/resubmit_count"
  COUNT=0
  if [ -f "${RESUBMIT_COUNT_FILE}" ]; then
    COUNT="$(cat "${RESUBMIT_COUNT_FILE}")"
  fi
  if [ "${COUNT}" -lt "${MAX_RESUBMITS}" ] && [ -n "${COMPLETED_STAGES}" ]; then
    if [ -n "${MISSING_ARTEFACTS}" ]; then
      COUNT=$((COUNT + 1))
      echo "${COUNT}" > "${RESUBMIT_COUNT_FILE}"
      log "the run is incomplete, resubmitting (attempt ${COUNT} of ${MAX_RESUBMITS})"
      sleep 30
      sbatch --export=ALL,STAGES="${STAGES}",LIMIT="${LIMIT}",FORCE="${FORCE}",\
AUTO_RESUBMIT=1,MAX_RESUBMITS="${MAX_RESUBMITS}",SCRATCH_ROOT="${SCRATCH_ROOT}",\
WITH_CLAP="${WITH_CLAP}",CONDA_ENV_PATH="${CONDA_ENV_PATH}" "${SCRIPT_PATH}"
    else
      log "everything is present, no resubmission needed"
    fi
  fi
fi

log "job finished"
# The exit status tells Slurm, and anyone watching the queue, whether the run
# produced a complete deliverable. A job that finished with a failed stage
# used to exit 0, so the queue said the run was fine while half of the
# report was missing.
if [ -n "${FAILED_STAGES}" ] || [ -n "${MISSING_ARTEFACTS}" ]; then
  fail "the run did not produce a complete deliverable"
  exit 1
fi
exit 0
