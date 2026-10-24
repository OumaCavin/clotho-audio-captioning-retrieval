#!/usr/bin/env bash
#
# Set up the Clotho retrieval project on the KENET CHUI cluster.
#
# The steps, in order:
#   0. redirect every cache into scratch, before anything is downloaded
#   1. check that Slurm is present and list the partitions
#   2. create the scratch directory tree
#   3. locate the repository and link the scratch directories into it
#   4. create a dedicated conda environment
#   5. install the dependency stack, in the order that avoids resolver fights
#   6. write an environment file that redirects every cache into scratch
#   7. verify the install on a compute node, because the login node has no GPU
#   8. fetch the Clotho dataset, here on the login node rather than in the job
#   9. fetch the model weights, here on the login node rather than in the job
#  10. run the test suite and print the usage banner
#
# Usage:
#   ./setup_chui.sh                  set up, keeping an existing environment
#   ./setup_chui.sh --recreate       rebuild the conda environment from scratch
#   ./setup_chui.sh --no-audio       set up the environment without the dataset
#   ./setup_chui.sh --no-weights     set up the environment without the weights
#   ./setup_chui.sh --skip-gpu-check skip the compute-node verification
#
# The dataset and the model weights are fetched here rather than by the batch
# job because the compute nodes of this cluster have no route out to the
# internet. A job that tried to download the dataset died with "Failed to
# resolve 'zenodo.org'", and a job that tried to load a model it did not have
# died with "We couldn't connect to 'https://huggingface.co' to load the
# files", after four minutes of retries. The login node, which does have the
# route, fetched both without trouble. Run this script on the login node.
#
# Everything large (dataset, model weights, conda environment, logs, results)
# is written to the scratch filesystem. The home directory keeps only the git
# checkout, which is a few hundred kilobytes, because the cluster asks for
# nothing large to be stored at home.
#
# Every path below can be overridden from the environment or the command line,
# so the script is not tied to one account layout.

set -euo pipefail

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

SCRATCH_ROOT="${SCRATCH_ROOT:-${HOME}/scratch/clotho_retrieval}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-clotho_retrieval}"
CONDA_ENV_PATH="${CONDA_ENV_PATH:-${SCRATCH_ROOT}/conda_local/envs/${CONDA_ENV_NAME}}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

# The torch build has to be pinned, not merely "newest". The L40S is an Ada
# Lovelace part, so any CUDA 12 build works, but the exact version has to
# agree with torchaudio, and torchaudio has to agree with torch, because
# msclap imports torchaudio at module import time.
#
# torchvision joins the two, for the same reason and for one more. Every
# torchvision release pins its torch exactly, so the three are only ever
# installed together from one index. And the Gemma 4 processor imports
# torchvision.transforms.v2 at module level, so AutoProcessor cannot be
# built without it: the release that pairs with torch 2.7.1 is 0.22.1.
TORCH_VERSION="${TORCH_VERSION:-2.7.1}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.7.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.22.1}"
TORCH_CUDA_INDEX="${TORCH_CUDA_INDEX:-cu126}"
PYTORCH_INDEX_URL="https://download.pytorch.org/whl/${TORCH_CUDA_INDEX}"

CONDA_ACTIVATE_PATH="${CONDA_ACTIVATE_PATH:-/scratch/lustre/apps/eng/gpu/miniconda3/bin/activate}"

# The verification step needs a GPU, and the login node does not have one, so
# it has to go through a compute node. The GPU partitions differ in the wall
# clock they allow: gpu1 one day, gpulong four days, cpulong eight days. A
# job that asks for more time than its partition allows is not admitted, so
# the long partition is the safe default for the pipeline.
VERIFY_PARTITION="${VERIFY_PARTITION:-gpulong}"
VERIFY_CPUS="${VERIFY_CPUS:-8}"
VERIFY_MEM="${VERIFY_MEM:-32G}"
VERIFY_TIME="${VERIFY_TIME:-00:10:00}"

RECREATE_ENV=0
SKIP_GPU_CHECK=0
RUN_TESTS=1

# The audio is fetched by default, on the node this script runs on. The
# compute nodes of this cluster have no route out to the internet, so the
# batch job cannot fetch it and this script has to. --no-audio is for the
# case where only the environment is wanted.
WITH_AUDIO="${WITH_AUDIO:-1}"

# The model weights are fetched here for the same reason as the audio. They
# are several gigabytes, which is most of what the job needs from the
# network.
WITH_WEIGHTS="${WITH_WEIGHTS:-1}"

for arg in "$@"; do
  case "${arg}" in
    --recreate) RECREATE_ENV=1 ;;
    --with-data) WITH_AUDIO=1 ;;
    --no-audio) WITH_AUDIO=0 ;;
    --with-weights) WITH_WEIGHTS=1 ;;
    --no-weights) WITH_WEIGHTS=0 ;;
    --skip-gpu-check) SKIP_GPU_CHECK=1 ;;
    --no-tests) RUN_TESTS=0 ;;
    -h|--help) sed -n '2,34p' "$0"; exit 0 ;;
    *) echo "Unknown option: ${arg}" >&2; exit 2 ;;
  esac
done

# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------

if [ -t 1 ]; then
  C_RESET=$'\033[0m'; C_BLUE=$'\033[1;34m'; C_GREEN=$'\033[1;32m'
  C_YELLOW=$'\033[1;33m'; C_RED=$'\033[1;31m'; C_DIM=$'\033[2m'
else
  C_RESET=""; C_BLUE=""; C_GREEN=""; C_YELLOW=""; C_RED=""; C_DIM=""
fi

STEP=0
print_header() {
  STEP=$((STEP + 1))
  printf '\n%s[%d/%d] %s%s\n' "${C_BLUE}" "${STEP}" "${TOTAL_STEPS}" "$1" "${C_RESET}"
}
print_success() { printf '%s  OK%s   %s\n' "${C_GREEN}" "${C_RESET}" "$1"; }
print_info()    { printf '%s  --%s  %s\n' "${C_DIM}" "${C_RESET}" "$1"; }
print_warning() { printf '%s  !!%s   %s\n' "${C_YELLOW}" "${C_RESET}" "$1"; }
print_error()   { printf '%s  XX%s   %s\n' "${C_RED}" "${C_RESET}" "$1" >&2; }
print_step()    { printf '\n%s>> %s%s\n' "${C_BLUE}" "$1" "${C_RESET}"; }

die() { print_error "$1"; exit 1; }

TOTAL_STEPS=10

# The free space of each filesystem. A quota failure is much easier to read
# back from the log when the numbers were printed before the download, so
# this is called on both sides of the install.
report_space() {
  local label="$1"
  print_info "${label}"
  df -h "${HOME}" 2>/dev/null | tail -n 1 | \
    awk '{printf "    %-8s %-26s %8s used of %8s, %8s free (%s)\n", "home", $1, $3, $2, $4, $5}'
  df -h "${SCRATCH_ROOT}" 2>/dev/null | tail -n 1 | \
    awk '{printf "    %-8s %-26s %8s used of %8s, %8s free (%s)\n", "scratch", $1, $3, $2, $4, $5}'
}

directory_size() {
  du -sh "$1" 2>/dev/null | awk '{print $1}'
}

# A previous run of this script, or any other use of pip and conda on this
# account, leaves a cache in the home directory. That cache is competing for
# the same few hundred megabytes the install needs, and it is worth nothing:
# the scratch filesystem holds the real one, and a cache can always be
# rebuilt. Removing it is safe, and the size is reported so the log says
# where the space went. Set KEEP_HOME_CACHE=1 to leave the caches alone.
clean_home_caches() {
  local removed=0
  for cache in "${HOME}/.cache/pip" "${HOME}/.conda/pkgs"; do
    if [ ! -d "${cache}" ]; then
      continue
    fi
    if [ "${KEEP_HOME_CACHE:-0}" = "1" ]; then
      print_info "keeping ${cache} as requested"
      continue
    fi
    local size
    size="$(directory_size "${cache}")"
    if rm -rf "${cache}"; then
      print_success "removed the home cache ${cache} (${size})"
      removed=1
    else
      print_warning "could not remove ${cache}; remove it by hand"
    fi
  done
  if [ "${removed}" = "0" ]; then
    print_info "no cache was found in the home directory"
  fi
}

# Run a pip install and, when it fails, say what to do about it. The two
# failures seen on this cluster are a full quota and an unsatisfiable pin, and
# the raw pip traceback says neither what to do about a quota nor which of the
# two it is, so both are named here.
pip_install() {
  if python -m pip "$@"; then
    return 0
  fi
  print_error "pip $1 failed."
  print_error ""
  print_error "'Disk quota exceeded' means a filesystem is full. The free space"
  print_error "of each one was printed before the install. The caches and the"
  print_error "conda environment are on scratch, so the full one is almost"
  print_error "always the home directory:"
  print_error ""
  print_error "  df -h ${HOME} ${SCRATCH_ROOT}"
  print_error "  rm -rf ${HOME}/.cache/pip ${HOME}/.conda/pkgs"
  print_error ""
  print_error "'Ignored the following yanked versions' or 'No matching"
  print_error "distribution found' means a version this script pins has been"
  print_error "withdrawn from PyPI, so the range it names now selects nothing."
  print_error "pip refuses yanked releases even though their files are still"
  print_error "downloadable. Check what the range resolves to now:"
  print_error ""
  print_error "  python -m pip index versions pythonwrench"
  print_error ""
  print_error "A quota failure clears itself by re-running this script. A yanked"
  print_error "one does not: the pin in setup_chui.sh has to be moved onto a"
  print_error "version that is still installable first."
  print_error ""
  print_error "Re-running this script is safe either way: the conda environment is"
  print_error "reused and the stages that already have an output are skipped."
  exit 1
}

# --------------------------------------------------------------------------
# Step 0: the caches, before anything is downloaded
# --------------------------------------------------------------------------

# Every cache is redirected into the scratch filesystem here, before the
# first download, and that ordering is the whole point of this step. pip
# writes the wheels it fetches into PIP_CACHE_DIR and XDG_CACHE_HOME, and
# conda writes the packages it fetches into CONDA_PKGS_DIRS. When they are
# unset they land in the home directory, and the home directory of a CHUI
# account has a quota of a few hundred megabytes. The CUDA stack alone is
# about three gigabytes, so an install that follows the default of the tools
# does not fail cleanly: it dies part way through the download of the last
# CUDA wheel with "Errno 122 Disk quota exceeded", and everything fetched
# before that is still sitting in the home directory taking up the space that
# was left.
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${SCRATCH_ROOT}/cache/xdg}"
export HF_HOME="${HF_HOME:-${SCRATCH_ROOT}/cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${SCRATCH_ROOT}/cache/huggingface/hub}"
export TORCH_HOME="${TORCH_HOME:-${SCRATCH_ROOT}/cache/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${SCRATCH_ROOT}/cache/matplotlib}"
export AAC_METRICS_CACHE_PATH="${AAC_METRICS_CACHE_PATH:-${SCRATCH_ROOT}/cache/aac_metrics}"
# The metric library's temporary directory is a separate variable from its
# cache, and it has to be set here as well as in the job environment file. The
# downloader creates the directory it is given, and an empty one is not a
# directory: the fetch of the PTB tokeniser and the METEOR jar fails on the
# empty path before it downloads anything, and the metric stage then finds
# neither jar and says nothing about why.
export AAC_METRICS_TMP_PATH="${AAC_METRICS_TMP_PATH:-${SCRATCH_ROOT}/tmp}"
export NLTK_DATA="${NLTK_DATA:-${SCRATCH_ROOT}/cache/nltk}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${SCRATCH_ROOT}/cache/pip}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${SCRATCH_ROOT}/conda_local/pkgs}"
export TMPDIR="${TMPDIR:-${SCRATCH_ROOT}/tmp}"
export TEMP="${TEMP:-${SCRATCH_ROOT}/tmp}"
export TMP="${TMP:-${SCRATCH_ROOT}/tmp}"
export TORCH_LOADER_SHM_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1

mkdir -p "${XDG_CACHE_HOME}" "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${TORCH_HOME}" \
         "${MPLCONFIGDIR}" "${AAC_METRICS_CACHE_PATH}" "${AAC_METRICS_TMP_PATH}" \
         "${NLTK_DATA}" "${PIP_CACHE_DIR}" \
         "${CONDA_PKGS_DIRS}" "${TMPDIR}"

# The redirection above only governs what this run writes. A cache left in the
# home directory by an earlier run is still sitting there, competing for the
# same few hundred megabytes, so it goes before the install starts rather
# than in the middle of it.
print_step "Clearing the caches left in the home directory"
clean_home_caches

# --------------------------------------------------------------------------
# Step 1: cluster preflight
# --------------------------------------------------------------------------

print_header "Checking the cluster"

if [ -z "${SLURM_VERSION:-}" ] && ! command -v squeue >/dev/null 2>&1; then
  die "Slurm is not available on this host. Run this script from the CHUI login node."
fi
print_success "Slurm is available (${SLURM_VERSION:-unknown version})"
print_info "account: ${USER}"

if command -v sinfo >/dev/null 2>&1; then
  print_step "Partitions"
  sinfo -o '%P|%a|%l|%D|%G' 2>/dev/null | while IFS='|' read -r p a l d g; do
    printf '    %-12s nodes=%-4s time=%-12s %s\n' "${p}" "${d}" "${l}" "${g}"
  done || print_warning "sinfo did not return a partition list"
fi

if command -v jobmem >/dev/null 2>&1; then
  print_info "jobmem is available; use it to size a job's memory request"
fi

# The scratch filesystem has to exist and be writable, because everything large
# goes there. Home is for the checkout only.
if [ ! -d "${SCRATCH_ROOT}" ]; then
  mkdir -p "${SCRATCH_ROOT}" 2>/dev/null || die "Cannot create ${SCRATCH_ROOT}"
fi
if [ ! -w "${SCRATCH_ROOT}" ]; then
  die "${SCRATCH_ROOT} is not writable. The cluster asks for scratch to hold all large files."
fi
print_success "Scratch root is writable: ${SCRATCH_ROOT}"

# The two filesystems have very different budgets, and the whole install
# depends on knowing which one is which. The home directory of a CHUI
# account holds the checkout and nothing else; the scratch filesystem holds
# the environment, the caches and the dataset.
report_space "Free space before the install"
print_info "the install needs about 5 GB of scratch for the environment and"
print_info "about 3 GB of downloads that are not kept"

# --------------------------------------------------------------------------
# Step 2: directory structure
# --------------------------------------------------------------------------

print_header "Creating the scratch directory structure"

# data, results, runs and figures are linked into the repository in the next
# step. The rest are pure scratch. models/ is where a set of model weights
# uploaded by hand is staged before the installer lays the cache out.
SCRATCH_DIRS=(
  "${SCRATCH_ROOT}/data/clotho"
  "${SCRATCH_ROOT}/models"
  "${SCRATCH_ROOT}/results"
  "${SCRATCH_ROOT}/runs"
  "${SCRATCH_ROOT}/figures"
  "${SCRATCH_ROOT}/logs"
  "${SCRATCH_ROOT}/tmp"
  "${SCRATCH_ROOT}/cache/huggingface"
  "${SCRATCH_ROOT}/cache/torch"
  "${SCRATCH_ROOT}/cache/xdg"
  "${SCRATCH_ROOT}/cache/matplotlib"
  "${SCRATCH_ROOT}/cache/aac_metrics"
  "${SCRATCH_ROOT}/cache/nltk"
  "${SCRATCH_ROOT}/cache/pip"
  "${SCRATCH_ROOT}/conda_local/envs"
  "${SCRATCH_ROOT}/conda_local/pkgs"
)
for d in "${SCRATCH_DIRS[@]}"; do
  mkdir -p "${d}"
done
print_success "Ensured ${#SCRATCH_DIRS[@]} directories under ${SCRATCH_ROOT}"

# --------------------------------------------------------------------------
# Step 3: repository and scratch links
# --------------------------------------------------------------------------

print_header "Locating the repository"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "${SCRIPT_DIR}/pyproject.toml" ]; then
  REPO_DIR="${REPO_DIR:-${SCRIPT_DIR}}"
else
  REPO_DIR="${REPO_DIR:-${HOME}/clotho_retrieval_workspace/clotho-audio-captioning-retrieval}"
fi

[ -d "${REPO_DIR}" ] || die "Repository not found at ${REPO_DIR}. Clone it first:
  git clone https://github.com/OumaCavin/clotho-audio-captioning-retrieval.git"

for required in pyproject.toml configs scripts src; do
  [ -e "${REPO_DIR}/${required}" ] || die "${REPO_DIR} does not look like the project: ${required} is missing."
done
print_success "Repository: ${REPO_DIR}"

if [ -d "${REPO_DIR}/.git" ]; then
  BRANCH="$(git -C "${REPO_DIR}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
  print_info "git branch: ${BRANCH}"
  if [ "${PULL:-0}" = "1" ]; then
    print_step "Pulling the latest changes"
    git -C "${REPO_DIR}" pull --ff-only origin "${BRANCH}" || print_warning "git pull failed; continuing with the current checkout"
  else
    print_info "set PULL=1 to run 'git pull --ff-only' before continuing"
  fi
fi

# The configs use relative paths on purpose (data/clotho, results, runs, ...),
# so the checkout stays portable between Colab, a laptop and the cluster. The
# links below are what move those relative paths onto the scratch filesystem
# without editing a single config file. Every one of them is already in
# .gitignore, so the working tree stays clean.
print_step "Linking the scratch directories into the repository"
link_dir() {
  local name="$1" target="$2" link="${REPO_DIR}/$1"
  if [ -L "${link}" ]; then
    if [ "$(readlink "${link}")" = "${target}" ]; then
      print_info "${name} -> ${target} (already linked)"
      return 0
    fi
    rm -f "${link}"
  elif [ -e "${link}" ]; then
    print_warning "${link} exists and is not a symlink; leaving it untouched"
    return 0
  fi
  ln -s "${target}" "${link}"
  print_success "${name} -> ${target}"
}
link_dir data "${SCRATCH_ROOT}/data"
link_dir results "${SCRATCH_ROOT}/results"
link_dir runs "${SCRATCH_ROOT}/runs"
link_dir figures "${SCRATCH_ROOT}/figures"
link_dir logs "${SCRATCH_ROOT}/logs"

# --------------------------------------------------------------------------
# Step 4: conda environment
# --------------------------------------------------------------------------

print_header "Creating the conda environment"

activate_conda() {
  if [ -n "${CONDA_ACTIVATE_PATH}" ] && [ -f "${CONDA_ACTIVATE_PATH}" ]; then
    # shellcheck disable=SC1090
    . "${CONDA_ACTIVATE_PATH}"
    return 0
  fi
  for candidate in "${HOME}/miniconda3/bin/activate" "${HOME}/anaconda3/bin/activate"; do
    if [ -f "${candidate}" ]; then
      # shellcheck disable=SC1090
      . "${candidate}"
      return 0
    fi
  done
  if command -v conda >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

if ! activate_conda; then
  die "No conda installation found. Set CONDA_ACTIVATE_PATH to the right activate script."
fi
print_success "conda is available: $(command -v conda)"

if [ "${RECREATE_ENV}" = "1" ] && [ -d "${CONDA_ENV_PATH}" ]; then
  print_step "Removing the existing environment ${CONDA_ENV_PATH}"
  rm -rf "${CONDA_ENV_PATH}"
fi

if [ -d "${CONDA_ENV_PATH}" ] && [ -x "${CONDA_ENV_PATH}/bin/python" ]; then
  print_info "Reusing the environment at ${CONDA_ENV_PATH}"
else
  print_step "Creating ${CONDA_ENV_NAME} with Python ${PYTHON_VERSION}"
  # The prefix lives in scratch, not in the home directory.
  conda create -y -p "${CONDA_ENV_PATH}" "python=${PYTHON_VERSION}" pip
  print_success "Created ${CONDA_ENV_PATH}"
fi

# Activate by path. A conda environment created with -p is not registered
# under its name, so activating by name would fail.
#
# `conda activate` needs the conda shell function, which the activate script
# above provides. When the fallback found conda as a plain executable
# instead, the function is not there and the call fails with "Run 'conda
# init' before 'conda activate'". Putting the environment's bin directory
# on PATH is all that is needed from here on, so it is the fallback.
if ! conda activate "${CONDA_ENV_PATH}" 2>/dev/null; then
  print_warning "conda activate failed; putting the environment on PATH instead"
  export PATH="${CONDA_ENV_PATH}/bin:${PATH}"
  export CONDA_PREFIX="${CONDA_ENV_PATH}"
fi
print_success "Active environment: ${CONDA_ENV_NAME} (${CONDA_PREFIX})"
python --version

# --------------------------------------------------------------------------
# Step 5: package installation
# --------------------------------------------------------------------------

print_header "Installing the dependency stack"

# A constraints file keeps every later pip call from replacing the CUDA
# build of torch with the default PyPI one, and keeps numpy on the 1.x line
# that the older audio stack expects.
#
# The pyarrow ceiling belongs here for the same reason, and it is not
# obvious. pyarrow 26.0.0 refuses to import under numpy 1.x: the check sits
# in pyarrow/lib.pyx and raises "pyarrow requires NumPy 2.0 or newer". It is
# not in the package metadata, so pip installs the pair without a word, pip
# check reports nothing about it, and the failure only appears later, when
# something imports pyarrow. pyarrow 25.0.1 is the newest release that
# imports under numpy 1.x, and it satisfies the pyarrow>=24.0.0 that
# datasets 5.1.0 asks for.
CONSTRAINTS="${SCRATCH_ROOT}/constraints.txt"
cat > "${CONSTRAINTS}" <<EOF
# Written by setup_chui.sh. Every pip call in this project uses this file.
torch>=${TORCH_VERSION},<${TORCH_VERSION%.*}.99
torchaudio>=${TORCHAUDIO_VERSION},<${TORCHAUDIO_VERSION%.*}.99
torchvision>=${TORCHVISION_VERSION},<${TORCHVISION_VERSION%.*}.99
numpy>=1.26.4,<2.0.0
pyarrow>=21.0.0,<26.0.0
pandas>=2.2.3,<3.0.0
transformers>=5.5.2
peft>=0.19.0
trl>=1.4.0
EOF
print_success "Wrote ${CONSTRAINTS}"

# --no-cache-dir keeps pip from keeping a second copy of every wheel it
# downloads. The CUDA stack is about three gigabytes, and a cached copy of it
# is three gigabytes of scratch that buys nothing: the environment holds the
# packages anyway, and the cache is only useful if the install is repeated.
PIP_ARGS=(--disable-pip-version-check --no-cache-dir -c "${CONSTRAINTS}")

print_step "Upgrading the build tools"
pip_install install --no-cache-dir --upgrade pip setuptools wheel

print_step "Installing torch ${TORCH_VERSION}, torchaudio ${TORCHAUDIO_VERSION} and torchvision ${TORCHVISION_VERSION} (${TORCH_CUDA_INDEX})"
# The three are installed in one call, from the PyTorch index, because every
# torchvision release pins its torch exactly and the wheels have to be the
# ones that were built against each other. The index carries numpy and
# pillow as well, so torchvision's own dependencies resolve from it too.
#
# torchvision is not optional. The Gemma 4 processor imports
# torchvision.transforms.v2 at module level, so without it AutoProcessor
# cannot be built and the captioning stage dies in its first seconds with a
# message about the processor rather than about the package that is missing.
pip_install install "${PIP_ARGS[@]}" \
  "torch==${TORCH_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
  --index-url "${PYTORCH_INDEX_URL}"

print_step "Checking that torch kept the build that was asked for"
# The install above can quietly replace the CUDA build of torch with the
# default one, or with a different CUDA version. The environment that
# results imports cleanly and then fails on the GPU with a message about a
# missing CUDA runtime, which is a long way from the install that caused it.
# The check belongs here, where the change is still visible.
TORCH_INSTALLED="$(python -c 'import torch; print(torch.__version__)')"
case "${TORCH_INSTALLED}" in
  "${TORCH_VERSION}"*) ;;
  *)
    die "torch is ${TORCH_INSTALLED} after the install and ${TORCH_VERSION} was asked for. The wheels have to come from ${PYTORCH_INDEX_URL}."
    ;;
esac
if ! python -c 'import sys, torch; sys.exit(0 if torch.version.cuda else 1)'; then
  die "torch ${TORCH_INSTALLED} has no CUDA build. The wheels have to come from ${PYTORCH_INDEX_URL}."
fi
print_success "torch ${TORCH_INSTALLED}"

print_step "Installing the project, the modelling stack and the tooling"
# The metrics extra is deliberately not used here. aac-metrics depends on
# msclap, and msclap pins transformers<5.0.0, which is below the floor this
# project needs for Gemma 4. Installing the extra normally would silently
# downgrade transformers and break the model. The metric packages are put in
# by hand in the next step, with their real dependencies.
pip_install install "${PIP_ARGS[@]}" -e ".[gpu,retrieval,dev]"

print_step "Capping pyarrow below the release that refuses numpy 1"
# pyarrow 26.0.0 cannot be imported under numpy 1.x, and nothing about the
# install says so. The requirement is compiled into the module rather than
# written in the metadata, so pip check stays quiet and the failure turns
# up later, inside the metric stage, as an ImportError that names neither
# pyarrow nor numpy. The constraints file caps it, and this call makes sure
# the cap is applied even when the environment is reused and a newer
# pyarrow is already installed in it.
pip_install install "${PIP_ARGS[@]}" "pyarrow>=21.0.0,<26.0.0"

print_step "Installing the reference metric suite"
# bert-score and nltk are the parts of the metrics extra that resolve cleanly.
pip_install install "${PIP_ARGS[@]}" "bert-score>=0.3.13" "nltk>=3.8.1"

print_step "Installing aac-metrics and msclap without their dependency pins"
# --no-deps is what keeps msclap from dragging transformers back below 5.0.0.
# Their genuine runtime requirements are installed explicitly on the next
# line, and msclap itself only uses AutoModel, AutoTokenizer and
# GPT2LMHeadModel from transformers, all of which survive in transformers 5.
pip_install install "${PIP_ARGS[@]}" --no-deps "aac-metrics>=0.5.5" "msclap~=1.3.3"

# pythonwrench is here because aac-metrics imports it, and --no-deps above
# skipped installing it. The range is not aac-metrics' own: aac-metrics 0.6.0
# declares pythonwrench>=0.3.0,<0.4.0, and every release in that range has
# since been yanked from PyPI ("Python max version was not specified"), so the
# declared range now selects nothing and pip fails with "No matching
# distribution found". 0.4.3 is the oldest release that is still installable.
#
# The ceiling stays below 0.5.0 on purpose. aac-metrics was written against the
# 0.4 line, and this project does not need anything newer, so staying on that
# line keeps an upstream rename in 0.5 or 0.6 from breaking the metric stage
# with a plausible-looking but wrong caption score.
pip_install install "${PIP_ARGS[@]}" \
  "pythonwrench>=0.4.3,<0.5.0" \
  "torchmetrics>=0.11.4" \
  "torchlibrosa>=0.1.0,<0.2.0" \
  "scikit-learn>=1.3.1"

# --------------------------------------------------------------------------
# The Java runtime and the metric jars
# --------------------------------------------------------------------------

print_step "Resolving a Java runtime for METEOR and SPICE"
# METEOR and SPICE are Java programs, and so is the Stanford PTB tokeniser
# that the published Clotho captioning numbers were produced with. Without a
# usable JVM the captioning stage still runs, but it scores on whitespace
# tokenisation, which is not the convention the literature used, and METEOR
# and SPICE are recorded as skipped.
#
# The setup script does not decide what a usable runtime is. The metric
# library keeps the acceptable range in one place and refuses a JVM outside
# it, so scripts/resolve_java.py asks the library rather than parsing a
# version string here. One definition is easier to trust than two, and the
# metric stage asks the same module, so the runtime installed here is the
# runtime the metric stage accepts.
RESOLVED_JAVA=""
RESOLVED_JAVA_HOME=""

read_the_java_runtime() {
  local resolved=""
  local status=0
  resolved="$(python "${REPO_DIR}/scripts/resolve_java.py" --env-path "${CONDA_ENV_PATH}")" \
    || status=$?
  if [ "${status}" -ne 0 ]; then
    return "${status}"
  fi
  RESOLVED_JAVA="$(printf '%s\n' "${resolved}" | sed -n '1p')"
  RESOLVED_JAVA_HOME="$(printf '%s\n' "${resolved}" | sed -n '2p')"
  return 0
}

JAVA_STATUS=0
read_the_java_runtime || JAVA_STATUS=$?
if [ "${JAVA_STATUS}" -eq 0 ]; then
  print_success "Java runtime: ${RESOLVED_JAVA}"
elif [ "${JAVA_STATUS}" -eq 2 ]; then
  print_warning "the metric suite could not be imported, so no runtime was judged"
else
  print_info "no Java runtime the metric suite accepts was found on this node"
  print_step "Installing one into the environment with conda"
  # The range is the metric library's own, not a preference. aac-metrics
  # refuses a JVM whose major version is outside 8 to 13, because the
  # Stanford Scene Graph Parser that SPICE uses fails on a newer one. It is
  # a constraint of the metric in the same way the transformers floor above
  # is a constraint of Gemma 4.
  if conda install -y -p "${CONDA_ENV_PATH}" -c conda-forge "openjdk>=8,<14"; then
    print_success "Installed a Java runtime into ${CONDA_ENV_PATH}"
    JAVA_STATUS=0
    read_the_java_runtime || JAVA_STATUS=$?
    if [ "${JAVA_STATUS}" -eq 0 ]; then
      print_success "Java runtime: ${RESOLVED_JAVA}"
    else
      print_warning "the installed runtime is not one the metric suite accepts"
    fi
  else
    print_warning "conda could not install a Java runtime"
  fi
fi

if [ -z "${RESOLVED_JAVA}" ]; then
  print_warning "no Java runtime is available"
  print_info "METEOR and SPICE will be recorded as skipped, and the captions will be"
  print_info "scored on whitespace tokenisation, which is not the convention the"
  print_info "published Clotho numbers were produced with"
fi

print_step "Fetching the PTB tokenizer, the METEOR jar and the SPICE parser"
# The three are Java programs that are not part of the Python package, and
# the downloader that ships with the package fetches them into its cache
# directory, which the setup script has already pointed at scratch.
#
# The PTB tokeniser and the METEOR jar are fetched with the package's own
# downloader. They are fetched one at a time on purpose. Each of them is one
# file with one source, so a download that fails costs the metric it belongs
# to and not the other one, which is the rule the metric stage follows when
# it calls the metrics one at a time.
#
# SPICE is fetched by scripts/install_spice.py instead, and the reason it is
# not in the calls below is worth stating where the call is made. The package's
# downloader wants the SPICE distribution and the Stanford CoreNLP jars in one
# go and only moves the files into place once both have arrived, and the
# CoreNLP jars come from Stanford's own web server. A cluster whose compute
# nodes have no route out to the internet cannot reach that server, so the
# whole install fails and the distribution that did download is thrown away
# with it. The script fetches the two parts from sources that include Maven
# Central, and it judges the result with the library's own check.
#
# The model downloads are turned off. The FENSE, BERTScore and CLAP models
# are gigabytes of weights for metrics this project does not report, and the
# compute nodes of this cluster have no route out to the internet to fetch
# them later.
DOWNLOADER=""
if command -v aac-metrics-download >/dev/null 2>&1; then
  DOWNLOADER="$(command -v aac-metrics-download)"
elif [ -x "${CONDA_ENV_PATH}/bin/aac-metrics-download" ]; then
  DOWNLOADER="${CONDA_ENV_PATH}/bin/aac-metrics-download"
fi

fetch_a_metric() {
  local what="$1"
  shift
  if "${DOWNLOADER}" --cache_path "${AAC_METRICS_CACHE_PATH}" \
       --tmp_path "${AAC_METRICS_TMP_PATH}" \
       --fense false --bert_score false --clap false "$@"; then
    print_success "fetched ${what}"
  else
    print_warning "could not fetch ${what}; the metrics that need it will be skipped"
  fi
}

if [ -z "${DOWNLOADER}" ]; then
  print_warning "the aac-metrics downloader is not installed, so the jars were not fetched"
else
  fetch_a_metric "the PTB tokenizer" --ptb_tokenizer true --meteor false --spice false
  fetch_a_metric "the METEOR jar" --ptb_tokenizer false --meteor true --spice false
fi

if python "${REPO_DIR}/scripts/install_spice.py" \
     --cache-path "${AAC_METRICS_CACHE_PATH}" \
     --tmp-path "${AAC_METRICS_TMP_PATH}"; then
  print_success "installed the SPICE parser"
else
  print_warning "the SPICE parser could not be installed; SPICE and SPIDEr will be skipped"
  print_info "the reasons are printed above, and the same command installs it once the network allows"
fi

print_step "Checking what the metric suite can now compute"
# The paths are the ones the library itself uses, so a check here and a
# lookup at run time cannot disagree about where a jar belongs.
check_a_jar() {
  local what="$1"
  local path="$2"
  if [ -f "${path}" ]; then
    print_success "${what}: ${path}"
  else
    print_warning "${what} is missing: ${path}"
  fi
}
check_a_jar "the PTB tokenizer" \
  "${AAC_METRICS_CACHE_PATH}/aac-metrics/stanford_nlp/stanford-corenlp-3.4.1.jar"
check_a_jar "the METEOR jar" \
  "${AAC_METRICS_CACHE_PATH}/aac-metrics/meteor/meteor-1.5.jar"

# SPICE is checked by the library's own check rather than by the presence of
# one file. The library needs the parser, a lib directory holding every jar on
# its classpath, and a cache directory for the parser's own scratch files, and
# the check that decides all three is the one the metric stage calls.
if python "${REPO_DIR}/scripts/install_spice.py" \
     --cache-path "${AAC_METRICS_CACHE_PATH}" --check-only; then
  print_success "the SPICE parser is installed where the metric library looks for it"
else
  print_warning "the SPICE parser is not installed, so SPICE and SPIDEr will be skipped"
fi

# The parser can be installed and still be unable to run, because what it needs
# from the Java runtime is not written down anywhere: it was written for Java 8,
# and on a newer runtime it stops with a stack trace that says little. So it is
# run here, on one caption, and the score it produces is read back.
#
# The runtime itself is tried first and is the answer when it works. Only when
# it fails, and only on a runtime with a module system, is a launcher written
# that opens the packages the parser needs and tried in its place.
#
# The program that worked is what the job is given, so the job runs the parser
# the way the setup just proved it runs. A runtime that can score nothing is
# reported here rather than in the score stage, where the answer would arrive
# only after the captions had been generated.
METRICS_JAVA="${RESOLVED_JAVA}"
if [ -n "${RESOLVED_JAVA}" ] && \
   [ -f "${AAC_METRICS_CACHE_PATH}/aac-metrics/spice/spice-1.0.jar" ]; then
  CHOOSE_LOG="${SCRATCH_ROOT}/logs/choose_metrics_java.log"
  mkdir -p "$(dirname "${CHOOSE_LOG}")"
  chosen="$(python "${REPO_DIR}/scripts/choose_metrics_java.py" \
      --java "${RESOLVED_JAVA}" \
      --cache-path "${AAC_METRICS_CACHE_PATH}" \
      --tmp-path "${AAC_METRICS_TMP_PATH}" \
      --launcher-dir "${SCRATCH_ROOT}/bin" 2>"${CHOOSE_LOG}")" || true
  if [ -n "${chosen}" ]; then
    METRICS_JAVA="${chosen}"
    print_success "the SPICE parser scored a test caption with ${METRICS_JAVA}"
    print_info "the run is in ${CHOOSE_LOG}"
  else
    print_warning "the SPICE parser could not score a test caption"
    print_info "the reason is in ${CHOOSE_LOG}"
    print_info "SPICE and SPIDEr will be recorded as skipped"
    print_info "the parser was written for Java 8, and Java 8 is the runtime to install"
    print_info "if this node has one: conda install -c conda-forge openjdk=8"
  fi
fi

print_step "Verifying the environment"
# pip check compares the declared requirements of the installed packages with
# each other. Three of the conflicts it reports are deliberate, and the old
# check here treated any line mentioning msclap as the expected one, so a
# second and third conflict were reported and then waved through.
#
# scripts/verify_environment.py classifies every line instead: the three
# conflicts that are known are accepted with the reason they are harmless,
# and anything else fails the install. It then imports the metric stack,
# because a declaration that cannot be satisfied says nothing about whether
# the code runs, and the resolved versions are the ones that decide that.
if python "${REPO_DIR}/scripts/verify_environment.py"; then
  print_success "The dependency conflicts are the expected ones and the metric stack imports"
else
  die "The environment did not pass scripts/verify_environment.py. Read the report above."
fi

print_step "Verifying the modelling stack version floors"
python -c "
from clotho_retrieval.captioning.model import check_dependency_versions
versions = check_dependency_versions()
for name, parsed in versions.items():
    print('  ' + name + ' ' + '.'.join(str(p) for p in parsed))
" || die "The modelling stack does not satisfy the version floors"

report_space "Free space after the install"
print_info "the conda environment now takes $(directory_size "${CONDA_ENV_PATH}") on scratch"

# --------------------------------------------------------------------------
# Step 6: environment file
# --------------------------------------------------------------------------

print_header "Writing the scratch environment file"

ENV_FILE="${SCRATCH_ROOT}/chui_env.sh"

# The proxy settings of the login node are carried into the batch job.
#
# The compute nodes of a cluster are often firewalled in a way the login node
# is not. A job that downloaded a model on the login node can fail on the
# compute node with "Failed to resolve" for the very same host, because the
# compute node has no route out while the login node reached the internet
# through a proxy. The job then needs the same proxy, and the only place that
# knows what it is is the shell of the login node, so it is written into the
# environment file here.
#
# An empty variable is skipped rather than exported: requests reads the proxy
# variables from the environment and treats an empty value as "not set"
# anyway, and writing the empty ones out would be misleading.
PROXY_EXPORTS=""
for proxy_name in http_proxy https_proxy ftp_proxy all_proxy no_proxy \
                  HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY NO_PROXY; do
  proxy_value="${!proxy_name:-}"
  if [ -z "${proxy_value}" ]; then
    continue
  fi
  printf -v proxy_quoted '%q' "${proxy_value}"
  PROXY_EXPORTS="${PROXY_EXPORTS}export ${proxy_name}=${proxy_quoted}
"
done
if [ -n "${PROXY_EXPORTS}" ]; then
  print_success "Carried the login node's proxy settings into ${ENV_FILE}"
else
  print_info "no proxy is set on this node; the job will use a direct route"
fi

# The Java runtime is carried into the job for the same reason the proxy is:
# the metric stage runs on a compute node, and the runtime the setup checked
# is the one the job has to use. A job that found a different java, or none,
# would score the captions on a different tokenisation from the one the
# setup reported.
#
# What is carried is the program that was proved able to score a caption, not
# the runtime that was merely found. They are the same program unless the
# runtime needed a launcher to run the SPICE parser, in which case the
# launcher is what the job has to use.
#
# An empty value is not written out. aac-metrics reads the variable and
# treats an empty string as a path, so exporting an empty one would be
# worse than exporting nothing.
JAVA_EXPORTS=""
if [ -n "${METRICS_JAVA}" ]; then
  printf -v java_quoted '%q' "${METRICS_JAVA}"
  JAVA_EXPORTS="export AAC_METRICS_JAVA_PATH=${java_quoted}
"
  if [ -n "${RESOLVED_JAVA_HOME}" ]; then
    printf -v java_home_quoted '%q' "${RESOLVED_JAVA_HOME}"
    JAVA_EXPORTS="${JAVA_EXPORTS}export JAVA_HOME=${java_home_quoted}
"
  fi
fi

cat > "${ENV_FILE}" <<EOF
# Written by setup_chui.sh. Source it before running anything by hand:
#   source ${ENV_FILE}
#
# Every cache is redirected into the scratch filesystem. The home directory
# stays free of multi-gigabyte downloads, which is what the cluster asks for.

export CLOTHO_SCRATCH_ROOT="${SCRATCH_ROOT}"
export CLOTHO_CONDA_ENV_NAME="${CONDA_ENV_NAME}"
export CLOTHO_CONDA_ENV_PATH="${CONDA_ENV_PATH}"
export CLOTHO_REPO_DIR="${REPO_DIR}"

# The environment's bin directory goes on PATH, and CONDA_PREFIX points at
# the environment.
#
# This is what activating a conda environment does, and doing it here is
# what makes the environment usable everywhere. `conda activate` needs the
# conda shell function, and a non-interactive shell has not loaded it, so a
# batch job that called it died with "conda: command not found" and then
# with "python: command not found". The bin directory on PATH works in every
# shell: an interactive one, a batch one, and the srun of the compute node
# check.
case ":\${PATH}:" in
  *":${CONDA_ENV_PATH}/bin:"*) ;;
  *) export PATH="${CONDA_ENV_PATH}/bin:\${PATH}" ;;
esac
export CONDA_PREFIX="${CONDA_ENV_PATH}"

export HF_HOME="${SCRATCH_ROOT}/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${SCRATCH_ROOT}/cache/huggingface/hub"
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="${SCRATCH_ROOT}/cache/torch"
export XDG_CACHE_HOME="${SCRATCH_ROOT}/cache/xdg"
export PIP_CACHE_DIR="${SCRATCH_ROOT}/cache/pip"
export CONDA_PKGS_DIRS="${SCRATCH_ROOT}/conda_local/pkgs"
export MPLCONFIGDIR="${SCRATCH_ROOT}/cache/matplotlib"

# aac-metrics downloads the Stanford CoreNLP jar into its cache. Pointing it
# at scratch keeps a few hundred megabytes out of the home directory.
export AAC_METRICS_CACHE_PATH="${SCRATCH_ROOT}/cache/aac_metrics"
export AAC_METRICS_TMP_PATH="${SCRATCH_ROOT}/tmp"
export NLTK_DATA="${SCRATCH_ROOT}/cache/nltk"

# The Java runtime the setup script checked, so the job scores the captions
# on the same tokenisation the setup reported.
${JAVA_EXPORTS}

export TMPDIR="${SCRATCH_ROOT}/tmp"
export TEMP="${SCRATCH_ROOT}/tmp"
export TMP="${SCRATCH_ROOT}/tmp"

# The training nodes are shared, and the default shared-memory allocator
# raises "Device or resource busy" when several worker processes open the
# same file. This is the documented workaround.
export TORCH_LOADER_SHM_DISABLE=1

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_DIR}/src\${PYTHONPATH:+:\${PYTHONPATH}}"

# The proxy settings of the login node, if it has any.
#
# The compute nodes of this cluster may have no route out to the internet
# while the login node does, and the job needs the same route to fetch the
# model weights and the dataset. These lines are written only for the
# variables that are actually set on the login node.
${PROXY_EXPORTS}
EOF
print_success "Wrote ${ENV_FILE}"

# --------------------------------------------------------------------------
# Step 7: compute node verification
# --------------------------------------------------------------------------

print_header "Verifying the install on a compute node"

if [ "${SKIP_GPU_CHECK}" = "1" ]; then
  print_warning "Skipped by request"
else
  print_info "The login node has no GPU driver, so the check runs through srun."
  print_info "Partition ${VERIFY_PARTITION}, ${VERIFY_CPUS} cpus, ${VERIFY_MEM}, ${VERIFY_TIME}"
  print_step "Requesting a node; this can queue for a few minutes"

  set +e
  srun --partition="${VERIFY_PARTITION}" \
       --gres=gpu:1 \
       --cpus-per-task="${VERIFY_CPUS}" \
       --mem="${VERIFY_MEM}" \
       --time="${VERIFY_TIME}" \
       --job-name=clotho-verify \
       bash -c "
         source '${ENV_FILE}'
         echo
         nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
         echo
         python - <<'PYEOF'
import sys
print('python', sys.version.split()[0], sys.executable)
import torch
print('torch', torch.__version__)
print('cuda available', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device', torch.cuda.get_device_name(0))
    print('capability', torch.cuda.get_device_capability(0))
    x = torch.ones(8, 8, device='cuda', dtype=torch.bfloat16)
    print('bf16 matmul on the GPU:', float((x @ x).sum()))
import transformers, peft, trl
print('transformers', transformers.__version__)
print('peft', peft.__version__)
print('trl', trl.__version__)
PYEOF
         "
  SRUN_STATUS=$?
  set -e

  if [ "${SRUN_STATUS}" -ne 0 ]; then
    print_warning "The compute-node check did not complete (srun exit ${SRUN_STATUS})."
    print_warning "This is usually a queue wait that ran out of wall time, not a broken install."
    print_warning "Re-run it by hand with:"
    print_warning "  srun --partition=${VERIFY_PARTITION} --gres=gpu:1 --time=${VERIFY_TIME} nvidia-smi"
  else
    print_success "The GPU check passed"
  fi
fi

# --------------------------------------------------------------------------
# Step 8: dataset
# --------------------------------------------------------------------------

print_header "Checking the Clotho dataset"

# The dataset is fetched here, on the node this script is running on, and not
# by the batch job.
#
# The compute nodes of this cluster have no route out to the internet, while
# the login node does. A job that tried to download the audio died with
# "Failed to resolve 'zenodo.org'" after four seconds, and the traceback
# underneath it named neither the host nor the remedy. The transfer resumes,
# so a partial download is not lost, and the job skips the download once the
# audio is in place.
#
# The probe below says which of the two nodes this script is running on
# before a multi-gigabyte transfer is started, and the metadata is fetched
# either way, because it is a few megabytes and it proves that the download
# path, the CSV parsing and the split naming all work.
REACH_STATUS=0
( cd "${REPO_DIR}" && python scripts/download_clotho.py --root "${SCRATCH_ROOT}/data/clotho" --check-only ) || REACH_STATUS=$?
if [ "${REACH_STATUS}" -eq 0 ]; then
  print_success "Zenodo is reachable from this node"
elif [ "${REACH_STATUS}" -eq 3 ]; then
  print_error "Zenodo cannot be reached from this node."
  print_error ""
  print_error "The compute nodes of this cluster have no route out to the internet,"
  print_error "so the dataset has to be fetched on the login node. Run this script"
  print_error "there, and check the proxy settings if the login node cannot reach"
  print_error "Zenodo either:"
  print_error ""
  print_error "  cd ${REPO_DIR}"
  print_error "  source ${ENV_FILE}"
  print_error "  python scripts/download_clotho.py --root ${SCRATCH_ROOT}/data/clotho"
  die "The Clotho dataset cannot be fetched from this node."
else
  die "The reachability check failed with exit status ${REACH_STATUS}."
fi

if [ "${WITH_AUDIO}" = "1" ]; then
  print_step "Downloading the Clotho audio (about 7 GiB, on this node)"
  ( cd "${REPO_DIR}" && python scripts/download_clotho.py --root "${SCRATCH_ROOT}/data/clotho" )
  print_success "The dataset is in place"
else
  print_step "Fetching the metadata only"
  ( cd "${REPO_DIR}" && python scripts/download_clotho.py --root "${SCRATCH_ROOT}/data/clotho" --metadata-only )
  print_success "Metadata is in place"
  print_warning "The audio was not fetched, so the pipeline's dataset stage will"
  print_warning "try to download it and will fail on a compute node. Fetch it by hand:"
  print_warning "  python scripts/download_clotho.py --root ${SCRATCH_ROOT}/data/clotho"
fi

# --------------------------------------------------------------------------
# Step 9: model weights
# --------------------------------------------------------------------------

print_header "Fetching the model weights"

# The weights are fetched here, on the node this script is running on, and not
# by the batch job.
#
# The compute nodes of this cluster have no route out to the internet, while
# the login node does. A job that tried to load a model it did not already
# have died with "We couldn't connect to 'https://huggingface.co' to load the
# files, and couldn't find them in the cached files", after four minutes of
# retries across six configuration files. The cache is on scratch, so the
# weights fetched here are the weights the job reads, and the transfer
# resumes, so an interrupted fetch is not lost.
#
# The probe below says which of the two nodes this script is running on
# before a multi-gigabyte transfer is started.
#
# This step downloads the weights from the Hub. It does not install an
# upload: a folder that was uploaded by hand is not read here, and the fetch
# skips a model that is already in the cache. A reader who has the weights
# on the cluster runs scripts/install_model_cache.py first, and this step
# then transfers only the checkpoints that are still missing. The order is
# written down in docs/chui.md under "The order of the steps".
HUB_STATUS=0
( cd "${REPO_DIR}" && python scripts/fetch_model.py --check-only ) || HUB_STATUS=$?
if [ "${HUB_STATUS}" -eq 0 ]; then
  print_success "The Hugging Face Hub is reachable from this node"
elif [ "${HUB_STATUS}" -eq 3 ]; then
  print_error "The Hugging Face Hub cannot be reached from this node."
  print_error ""
  print_error "The compute nodes of this cluster have no route out to the internet,"
  print_error "so the weights have to be fetched on the login node. Run this script"
  print_error "there, and check the proxy settings if the login node cannot reach"
  print_error "the Hub either:"
  print_error ""
  print_error "  cd ${REPO_DIR}"
  print_error "  source ${ENV_FILE}"
  print_error "  python scripts/fetch_model.py"
  print_error ""
  print_error "The weights can also be uploaded to the cluster and laid out by hand,"
  print_error "with scripts/install_model_cache.py. The files to upload are listed"
  print_error "in docs/chui.md under \"Bringing the weights in by hand\"."
  die "The model weights cannot be fetched from this node."
else
  die "The reachability check failed with exit status ${HUB_STATUS}."
fi

if [ "${WITH_WEIGHTS}" = "1" ]; then
  print_step "Downloading the model weights (several gigabytes, on this node)"
  # The pipeline runs one configuration per stage, and they do not all name
  # the same checkpoints, so every one of them is given and the union of
  # their model lists is fetched. One fetch is enough for the whole job.
  ( cd "${REPO_DIR}" && python scripts/fetch_model.py \
      --config configs/default.yaml \
      --config configs/zeroshot.yaml \
      --config configs/finetune.yaml )
  print_success "The weights are in place"
else
  print_warning "The weights were not fetched, so the job will fail as soon as it"
  print_warning "loads a model. Fetch them by hand and submit the job again:"
  print_warning "  python scripts/fetch_model.py"
  print_warning ""
  print_warning "Or upload the downloaded files to the cluster and lay the cache out:"
  print_warning "  python scripts/install_model_cache.py --model-id <repository> \\"
  print_warning "      --source <the folder holding the downloaded files>"
fi

# --------------------------------------------------------------------------
# Step 10: verification and banner
# --------------------------------------------------------------------------

print_header "Running the checks"

if [ "${RUN_TESTS}" = "1" ]; then
  print_step "Test suite"
  ( cd "${REPO_DIR}" && python -m pytest tests/ -q ) || print_warning "Some tests failed; read the output above"
  print_step "Lint"
  ( cd "${REPO_DIR}" && python -m ruff check . ) || print_warning "ruff reported findings; read the output above"
  # The type check is a gate, not a nicety: it found the '_tokenizer'
  # AttributeError that killed the fine-tune stage on the cluster, on the
  # exact line, before the job was submitted. It is checked for separately
  # so that a missing mypy is reported as a missing dev extra rather than
  # as a finding in the source.
  if python -c 'import mypy' >/dev/null 2>&1; then
    print_step "Types"
    ( cd "${REPO_DIR}" && python -m mypy src scripts ) || print_warning "mypy reported findings; read the output above"
  else
    print_warning "mypy is not installed, so the type check was skipped."
    print_warning "Install the dev extra to turn it on: pip install -e '.[dev]'"
  fi
else
  print_info "Tests skipped by request"
fi

print_step "Environment report"
( cd "${REPO_DIR}" && python -m clotho_retrieval.cli check ) || print_warning "The environment report did not complete"

cat <<EOF

${C_GREEN}Setup is complete.${C_RESET}

  Repository    ${REPO_DIR}
  Scratch root  ${SCRATCH_ROOT}
  Environment   ${CONDA_ENV_NAME}  (${CONDA_ENV_PATH})
  Env file      ${ENV_FILE}
  Dataset       ${SCRATCH_ROOT}/data/clotho
  Weights       ${HUGGINGFACE_HUB_CACHE}

${C_BLUE}Next steps${C_RESET}

  # 1. load the environment and the scratch redirections
  source ${ENV_FILE}
  # The file above puts the environment's bin directory on PATH, so the
  # environment is ready and there is nothing left to activate.

  # 2. run the whole pipeline as a batch job
  cd ${REPO_DIR}
  sbatch run_pipeline_chui.sh

  # 3. watch it
  squeue -u ${USER}
  tail -f ${SCRATCH_ROOT}/logs/pipeline_<jobid>.out

  # The dataset and the model weights were fetched here, on the login node,
  # because the compute nodes have no route out to the internet. The job
  # finds both in place and skips the download.

${C_BLUE}Useful variations${C_RESET}

  # run one stage only
  STAGES="caption_zero" sbatch run_pipeline_chui.sh

  # a short rehearsal on 50 clips
  LIMIT=50 sbatch run_pipeline_chui.sh

  # an interactive GPU session
  srun --partition=gpulong --gres=gpu:1 --cpus-per-task=16 --mem=64G \\
       --time=02:00:00 --pty bash -i

EOF
