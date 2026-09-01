#!/bin/bash
#SBATCH --job-name=preproc-v4
#SBATCH --account=def-cevacu
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/preproc-v4_%A_%a.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/preproc-v4_%A_%a.err

# v4 preprocessing: the v3_iclabel code path with the two settings the v4 arm
# sweep selected -- the ICA fitted on the whole recording instead of a 300 s
# excerpt, and ASR at cutoff 20 before the fit. Arm D of that sweep; see
# RESULTS.md. Extended Infomax is kept, so this needs no GPU and runs on the
# CPU cluster (tri-login*, def-cevacu, no --gpus-per-node).
#
# One recording per array task, for every dataset:
#   sbatch --array=1-20 jobs/preprocess_v4.sbatch SEED-germany
#   sbatch --array=1-45 jobs/preprocess_v4.sbatch SEED
#   sbatch --array=1-24 jobs/preprocess_v4.sbatch SEED-france
#   sbatch --array=1-60 jobs/preprocess_v4.sbatch SEED_MYA
#   sbatch --array=1-45 jobs/preprocess_v4.sbatch SEED_IV
#   sbatch --array=1-48 jobs/preprocess_v4.sbatch SEED_V
#   sbatch --array=1-80 jobs/preprocess_v4.sbatch SEED_VII
# Afterwards build each dataset's combined metadata.csv:
#   DATASET=<ds> OUTPUT_DATASET=<ds>_v4 python src/combine_metadata.py

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}/.venv/lib/python3.11/site-packages"
export PREPROCESSED_ROOT="${PREPROCESSED_ROOT:-/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/scratch/shyamal/eeg/isfc-eeg/.cache}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${XDG_CACHE_HOME}/numba}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${XDG_CACHE_HOME}/matplotlib}"
export MNE_DONTWRITE_HOME=true
export ICA_MUSCLE_THRESHOLD=0.8

# The v4 settings. The site sbatch wrapper forces --export=NONE, so these have
# to be set here rather than inherited from the submitting shell.
export ICA_FIT_SECONDS=0     # fit the ICA on the whole recording
export ASR_CUTOFF=20         # ASR before the fit
export ICA_METHOD=infomax    # extended Infomax; AMICA was evaluated and rejected

mkdir -p "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}" /scratch/shyamal/eeg/isfc-eeg/logs

DS="${1:?Usage: sbatch --array=1-N $0 <SEED|SEED-france|SEED-germany|SEED_MYA|SEED_IV|SEED_V|SEED_VII>}"
OUTDS="${DS}_v4"

file_args=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    file_args=(--file-index "${SLURM_ARRAY_TASK_ID}")
    echo "v4 preprocessing ${DS} file index ${SLURM_ARRAY_TASK_ID}"
fi

case "$DS" in
  SEED|SEED-france|SEED-germany|SEED_MYA)
    python -u src/seed_family/preprocessing.py --dataset "$DS" \
      "${file_args[@]}" --pipeline v3_iclabel \
      --output-root "$PREPROCESSED_ROOT" --output-dataset "$OUTDS" ;;
  SEED_IV)
    python -u src/seed_iv/preprocessing.py "${file_args[@]}" \
      --pipeline v3_iclabel --output-root "$PREPROCESSED_ROOT" --output-dataset "$OUTDS" ;;
  SEED_V)
    python -u src/seed_v/preprocessing.py "${file_args[@]}" \
      --pipeline v3_iclabel --output-root "$PREPROCESSED_ROOT" --output-dataset "$OUTDS" ;;
  SEED_VII)
    python -u src/seed_vii/preprocessing.py "${file_args[@]}" \
      --pipeline v3_iclabel --output-root "$PREPROCESSED_ROOT" --output-dataset "$OUTDS" ;;
  *) echo "unknown dataset $DS" >&2; exit 2 ;;
esac
