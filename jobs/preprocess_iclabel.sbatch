#!/bin/bash
#SBATCH --job-name=preproc-iclabel
#SBATCH --account=rrg-cevacu
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/preproc-iclabel_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/preproc-iclabel_%j.err

# ICLabel preprocessing sensitivity (pipeline v3_iclabel) for one dataset.
# Extended-Infomax ICA fitted and labelled on a 1-100 Hz average-referenced copy;
# the resulting spatial filter is applied to the 1-50 Hz analysis signal.
#   sbatch jobs/preprocess_iclabel.sbatch SEED_VII
# Dataset is positional because the site sbatch wrapper forces --export=NONE.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}/.venv/lib/python3.11/site-packages"
export PREPROCESSED_ROOT="${PREPROCESSED_ROOT:-/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/scratch/shyamal/eeg/isfc-eeg/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${XDG_CACHE_HOME}/matplotlib}"
export MNE_DONTWRITE_HOME=true
export ICA_MUSCLE_THRESHOLD=0.8
mkdir -p "${MPLCONFIGDIR}" /scratch/shyamal/eeg/isfc-eeg/logs

DS="${1:?Usage: sbatch $0 <SEED|SEED-france|SEED-germany|SEED_MYA|SEED_IV|SEED_V|SEED_VII>}"
OUTDS="${DS}_v3_iclabel"

# Submitting with --array=M-N processes one recording per task, which is how
# SEED_MYA fits: its 60 recordings take ~12 minutes each, well past this job's
# 8-hour limit when run sequentially. The combined metadata.csv is only written
# by a non-array run, so after an array finishes build it with:
#   DATASET=<ds> OUTPUT_DATASET=<ds>_v3_iclabel python src/combine_metadata.py
file_args=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    file_args=(--file-index "${SLURM_ARRAY_TASK_ID}")
    echo "Preprocessing ${DS} file index ${SLURM_ARRAY_TASK_ID}"
fi

case "$DS" in
  SEED|SEED-france|SEED-germany|SEED_MYA)
    python -u src/seed_family/preprocessing.py --dataset "$DS" \
      "${file_args[@]}" --pipeline v3_iclabel --output-root "$PREPROCESSED_ROOT" --output-dataset "$OUTDS" ;;
  SEED_IV)
    python -u src/seed_iv/preprocessing.py \
      --pipeline v3_iclabel --output-root "$PREPROCESSED_ROOT" --output-dataset "$OUTDS" ;;
  SEED_V)
    python -u src/seed_v/preprocessing.py \
      --pipeline v3_iclabel --output-root "$PREPROCESSED_ROOT" --output-dataset "$OUTDS" ;;
  SEED_VII)
    python -u src/seed_vii/preprocessing.py \
      --pipeline v3_iclabel --output-root "$PREPROCESSED_ROOT" --output-dataset "$OUTDS" ;;
  *) echo "unknown dataset $DS" >&2; exit 2 ;;
esac
