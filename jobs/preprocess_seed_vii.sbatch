#!/bin/bash
#SBATCH --job-name=seed-vii-preproc-v2
#SBATCH --account=rrg-cevacu
#SBATCH --partition=compute
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/seed-vii-preproc-v2_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/seed-vii-preproc-v2_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}/.venv/lib/python3.11/site-packages"
export PREPROCESSING_VERSION="${PREPROCESSING_VERSION:-v2}"
export PREPROCESSED_DATASET="${PREPROCESSED_DATASET:-SEED_VII_v2}"
export PREPROCESSED_ROOT="${PREPROCESSED_ROOT:-/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/scratch/shyamal/eeg/isfc-eeg/.cache}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${XDG_CACHE_HOME}/numba}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${XDG_CACHE_HOME}/matplotlib}"
export MNE_DONTWRITE_HOME=true
export ICA_EYE_THRESHOLD=0.8
export ICA_MUSCLE_THRESHOLD=0.8

mkdir -p "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}"

file_args=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    file_args=(--file-index "${SLURM_ARRAY_TASK_ID}")
    echo "Preprocessing SEED-VII file index ${SLURM_ARRAY_TASK_ID}"
else
    echo "Preprocessing all 80 SEED-VII recordings sequentially"
fi
echo "Pipeline ${PREPROCESSING_VERSION}; output ${PREPROCESSED_ROOT}/${PREPROCESSED_DATASET}"
echo "ICA thresholds: eye=${ICA_EYE_THRESHOLD}, muscle=${ICA_MUSCLE_THRESHOLD}"
python -u src/seed_vii/preprocessing.py \
    "${file_args[@]}" \
    --pipeline "${PREPROCESSING_VERSION}" \
    --output-root "${PREPROCESSED_ROOT}" \
    --output-dataset "${PREPROCESSED_DATASET}"
