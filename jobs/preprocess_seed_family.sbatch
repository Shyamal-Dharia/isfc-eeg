#!/bin/bash
#SBATCH --job-name=seed-family-preproc-v2
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/seed-family-preproc-v2_%A_%a.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/seed-family-preproc-v2_%A_%a.err

# The dataset is a positional argument, not an environment variable, because the
# site sbatch wrapper forces --export=NONE.
#
# One job per dataset, processing its recordings sequentially (~1.5 min each, so
# SEED's 45 take about 70 minutes). Trillium allocates whole nodes, so a 1-job-
# per-recording array would hold 89 nodes for 1.5 minutes each; sequential is the
# better citizen and writes the combined metadata.csv at the end.
#   sbatch jobs/preprocess_seed_family.sbatch SEED
#   sbatch jobs/preprocess_seed_family.sbatch SEED-france
#   sbatch jobs/preprocess_seed_family.sbatch SEED-germany
#
# Passing --array=1-N still works and processes one recording per task, but then
# the combined metadata must be built afterwards with:
#   python src/combine_metadata.py --preprocessed-path <root>/<dataset>_v2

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

# Harmonized with the SEED-IV / SEED-V / SEED-VII v2 runs.
export ICA_MUSCLE_THRESHOLD=0.8

SEED_DATASET="${1:-${SEED_DATASET:-}}"
if [[ -z "${SEED_DATASET}" ]]; then
    echo "Usage: sbatch --array=1-N $0 <SEED|SEED-france|SEED-germany>" >&2
    exit 2
fi

mkdir -p "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}" \
    /scratch/shyamal/eeg/isfc-eeg/logs

file_args=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    file_args=(--file-index "${SLURM_ARRAY_TASK_ID}")
    echo "Preprocessing ${SEED_DATASET} file index ${SLURM_ARRAY_TASK_ID}"
else
    echo "Preprocessing all ${SEED_DATASET} recordings sequentially"
fi

python -u src/seed_family/preprocessing.py \
    --dataset "${SEED_DATASET}" \
    "${file_args[@]}" \
    --output-root "${PREPROCESSED_ROOT}" \
    --output-dataset "${SEED_DATASET}_v2"
