#!/bin/bash
#SBATCH --job-name=seed-iv-central-roi
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/seed-iv-central-roi_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/seed-iv-central-roi_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}/.venv/lib/python3.11/site-packages"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/scratch/shyamal/eeg/isfc-eeg/.cache}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${XDG_CACHE_HOME}/numba}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${XDG_CACHE_HOME}/matplotlib}"
export MNE_DONTWRITE_HOME=true

mkdir -p "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}" \
    /scratch/shyamal/eeg/isfc-eeg/logs

python -u src/seed_iv/analyze_central_roi_sensitivity.py \
    --preprocessed-path \
    /scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed/SEED_IV_v2 \
    --output-path \
    /scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/SEED_IV/central_roi_replication_preproc_v2
