#!/bin/bash
#SBATCH --job-name=seed-family-valence
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/seed-family-valence_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/seed-family-valence_%j.err

# Valence ISC/ISFC mixed models for SEED, SEED-france and SEED-germany.
# The dataset is a positional argument because the site sbatch wrapper forces
# --export=NONE.
#   sbatch jobs/analyze_seed_family_valence.sbatch SEED
#
# These must run on a compute node: fitting the ten crossed models exceeds the
# login-node CPU limit for every dataset except SEED-germany.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}/.venv/lib/python3.11/site-packages"
export PREPROCESSED_ROOT="${PREPROCESSED_ROOT:-/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed}"
# /project is not writable from compute nodes, so outputs go to /scratch like
# every other analysis job here and are copied back afterwards.
export CONNECTIVITY_ROOT="${CONNECTIVITY_ROOT:-/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/scratch/shyamal/eeg/isfc-eeg/.cache}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${XDG_CACHE_HOME}/numba}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${XDG_CACHE_HOME}/matplotlib}"
export MNE_DONTWRITE_HOME=true

SEED_DATASET="${1:-${SEED_DATASET:-}}"
if [[ -z "${SEED_DATASET}" ]]; then
    echo "Usage: sbatch $0 <SEED|SEED-france|SEED-germany>" >&2
    exit 2
fi

mkdir -p "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}" \
    /scratch/shyamal/eeg/isfc-eeg/logs

python -u src/seed_family/analyze_valence_isc.py \
    --dataset "${SEED_DATASET}" \
    --preprocessed-path "${PREPROCESSED_ROOT}/${SEED_DATASET}_v2" \
    --output-path "${CONNECTIVITY_ROOT}/${SEED_DATASET}/valence_isc_preproc_v2"
