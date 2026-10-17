#!/bin/bash
#SBATCH --job-name=compare-iclabel-isc
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/compare-iclabel-isc_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/compare-iclabel-isc_%j.err

# Fit the neutral-inclusive scalar models for one dataset under BOTH
# preprocessing variants through the same code, so the only difference between
# the two result sets is the preprocessing.
#   sbatch jobs/compare_iclabel_isc.sbatch SEED_IV
#   sbatch jobs/compare_iclabel_isc.sbatch SEED_IV v4
# The version list is positional because environment variables do not survive
# sbatch: `VERSIONS=v4 sbatch ...` silently runs the default list instead.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="${SLURM_SUBMIT_DIR}/.venv/lib/python3.11/site-packages"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/scratch/shyamal/eeg/isfc-eeg/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${XDG_CACHE_HOME}/matplotlib}"
export MNE_DONTWRITE_HOME=true
mkdir -p "${MPLCONFIGDIR}" /scratch/shyamal/eeg/isfc-eeg/logs

PRE=/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed
OUT=/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/ICLABEL_COMPARISON
DS="${1:?Usage: sbatch $0 <dataset>}"

for VER in ${2:-${VERSIONS:-v2 v3_iclabel}}; do
    SRC="${PRE}/${DS}_${VER}"
    if [ ! -f "${SRC}/metadata.csv" ]; then
        echo "SKIP ${DS} ${VER}: no metadata at ${SRC}"; continue
    fi
    echo "########## ${DS} ${VER}"
    python -u src/analyze_neutral_inclusive_scalar.py \
        --dataset "${DS}" \
        --preprocessed-path "${SRC}" \
        --output-path "${OUT}/${DS}/${VER}"
done
