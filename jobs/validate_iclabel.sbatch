#!/bin/bash
#SBATCH --job-name=validate-iclabel
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/validate-iclabel_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/validate-iclabel_%j.err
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
export ICA_MUSCLE_THRESHOLD=0.8
OUT=/scratch/shyamal/eeg/isfc-eeg/derivatives/validate_iclabel
mkdir -p "${MPLCONFIGDIR}" "${OUT}" /scratch/shyamal/eeg/isfc-eeg/logs

echo "########## v2 regression (must match the completed SEED_v2 run)"
python -u src/seed_family/preprocessing.py --dataset SEED --file-index 1 \
    --pipeline v2 --output-root "${OUT}" --output-dataset SEED_v2_regress

echo "########## v3_iclabel smoke test"
python -u src/seed_family/preprocessing.py --dataset SEED --file-index 1 \
    --pipeline v3_iclabel --output-root "${OUT}" --output-dataset SEED_v3_smoke
