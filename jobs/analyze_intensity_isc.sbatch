#!/bin/bash
#SBATCH --job-name=intensity-isc
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/intensity-isc_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/intensity-isc_%j.err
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
OUT=/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/SEED_VII/intensity_isc
python -u src/analyze_intensity_isc.py --version "${VERSION:-v4}" --output-path "$OUT"
python -u src/analyze_intensity_isc.py --version "${VERSION:-v4}" --output-path "$OUT" --include-neutral
