#!/bin/bash
#SBATCH --job-name=channel-contrasts
#SBATCH --account=def-cevacu
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/channel-contrasts_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/channel-contrasts_%j.err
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
python -u src/analyze_channel_contrasts.py --dataset "${1:?dataset}" \
    --band "${2:-beta}" --version "${3:-${VERSION:-v3_iclabel}}"
