#!/bin/bash
#SBATCH --job-name=fc-hubness
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/fc-hubness_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/fc-hubness_%j.err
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
DS="${1:?dataset}"
for V in ${VERSIONS:-v2 v3_iclabel}; do
  for SD in 1 2; do
    echo "########## ${DS} ${V} ${SD}SD"
    python -u src/analyze_fc_hubness.py --dataset "${DS}" --version "${V}" \
        --threshold-sd "${SD}" --permutations 10000 || echo "FAILED ${DS} ${V} ${SD}"
  done
done
