#!/bin/bash
#SBATCH --job-name=seed-iv-neutral-inclusive
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/seed-iv-neutral-inclusive_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/seed-iv-neutral-inclusive_%j.err

# Secondary neutral-inclusive SEED-IV model. The locked replication modelled only
# the 54 non-neutral clips; this refits the ten scalar ISC/|ISFC| outcomes with
# the 18 neutral clips added, harmonized with the SEED-V and SEED-VII
# neutral-inclusive sensitivities.
#
# Reuses the locked run's cached non-neutral ISFC and extracts only the neutral
# clips, which is valid because leave-one-subject-out ISFC is computed
# independently within each stimulus.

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

python -u src/seed_iv/analyze_neutral_inclusive.py \
    --preprocessed-path \
    "${PREPROCESSED_ROOT:-derivatives/preprocessed}/SEED_IV_v2" \
    --output-path \
    "${CONNECTIVITY_ROOT:-derivatives/connectivity}/SEED_IV/all_video_replication_preproc_v2"
