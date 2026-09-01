#!/bin/bash
#SBATCH --job-name=amica-arm
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/amica-arm_%A_%a.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/amica-arm_%A_%a.err

# Arm E for the v4 comparison: the D configuration (full-length fit, ASR 20)
# with pamica's AMICA in place of extended Infomax. ICLabel scores it through
# the same mne ICA interface, so E and D differ only in the decomposition.
#   sbatch --array=1-3 jobs/sweep_amica_arm.sbatch

set -euo pipefail
cd /project/rrg-cevacu/shyamal/isfc-eeg
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="/project/rrg-cevacu/shyamal/isfc-eeg/.venv/lib/python3.11/site-packages"
export XDG_CACHE_HOME="/scratch/shyamal/eeg/isfc-eeg/.cache"
export MPLCONFIGDIR="${XDG_CACHE_HOME}/matplotlib"
export MNE_DONTWRITE_HOME=true
PSD=/scratch/shyamal/eeg/isfc-eeg/derivatives/v4_sweep/psd
mkdir -p "${MPLCONFIGDIR}" /scratch/shyamal/eeg/isfc-eeg/logs "${PSD}"

RECORDINGS=(1_1 8_2 15_3)
REC="${RECORDINGS[$(( SLURM_ARRAY_TASK_ID - 1 ))]}"
LABEL=E_amica_fitFULL_ASR20

echo "task ${SLURM_ARRAY_TASK_ID}: ${REC} ${LABEL}"
nvidia-smi --query-gpu=name --format=csv,noheader
ICA_FIT_SECONDS=0 ASR_CUTOFF=20 ICA_METHOD=amica \
    python -u src/sweep_ica_arms.py --recording "${REC}" --label "${LABEL}" \
      --save-psd "${PSD}/${REC}_${LABEL}.npz"
