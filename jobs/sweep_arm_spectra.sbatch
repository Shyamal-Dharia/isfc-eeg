#!/bin/bash
#SBATCH --job-name=arm-spectra
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/arm-spectra_%A_%a.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/arm-spectra_%A_%a.err

# Signal-preservation check for v4: does the extra variance ASR + ICA remove
# cost real physiology? Compares the cleaned spectrum of the v3 baseline (A)
# against the candidate v4 (D). The posterior alpha peak is the positive
# control -- artifact removal should leave it standing.
#   sbatch --array=1-6 jobs/sweep_arm_spectra.sbatch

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
ARMS=("300 0 A_fit300_noASR" "0 20 D_fitFULL_ASR20")

I=$(( SLURM_ARRAY_TASK_ID - 1 ))
REC="${RECORDINGS[$(( I / ${#ARMS[@]} ))]}"
read -r FIT ASR LABEL <<< "${ARMS[$(( I % ${#ARMS[@]} ))]}"

echo "task ${SLURM_ARRAY_TASK_ID}: ${REC} ${LABEL}"
ICA_FIT_SECONDS="${FIT}" ASR_CUTOFF="${ASR}" \
    python -u src/sweep_ica_arms.py --recording "${REC}" --label "${LABEL}" \
      --save-psd "${PSD}/${REC}_${LABEL}.npz"
