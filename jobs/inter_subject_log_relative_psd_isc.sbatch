#!/bin/bash
#SBATCH --job-name=seed-is-psd-isc
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --array=1-45
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/seed-is-psd-isc_%A_%a.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/seed-is-psd-isc_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1
export DATASET="${DATASET:-SEED}"

echo "Extracting inter-subject log-relative PSD ISC for ${DATASET}, group ${SLURM_ARRAY_TASK_ID}"
python ./src/extract_inter_subject_log_relative_psd_isc.py \
    --segment "${SEGMENT:-middle_60s}" \
    --preprocessed-dataset "${PREPROCESSED_DATASET:-${DATASET}}" \
    --analysis-name "${ANALYSIS_NAME:-inter_subject_log_relative_psd_isc}" \
    --group-index "${SLURM_ARRAY_TASK_ID}"
