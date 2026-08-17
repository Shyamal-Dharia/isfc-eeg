#!/bin/bash
#SBATCH --job-name=seed-vii-locking
#SBATCH --account=rrg-cevacu
#SBATCH --partition=debug
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/seed-vii-locking_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/seed-vii-locking_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}/.venv/lib/python3.11/site-packages"
export DATASET=SEED_VII
export OUTPUT_ROOT="${OUTPUT_ROOT:-/scratch/shyamal/eeg/isfc-eeg/derivatives}"
export PERMUTATIONS="${PERMUTATIONS:-10000}"
export PREPROCESSED_DATASET="${PREPROCESSED_DATASET:-SEED_VII}"
export ANALYSIS_NAME="${ANALYSIS_NAME:-all_nonneutral_log_relative_psd_isfc}"

seq 1 72 | xargs -n 1 -P "${SLURM_CPUS_PER_TASK}" bash -c '
    python -u src/seed_vii/analyze_stimulus_locking.py \
        --segment full \
        --preprocessed-dataset "${PREPROCESSED_DATASET}" \
        --analysis-name "${ANALYSIS_NAME}" \
        --stimulus-selection \
        derivatives/connectivity/SEED_VII/all_nonneutral_stimulus_selection/selected_stimuli.csv \
        --non-overlapping-windows \
        --group-index "$1" \
        --permutations "${PERMUTATIONS}" \
        --output-root "${OUTPUT_ROOT}"
' _

python -u src/seed_vii/analyze_stimulus_locking.py \
    --segment full \
    --analysis-name "${ANALYSIS_NAME}" \
    --output-root "${OUTPUT_ROOT}" \
    --combine \
    --expected-groups 72
