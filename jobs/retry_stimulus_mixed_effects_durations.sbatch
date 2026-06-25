#!/bin/bash
#SBATCH --job-name=seed-stimulus-duration-bfgs
#SBATCH --account=def-cevacu_cpu
#SBATCH --array=1-150%30
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=02:00:00
#SBATCH --output=logs/seed-stimulus-duration-bfgs_%A_%a.out
#SBATCH --error=logs/seed-stimulus-duration-bfgs_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

DURATIONS=(30 60 120)
BANDS=(delta theta alpha beta gamma)
N_CHUNKS=10
TASK_INDEX=$((SLURM_ARRAY_TASK_ID - 1))
DURATION_INDEX=$((TASK_INDEX / 50))
BAND_INDEX=$(((TASK_INDEX % 50) / N_CHUNKS))
CHUNK_INDEX=$((TASK_INDEX % N_CHUNKS))
DURATION="${DURATIONS[$DURATION_INDEX]}"
BAND="${BANDS[$BAND_INDEX]}"
SEGMENT="middle_${DURATION}s"

python ./src/retry_stimulus_mixed_effects.py \
    --segment "${SEGMENT}" \
    --band "${BAND}" \
    --chunk-index "${CHUNK_INDEX}" \
    --n-chunks "${N_CHUNKS}"
