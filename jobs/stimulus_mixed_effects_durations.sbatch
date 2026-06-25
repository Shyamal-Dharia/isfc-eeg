#!/bin/bash
#SBATCH --job-name=seed-stimulus-duration
#SBATCH --account=def-cevacu_cpu
#SBATCH --array=1-15
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=03:00:00
#SBATCH --output=logs/seed-stimulus-duration_%A_%a.out
#SBATCH --error=logs/seed-stimulus-duration_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

DURATIONS=(30 60 120)
BANDS=(delta theta alpha beta gamma)
TASK_INDEX=$((SLURM_ARRAY_TASK_ID - 1))
DURATION="${DURATIONS[$((TASK_INDEX / 5))]}"
BAND="${BANDS[$((TASK_INDEX % 5))]}"
SEGMENT="middle_${DURATION}s"

python ./src/mixed_effects_coherence_by_stimulus.py \
    --segment "${SEGMENT}" \
    --band "${BAND}"
