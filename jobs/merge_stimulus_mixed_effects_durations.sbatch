#!/bin/bash
#SBATCH --job-name=seed-merge-duration-bfgs
#SBATCH --account=def-cevacu_cpu
#SBATCH --array=1-15
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=logs/seed-merge-duration-bfgs_%A_%a.out
#SBATCH --error=logs/seed-merge-duration-bfgs_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

DURATIONS=(30 60 120)
BANDS=(delta theta alpha beta gamma)
TASK_INDEX=$((SLURM_ARRAY_TASK_ID - 1))
DURATION="${DURATIONS[$((TASK_INDEX / 5))]}"
BAND="${BANDS[$((TASK_INDEX % 5))]}"
SEGMENT="middle_${DURATION}s"

python ./src/merge_stimulus_mixed_effects_retries.py \
    --segment "${SEGMENT}" \
    --band "${BAND}"
