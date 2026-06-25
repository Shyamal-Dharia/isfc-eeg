#!/bin/bash
#SBATCH --job-name=seed-merge-bfgs
#SBATCH --account=def-cevacu_cpu
#SBATCH --array=1-5
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=logs/seed-merge-bfgs_%A_%a.out
#SBATCH --error=logs/seed-merge-bfgs_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

source .venv/bin/activate

BANDS=(delta theta alpha beta gamma)
BAND="${BANDS[$((SLURM_ARRAY_TASK_ID - 1))]}"

python ./src/merge_stimulus_mixed_effects_retries.py \
    --segment "${SEGMENT}" \
    --band "${BAND}"
