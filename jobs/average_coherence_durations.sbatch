#!/bin/bash
#SBATCH --job-name=seed-average-duration
#SBATCH --account=def-cevacu_cpu
#SBATCH --array=1-3
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/seed-average-duration_%A_%a.out
#SBATCH --error=logs/seed-average-duration_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

DURATIONS=(30 60 120)
DURATION="${DURATIONS[$((SLURM_ARRAY_TASK_ID - 1))]}"
SEGMENT="middle_${DURATION}s"

python ./src/average_coherence_by_emotion.py \
    --segment "${SEGMENT}"
