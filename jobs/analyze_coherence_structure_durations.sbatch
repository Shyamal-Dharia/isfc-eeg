#!/bin/bash
#SBATCH --job-name=seed-structure-duration
#SBATCH --account=def-cevacu_cpu
#SBATCH --array=1-3
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --output=logs/seed-structure-duration_%A_%a.out
#SBATCH --error=logs/seed-structure-duration_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

DURATIONS=(30 60 120)
DURATION="${DURATIONS[$((SLURM_ARRAY_TASK_ID - 1))]}"
SEGMENT="middle_${DURATION}s"

python ./src/analyze_coherence_structure.py \
    --segment "${SEGMENT}"
