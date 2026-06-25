#!/bin/bash
#SBATCH --job-name=seed-compare-duration
#SBATCH --account=def-cevacu_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/seed-compare-duration_%j.out
#SBATCH --error=logs/seed-compare-duration_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

python ./src/compare_coherence_durations.py
