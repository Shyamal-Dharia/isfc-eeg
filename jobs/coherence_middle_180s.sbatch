#!/bin/bash
#SBATCH --job-name=seed-coherence-180s
#SBATCH --account=def-cevacu_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/seed-coherence-180s_%j.out
#SBATCH --error=logs/seed-coherence-180s_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

source .venv/bin/activate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python ./src/extract_coherence.py --segment middle_180s
