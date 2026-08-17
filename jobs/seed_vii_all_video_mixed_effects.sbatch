#!/bin/bash
#SBATCH --job-name=seed-vii-all-mixed
#SBATCH --account=rrg-cevacu
#SBATCH --partition=debug
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/seed-vii-all-mixed_%j.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/seed-vii-all-mixed_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}/.venv/lib/python3.11/site-packages"
export PERMUTATIONS="${PERMUTATIONS:-10000}"
export OUTPUT_PATH="${OUTPUT_PATH:-/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/SEED_VII/all_video_mixed_effects_preproc_v2}"

python -u src/seed_vii/analyze_all_video_mixed_effects.py \
    --preprocessed-dataset SEED_VII_v2 \
    --output-path "${OUTPUT_PATH}" \
    --permutations "${PERMUTATIONS}"
