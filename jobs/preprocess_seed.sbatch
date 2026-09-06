#!/bin/bash
#SBATCH --job-name=seed-preproc
#SBATCH --account=rrg-cevacu
#SBATCH --gpus-per-node=1
#SBATCH --array=1-45
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/shyamal/eeg/isfc-eeg/logs/seed-preproc_%A_%a.out
#SBATCH --error=/scratch/shyamal/eeg/isfc-eeg/logs/seed-preproc_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

source .venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# One CNT file per array task.
export DATASET="${DATASET:-SEED}"
export OUTPUT_DATASET="${OUTPUT_DATASET:-${DATASET}}"
export FILE_INDEX="${SLURM_ARRAY_TASK_ID}"
export N_JOBS=1

echo "Preprocessing ${DATASET} file index ${FILE_INDEX}"
python ./src/preprocessing.py
