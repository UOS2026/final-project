#!/bin/bash
#SBATCH -J abide_s10n
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 8
#SBATCH --mem 32G
#SBATCH -t 04:00:00
#SBATCH --array=0-2
#SBATCH -o logs/%x-%A_%a.out
# Stage 10: normative-model deviation z-scores + QC-note keyword flags (run_stage10_norm.py); validation only
source ubai/improve_common.sh
mkdir -p results/s10n
IMPS=(miceclip missforest none)
python -I scripts/run_stage10_norm.py data/abide.csv results/s10n ${IMPS[$SLURM_ARRAY_TASK_ID]} 5
