#!/bin/bash
#SBATCH -J abide_s15
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 8
#SBATCH --mem 32G
#SBATCH -t 04:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Stage 15: raw columns outside the notebook lists (SUB_IN_SMP / no-file flags; medication status as a
# sensitivity analysis only); validation only
source ubai/improve_common.sh
mkdir -p results/s15
IMPS=(miceclip missforest)
CUDA_VISIBLE_DEVICES= python -I scripts/run_stage15_extra_cols.py data/abide.csv results/s15 ${IMPS[$SLURM_ARRAY_TASK_ID]} 5
