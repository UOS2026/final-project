#!/bin/bash
#SBATCH -J abide_diffimp
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 06:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Stage 6a: CSDI-style diffusion imputer (label-free, training rows only) + the stage-3 / stage-3c model grids
source ubai/improve_common.sh
mkdir -p results/diff_imp
GROUPS_=(cpu:diff cpu3c:diff)
python -I scripts/run_val_improve.py data/abide.csv results/diff_imp ${GROUPS_[$SLURM_ARRAY_TASK_ID]} 15
