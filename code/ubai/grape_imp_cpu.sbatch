#!/bin/bash
#SBATCH -J abide_grapeimp
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 06:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Stage 4b: inductive GRAPE imputer (label-free, training subjects only) + the stage-3 / stage-3c model grids
source ubai/improve_common.sh
mkdir -p results/grape_imp
GROUPS_=(cpu:grape cpu3c:grape)
python -I scripts/run_val_improve.py data/abide.csv results/grape_imp ${GROUPS_[$SLURM_ARRAY_TASK_ID]} 15
