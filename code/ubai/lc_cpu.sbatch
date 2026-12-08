#!/bin/bash
#SBATCH -J abide_lc
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 04:00:00
#SBATCH --array=0-2
#SBATCH -o logs/%x-%A_%a.out
# Learning curve: strong stage-3 configs on 25/50/75/100 % of the training split (F3); validation only
source ubai/improve_common.sh
mkdir -p results/lc
IMPS=(miceclip missforest none)
python -I scripts/run_val_improve.py data/abide.csv results/lc lc:${IMPS[$SLURM_ARRAY_TASK_ID]} 16
