#!/bin/bash
#SBATCH -J abide_lcm
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 04:00:00
#SBATCH --array=0-2
#SBATCH -o logs/%x-%A_%a.out
# ABIDE II simulation (task_lcm): 25 | 50 % core + the rest of the training split without QC / WISC columns; validation only
source ubai/improve_common.sh
mkdir -p results/lcm
IMPS=(miceclip missforest none)
python -I scripts/run_val_improve.py data/abide.csv results/lcm lcm:${IMPS[$SLURM_ARRAY_TASK_ID]} 16
