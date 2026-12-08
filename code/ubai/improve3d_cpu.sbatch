#!/bin/bash
#SBATCH -J abide_cpu3d
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 04:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Stage 3d: the stage-3c grids with two more imputers (KNN, mean) for ensemble diversity; validation only
source ubai/improve_common.sh
mkdir -p results/improve3d
IMPS=(knn mean)
python -I scripts/run_val_improve.py data/abide.csv results/improve3d cpu3c:${IMPS[$SLURM_ARRAY_TASK_ID]} 15
