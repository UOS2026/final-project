#!/bin/bash
#SBATCH -J abide_s12
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 8
#SBATCH --mem 32G
#SBATCH -t 04:00:00
#SBATCH --array=0-2
#SBATCH -o logs/%x-%A_%a.out
# Stage 12: fold bagging, monotone GBMs, pairwise-rank XGBoost, spline GAM (run_stage12.py); validation only
source ubai/improve_common.sh
mkdir -p results/s12
IMPS=(miceclip missforest none)
python -I scripts/run_stage12.py data/abide.csv results/s12 ${IMPS[$SLURM_ARRAY_TASK_ID]} 5
