#!/bin/bash
#SBATCH -J abide_s14g
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem 48G
#SBATCH -t 06:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Stage 14: feature selection inside each training split, TabPFN v2 / TabICL v2 students; validation only
source ubai/improve_common.sh
mkdir -p results/s14
IMPS=(miceclip missforest)
python -I scripts/run_stage14_select.py data/abide.csv results/s14 ${IMPS[$SLURM_ARRAY_TASK_ID]} gpu 5
