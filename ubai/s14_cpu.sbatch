#!/bin/bash
#SBATCH -J abide_s14c
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 8
#SBATCH --mem 32G
#SBATCH -t 04:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Stage 14: feature selection inside each training split (univariate / permutation / stability / Boruta),
# CPU students; validation only
source ubai/improve_common.sh
mkdir -p results/s14
IMPS=(miceclip missforest)
CUDA_VISIBLE_DEVICES= python -I scripts/run_stage14_select.py data/abide.csv results/s14 ${IMPS[$SLURM_ARRAY_TASK_ID]} cpu 5
