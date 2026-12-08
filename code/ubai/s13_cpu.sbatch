#!/bin/bash
#SBATCH -J abide_s13
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 8
#SBATCH --mem 32G
#SBATCH -t 04:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Stage 13: subclass training (DSM-IV-TR subtypes as a training target, within-class k-means) and confident-learning
# label cleaning; validation only
source ubai/improve_common.sh
mkdir -p results/s13
IMPS=(miceclip missforest)
CUDA_VISIBLE_DEVICES= python -I scripts/run_stage13_subclass.py data/abide.csv results/s13 ${IMPS[$SLURM_ARRAY_TASK_ID]} 5
