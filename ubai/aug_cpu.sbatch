#!/bin/bash
#SBATCH -J abide_aug
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 06:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Stage 6b: training-split augmentation (none / SMOTE / TabDDPM-style diffusion) x the learning-curve configs; validation only
source ubai/improve_common.sh
mkdir -p results/aug
IMPS=(miceclip missforest)
python -I scripts/run_val_improve.py data/abide.csv results/aug aug:${IMPS[$SLURM_ARRAY_TASK_ID]} 15
