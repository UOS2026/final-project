#!/bin/bash
#SBATCH -J abide_cpu9
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 06:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Stage 9b: SVM / GP / kNN / LDA / TabM-style MLP on F1 / F3 / F4i (run_val_improve.py cpu9:<imputer>); validation only
source ubai/improve_common.sh
mkdir -p results/cpu9
IMPS=(miceclip missforest)
python -I scripts/run_val_improve.py data/abide.csv results/cpu9 cpu9:${IMPS[$SLURM_ARRAY_TASK_ID]} 15
