#!/bin/bash
#SBATCH -J abide_cpu3c
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 08:00:00
#SBATCH --array=0-4
#SBATCH -o logs/%x-%A_%a.out
# Stage 3c: wider grids (CPU_MODELS_3C) for F1/F3/F4i, one imputer per task; validation only
source ubai/improve_common.sh
mkdir -p results/improve3c
IMPS=(mice miceclip missforest median none)
python -I scripts/run_val_improve.py data/abide.csv results/improve3c cpu3c:${IMPS[$SLURM_ARRAY_TASK_ID]} 15
