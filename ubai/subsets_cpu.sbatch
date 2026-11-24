#!/bin/bash
#SBATCH -J abide_sub
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 08:00:00
#SBATCH --array=0-2
#SBATCH -o logs/%x-%A_%a.out
# Stage 3b: F3 column subsets (noQC / noSite / core) x all CPU models, one imputer per task; validation only
source ubai/improve_common.sh
mkdir -p results/subsets
IMPS=(miceclip mice none)
python -I scripts/run_val_improve.py data/abide.csv results/subsets sub:${IMPS[$SLURM_ARRAY_TASK_ID]} 15
