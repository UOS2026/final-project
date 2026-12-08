#!/bin/bash
#SBATCH -J abide_s8
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 8
#SBATCH --mem 32G
#SBATCH -t 04:00:00
#SBATCH --array=0-2
#SBATCH -o logs/%x-%A_%a.out
# Stage 8: IQ-by-test-type z-scores, site target encoding, privileged SRS feature (run_stage8.py); validation only
source ubai/improve_common.sh
mkdir -p results/s8
IMPS=(miceclip missforest none)
python -I scripts/run_stage8.py data/abide.csv results/s8 ${IMPS[$SLURM_ARRAY_TASK_ID]} 5
