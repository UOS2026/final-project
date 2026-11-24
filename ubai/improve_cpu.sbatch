#!/bin/bash
#SBATCH -J abide_cpu
#SBATCH -p cpu2
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 1-00:00:00
#SBATCH --array=0-5
#SBATCH -o logs/%x-%A_%a.out
# one imputer per array element; all features x seeds 0-4 x CPU models; validation only
source ubai/improve_common.sh
export CUDA_VISIBLE_DEVICES=
IMPS=(median mice miceclip missforest mi5 none)
python -I scripts/run_val_improve.py data/abide.csv results/improve "cpu:${IMPS[$SLURM_ARRAY_TASK_ID]}" 15
