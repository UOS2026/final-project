#!/bin/bash
#SBATCH -J abide_lf_gpu
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem 48G
#SBATCH -t 12:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Leak-free rerun (11-28): TabPFN v2 and TabICL v2 on the leak-free inputs; validation only
source ubai/improve_common.sh
export ABIDE_LEAKFREE=1
G=(gpu gpu_icl)
D=(improve icl)
i=$SLURM_ARRAY_TASK_ID
mkdir -p results/leakfree/${D[$i]}
python -I scripts/run_val_improve.py data/abide.csv results/leakfree/${D[$i]} ${G[$i]} 4
