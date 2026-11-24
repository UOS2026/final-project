#!/bin/bash
#SBATCH -J abide_grape
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem 32G
#SBATCH -t 12:00:00
#SBATCH --array=0-2
#SBATCH -o logs/%x-%A_%a.out
# Stage 4: inductive GRAPE, grid g1 (32 configs x 5 seeds, with 5-fold OOF); validation only.
# One array task per feature set; NP processes share the task's GPU (the graphs are small).
source ubai/improve_common.sh
mkdir -p results/grape
export OMP_NUM_THREADS=2
NP=8
for p in $(seq 0 $((NP - 1))); do
  python -I scripts/grape_inductive.py data/abide.csv results/grape $((SLURM_ARRAY_TASK_ID * NP + p)) $NP g1 \
    > logs/grape_g1_${SLURM_ARRAY_TASK_ID}_p${p}.log 2>&1 &
done
wait
grep -h -c "val_auc" logs/grape_g1_${SLURM_ARRAY_TASK_ID}_p*.log
