#!/bin/bash
#SBATCH -J abide_grape
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem 32G
#SBATCH -t 12:00:00
#SBATCH --array=0-2
#SBATCH -o logs/%x-%A_%a.out
# Stage 4: inductive GRAPE on one grid (sbatch --export=ALL,GRID=g2 ubai/grape.sbatch); validation only.
# One array task per feature set; NP processes share the task's GPU (the graphs are small).
source ubai/improve_common.sh
mkdir -p results/grape
export OMP_NUM_THREADS=2
GRID=${GRID:-g2}
NP=${NP:-8}
for p in $(seq 0 $((NP - 1))); do
  python -I scripts/grape_inductive.py data/abide.csv results/grape $((SLURM_ARRAY_TASK_ID * NP + p)) $NP $GRID \
    > logs/grape_${GRID}_${SLURM_ARRAY_TASK_ID}_p${p}.log 2>&1 &
done
wait
grep -h -c "val_auc" logs/grape_${GRID}_${SLURM_ARRAY_TASK_ID}_p*.log
