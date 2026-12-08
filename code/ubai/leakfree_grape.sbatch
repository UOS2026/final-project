#!/bin/bash
#SBATCH -J abide_lf_grape
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem 32G
#SBATCH -t 12:00:00
#SBATCH --array=0-2
#SBATCH -o logs/%x-%A_%a.out
# Leak-free rerun (11-28): inductive GRAPE classifier, grid g3 (the progress-report setting), one feature set per task
source ubai/improve_common.sh
mkdir -p results/leakfree/grape
export OMP_NUM_THREADS=2
NP=8
for p in $(seq 0 $((NP - 1))); do
  python -I scripts/run_grape_leakfree.py data/abide.csv results/leakfree/grape $((SLURM_ARRAY_TASK_ID * NP + p)) $NP g3 \
    > logs/lf_grape_${SLURM_ARRAY_TASK_ID}_p${p}.log 2>&1 &
done
wait
