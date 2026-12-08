#!/bin/bash
#SBATCH -J abide_ftest_cpu
#SBATCH -p cpu2,cpu1,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 08:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Final test (results/final_test/PLAN.md): validation + test-row predictions of the 2,109 stage-3 configurations.
# Task 0: original inputs (O13). Task 1: leak-free inputs (L13, L11a) and FT-Transformer (L11b).
# Predictions only; the scoring is done on the PC by scripts/score_final_test_grid.py.
source ubai/improve_common.sh
export CUDA_VISIBLE_DEVICES=
mkdir -p results/final_test/ubai
M=results/final_test/grid_manifest.csv
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  python -I scripts/final_test_grid_predict.py data/abide.csv $M results/final_test/ubai/original_cpu.pkl cpu 15
else
  export ABIDE_LEAKFREE=1
  python -I scripts/final_test_grid_predict.py data/abide.csv $M results/final_test/ubai/leakfree_cpu.pkl cpu 15
  python -I scripts/final_test_grid_predict.py data/abide.csv - results/final_test/ubai/leakfree_ftt.pkl ftt 5
fi
