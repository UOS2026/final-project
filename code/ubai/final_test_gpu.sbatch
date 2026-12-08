#!/bin/bash
#SBATCH -J abide_ftest_gpu
#SBATCH -p gpu1,gpu4,gpu6,gpu2,gpu3
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem 48G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Final test (results/final_test/PLAN.md): TabPFN v2 members of the grid (both inputs; L11c, part of L13 / O13)
# and the GRAPE classifier (L11d). Predictions only; the scoring is done on the PC.
source ubai/improve_common.sh
mkdir -p results/final_test/ubai
M=results/final_test/grid_manifest.csv
python -I scripts/final_test_grid_predict.py data/abide.csv $M results/final_test/ubai/original_tabpfn.pkl tabpfn 2
export ABIDE_LEAKFREE=1
python -I scripts/final_test_grid_predict.py data/abide.csv $M results/final_test/ubai/leakfree_tabpfn.pkl tabpfn 2
export OMP_NUM_THREADS=2
python -I scripts/final_test_grid_predict.py data/abide.csv - results/final_test/ubai/leakfree_grape.pkl grape 1
