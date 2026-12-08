#!/bin/bash
#SBATCH -J abide_ftest_base_gpu
#SBATCH -p gpu1,gpu4,gpu6,gpu2,gpu3
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem 48G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# Final test, added comparison baselines (results/final_test/PLAN.md section 9): TabICL v2, validation-chosen
# configuration, leak-free inputs. Predictions only; the scoring is done on the PC.
source ubai/improve_common.sh
export ABIDE_LEAKFREE=1
mkdir -p results/final_test/ubai
python -I scripts/final_test_grid_predict.py data/abide.csv results/final_test/baseline_manifest_gpu.csv results/final_test/ubai/leakfree_baselines_gpu.pkl icl 2
