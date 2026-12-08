#!/bin/bash
#SBATCH -J abide_ftest_base
#SBATCH -p cpu2,cpu1,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Final test, added comparison baselines (results/final_test/PLAN.md section 9): validation + test-row predictions of
# the validation-chosen configuration of SVM, kNN, GP, LDA, TabM-lite, pytabkit TabM / MLP-PLR / RealMLP / RealTabR /
# xRFM and HGNN-lite on the leak-free inputs. Predictions only; the scoring is done on the PC by
# scripts/score_final_test_baselines.py.
source ubai/improve_common.sh
export CUDA_VISIBLE_DEVICES=
export ABIDE_LEAKFREE=1
mkdir -p results/final_test/ubai
python -I scripts/final_test_grid_predict.py data/abide.csv results/final_test/baseline_manifest.csv results/final_test/ubai/leakfree_baselines_cpu.pkl cpu 15
