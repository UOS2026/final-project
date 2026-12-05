#!/bin/bash
#SBATCH -J abide_lf_cpu
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 1-00:00:00
#SBATCH --array=0-11
#SBATCH -o logs/%x-%A_%a.out
# Leak-free rerun (11-28) of every stage-3 family on the leak-free inputs (ABIDE_LEAKFREE=1, scripts/leakfree.py);
# validation only, same groups as the original stage 3 / 3b / 3c / 3d / 9 / GRAPE- and diffusion-imputer runs, plus HGNN
source ubai/improve_common.sh
export CUDA_VISIBLE_DEVICES= ABIDE_LEAKFREE=1
G=(cpu:median cpu:mice cpu:miceclip cpu:missforest cpu:mi5 cpu:none
   cpu3c:mice cpu3c:miceclip cpu3c:missforest cpu3c:median cpu3c:none
   sub:miceclip sub:mice sub:none
   cpu3c:knn cpu3c:mean
   cpu9:miceclip cpu9:missforest
   cpu:grape cpu3c:grape cpu:diff cpu3c:diff
   hgnn:miceclip hgnn:missforest)
D=(improve improve improve improve improve improve
   improve3c improve3c improve3c improve3c improve3c
   subsets subsets subsets
   improve3d improve3d
   cpu9 cpu9
   grape_imp grape_imp diff_imp diff_imp
   hgnn hgnn)
# UBAI allows 20 submitted / 10 running jobs per user: two groups per array task, run one after the other
for i in $((2 * SLURM_ARRAY_TASK_ID)) $((2 * SLURM_ARRAY_TASK_ID + 1)); do
  mkdir -p results/leakfree/${D[$i]}
  python -I scripts/run_val_improve.py data/abide.csv results/leakfree/${D[$i]} ${G[$i]} 15
done
