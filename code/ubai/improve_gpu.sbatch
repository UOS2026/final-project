#!/bin/bash
#SBATCH -J abide_tabpfn
#SBATCH -p gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem 48G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/%x-%j.out
# TabPFN v2 on the GPU (imputers none / miceclip / missforest); validation only
source ubai/improve_common.sh
python -I scripts/run_val_improve.py data/abide.csv results/improve gpu 4
