#!/bin/bash
#SBATCH -J abide_tabicl
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem 48G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
# Stage 9: TabICL v2 on the GPU (imputers none / miceclip / missforest); validation only
source ubai/improve_common.sh
mkdir -p results/icl
python -I scripts/run_val_improve.py data/abide.csv results/icl gpu_icl 4
