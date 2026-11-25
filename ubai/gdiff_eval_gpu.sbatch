#!/bin/bash
#SBATCH -J abide_gdeval
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem 32G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# Stage 7: one graph-diffusion imputer -> learning-curve model configs, seeds 0-4, validation only.
# sbatch ubai/gdiff_eval_gpu.sbatch <fp|gd> '<hp_json>' <tag>
source ubai/improve_common.sh
mkdir -p results/gdiff
python -I scripts/run_gdiff.py data/abide.csv results/gdiff eval "$1" "$2" "$3" 16
