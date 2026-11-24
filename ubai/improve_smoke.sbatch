#!/bin/bash
#SBATCH -J abide_smoke
#SBATCH -p gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem 16G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# CatBoost + TabPFN check on one seed (validation only) before the full runs start
source ubai/improve_common.sh
python -I scripts/run_val_improve.py data/abide.csv results/smoke smoke_srv 2
