#!/bin/bash
#SBATCH -J gnnmim_abide
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 5
#SBATCH --mem 16G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# Part 2: GNNmim / GNNmi / MLP on ABIDE, inductive population graph, validation only (no test metric computed)
cd ~/ailab_final/repro/gnnmim
source ~/ailab_final/venv/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs out/abide
CUDA_VISIBLE_DEVICES= python -I abide_gnnmim.py ~/ailab_final/data/abide.csv out/abide 5
