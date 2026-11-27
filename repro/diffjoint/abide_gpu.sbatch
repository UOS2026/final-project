#!/bin/bash
#SBATCH -J dj_abide
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem 16G
#SBATCH -t 03:00:00
#SBATCH -o /home1/soyeon24/ailab_final/repro/diffjoint/logs/%x-%j.out
# Part 2: Diff-Joint + CSDI-style diffusion imputer on ABIDE, training rows only, train+val rows transformed.
# Args: seeds (comma list, default 0,1,2,3,4) and outer iterations (default 5).
cd ~/ailab_final
source venv/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi --query-gpu=name --format=csv,noheader
python -I repro/diffjoint/run_abide_gpu.py data/abide.csv results/repro_diffjoint/abide_npz ${1:-0,1,2,3,4} ${2:-5}
