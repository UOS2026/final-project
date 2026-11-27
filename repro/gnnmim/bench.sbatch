#!/bin/bash
#SBATCH -J gnnmim_bench
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 8
#SBATCH --mem 16G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# Part 1 (paper re-check): own GNNmim / GNNmi / GNNzero / FP / MLP+MIM on the dense benchmarks
# usage: sbatch bench.sbatch <out_csv> [datasets] ; run from ~/ailab_final/repro/gnnmim
cd ~/ailab_final/repro/gnnmim
source ~/ailab_final/venv/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs out
CUDA_VISIBLE_DEVICES= python -I bench.py data_npz "$1" "${2:-}" 8
