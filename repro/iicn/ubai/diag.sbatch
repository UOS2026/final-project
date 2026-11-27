#!/bin/bash
#SBATCH -J iicn_diag
#SBATCH -p gpu1,gpu6,gpu2,gpu4,cpu2
#SBATCH -c 32
#SBATCH --mem 32G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# IICN implementation sanity checks: UCI (one fold) and ABIDE (training rows only); CPU only
cd ~/ailab_final
source venv/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
mkdir -p results/repro_iicn logs
python -I repro/iicn/diag_uci.py repro/iicn/data_uci results/repro_iicn/diag_uci.csv 10
python -I repro/iicn/diag_abide.py data/abide.csv scripts results/repro_iicn/diag_abide.csv 30
