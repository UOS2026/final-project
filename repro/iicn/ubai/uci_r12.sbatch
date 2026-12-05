#!/bin/bash
#SBATCH -J iicn_uci_r12
#SBATCH -p gpu1,gpu6,gpu2,gpu4,cpu2
#SBATCH -c 48
#SBATCH --mem 48G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# IICN reproduction, part 1: UCI 5-fold CV, extra repetitions 1,2 (CPU only)
cd ~/ailab_final
source venv/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
mkdir -p results/repro_iicn logs
python -I repro/iicn/run_uci.py repro/iicn/data_uci results/repro_iicn 48 mammo,credit,diabetes,hepatitis,thyroid 1,2
