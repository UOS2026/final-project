#!/bin/bash
#SBATCH -J iicn_abide_s
#SBATCH -p gpu1,gpu6,gpu2,gpu4,cpu2
#SBATCH -c 48
#SBATCH --mem 48G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# IICN reproduction, part 2b: ABIDE with the small (course-baseline-sized) classifier, validation only (CPU only); the test split is never used
cd ~/ailab_final
source venv/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
mkdir -p results/repro_iicn logs
python -I repro/iicn/run_abide.py data/abide.csv scripts results/repro_iicn 48 small
