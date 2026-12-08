#!/bin/bash
#SBATCH -J abide_gdtune
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem 24G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Stage 7: label-free tuning of the graph-denoiser diffusion imputer (held-out RMSE on hidden training cells,
# seeds 0-2); 4 processes share the GPU, 2 configurations each.
source ubai/improve_common.sh
mkdir -p results/gdiff
export OMP_NUM_THREADS=2
for p in 0 1 2 3; do
  python -I scripts/run_gdiff.py data/abide.csv results/gdiff tune_gd $p 4 > logs/gdiff_tune_p$p.log 2>&1 &
done
wait
cat logs/gdiff_tune_p*.log | grep -v Warn
