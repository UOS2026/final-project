#!/bin/bash
#SBATCH -J abide_s11
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 8
#SBATCH --mem 32G
#SBATCH -t 06:00:00
#SBATCH --array=0-1
#SBATCH -o logs/%x-%A_%a.out
# Stage 11: synthetic training rows (TabDDPM / copula / jitter / mixup) labelled by the generator or by a teacher
# ensemble (MUNGE-style distillation); validation only
source ubai/improve_common.sh
mkdir -p results/s11
IMPS=(miceclip missforest)
CUDA_VISIBLE_DEVICES= python -I scripts/run_stage11_synth.py data/abide.csv results/s11 ${IMPS[$SLURM_ARRAY_TASK_ID]} 5
