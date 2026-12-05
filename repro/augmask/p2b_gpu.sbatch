#!/bin/bash
#SBATCH -J augmask_abgen
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem 48G
#SBATCH -t 03:00:00
#SBATCH -o /home1/soyeon24/ailab_final/repro/augmask/logs/%x-%j.out
# Part 2b: TabDiff + AugMask (and TabDiff + NoAug) generators on the 222 training rows of each seed; synthetic rows
# added to the stage-11 students; validation only. Shared project venv used read-only.
set -u
R=$HOME/ailab_final/repro/augmask
cd $HOME/ailab_final
source venv/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GEN_JOBS=8
export AUGMASK_SRC=$HOME/ailab_final/repro/upstream/AugMask ABIDE_SCRIPTS=$HOME/ailab_final/scripts
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $R/results_abide
python -I $R/abide_tabdiff_gen.py data/abide.csv $R/results_abide augmask,noaug 5
