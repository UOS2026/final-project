#!/bin/bash
#SBATCH -J augmask_abide2
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 8
#SBATCH --mem 32G
#SBATCH -t 01:00:00
#SBATCH -o /home1/soyeon24/ailab_final/repro/augmask/logs/%x-%j.out
# Part 2a follow-up: LGBM-S with the log-chi^2 variance correction, and the RMSE / spread check including it; validation only.
# Uses the shared project venv read-only (nothing is installed into it) and the upstream AugMask clone for the augmenter.
set -u
R=$HOME/ailab_final/repro/augmask
cd $HOME/ailab_final
source venv/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
export AUGMASK_SRC=$HOME/ailab_final/repro/upstream/AugMask ABIDE_SCRIPTS=$HOME/ailab_final/scripts
mkdir -p $R/results_abide
python -I $R/abide_lgbms.py data/abide.csv $R/results_abide 8 --corrected
python -I $R/abide_lgbms.py data/abide.csv $R/results_abide 3 --rmse --corrected
