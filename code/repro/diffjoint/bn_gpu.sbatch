#!/bin/bash
#SBATCH -J dj_bn
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem 24G
#SBATCH -t 04:00:00
#SBATCH -o /home1/soyeon24/ailab_final/repro/diffjoint/logs/%x-%j.out
# Diff-Joint reproduction on the Bayesian-network data. Args: list of "mech ratio seed" triples, run in sequence.
# Env DJ_OUTER / DJ_REPEATS / DJ_K / DJ_EPOCHS / DJ_STEPS override the defaults (10 / 10 / 30 / 1001 / 50).
cd ~/ailab_final
source venv/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
OUT=results/repro_diffjoint/bn
mkdir -p $OUT
while [ $# -ge 3 ]; do
  python -I repro/diffjoint/run_bn.py $OUT $1 $2 $3 ${DJ_OUTER:-10} ${DJ_REPEATS:-10} ${DJ_K:-30}
  shift 3
done
