#!/bin/bash
#SBATCH -J augmask_p1
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem 48G
#SBATCH -t 05:00:00
#SBATCH -o /home1/soyeon24/ailab_final/repro/augmask/logs/%x-%j.out
# AugMask reproduction, part 1 (paper datasets only; UCI test splits are the paper's own evaluation).
# Two streams share the GPU:
#   A  README check: Adult, MCAR 50 %, seed 0, release default (--fills 5)   -> runs_f5/
#   B  core claim:   Magic, MCAR 50 %, seed 0, paper setting (--fills 1)     -> runs_f1/
# Usage: sbatch p1_gpu.sbatch "<stream A methods>" "<stream B methods>" [seed] [streamB dataset]
set -u
R=$HOME/ailab_final/repro/augmask
cd $HOME/ailab_final/repro/upstream/AugMask
source $R/venv/bin/activate
export AUGMASK_DATA=$R/datasets PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
A_METHODS=${1:-"tabdiff-augmask cdtd-augmask"}
B_METHODS=${2:-"tabdiff-noaug tabdiff-augfull tabdiff-augmask cdtd-noaug cdtd-augfull cdtd-augmask"}
SEED=${3:-0}
B_DATA=${4:-magic}
A_DATA=${5:-adult}
B_FILLS=${6:-1}
run_stream() {  # dataset fills out methods...
  local d=$1 f=$2 out=$3; shift 3
  for m in "$@"; do
    [ -f "$R/$out/$d/mcar/p0.5/seed$SEED/$m.json" ] && { echo "skip $d $m"; continue; }
    local t0=$(date +%s)
    python -m augmask.run --dataset $d --mechanism mcar --p 0.5 --seed $SEED --method $m --fills $f \
      --artifacts $R/artifacts --out $R/$out > $R/logs/run_${d}_${m}_f${f}_s${SEED}.log 2>&1
    echo "$(date +%T) done $d $m fills=$f seed=$SEED rc=$? sec=$(( $(date +%s) - t0 ))"
  done
}
[ -n "$A_METHODS" ] && run_stream $A_DATA 5 runs_f5 $A_METHODS &
[ -n "$B_METHODS" ] && run_stream $B_DATA $B_FILLS runs_f$B_FILLS $B_METHODS &
wait
echo all done
