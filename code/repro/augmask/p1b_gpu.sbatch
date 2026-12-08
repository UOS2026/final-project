#!/bin/bash
#SBATCH -J augmask_p1b
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem 48G
#SBATCH -t 04:00:00
#SBATCH -o /home1/soyeon24/ailab_final/repro/augmask/logs/%x-%j.out
# AugMask reproduction, part 1b: more seeds / settings. Items "dataset:seed:fills:method" are dealt round-robin to
# $NSTREAMS processes sharing the GPU. Outputs go to runs_f<fills>/.
# Usage: sbatch p1b_gpu.sbatch <items file> [nstreams]
set -u
R=$HOME/ailab_final/repro/augmask
ITEMS=$1
NSTREAMS=${2:-3}
cd $HOME/ailab_final/repro/upstream/AugMask
source $R/venv/bin/activate
export AUGMASK_DATA=$R/datasets PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
stream() {
  local i=0
  while read -r item; do
    [ -z "$item" ] && continue
    i=$((i + 1)); [ $(( (i - 1) % NSTREAMS )) -ne $1 ] && continue
    IFS=: read -r d s f m <<< "$item"
    [ -f "$R/runs_f$f/$d/mcar/p0.5/seed$s/$m.json" ] && { echo "skip $item"; continue; }
    local t0=$(date +%s)
    python -m augmask.run --dataset $d --mechanism mcar --p 0.5 --seed $s --method $m --fills $f \
      --artifacts $R/artifacts --out $R/runs_f$f > $R/logs/run_${d}_${m}_f${f}_s${s}.log 2>&1
    local rc=$?
    echo "$(date +%T) done $item rc=$rc sec=$(( $(date +%s) - t0 ))"
  done < $R/$ITEMS
}
for k in $(seq 0 $((NSTREAMS - 1))); do stream $k & done
wait
echo all done
