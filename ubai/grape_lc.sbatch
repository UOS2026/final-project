#!/bin/bash
#SBATCH -J abide_grapelc
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem 32G
#SBATCH -t 06:00:00
#SBATCH --array=0-3
#SBATCH -o logs/%x-%A_%a.out
# Stage 4: GRAPE learning curve (validation only, inductive): 4 configs x 5 seeds x (3 fractions x 3 draws + full)
# = 200 units split over 4 array tasks x NP processes sharing each GPU.
source ubai/improve_common.sh
mkdir -p results/lc_grape
export OMP_NUM_THREADS=2
NP=${NP:-8}
N=$((4 * NP))
for p in $(seq 0 $((NP - 1))); do
  python -I scripts/grape_inductive.py data/abide.csv results/lc_grape lc $((SLURM_ARRAY_TASK_ID * NP + p)) $N \
    > logs/grape_lc_${SLURM_ARRAY_TASK_ID}_p${p}.log 2>&1 &
done
wait
grep -h -c "val_auc" logs/grape_lc_${SLURM_ARRAY_TASK_ID}_p*.log
