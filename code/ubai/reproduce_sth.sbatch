#!/bin/bash
#SBATCH -J abide_sth_repro
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 8
#SBATCH --mem 16G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Reproduce S+T+H (team candidate (c)) validation numbers: team rank .685, per-subject .683 / acc .627.
# Validation only (test rows never used). Exits 1 if a per-seed value differs from the expected one.
#   sbatch ubai/reproduce_sth.sbatch
set -e
cd ~/ailab_final && source venv/bin/activate
mkdir -p logs
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
for p in ~/ailab_final/data_option3/abide.csv ~/ailab_final/data/abide.csv; do [ -f "$p" ] && DATA="$p" && break; done
python scripts/reproduce_sth.py --data "$DATA" --jobs "$SLURM_CPUS_PER_TASK"
