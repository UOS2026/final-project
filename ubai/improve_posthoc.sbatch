#!/bin/bash
#SBATCH -J abide_posthoc
#SBATCH -p cpu2
#SBATCH -c 4
#SBATCH --mem 16G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# thresholds / Platt from OOF train predictions, ensembles; validation only
source ubai/improve_common.sh
python -I scripts/run_posthoc.py data/abide.csv results/improve results/val_grid.csv
