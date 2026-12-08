#!/bin/bash
#SBATCH -J abide_lf_new
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 16
#SBATCH --mem 48G
#SBATCH -t 1-00:00:00
#SBATCH --array=0-3
#SBATCH -o logs/%x-%A_%a.out
# Models not tried before (11-28): pytabkit RealMLP / TabM / FT-Transformer / RealTabR / MLP-PLR / xRFM, and HGNN.
# Tasks 0-1: leak-free inputs. Tasks 2-3: the original notebook inputs (reference, comparable with stage 3); validation only
source ubai/improve_common.sh
export CUDA_VISIBLE_DEVICES=
IMPS=(miceclip missforest miceclip missforest)
i=$SLURM_ARRAY_TASK_ID
imp=${IMPS[$i]}
if [ $i -lt 2 ]; then
  export ABIDE_LEAKFREE=1
  mkdir -p results/leakfree/ptk
  python -I scripts/run_val_improve.py data/abide.csv results/leakfree/ptk ptk:$imp 15
else
  mkdir -p results/newmodels
  python -I scripts/run_val_improve.py data/abide.csv results/newmodels ptk:$imp 15
  python -I scripts/run_val_improve.py data/abide.csv results/newmodels hgnn:$imp 15
fi
