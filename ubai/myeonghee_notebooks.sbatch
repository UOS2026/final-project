#!/bin/bash
#SBATCH -J abide_mh_nb
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 8
#SBATCH --mem 16G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# Execute notebooks/generalization_study.ipynb (ideas 1+2+3) and notebooks/phenotype_fightin_words.ipynb (idea 5).
# Validation only: NB_RUN_TEST is NOT set here. Set NB_RUN_TEST=1 only for the single final test run (12/7).
#   sbatch ubai/myeonghee_notebooks.sbatch            # both notebooks
#   sbatch ubai/myeonghee_notebooks.sbatch gen        # generalization_study only
#   sbatch ubai/myeonghee_notebooks.sbatch fw         # phenotype_fightin_words only
#   sbatch ubai/myeonghee_notebooks.sbatch sth        # v2 notebooks with soyeon's S+T+H (both, slower: ~10-20 min)
#   sbatch ubai/myeonghee_notebooks.sbatch gen_sth    # generalization_study_sth only
#   sbatch ubai/myeonghee_notebooks.sbatch fw_sth     # phenotype_fightin_words_sth only
#   NB_QUICK=1 sbatch ubai/myeonghee_notebooks.sbatch # 2 seeds, small grids (smoke test, ~1 min)
set -e
cd ~/ailab_final && source venv/bin/activate
mkdir -p logs nbtest/jupyter/kernels/abide
cat > nbtest/jupyter/kernels/abide/kernel.json <<JSON
{"argv": ["$(which python)", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
 "display_name": "abide venv", "language": "python"}
JSON
export JUPYTER_PATH=~/ailab_final/nbtest/jupyter
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
for p in ~/ailab_final/data/abide.csv ~/ailab_final/data_option3/abide.csv; do [ -f "$p" ] && export ABIDE_CSV="$p" && break; done
echo "ABIDE_CSV=$ABIDE_CSV NB_QUICK=${NB_QUICK:-0} NB_RUN_TEST=${NB_RUN_TEST:-0} cpus=$SLURM_CPUS_PER_TASK"
WHICH=${1:-all}
run() {  # $1 notebook name, $2 results subfolder
  out=~/ailab_final/results/$2; mkdir -p "$out"
  NB_OUT="$out" jupyter nbconvert --to notebook --execute notebooks/$1.ipynb \
    --output-dir "$out" --output $1_executed.ipynb \
    --ExecutePreprocessor.timeout=10800 --ExecutePreprocessor.kernel_name=abide
  echo "done: $out"; ls "$out"
}
[ "$WHICH" = all ] || [ "$WHICH" = gen ] && run generalization_study generalization
[ "$WHICH" = all ] || [ "$WHICH" = fw ] && run phenotype_fightin_words fightin_words
[ "$WHICH" = sth ] || [ "$WHICH" = gen_sth ] && run generalization_study_sth generalization_sth
[ "$WHICH" = sth ] || [ "$WHICH" = fw_sth ] && run phenotype_fightin_words_sth fightin_words_sth
exit 0
