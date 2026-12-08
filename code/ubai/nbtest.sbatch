#!/bin/bash
#SBATCH -J abide_nbtest
#SBATCH -p cpu2,gpu4,gpu6,gpu2,gpu3
#SBATCH -c 4
#SBATCH --mem 16G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Run models/reproduce_models.ipynb from scratch in a clean folder (nbtest/ = scripts + data + models/index.csv only).
# The user-level Jupyter kernel "python3" on UBAI points to the conda env "ailab" (no scikit-learn/joblib), so a
# kernelspec for this venv is provided through JUPYTER_PATH instead of touching ~/.local/share/jupyter.
cd ~/ailab_final && source venv/bin/activate
mkdir -p nbtest/jupyter/kernels/abide
cat > nbtest/jupyter/kernels/abide/kernel.json <<JSON
{"argv": ["$(which python)", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
 "display_name": "abide venv", "language": "python"}
JSON
export JUPYTER_PATH=~/ailab_final/nbtest/jupyter
cd nbtest/models
jupyter nbconvert --to notebook --execute reproduce_models.ipynb --output reproduce_models.ipynb \
  --ExecutePreprocessor.timeout=3600 --ExecutePreprocessor.kernel_name=abide
du -sh stage2_inductive; ls stage2_inductive
