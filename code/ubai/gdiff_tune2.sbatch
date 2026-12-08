#!/bin/bash
#SBATCH -J abide_gdtune2
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem 24G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Stage 7 diagnostics (label-free held-out RMSE, seeds 0-2): GRAPE deterministic imputer as reference, and the
# graph-denoiser diffusion with more reverse samples (mean vs CSDI median).
source ubai/improve_common.sh
export OMP_NUM_THREADS=2
python -I - <<'PY'
import sys, json, time
sys.path.insert(0, 'scripts')
import numpy as np, abide_lab as L, run_gdiff as G
from grape_inductive import grape_impute
from graph_diffusion import gdiff_impute
df = L.load_raw('data/abide.csv'); S = G.tune_setups(df)
def rmse(fn):
    return np.mean([np.sqrt(np.mean((fn(Xa, tr, s)[rh, hc] - t) ** 2)) for s, tr, Xa, rh, hc, t in S])
t0 = time.time(); print('grape_impute (deterministic GRAPE imputer) %.4f %.0fs' % (rmse(lambda Xa, tr, s: grape_impute(Xa, tr, s)), time.time() - t0), flush=True)
for kw in [dict(d=64, layers=2, steps=3000, k_samples=30, agg='mean'), dict(d=64, layers=2, steps=3000, k_samples=30, agg='median'),
           dict(d=128, layers=2, steps=8000, k_samples=30, agg='median'), dict(d=64, layers=2, steps=8000, lr=3e-4, k_samples=30, agg='median')]:
    t0 = time.time()
    print('gd', json.dumps(kw), '%.4f' % rmse(lambda Xa, tr, s: gdiff_impute(Xa, tr, s, rows=tr, **kw)), '%.0fs' % (time.time() - t0), flush=True)
PY
