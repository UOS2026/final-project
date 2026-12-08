#!/bin/bash
#SBATCH -J abide_difftune
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem 16G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# Stage 6a tuning of the diffusion imputer, label-free and training rows only: hide 10 % of the observed
# training cells, fit on the rest, RMSE on the hidden cells (seeds 0-2, F3). No labels, no validation rows.
source ubai/improve_common.sh
python -I - <<'PY'
import sys, time, itertools, json
sys.path.insert(0, 'scripts')
import numpy as np, abide_lab as L, run_val_improve as R
from diffusion_tab import diff_impute
df = L.load_raw('data/abide.csv')
setups = []
for seed in range(3):
    tr, va, _ = L.random_split(len(df), seed)
    X, y = R.features(L, df, 'F3 clean+ind+derived', tr)
    Xa = X.to_numpy(float).copy(); obs = np.argwhere(~np.isnan(Xa[tr])); rng = np.random.default_rng(seed)
    h = obs[rng.random(len(obs)) < 0.1]; rows_h = tr[h[:, 0]]; truth = Xa[rows_h, h[:, 1]].copy()
    Xa[rows_h, h[:, 1]] = np.nan
    setups.append((tr, Xa, rows_h, h[:, 1], truth))
def rmse(fn):
    return np.mean([np.sqrt(np.mean((fn(Xa, tr, s)[rh, hc] - t) ** 2)) for s, (tr, Xa, rh, hc, t) in enumerate(setups)])
print('miceclip %.4f' % rmse(lambda Xa, tr, s: L.impute(Xa, tr, 'miceclip')), flush=True)
print('missforest %.4f' % rmse(lambda Xa, tr, s: L.impute(Xa, tr, 'missforest')), flush=True)
grid = [dict(steps=st, hidden=hd, lr=1e-3, T=100, p_hist=ph) for st in (4000, 12000) for hd in (512, 1024) for ph in (0.0, 0.5)]
for kw in grid:
    t = time.time()
    print('diff %s %.4f %.0fs' % (json.dumps(kw), rmse(lambda Xa, tr, s: diff_impute(Xa, tr, s, **kw)), time.time() - t), flush=True)
PY
