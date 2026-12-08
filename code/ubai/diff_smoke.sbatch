#!/bin/bash
#SBATCH -J abide_diffsmoke
#SBATCH -p gpu4,gpu6,gpu2,gpu3,gpu1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem 16G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# Stage 6 smoke: diffusion imputer + TabDDPM on seed 0 (CPU, 1 thread, as in the CPU arrays), then one task_aug.
source ubai/improve_common.sh
CUDA_VISIBLE_DEVICES= python -I - <<'PY'
import sys, time
sys.path.insert(0, 'scripts')
import numpy as np, abide_lab as L, run_val_improve as R
from diffusion_tab import diff_impute, TabDDPM
df = L.load_raw('data/abide.csv'); tr, va, _ = L.random_split(len(df), 0)
X, y = R.features(L, df, 'F3 clean+ind+derived', tr)
t = time.time(); Xd = diff_impute(X.to_numpy(float), tr, 0); print('diff_impute sec %.0f' % (time.time() - t), Xd.shape, np.isnan(Xd).sum(), Xd.min(), Xd.max(), flush=True)
Xm = L.impute(X, tr, 'miceclip')
miss = np.isnan(X.to_numpy(float))
print('mean |diff - mice| on missing cells %.3f' % np.abs(Xd - Xm)[miss].mean(), flush=True)
# imputation quality, label-free: hide 10 % of the observed training cells, fit on the rest, score the hidden ones
Xa = X.to_numpy(float).copy(); obs = np.argwhere(~np.isnan(Xa[tr])); rng = np.random.default_rng(0)
h = obs[rng.random(len(obs)) < 0.1]; rows_h = tr[h[:, 0]]; truth = Xa[rows_h, h[:, 1]].copy(); Xa[rows_h, h[:, 1]] = np.nan
for name, Z in (('diff', diff_impute(Xa, tr, 0)), ('miceclip', L.impute(Xa, tr, 'miceclip')), ('median', L.impute(Xa, tr, 'median'))):
    print('held-out RMSE %-8s %.4f' % (name, np.sqrt(np.mean((Z[rows_h, h[:, 1]] - truth) ** 2))), flush=True)
t = time.time(); g = TabDDPM(seed=0).fit(Xm[tr], y[tr]); Xs, ys = g.sample(444, 0); print('tabddpm sec %.0f' % (time.time() - t), Xs.shape, ys.mean(), flush=True)
print('real col means vs synth (first 8)', np.round(Xm[tr].mean(0)[:8], 2), np.round(Xs.mean(0)[:8], 2))
print('mean |real - synth| col means %.3f, col sd real %.3f synth %.3f' % (np.abs(Xm[tr].mean(0) - Xs.mean(0)).mean(), Xm[tr].std(0).mean(), Xs.std(0).mean()))
R.LC_MODELS = {'rf': [{'n': 300, 'leaf': 3, 'mf': 'sqrt'}], 'cat': [{'depth': 4, 'l2': 1.0, 'lr': 0.1}]}
for m in ('none', 'ddpm'):
    rows, p = R.task_aug('data/abide.csv', 'F3 clean+ind+derived', 'miceclip', 0, m)
    print([(r['model'], r['ratio'], round(r['val_auc'], 3), round(r['gen_sec'])) for r in rows], flush=True)
rows, p = R.task('data/abide.csv', 'F3 clean+ind+derived', 'diff', 0, R.LC_MODELS)
print('cpu:diff task', [(r['model'], round(r['val_auc'], 3)) for r in rows])
PY
