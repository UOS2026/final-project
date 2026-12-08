"""How well does each imputer recover IQ values?  Validation rows only, labels unused.

For each seed: hide 30 % of the observed FIQ/VIQ/PIQ entries of the validation rows, impute with each
method (fit on train rows, or on all rows' features with the hidden entries still hidden), and
report RMSE in IQ points on the hidden entries.
Usage: python -I run_imputation_quality.py <abide.csv> <out.csv>
"""
import os
import sys

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
import numpy as np
import pandas as pd

import abide_lab as L

csv, out = sys.argv[1], sys.argv[2]
df = L.load_raw(csv)
X, y = L.preprocess_v2(df, clean_cats=True, derived=False, indicators=False)
cols = ['FIQ', 'VIQ', 'PIQ']
lo, hi = df[cols].min(), df[cols].max()
rows = []
for seed in range(5):
    tr, va, _ = L.random_split(len(y), seed)
    rng = np.random.RandomState(100 + seed)
    Xh = X.copy()
    hidden = []
    for c in cols:
        obs = va[Xh[c].iloc[va].notna().to_numpy()]
        pick = rng.choice(obs, size=int(0.3 * len(obs)), replace=False)
        hidden += [(c, i) for i in pick]
        Xh.iloc[pick, Xh.columns.get_loc(c)] = np.nan
    for imp, fit_on in [('zero', 'train'), ('mean', 'train'), ('median', 'train'), ('knn', 'train'),
                        ('knn', 'all'), ('mice', 'train'), ('mice', 'all')]:
        Z = L.impute(Xh, tr, imp, fit_on)
        for c in cols:
            j = X.columns.get_loc(c)
            idx = np.array([i for cc, i in hidden if cc == c])
            scale = hi[c] - lo[c]
            err = (Z[idx, j] - X.iloc[idx, j].to_numpy()) * scale
            rows.append(dict(seed=seed, imp=f'{imp}/{fit_on}', col=c, n=len(idx), rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))), medae=float(np.median(np.abs(err))), max_err=float(np.max(np.abs(err)))))
r = pd.DataFrame(rows)
r.to_csv(out, index=False)
print(r.groupby(['imp', 'col'])[['rmse', 'mae', 'medae', 'max_err']].mean().round(2).to_string())
