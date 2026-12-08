"""Descriptive check (no labels, no models): share of ABIDE missing cells (train + val rows of seed 0) that lie in
(variable, site) blocks that are >= 90 % missing. Run from final/: python -I repro/gnnmim/abide_missing_by_site.py"""
import sys
sys.path.insert(0, 'scripts')
import numpy as np
import pandas as pd
import abide_lab as L
df = L.load_raw('data_option3/abide.csv')
B, y = L.preprocess_v2(df, clean_cats=True, derived=True, indicators=False)
tr, va, _ = L.random_split(len(y), 0)
rows = np.concatenate([tr, va])
M = B.isna().iloc[rows]
site = df['SITE_ID'].iloc[rows].to_numpy()
tot = struct = 0
for c in M.columns:
    m = M[c].to_numpy()
    if m.sum() == 0:
        continue
    rate = pd.Series(m).groupby(site).transform('mean').to_numpy()
    tot += m.sum()
    struct += (m & (rate >= 0.9)).sum()
print('missing cells', tot, 'share in (variable, site) blocks that are >= 90 pct missing:', round(struct / tot, 3))
