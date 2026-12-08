"""Correlation between the numeric columns, and whether it differs between ASD and controls (training rows only)."""
import numpy as np
import pandas as pd

import nm_harness as H

if __name__ == '__main__':
    acc = {}
    for seed in range(5):
        D = H.data(seed)
        cols = [j for j in range(len(D['names'])) if D['kind'][j] == 'num' and (~np.isnan(D['X'][D['tr'], j])).sum() >= 60]
        names = [D['names'][j] for j in cols]
        tr, y = D['tr'], D['y'][D['tr']]
        df = pd.DataFrame(D['X'][tr][:, cols], columns=names)
        R, R1, R0 = df.corr(min_periods=40), df[y == 1].corr(min_periods=20), df[y == 0].corr(min_periods=20)
        N1, N0 = (df[y == 1].notna().astype(int).T @ df[y == 1].notna().astype(int)), (df[y == 0].notna().astype(int).T @ df[y == 0].notna().astype(int))
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                z = (np.arctanh(np.clip(R1.loc[a, b], -.999, .999)) - np.arctanh(np.clip(R0.loc[a, b], -.999, .999))) \
                    / np.sqrt(1 / max(N1.loc[a, b] - 3, 1) + 1 / max(N0.loc[a, b] - 3, 1))
                acc.setdefault((a, b), []).append((R.loc[a, b], R1.loc[a, b], R0.loc[a, b], z))
    t = pd.DataFrame([(a, b, *np.nanmean(v, 0)) for (a, b), v in acc.items()], columns=['a', 'b', 'r', 'r_asd', 'r_tc', 'z_diff'])
    t.to_csv(H.os.path.join(H.OUT, 'column_correlations.csv'), index=False)
    pd.set_option('display.width', 200)
    print(len(names), 'columns,', len(t), 'pairs;  |r| >= .7:', (t.r.abs() >= .7).sum(), ' .4-.7:', ((t.r.abs() >= .4) & (t.r.abs() < .7)).sum(),
          ' < .2:', (t.r.abs() < .2).sum())
    print('\nstrongest pairs (mean over 5 seeds of the training rows)')
    print(t.reindex(t.r.abs().sort_values(ascending=False).index).head(22).round(2).to_string(index=False))
    print('\nlargest ASD - control difference in correlation (z = Fisher z per seed, averaged; |z| > 2 would be nominal p < .05)')
    print(t.reindex(t.z_diff.abs().sort_values(ascending=False).index).head(10).round(2).to_string(index=False))
    print('pairs with mean |z| > 2:', (t.z_diff.abs() > 2).sum(), 'of', len(t), '(about', round(len(t) * 0.05), 'expected by chance at one seed)')
