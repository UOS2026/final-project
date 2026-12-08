"""Correlation of every input column with the diagnosis (training rows only, seeds 0-4).

For every column of the leak-free input table:
  r         Pearson correlation of the measured values with the label (point-biserial)
  r_site    the same after the column and the label are centred inside each site (measured rows)
  auc       AUROC of the single column, |auc - .5| + .5 with the sign of r kept in `r`
  n         measured training rows (mean over seeds)
  same      seeds in which r has the sign of its mean
  big       seeds with |r| > 0.13 (about p < .05 at n = 222)
and for "is the cell measured" (1 / 0) the same r.  Leak-free table only: cells that follow the diagnosis are blanked
and the IQ instrument names are not inputs, so IQ enters as the standard score whatever the test was.

An earlier table with Welch t / Fisher tests exists (results/leakfree/stats/stats_univariate.csv, 2026-11-27); it skips
columns measured in under half of the rows and has no within-site version.  Code by Claude (on request).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import nm_harness as H


def corr(a, b):
    if len(a) < 10 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def centre(v, g):
    return v - pd.Series(v).groupby(g).transform('mean').to_numpy()


def table(D):
    tr = D['tr']
    y, site, X = D['y'][tr], D['site'][tr], D['X'][tr]
    rows = []
    for j, nm in enumerate(D['names']):
        m = ~np.isnan(X[:, j])
        x, yy, g = X[m, j], y[m], site[m]
        r = corr(x, yy)
        auc = roc_auc_score(yy, x) if m.sum() >= 10 and len(set(yy)) == 2 and x.std() > 0 else np.nan
        rows.append(dict(col=nm, kind=D['kind'][j], n=m.sum(), r=r,
                         r_site=np.nan if D['kind'][j] == 'site' else corr(centre(x, g), centre(yy, g)),
                         auc=auc, r_measured=corr(m.astype(float), y),
                         r_measured_site=corr(centre(m.astype(float), site), centre(y, site))))
    return pd.DataFrame(rows)


def summarise(frames):
    a = pd.concat(frames)
    g = a.groupby('col', sort=False)
    out = g[['n', 'r', 'r_site', 'auc', 'r_measured', 'r_measured_site']].mean()
    out.insert(0, 'kind', g.kind.first())
    sign = np.sign(out.r)
    out['same'] = [int((np.sign(a.r[a.col == c]) == sign[c]).sum()) for c in out.index]
    out['big'] = g.r.apply(lambda v: int((v.abs() > 0.13).sum()))
    return out


if __name__ == '__main__':
    pd.set_option('display.width', 200)
    clean = summarise([table(H.data(s)) for s in range(5)])
    clean.to_csv(H.os.path.join(H.OUT, 'label_corr_leakfree.csv'))

    v = clean[clean.kind != 'site'].copy()
    v = v.reindex(v.r.abs().sort_values(ascending=False).index)
    print('[leak-free table] value vs diagnosis, sorted by |r|')
    print(v[['kind', 'n', 'r', 'r_site', 'auc', 'same', 'big']].round(3).to_string())

    s = clean[clean.kind == 'site']
    print('\n[site columns] r of "is at this site" with the diagnosis: mean |r| %.3f, max |r| %.3f' % (s.r.abs().mean(), s.r.abs().max()))

    m = clean[(clean.n < 221.5) & (clean.kind != 'site')]
    m = m.reindex(m.r_measured.abs().sort_values(ascending=False).index)
    print('\n[is the cell measured] r with the diagnosis after the leak cells are blanked')
    print(m[['n', 'r_measured', 'r_measured_site']].round(3).to_string())
