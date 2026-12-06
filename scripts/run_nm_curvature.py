"""Where does the quadratic IQ effect come from?  (training rows only for ABIDE I; ABIDE II is descriptive)

Question.  ASD rows sit in both tails of IQ, so a pooled model needs squared terms.  Two readings:
  (1) inside every site the ASD group is more spread out than the controls (individual heterogeneity)
  (2) inside a site the ASD group is shifted one way, and the direction differs between sites (recruitment);
      pooled over sites a random shift looks like extra spread:  N(b_s, v) mixed over b_s ~ N(m, t2) = N(m, v + t2)

Numbers per column: variance ratio ASD / control pooled over all rows, the same ratio inside sites (pooled
within-site variances), and the between-site variance t2 of the group difference d_s beyond sampling noise
(DerSimonian-Laird), in units of the pooled within-site control variance.  Code by Claude (on request).
"""
import numpy as np
import pandas as pd

import nm_harness as H

COLS = ('VIQ', 'FIQ', 'PIQ', 'VIQ_minus_PIQ', 'func_mean_fd')


def one(x, y, site):
    ok = ~np.isnan(x)
    x, y, site = x[ok], y[ok], site[ok]
    out = dict(n=len(x), pooled_ratio=x[y == 1].var(ddof=1) / x[y == 0].var(ddof=1))
    ss, df, d, v = {0: 0.0, 1: 0.0}, {0: 0, 1: 0}, [], []
    for s in np.unique(site):
        g = {k: x[(site == s) & (y == k)] for k in (0, 1)}
        for k in (0, 1):
            if len(g[k]) > 1:
                ss[k] += ((g[k] - g[k].mean()) ** 2).sum()
                df[k] += len(g[k]) - 1
        if min(len(g[0]), len(g[1])) > 1:
            d.append(g[1].mean() - g[0].mean())
            v.append(g[1].var(ddof=1) / len(g[1]) + g[0].var(ddof=1) / len(g[0]))
    w0 = ss[0] / df[0]
    out['within_ratio'] = (ss[1] / df[1]) / w0
    d, v = np.array(d), np.array(v)
    w = 1 / v
    dbar = (w * d).sum() / w.sum()
    Q = (w * (d - dbar) ** 2).sum()
    t2 = max(0.0, (Q - (len(d) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    out.update(sites=len(d), mean_shift_sd=dbar / np.sqrt(w0), tau2_over_var=t2 / w0, Q=Q, Q_df=len(d) - 1)
    return out


if __name__ == '__main__':
    rows = []
    for seed in range(5):
        D = H.data(seed)
        for c in COLS:
            x = H.col(D, c).copy()
            if c == 'func_mean_fd':
                x = np.log(np.maximum(x, 1e-6))
            tr = D['tr']
            rows.append(dict(table='ABIDE I training rows', seed=seed, col=c, **one(x[tr], D['y'][tr], D['site'][tr])))
            if seed == 0:
                q = D['q2']
                rows.append(dict(table='ABIDE II all rows (descriptive)', seed=0, col=c, **one(x[q], D['y'][q], D['site'][q])))
    r = pd.DataFrame(rows)
    r.to_csv(H.os.path.join(H.OUT, 'curvature_source.csv'), index=False)
    pd.set_option('display.width', 250)
    print(r.groupby(['table', 'col'], sort=False)[['n', 'sites', 'pooled_ratio', 'within_ratio', 'mean_shift_sd',
                                                    'tau2_over_var', 'Q', 'Q_df']].mean().round(3).to_string())
