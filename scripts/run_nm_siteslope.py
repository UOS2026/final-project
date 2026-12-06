"""Site-specific direction of the IQ shift: does resolving it help?  (validation only)

run_nm_curvature shows that in ABIDE I the ASD - control IQ difference varies between sites beyond sampling noise
(VIQ: between-site variance 0.58 control variances), on top of a larger ASD spread inside every site.  If the
direction is a property of the site, a model can learn it from the site's own training rows.

  base      linear (L) or quadratic (Q) logistic model on VIQ, FIQ, PIQ, log mean FD (standardised, missing = 0)
  + site    a ridge-shrunk intercept per site and a ridge-shrunk IQ slope vector per site (prior sd tau).
            tau is chosen on the training rows by 5-fold log-loss from (0, 0.3, 0.6, 1.0).
  score     known site: base + site intercept + site slopes;  new site (ABIDE II): base only.

This is a random-slope logistic model fitted by penalised likelihood (an existing model class).  Code by Claude.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import nm_harness as H
import run_nm_batch8 as B

TAUS = (0.0, 0.3, 0.6, 1.0)


def design(D, quad, tau, sa):
    Z = np.nan_to_num(B.zcols(D))
    F = [Z] + ([np.column_stack([Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 0] * Z[:, 1]])] if quad else [])
    base = np.column_stack(F) * 10.0                                   # practically unpenalised
    lev = np.unique(D['site'][D['tr']])
    S = (D['site'][:, None] == lev[None, :]).astype(float)
    parts = [base]
    if sa > 0:
        parts.append(sa * S)
    if tau > 0:
        parts += [tau * S * Z[:, [k]] for k in range(3)]
    return np.column_stack(parts)


def fit(D, quad, tau, sa, rows=None):
    X = design(D, quad, tau, sa)
    rows = D['tr'] if rows is None else rows
    return LogisticRegression(C=1.0, max_iter=5000).fit(X[rows], D['y'][rows]), X


def site_slope(D, quad=False, sa=1.0, taus=TAUS):
    tr, y = D['tr'], D['y']
    folds = np.array_split(np.random.RandomState(D['seed']).permutation(tr), 5)
    loss = []
    for tau in taus:
        l = 0.0
        for k in range(5):
            m, X = fit(D, quad, tau, sa, np.concatenate([folds[i] for i in range(5) if i != k]))
            p = np.clip(m.predict_proba(X[folds[k]])[:, 1], 1e-6, 1 - 1e-6)
            l -= (y[folds[k]] * np.log(p) + (1 - y[folds[k]]) * np.log(1 - p)).sum()
        loss.append(l)
    tau = taus[int(np.argmin(loss))]
    D.setdefault('_tau', {})[(quad, sa, D['seed'])] = tau
    m, X = fit(D, quad, tau, sa)
    return m.decision_function(X)


if __name__ == '__main__':
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    models = {'L': lambda D: site_slope(D, False, 0.0, (0.0,)), 'L + site intercept': lambda D: site_slope(D, False, 1.0, (0.0,)),
              'L + site intercept + site slopes': site_slope,
              'Q': lambda D: site_slope(D, True, 0.0, (0.0,)), 'Q + site intercept': lambda D: site_slope(D, True, 1.0, (0.0,)),
              'Q + site intercept + site slopes': lambda D: site_slope(D, True)}
    r, p = H.run(models, 'batch10_siteslope')
    for seed in range(5):
        print('  chosen tau, seed', seed, {k[:2]: v for k, v in H.data(seed).get('_tau', {}).items()})
    for a, b in (('L + site intercept + site slopes', 'L + site intercept'), ('Q + site intercept + site slopes', 'Q + site intercept'),
                 ('Q + site intercept', 'Q'), ('L + site intercept', 'L')):
        print(' ', H.paired(p, a, b))
    for a in ('Q + site intercept', 'Q + site intercept + site slopes'):
        print(' ', H.paired(p, a, 'quadratic-IQ GLM', ref))
