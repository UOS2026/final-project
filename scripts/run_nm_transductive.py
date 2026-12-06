"""Transductive use of the validation rows' features (no labels), measured on validation only.

The team rule of 2026-11-24 is inductive only: nothing may be fitted on validation / test features.  This script
measures what that rule costs on the leak-free table.  It is an analysis; none of these models can be the final model
unless the team and the instructor allow the setting.  TEST ROWS ARE NEVER READ: the unlabeled pool is the 222
validation rows only (at test time it would be the 668 test rows, so the pool here is smaller).

Every transductive variant has an inductive counterpart that differs only in which rows the label-free statistics
come from (training rows vs training + validation rows).  Labels of validation rows are never used.

  site       per-site centring of the numeric columns (site mean from the pool; under 3 measured rows -> no shift)
  mice       iterative (regression) imputation fitted on the pool
  ce         conditional-expectation terms: column means, sds and correlation matrix from the pool
  fp         feature propagation on a k-nearest-neighbour graph of the pool (missing cells diffuse, measured cells fixed);
             inductive counterpart: every row takes its neighbours among the training rows only
  smooth     the base GLM probabilities diffused over the graph of training + validation rows, training rows fixed at
             their labels (correct-and-smooth style)
  spread     label spreading (scikit-learn) from the training labels over the same rows
  self       self-training: validation rows the forest is sure about (p < .3 or > .7) get pseudo-labels, one refit

Code by Claude (on request).
"""
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit

import nm_harness as H
import run_nm_condterm2 as C

warnings.filterwarnings('ignore')
NUMK = ('num', 'gap')


def pool(D, trans):
    return np.concatenate([D['tr'], D['va']]) if trans else D['tr']


def site_centre(D, trans):
    fit = pool(D, trans)
    X = D['X'].copy()
    for j in np.flatnonzero(np.isin(D['kind'], NUMK)):
        x = D['X'][:, j]
        grand = np.nanmean(x[fit]) if (~np.isnan(x[fit])).any() else 0.0
        for s in np.unique(D['site'][fit]):
            v = x[fit][D['site'][fit] == s]
            if (~np.isnan(v)).sum() >= 3:
                X[D['site'] == s, j] = x[D['site'] == s] - np.nanmean(v) + grand
    return {**D, 'X': X}


def mice(D, trans):
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    fit = pool(D, trans)
    cols = np.flatnonzero((D['kind'] != 'site') & ((~np.isnan(D['X'][D['tr']])).mean(0) >= 0.3))
    imp = IterativeImputer(max_iter=10, random_state=D['seed']).fit(D['X'][fit][:, cols])
    X = D['X'].copy()
    Xi = imp.transform(D['X'][:, cols])
    lo, hi = np.nanmin(D['X'][fit][:, cols], 0), np.nanmax(D['X'][fit][:, cols], 0)
    X[:, cols] = np.clip(Xi, lo, hi)
    return {**D, 'X': X}


def ce(D, trans):
    T = C.cond_terms({**D, 'tr': pool(D, trans)})
    T = T - T[D['tr']].mean(0)
    return T @ C.beta_pairs(T, D)


def zspace(D, fit):
    cols = [j for j in range(len(D['names'])) if D['kind'][j] in ('num', 'gap', 'dev') and (~np.isnan(D['X'][D['tr'], j])).mean() >= 0.7]
    X = D['X'][:, cols]
    X = np.where(np.isnan(X), np.nanmedian(X[fit], 0), X)
    sd = X[fit].std(0)
    return (X - X[fit].mean(0)) / np.where(sd > 0, sd, 1.0)


def knn(Z, rows, cand, k):
    """For each of `rows`, the k nearest of `cand` (never itself)."""
    d = ((Z[rows][:, None, :] - Z[cand][None, :, :]) ** 2).sum(2)
    d[rows[:, None] == cand[None, :]] = np.inf
    return cand[np.argsort(d, 1)[:, :k]]


def fp(D, trans, k=10, iters=40):
    tr, va = D['tr'], D['va']
    fit = pool(D, trans)
    Z = zspace(D, fit)
    cols = np.flatnonzero(np.isin(D['kind'], ('num', 'gap', 'dev')) & ((~np.isnan(D['X'][tr])).mean(0) >= 0.3))
    X = D['X'].copy()
    rows = np.concatenate([tr, va])
    nb = {r: n for r, n in zip(rows, knn(Z, rows, fit, k))} if trans else \
        {**{r: n for r, n in zip(tr, knn(Z, tr, tr, k))}, **{r: n for r, n in zip(va, knn(Z, va, tr, k))}}
    for j in cols:
        x = D['X'][:, j]
        known = ~np.isnan(x)
        f = np.where(known, x, np.nanmean(x[fit]))
        for _ in range(iters):
            g = f.copy()
            for r in rows:
                if not known[r]:
                    g[r] = f[nb[r]].mean()
            f = g
        X[rows, j] = f[rows]
    return {**D, 'X': X}


def smooth(D, k=10, alpha=0.5, iters=20):
    tr, va = D['tr'], D['va']
    rows = np.concatenate([tr, va])
    Z = zspace(D, rows)
    s = np.asarray(H.ref_glm(D), float)
    p = expit((s - s[tr].mean()) / s[tr].std())
    f0 = p.copy()
    f0[tr] = D['y'][tr]
    nb = knn(Z, rows, rows, k)
    f = f0.copy()
    for _ in range(iters):
        g = f.copy()
        g[va] = (1 - alpha) * f0[va] + alpha * f[nb[len(tr):]].mean(1)
        f = g
    return f


def spread(D, k=10):
    from sklearn.semi_supervised import LabelSpreading
    tr, va = D['tr'], D['va']
    rows = np.concatenate([tr, va])
    X, _ = H.impute(D, [D['names'].index(c) for c in ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd')])
    Z = (X - X[rows].mean(0)) / X[rows].std(0)
    lab = np.r_[D['y'][tr].astype(int), -np.ones(len(va), int)]
    m = LabelSpreading(kernel='knn', n_neighbors=k, alpha=0.8).fit(Z[rows], lab)
    out = np.full(len(D['X']), np.nan)
    out[rows] = m.label_distributions_[:, 1]
    return out


def self_train(D):
    from sklearn.ensemble import RandomForestClassifier
    X, _ = H.impute(D)
    tr, va = D['tr'], D['va']
    rf = lambda i, y: RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features='sqrt', max_samples=0.5,
                                             n_jobs=-1, random_state=D['seed']).fit(X[i], y)
    p0 = rf(tr, D['y'][tr]).predict_proba(X)[:, 1]
    sure = va[(p0[va] < 0.3) | (p0[va] > 0.7)]
    p = rf(np.concatenate([tr, sure]), np.r_[D['y'][tr], (p0[sure] > 0.5).astype(float)]).predict_proba(X)[:, 1]
    p[sure] = p0[sure]                                                    # rows that carried a pseudo-label keep their first score
    return p


def pair(name, prep, base):
    return {f'{name} | inductive': lambda D: base(prep(D, False)), f'{name} | transductive': lambda D: base(prep(D, True))}


MODELS = {'quadratic-IQ GLM': H.ref_glm, 'RF': H.ref_rf,
          **pair('site-centred GLM', site_centre, H.ref_glm), **pair('site-centred RF', site_centre, H.ref_rf),
          **pair('MICE GLM', mice, H.ref_glm), **pair('MICE RF', mice, H.ref_rf),
          'CE pairs | inductive': lambda D: ce(D, False), 'CE pairs | transductive': lambda D: ce(D, True),
          **pair('feature propagation GLM', fp, H.ref_glm), **pair('feature propagation RF', fp, H.ref_rf),
          'GLM scores smoothed over the graph | transductive': smooth,
          'label spreading, four GLM columns | transductive': spread,
          'self-training RF | transductive': self_train}

if __name__ == '__main__':
    r, p = H.run(MODELS, 'batch24_transductive')
    print()
    for m in MODELS:
        if m.endswith('| transductive'):
            b = m.replace('| transductive', '| inductive')
            if b not in MODELS:
                b = 'RF' if 'RF' in m else 'quadratic-IQ GLM'
            print(' ', H.paired(p, m, b))
    for m in ('site-centred GLM | inductive', 'site-centred RF | inductive', 'MICE GLM | inductive', 'MICE RF | inductive'):
        print(' ', H.paired(p, m, 'RF' if 'RF' in m else 'quadratic-IQ GLM'))
