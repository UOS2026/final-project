"""A non-site change to the split formula: interval (two-sided) splits.  Validation only.

Known property of this table: ASD rows sit in BOTH tails of IQ (variance 1.7-1.9 x the controls inside sites).  An
ordinary split x <= t needs two levels to cut out a middle band, and each level halves the rows.  Here one split is
"inside [a, b] / outside", both ends searched; the usual gain formula is unchanged
    gain = S_in^2 / n_in + S_out^2 / n_out - S^2 / n          (variance reduction; XGBoost's gain with h = 1, lambda = 0)
and x <= t is the special case a = -inf.  The hand-made |IQ - control centre| columns are the fixed, symmetric version.

Same forest code for all rows of the table: 300 trees, half of the rows, sqrt columns, depth 12, min child 5, median
imputation, leaf = label mean.  Interval tests in trees are an existing idea; code by Claude (on request).
"""
import numpy as np
import pandas as pd

import nm_harness as H

TREES, DEPTH, MIN_CHILD = 300, 12, 5


def best_split(X, y, rows, cols, interval):
    best, out = 1e-9, None
    m, T = len(rows), y[rows].sum()
    for j in cols:
        x = X[rows, j]
        o = np.argsort(x, kind='stable')
        xs = x[o]
        S = np.r_[0.0, np.cumsum(y[rows][o])]
        b = np.r_[0, np.flatnonzero(xs[1:] != xs[:-1]) + 1, m]              # boundaries between distinct values
        if len(b) < 3:
            continue
        if interval:
            i, k = np.meshgrid(b, b, indexing='ij')
            ok = (k > i) & ~((i == 0) & (k == m))
        else:
            i, k = np.zeros(len(b) - 2, int), b[1:-1]
            ok = np.ones(len(k), bool)
        c = (k - i).astype(float)
        ok = ok & (c >= MIN_CHILD) & (m - c >= MIN_CHILD)
        if not ok.any():
            continue
        s = S[k] - S[i]
        with np.errstate(divide='ignore', invalid='ignore'):
            g = np.where(ok, s ** 2 / c + (T - s) ** 2 / (m - c) - T ** 2 / m, -1.0)
        a = np.unravel_index(np.argmax(g), g.shape)
        if g[a] > best:
            ii, kk = int(i[a]), int(k[a])
            lo = -np.inf if ii == 0 else (xs[ii - 1] + xs[ii]) / 2
            hi = np.inf if kk == m else (xs[kk - 1] + xs[kk]) / 2
            best, out = g[a], (j, lo, hi)
    return out


def grow(X, y, rows, depth, rng, mtry, interval, stats):
    if depth == 0 or len(rows) < 2 * MIN_CHILD or y[rows].min() == y[rows].max():
        return y[rows].mean()
    sp = best_split(X, y, rows, rng.choice(X.shape[1], mtry, replace=False), interval)
    if sp is None:
        return y[rows].mean()
    j, lo, hi = sp
    stats[0] += 1
    stats[1] += np.isfinite(lo) and np.isfinite(hi)
    stats[2][j] += np.isfinite(lo) and np.isfinite(hi)
    inside = (X[rows, j] > lo) & (X[rows, j] <= hi)
    return (j, lo, hi, grow(X, y, rows[inside], depth - 1, rng, mtry, interval, stats),
            grow(X, y, rows[~inside], depth - 1, rng, mtry, interval, stats))


def predict(t, X, q, out):
    if not isinstance(t, tuple):
        out[q] += t
        return
    inside = (X[q, t[0]] > t[1]) & (X[q, t[0]] <= t[2])
    predict(t[3], X, q[inside], out)
    predict(t[4], X, q[~inside], out)


def forest(D, interval, kinds=('num', 'cat', 'gap', 'dev')):
    cols = np.flatnonzero(np.isin(D['kind'], kinds))
    X, ok = H.impute(D, cols)
    names = [D['names'][j] for j in cols[ok]]
    rng = np.random.RandomState(D['seed'])
    mtry = int(round(np.sqrt(X.shape[1])))
    F, q = np.zeros(len(X)), np.arange(len(X))
    stats = [0, 0, np.zeros(X.shape[1])]
    for _ in range(TREES):
        bag = D['tr'][rng.choice(len(D['tr']), len(D['tr']) // 2, replace=False)]
        predict(grow(X, D['y'], bag, DEPTH, rng, mtry, interval, stats), X, q, F)
    D.setdefault('_int', {})[(D['seed'], interval, kinds)] = (stats[1] / max(stats[0], 1), names, stats[2])
    return F / TREES


if __name__ == '__main__':
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    raw = ('num', 'cat')
    share = {}

    def run(interval, kinds):
        def f(D):
            s = forest(D, interval, kinds)
            share.setdefault((interval, kinds), []).append(D['_int'][(D['seed'], interval, kinds)])
            return s
        return f
    models = {'ordinary splits, original columns': run(False, raw), 'interval splits, original columns': run(True, raw),
              'ordinary splits, + gap and deviation columns': run(False, ('num', 'cat', 'gap', 'dev')),
              'interval splits, + gap and deviation columns': run(True, ('num', 'cat', 'gap', 'dev'))}
    r, p = H.run(models, 'batch16_interval')
    for a, b in (('interval splits, original columns', 'ordinary splits, original columns'),
                 ('interval splits, + gap and deviation columns', 'ordinary splits, + gap and deviation columns'),
                 ('ordinary splits, + gap and deviation columns', 'ordinary splits, original columns')):
        print(' ', H.paired(p, a, b), '| ABIDE II', H.paired(p, a, b, target=1).split(': ')[1])
    for a in models:
        print(' ', H.paired(p, a, 'quadratic-IQ GLM', ref))
    for key in ((True, raw), (True, ('num', 'cat', 'gap', 'dev'))):
        v = share[key]
        tot = sum(x[2] for x in v)
        top = np.argsort(tot)[::-1][:6]
        print(f'  share of two-sided splits ({"original" if key[1] == raw else "all"} columns): {np.mean([x[0] for x in v]):.2f};'
              f' columns with most: ' + ', '.join(f'{v[0][1][i]} {int(tot[i])}' for i in top))
