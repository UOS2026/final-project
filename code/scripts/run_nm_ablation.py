"""PCF ablation: which ingredient does what (validation only).

One forest code, three switches.

  split      'var'  ordinary variance reduction (= the statistic below with a single stratum)
             'cmh'  Cochran-Mantel-Haenszel chi-square stratified by site
  missing    'impute'   training median, then no missing values exist
             'default'  rows without a value follow the side that maximises the split statistic (XGBoost style)
             'parent'   rows without a value stop and keep the node mean (Trinary-tree style)
             'third'    rows without a value take no increment and continue in a subtree of their own (PCF)
             'frac'     rows without a value take no increment and get the size-weighted average of both children;
                        training rows without a value are not passed down (PCF, fractional variant)
  values     'mean'         leaf means of the label, written as increments (child mean - node mean over all rows)
             'zerosum'      child mean - mean of the measured rows of the node
             'conditional'  mean stratum residual of the child (PCF)

Tables: the leak-free inputs as they are, and two planted leaks.
  planted A  FIQ blanked for ASD rows with probability 0.5 at every site (a partial leak: no site x column cell is
             exclusive, so the cell-blanking preprocessing rule would not see it)
  planted B  at the four largest sites FIQ is blanked for every control (measured for ASD only, the SBL pattern)

Code by Claude (on request).
"""
import numpy as np
import pandas as pd

import nm_harness as H

TREES, DEPTH, MIN_CHILD = 300, 12, 5
FIQ_COLS = ('FIQ', 'FIQ_minus_meanVP', 'FIQ_dev')


def stat_for(S, yr, o, cut, extra=None):
    """Stratified statistic for the cuts of one sorted column.  extra = (strata one-hot, y) of rows added to the left."""
    n_s, m_s = S.sum(0), S.T @ yr
    nL = np.cumsum(S[o], 0)[cut]
    aL = np.cumsum(S[o] * yr[o][:, None], 0)[cut]
    if extra is not None:
        n_s, m_s = n_s + extra[0].sum(0), m_s + extra[0].T @ extra[1]
        nL, aL = nL + extra[0].sum(0), aL + extra[0].T @ extra[1]
    ok = n_s > 1
    vfac = np.where(ok, m_s * (n_s - m_s) / (np.maximum(n_s, 1) ** 2 * np.maximum(n_s - 1, 1)), 0.0)
    num = ((aL - nL * m_s / np.maximum(n_s, 1)) * ok).sum(1) ** 2
    den = (nL * (n_s - nL) * vfac).sum(1)
    return np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)


def best_split(X, y, G, rows, cols, missing):
    best, out = 1e-9, None
    for j in cols:
        x = X[rows, j]
        m = ~np.isnan(x)
        if m.sum() < 2 * MIN_CHILD:
            continue
        r, xm = rows[m], x[m]
        o = np.argsort(xm, kind='stable')
        xs = xm[o]
        cut = np.flatnonzero(xs[1:] != xs[:-1])
        n0 = len(rows) - len(r)
        options = [None]
        if missing == 'default' and n0:
            options = [False, True]
        for dl in options:
            add = n0 if dl else 0
            keep = cut[(cut + 1 + add >= MIN_CHILD) & (len(r) - cut - 1 + (n0 - add if dl is not None else 0) >= MIN_CHILD)]
            if len(keep) == 0:
                continue
            if dl is None:
                st = stat_for(G[r], y[r], o, keep)
            else:
                rm = rows[~m]
                Sall = np.vstack([G[r], G[rm]])
                # rows without a value are counted in the strata totals; on the left only when dl is True
                n_s, m_s = Sall.sum(0), Sall.T @ np.r_[y[r], y[rm]]
                nL = np.cumsum(G[r][o], 0)[keep] + (G[rm].sum(0) if dl else 0)
                aL = np.cumsum(G[r][o] * y[r][o][:, None], 0)[keep] + (G[rm].T @ y[rm] if dl else 0)
                ok = n_s > 1
                vfac = np.where(ok, m_s * (n_s - m_s) / (np.maximum(n_s, 1) ** 2 * np.maximum(n_s - 1, 1)), 0.0)
                num = ((aL - nL * m_s / np.maximum(n_s, 1)) * ok).sum(1) ** 2
                den = (nL * (n_s - nL) * vfac).sum(1)
                st = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
            k = int(np.argmax(st))
            if st[k] > best:
                best, out = st[k], (j, (xs[keep[k]] + xs[keep[k] + 1]) / 2, bool(dl))
    return out


def grow(X, y, G, gid, rows, depth, rng, mtry, missing, values):
    if depth == 0 or len(rows) < 2 * MIN_CHILD:
        return None
    sp = best_split(X, y, G, rows, rng.choice(X.shape[1], mtry, replace=False), missing)
    if sp is None:
        return None
    j, thr, dl = sp
    x = X[rows, j]
    m = ~np.isnan(x)
    with np.errstate(invalid='ignore'):
        left = np.where(m, x <= thr, dl if missing == 'default' else False)
    right = ~left & (m | (missing == 'default'))
    if values == 'mean':
        ref = y[rows].mean()
        inc = (y[rows[left]].mean() - ref, y[rows[right]].mean() - ref)
    elif values == 'zerosum':
        ref = y[rows[m]].mean()
        inc = (y[rows[left]].mean() - ref, y[rows[right]].mean() - ref)
    else:
        r = rows[m]
        e = np.zeros(len(rows))
        e[m] = y[r] - pd.Series(y[r]).groupby(gid[r]).transform('mean').to_numpy()
        inc = (e[left].mean(), e[right].mean())
    kw = (depth - 1, rng, mtry, missing, values)
    third = grow(X, y, G, gid, rows[~m], *kw) if missing == 'third' else None
    return (j, thr, dl, inc[0], inc[1], grow(X, y, G, gid, rows[left], *kw), grow(X, y, G, gid, rows[right], *kw), third,
            left.sum() / max(left.sum() + right.sum(), 1))


def walk(t, X, q, F, missing):
    if t is None or len(q) == 0:
        return
    x = X[q, t[0]]
    m = ~np.isnan(x)
    with np.errstate(invalid='ignore'):
        left = np.where(m, x <= t[1], t[2] if missing == 'default' else False)
    right = ~left & (m | (missing == 'default'))
    F[q[left]] += t[3]
    F[q[right]] += t[4]
    walk(t[5], X, q[left], F, missing)
    walk(t[6], X, q[right], F, missing)
    walk(t[7], X, q[~m & ~left & ~right], F, missing)


def value(t, X, q):
    """Fractional descent.  Returns the path sum for the rows q."""
    out = np.zeros(len(q))
    if t is None or len(q) == 0:
        return out
    x = X[q, t[0]]
    m = ~np.isnan(x)
    with np.errstate(invalid='ignore'):
        left = m & (x <= t[1])
    right = m & ~left
    out[left] = t[3] + value(t[5], X, q[left])
    out[right] = t[4] + value(t[6], X, q[right])
    if (~m).any():
        wl = t[8]
        out[~m] = wl * value(t[5], X, q[~m]) + (1 - wl) * value(t[6], X, q[~m])
    return out


def forest(D, split, missing, values):
    cols = np.flatnonzero((D['kind'] != 'site') & ((~np.isnan(D['X'][D['tr']])).sum(0) > 0))
    X = D['X'][:, cols]
    if missing == 'impute':
        X = np.where(np.isnan(X), np.nanmedian(X[D['tr']], 0), X)
    gid = pd.factorize(D['site'])[0] if split == 'cmh' else np.zeros(len(X), int)
    G = np.zeros((len(X), gid.max() + 1))
    G[np.arange(len(X)), gid] = 1.0
    rng = np.random.RandomState(D['seed'])
    mtry = int(round(np.sqrt(X.shape[1])))
    F = np.zeros(len(X))
    q = np.arange(len(X))
    for _ in range(TREES):
        bag = D['tr'][rng.choice(len(D['tr']), len(D['tr']) // 2, replace=False)]
        t = grow(X, D['y'], G, gid, bag, DEPTH, rng, mtry, missing, values)
        if missing == 'frac':
            F += value(t, X, q)
        else:
            walk(t, X, q, F, missing)
    return F / TREES


def plant_a(D, rho=0.5):
    D2, X = dict(D), D['X'].copy()
    hit = (np.random.RandomState(500 + D['seed']).rand(len(X)) < rho) & (D['y'] == 1)
    for nm in FIQ_COLS:
        X[hit, D['names'].index(nm)] = np.nan
    D2['X'] = X
    return D2


def plant_b(D):
    D2, X = dict(D), D['X'].copy()
    n1 = D['n1']
    big = pd.Series(D['site'][:n1]).value_counts().index[:4]
    hit = np.isin(D['site'], big) & (D['y'] == 0)
    for nm in FIQ_COLS:
        X[hit, D['names'].index(nm)] = np.nan
    D2['X'] = X
    return D2


GRID = [('var', 'impute', 'mean'), ('var', 'default', 'mean'), ('var', 'parent', 'mean'), ('var', 'third', 'zerosum'),
        ('cmh', 'impute', 'mean'), ('cmh', 'default', 'mean'), ('cmh', 'parent', 'mean'), ('cmh', 'third', 'zerosum'),
        ('cmh', 'third', 'conditional')]

FRAC = [('var', 'frac', 'zerosum'), ('cmh', 'frac', 'zerosum'), ('cmh', 'frac', 'conditional')]

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'frac':
        GRID[:] = FRAC
    out = []
    for tag, tf in (('clean', lambda D: D), ('planted A', plant_a), ('planted B', plant_b)):
        models = {f'{s} | {m} | {v}': (lambda D, s=s, m=m, v=v: forest(tf(D), s, m, v)) for s, m, v in GRID}
        print(f'[{tag}]')
        r, _ = H.run(models, f'ablation_{tag.replace(" ", "_")}' + ('_frac' if GRID == FRAC else ''))
        r['table'] = tag
        out.append(r)
    r = pd.concat(out)
    w = r.pivot_table(index='model', columns='table', values='val_auc').reindex([f'{s} | {m} | {v}' for s, m, v in GRID])
    w['A - clean'] = w['planted A'] - w['clean']
    w['B - clean'] = w['planted B'] - w['clean']
    w['ABIDE II (clean)'] = r[r.table == 'clean'].groupby('model').abide2_auc.mean()
    print('\nval AUROC, mean over seeds: split | missing rule | values')
    print(w[['clean', 'planted A', 'A - clean', 'planted B', 'B - clean', 'ABIDE II (clean)']].round(3).to_string())
