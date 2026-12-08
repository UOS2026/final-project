"""New-model attempt, batch 2: process-conditional forest (PCF).  Validation only.

Idea.  Leak-removal so far is a preprocessing step (blank the site x column cells whose measurement pattern follows the
diagnosis, drop the IQ-instrument columns).  Here the forest itself is made unable to gain from the collection process:

  strata        the collection process is declared as a stratification, never as an input:
                site for every column; optionally site x IQ instrument for the IQ columns
  split         Cochran-Mantel-Haenszel chi-square of (left / right) x (ASD / control), stratified, computed only on
                the rows that have a measured value in the split column.  A stratum that holds one class only (an
                "exclusive cell") has zero variance and contributes nothing, so measurement patterns that follow the
                diagnosis inside a site cannot create gain.
  values        increments instead of leaf means.  'conditional': the mean, over the rows of a child, of
                y - (mean of y in the same stratum among the measured rows of the node).  'raw': child mean minus the
                mean of the measured rows of the node.  Both are zero-sum over the measured rows.
  missing       a row without a value in the split column takes no increment and continues in a third subtree grown
                on such rows only.  Being unmeasured therefore never moves a score by itself.
  score         F(x) = sum of the increments on the path, averaged over 500 trees (half of the rows, sqrt columns).

Checks: leak-free inputs; raw inputs with no cell blanking (instrument columns removed from the inputs and used as
strata); a planted leak (FIQ blanked for ASD rows with probability 0.5).  Code and derivation by Claude (on request).
"""
import numpy as np
import pandas as pd

import nm_harness as H
from nm_harness import ac, hg, kp, pn

TREES, DEPTH, MIN_CHILD = 500, 12, 5
IQ_OF = {'FIQ': ('FIQ',), 'VIQ': ('VIQ',), 'PIQ': ('PIQ',), 'VIQ_minus_PIQ': ('VIQ', 'PIQ'),
         'FIQ_minus_meanVP': ('FIQ', 'VIQ', 'PIQ'), 'FIQ_dev': ('FIQ',), 'VIQ_dev': ('VIQ',), 'PIQ_dev': ('PIQ',)}


def data_raw(seed):
    """Raw inputs: no cell blanking.  Instrument indicators are kept out of X and returned as strings per row."""
    f = H.os.path.join(H.CACHE, f'raw_seed{seed}.pkl')
    if H.os.path.exists(f):
        return pd.read_pickle(f)
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    a2 = ac.abide2(False)
    tr, va, _ = pn.random_split(len(y), seed)
    X1, names = pn.features(df, 'raw')
    X2 = ac.align(a2['df'], names)
    n_raw = len(names)
    X, names = kp.augment(np.vstack([X1, X2]), names, tr, np.concatenate([y, np.zeros(len(X2), int)]),
                          np.concatenate([site, a2['site']]), d['n_num'], ('gap', 'dev_iq'))
    kind = np.array(['num'] * d['n_num'] + ['site' if n.startswith('SITE_ID=') else
                                             'instr' if n.split('=')[0] in pn.TT else 'cat' for n in names[d['n_num']:n_raw]]
                    + ['gap', 'gap'] + ['dev'] * (len(names) - n_raw - 2))
    instr = {}
    for q in H.IQ:
        t = pn.clean_cat(df[f'{q}_TEST_TYPE']).str.lower().fillna('na').astype(str).to_numpy()
        instr[q] = np.concatenate([t, np.full(len(X2), 'na')])
    D = dict(seed=seed, X=X, names=names, kind=kind, tr=tr, va=va, n1=len(X1), q2=np.arange(len(X1), len(X)),
             y=np.concatenate([y, a2['y']]).astype(float), site=np.concatenate([site, a2['site']]), instr=instr)
    pd.to_pickle(D, f)
    return D


def strata_for(D, cols, process):
    """Integer stratum id per row for every input column."""
    site = pd.factorize(D['site'])[0]
    out = []
    for j in cols:
        nm = D['names'][j]
        if process and nm in IQ_OF and 'instr' in D:
            key = np.array(['|'.join(t) for t in zip(D['site'], *[D['instr'][q] for q in IQ_OF[nm]])])
            out.append(pd.factorize(key)[0])
        else:
            out.append(site)
    return out


def best_split(X, y, strata, rows, cols):
    best, out = 1e-9, None
    for j in cols:
        x = X[rows, j]
        m = ~np.isnan(x)
        if m.sum() < 2 * MIN_CHILD:
            continue
        r, xm = rows[m], x[m]
        ids = np.unique(strata[j][r], return_inverse=True)[1]
        S = np.zeros((len(r), ids.max() + 1))
        S[np.arange(len(r)), ids] = 1.0
        yr = y[r]
        n_s, m_s = S.sum(0), S.T @ yr
        ss = np.maximum(S.T @ (yr ** 2) - m_s ** 2 / n_s, 0.0)        # within-stratum sum of squares (binary y: CMH)
        vfac = np.where(n_s > 1, ss / (n_s * np.maximum(n_s - 1, 1)), 0.0)
        if vfac.sum() <= 0:
            continue
        o = np.argsort(xm, kind='stable')
        xs = xm[o]
        cut = np.flatnonzero(xs[1:] != xs[:-1])
        cut = cut[(cut + 1 >= MIN_CHILD) & (len(r) - cut - 1 >= MIN_CHILD)]
        if len(cut) == 0:
            continue
        nL = np.cumsum(S[o], 0)[cut]
        aL = np.cumsum(S[o] * yr[o][:, None], 0)[cut]
        num = (aL - nL * m_s / n_s).sum(1) ** 2
        den = (nL * (n_s - nL) * vfac).sum(1)
        stat = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
        k = int(np.argmax(stat))
        if stat[k] > best:
            best, out = stat[k], (j, (xs[cut[k]] + xs[cut[k] + 1]) / 2)
    return out


def grow(X, y, strata, rows, depth, rng, mtry, conditional):
    if depth == 0 or len(rows) < 2 * MIN_CHILD:
        return None
    sp = best_split(X, y, strata, rows, rng.choice(X.shape[1], mtry, replace=False))
    if sp is None:
        return None
    j, thr = sp
    x = X[rows, j]
    m = ~np.isnan(x)
    r = rows[m]
    left = x[m] <= thr
    if conditional:
        e = y[r] - pd.Series(y[r]).groupby(strata[j][r]).transform('mean').to_numpy()
    else:
        e = y[r] - y[r].mean()
    return (j, thr, e[left].mean(), e[~left].mean(), grow(X, y, strata, r[left], depth - 1, rng, mtry, conditional),
            grow(X, y, strata, r[~left], depth - 1, rng, mtry, conditional),
            grow(X, y, strata, rows[~m], depth - 1, rng, mtry, conditional))


def walk(t, X, q, F):
    if t is None or len(q) == 0:
        return
    x = X[q, t[0]]
    miss = np.isnan(x)
    with np.errstate(invalid='ignore'):
        left = ~miss & (x <= t[1])
    right = ~miss & ~left
    F[q[left]] += t[2]
    F[q[right]] += t[3]
    walk(t[4], X, q[left], F)
    walk(t[5], X, q[right], F)
    walk(t[6], X, q[miss], F)


def pcf(D, conditional=True, process=False, resp=None, trees=None, keep=None):
    """resp: response used for splits and increments (default the label; a residual gives a forest on top of a base
    model, with the stratified linear statistic that equals CMH for a binary response)."""
    cols = np.flatnonzero(~np.isin(D['kind'], ('site', 'instr')) & ((~np.isnan(D['X'][D['tr']])).sum(0) > 0))
    X, strata = D['X'][:, cols], strata_for(D, cols, process)
    rng = np.random.RandomState(D['seed'])
    mtry = int(round(np.sqrt(X.shape[1])))
    F = np.zeros(len(X))
    q = np.arange(len(X))
    r = D['y'] if resp is None else resp
    for _ in range(trees or TREES):
        bag = D['tr'][rng.choice(len(D['tr']), len(D['tr']) // 2, replace=False)]
        t = grow(X, r, strata, bag, DEPTH, rng, mtry, conditional)
        if keep is not None:
            keep.append((t, bag, cols))
        walk(t, X, q, F)
    return F / (trees or TREES)


def planted(D, rho=0.5):
    D2 = dict(D)
    X = D['X'].copy()
    hit = (np.random.RandomState(500 + D['seed']).rand(len(X)) < rho) & (D['y'] == 1)
    for nm in ('FIQ', 'FIQ_minus_meanVP', 'FIQ_dev'):
        X[hit, D['names'].index(nm)] = np.nan
    D2['X'] = X
    return D2


def rf_raw(D):
    """Ordinary RF on everything in D, instrument indicators included (median imputation)."""
    from sklearn.ensemble import RandomForestClassifier
    X, _ = H.impute(D)
    m = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features='sqrt', max_samples=0.5, n_jobs=-1,
                               random_state=D['seed']).fit(X[D['tr']], D['y'][D['tr']])
    return m.predict_proba(X)[:, 1]


if __name__ == '__main__':
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    print('[A] leak-free inputs')
    A = {'PCF, conditional increments': pcf, 'PCF, raw increments': lambda D: pcf(D, False)}
    r, p = H.run(A, 'batch2_pcf_leakfree')
    for a in A:
        print(' ', H.paired(p, a, 'RF (scikit-learn)', ref), '| ABIDE II', H.paired(p, a, 'RF (scikit-learn)', ref, target=1).split(': ')[1])
    print('[B] raw inputs, no cell blanking')
    Bm = {'RF, raw inputs with instrument columns': rf_raw,
          'PCF, site strata, conditional': pcf, 'PCF, site strata, raw increments': lambda D: pcf(D, False),
          'PCF, site x instrument strata, conditional': lambda D: pcf(D, True, True),
          'PCF, site x instrument strata, raw increments': lambda D: pcf(D, False, True)}
    r, p = H.run(Bm, 'batch2_pcf_raw', data=data_raw)
    for a in list(Bm)[1:]:
        print(' ', H.paired(p, a, 'RF (scikit-learn)', ref), '(RF = leak-free inputs) | ABIDE II',
              H.paired(p, a, 'RF (scikit-learn)', ref, target=1).split(': ')[1])
    print('[C] planted leak on the leak-free inputs (FIQ blanked for ASD rows with probability 0.5)')
    C = {'RF, planted': lambda D: H.ref_rf(planted(D)), 'PCF conditional, planted': lambda D: pcf(planted(D)),
         'PCF raw increments, planted': lambda D: pcf(planted(D), False)}
    H.run(C, 'batch2_pcf_planted')
