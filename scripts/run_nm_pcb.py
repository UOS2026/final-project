"""New-model attempt, batch 5: process-conditional boosting (PCB).  Validation only.

The additive, low-complexity counterpart of the process-conditional forest (PCF).

  model       score F(x) = sum over rounds of lr * increment; no intercept and no site term in the score
  nuisance    one intercept a_s per training site, re-solved every round so that sum over the site of
              (y - sigmoid(a_s + F)) = 0.  It absorbs the site's case share and is thrown away afterwards.
              A site with one class gets a_s = +-10, its gradients vanish: it cannot teach the model anything.
  gradient    g = y - sigmoid(a_s + F),  h = p (1 - p)
  split       the stratified linear statistic of g (CMH for a binary response), strata = site, rows with a measured
              value only
  increment   Newton step on the stratum residuals of the child: sum(g - stratum mean of g) / (sum h + 1)
  missing     a row without a value takes no increment; with depth > 1 it continues in a third subtree

Ablation with the same code: one stratum, no site intercepts (plain boosting with the same missing rule).
Code and derivation by Claude (on request).
"""
import numpy as np
import pandas as pd

import nm_harness as H
import run_nm_ablation as A
import run_nm_pcf as P

ROUNDS, LR = 300, 0.05


def grow(X, g, h, strata, rows, depth, rng, mtry):
    if depth == 0 or len(rows) < 2 * P.MIN_CHILD:
        return None
    sp = P.best_split(X, g, strata, rows, rng.choice(X.shape[1], mtry, replace=False))
    if sp is None:
        return None
    j, thr = sp
    x = X[rows, j]
    m = ~np.isnan(x)
    r = rows[m]
    left = x[m] <= thr
    e = g[r] - pd.Series(g[r]).groupby(strata[j][r]).transform('mean').to_numpy()
    step = lambda k: e[k].sum() / (h[r][k].sum() + 1.0)
    return (j, thr, step(left), step(~left), grow(X, g, h, strata, r[left], depth - 1, rng, mtry),
            grow(X, g, h, strata, r[~left], depth - 1, rng, mtry), grow(X, g, h, strata, rows[~m], depth - 1, rng, mtry))


def site_intercepts(F, y, gid, tr):
    a = np.zeros(gid.max() + 1)
    for s in np.unique(gid[tr]):
        r = tr[gid[tr] == s]
        if y[r].min() == y[r].max():
            a[s] = 10.0 if y[r][0] == 1 else -10.0
            continue
        for _ in range(25):
            p = 1 / (1 + np.exp(-(a[s] + F[r])))
            a[s] = np.clip(a[s] + (y[r] - p).sum() / max((p * (1 - p)).sum(), 1e-6), -10, 10)
    return a


def pcb(D, depth=1, conditional=True, rounds=ROUNDS, path=None):
    cols = np.flatnonzero(~np.isin(D['kind'], ('site', 'instr')) & ((~np.isnan(D['X'][D['tr']])).sum(0) > 0))
    X, tr, y = D['X'][:, cols], D['tr'], D['y']
    gid = pd.factorize(D['site'])[0] if conditional else np.zeros(len(X), int)
    strata = [gid] * X.shape[1]
    rng = np.random.RandomState(D['seed'])
    mtry = max(1, X.shape[1] // 2)
    F = np.zeros(len(X))
    q = np.arange(len(X))
    for k in range(rounds):
        if conditional:
            a = site_intercepts(F, y, gid, tr)
        else:
            a = np.full(1, np.log(y[tr].mean() / (1 - y[tr].mean())))
        p = 1 / (1 + np.exp(-(a[gid] + F)))
        g, h = np.zeros(len(X)), np.zeros(len(X))
        g[tr], h[tr] = y[tr] - p[tr], p[tr] * (1 - p[tr])
        bag = tr[rng.choice(len(tr), len(tr) // 2, replace=False)]
        step = np.zeros(len(X))
        P.walk(grow(X, g, h, strata, bag, depth, rng, mtry), X, q, step)
        F += LR * step
        if path is not None and (k + 1) % 50 == 0:
            path[k + 1] = F.copy()
    return F


if __name__ == '__main__':
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    models = {}
    for d in (1, 2, 3):
        models[f'PCB depth {d}'] = lambda D, d=d: pcb(D, d)
        models[f'plain boosting, same missing rule, depth {d}'] = lambda D, d=d: pcb(D, d, False)
    print('[A] leak-free inputs')
    r, p = H.run(models, 'batch5_pcb_leakfree')
    for a in models:
        for b in ('RF (scikit-learn)', 'quadratic-IQ GLM'):
            print(' ', H.paired(p, a, b, ref), '| ABIDE II', H.paired(p, a, b, ref, target=1).split(': ')[1])
    print('[B] number of rounds (depth 1 and 2, val AUROC mean over seeds)')
    for d in (1, 2):
        rows = {}
        for seed in range(5):
            D, path = H.data(seed), {}
            pcb(D, d, path=path)
            for k, F in path.items():
                rows.setdefault(k, []).append((H.pn.auroc(D['y'][D['va']], F[D['va']]), H.pn.auroc(D['y'][D['q2']], F[D['q2']])))
        print(f'  depth {d}: ' + '  '.join(f'{k}: {np.mean([v[0] for v in rows[k]]):.3f}/{np.mean([v[1] for v in rows[k]]):.3f}' for k in sorted(rows)))
    print('[C] planted leaks (val AUROC)')
    pl = {}
    for tag, tf in (('planted A', A.plant_a), ('planted B', A.plant_b)):
        for d in (1, 2):
            pl[f'PCB depth {d}, {tag}'] = lambda D, d=d, tf=tf: pcb(tf(D), d)
            pl[f'plain boosting depth {d}, {tag}'] = lambda D, d=d, tf=tf: pcb(tf(D), d, False)
    H.run(pl, 'batch5_pcb_planted')
    print('[D] raw table, no cell blanking (instrument columns kept out)')
    H.run({f'PCB depth {d}': (lambda D, d=d: pcb(D, d)) for d in (1, 2)}, 'batch5_pcb_rawtable', data=P.data_raw)
    print('[E] inside ABIDE II')
    r2, p2 = H.run({'RF (scikit-learn)': H.ref_rf, 'quadratic-IQ GLM': H.ref_glm, 'PCB depth 1': lambda D: pcb(D, 1),
                    'PCB depth 2': lambda D: pcb(D, 2), 'plain boosting depth 2': lambda D: pcb(D, 2, False)},
                   'batch5_pcb_inside', data=H.data2)
