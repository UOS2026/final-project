"""Learning curve beyond 222 rows inside ABIDE I (validation rows only; test rows are never read).

The leak-free curve of run_nm_learning_curve.py stops at the 222 training rows; beyond that the only evidence was
ABIDE II.  Here part of the validation rows is moved to training and the rest of the validation rows is scored.

  K = 2   train on 222 + 111 = 333 rows, score the other 111 validation rows (both halves, 3 random halvings)
  K = 4   train on 222 + 166 = 388 rows, score the other 55-56 validation rows (all four folds, 2 random foldings)
  base    the same models fit on the 222 training rows, scored on exactly the same held-out validation rows

Everything that is estimated (leak-cell detection, control centres for the deviation columns, imputation, the model)
uses the enlarged training rows only.  This is an analysis of sample size: a model refit on train + validation rows is
not allowed as the final model under the team rule.  Code by Claude (on request).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import nm_harness as H
import run_nm_ablation as A
import run_nm_pcglm as G

A.TREES = 150
hg, ac, kp, pn = H.hg, H.ac, H.kp, H.pn
_base = {}


def build(seed, tr, va):
    """H.data with a chosen training set (ABIDE I rows only)."""
    if 'd' not in _base:
        _base['d'] = hg.data()
    d = _base['d']
    df, y, site = d['df'], d['y'], d['site']
    X, names = pn.features(pn.harmonise(df, pn.detect_cells(df, y, tr)), 'leakfree')
    n_raw = len(names)
    X, names = kp.augment(X, names, tr, y, site, d['n_num'], ('gap', 'dev_iq'))
    kind = np.array(['num'] * d['n_num'] + ['site' if n.startswith('SITE_ID=') else 'cat' for n in names[d['n_num']:n_raw]]
                    + ['gap', 'gap'] + ['dev'] * (len(names) - n_raw - 2))
    return dict(seed=seed, X=X, names=names, kind=kind, tr=tr, va=va, n1=len(X), q2=np.arange(0), y=y.astype(float), site=site)


def linear(D):
    X, _ = H.impute(D, [D['names'].index(c) for c in ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd')])
    Z = (X - X[D['tr']].mean(0)) / X[D['tr']].std(0)
    return LogisticRegression(C=1e6, max_iter=2000).fit(Z[D['tr']], D['y'][D['tr']]).decision_function(Z)


MODELS = {'linear logistic (4 columns)': linear, 'quadratic-IQ GLM': H.ref_glm, 'PC-GLM (strict pairs)': G.pc_glm,
          'RF': H.ref_rf, 'PCF (fractional)': G.pcf_frac,
          'PC ensemble': G.rank_avg(G.pc_glm, G.pcf_frac)}

if __name__ == '__main__':
    rows = []
    for seed in range(5):
        tr, va, _ = pn.random_split(1112, seed)
        y = hg.data()['y'] if 'd' not in _base else _base['d']['y']
        D0 = build(seed, tr, va)
        base = {name: np.asarray(fn(D0), float) for name, fn in MODELS.items()}
        for K, reps in ((2, 3), (4, 2)):
            for rep in range(reps):
                rng = np.random.RandomState(9000 + 100 * seed + 10 * K + rep)
                fold = np.empty(len(va), int)
                for c in (0, 1):                                                # stratified by label
                    i = rng.permutation(np.flatnonzero(y[va] == c))
                    fold[i] = np.arange(len(i)) % K
                for k in range(K):
                    held, moved = va[fold == k], va[fold != k]
                    D = build(seed, np.concatenate([tr, moved]), held)
                    for name, fn in MODELS.items():
                        s = np.asarray(fn(D), float)
                        rows.append(dict(model=name, seed=seed, K=K, rep=rep, fold=k, n_train=len(D['tr']),
                                         auc_more=pn.auroc(y[held], s[held]), auc_222=pn.auroc(y[held], base[name][held])))
        print('seed', seed, 'done', flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(H.os.path.join(H.OUT, 'curve_ext.csv'), index=False)
    r['gain'] = r.auc_more - r.auc_222
    per_seed = r.groupby(['model', 'K', 'seed'], sort=False)[['n_train', 'auc_222', 'auc_more', 'gain']].mean().reset_index()
    t = per_seed.groupby(['model', 'K'], sort=False).agg(n_train=('n_train', 'mean'), auc_222=('auc_222', 'mean'),
                                                           auc_more=('auc_more', 'mean'), gain=('gain', 'mean'),
                                                           gain_sd=('gain', 'std'), seeds_up=('gain', lambda v: int((v > 0).sum())))
    t['se'] = t.gain_sd / np.sqrt(5)
    print(t.round(3).to_string())
