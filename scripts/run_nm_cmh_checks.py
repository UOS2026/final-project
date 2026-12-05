"""CMH forest: placebo (site labels of the training rows shuffled) and a Mantel-Haenszel leaf value (validation only)."""
import numpy as np
import pandas as pd

import nm_harness as H
import run_nm_sitecond as B


def shuffled(D):
    D2 = dict(D)
    site = D['site'].copy()
    site[D['tr']] = np.random.RandomState(777 + D['seed']).permutation(site[D['tr']])
    D2['site'] = site
    return D2


def mh_tree(X, y, S, rows, depth, rng, mtry, bag_stats):
    """Leaf value = Mantel-Haenszel risk difference, leaf vs the rest of the bag, stratified by site."""
    def leaf():
        nS, mS = bag_stats
        nl, al = S[rows].sum(0), S[rows].T @ y[rows]
        w = nl * (nS - nl) / np.maximum(nS, 1)
        num = (al - nl * mS / np.maximum(nS, 1)).sum()
        return num / w.sum() if w.sum() > 0 else 0.0
    if depth == 0 or len(rows) < 10:
        return leaf()
    sp = B.cmh_split(X, y, S, rows, rng.choice(X.shape[1], mtry, replace=False))
    if sp is None:
        return leaf()
    left = X[rows, sp[0]] <= sp[1]
    return sp + (mh_tree(X, y, S, rows[left], depth - 1, rng, mtry, bag_stats),
                 mh_tree(X, y, S, rows[~left], depth - 1, rng, mtry, bag_stats))


def cmh_forest_mh(D):
    X, _ = H.impute(D, np.flatnonzero(D['kind'] != 'site'))
    tr, y, site = D['tr'], D['y'], D['site']
    S = (site[:, None] == np.unique(site[tr])[None, :]).astype(float)
    rng = np.random.RandomState(D['seed'])
    mtry = int(round(np.sqrt(X.shape[1])))
    F = np.zeros(len(X))
    for _ in range(B.TREES):
        bag = tr[rng.choice(len(tr), len(tr) // 2, replace=False)]
        B.predict(mh_tree(X, y, S, bag, 12, rng, mtry, (S[bag].sum(0), S[bag].T @ y[bag])), X, np.arange(len(X)), F)
    return F / B.TREES


if __name__ == '__main__':
    models = {'CMH forest, MH leaf value': cmh_forest_mh,
              'CMH forest, shuffled sites': lambda D: B.cmh_forest(shuffled(D)),
              'CMH forest, raw leaf labels, shuffled sites': lambda D: B.cmh_forest(shuffled(D), False),
              'balanced-site forest, shuffled sites': lambda D: B.balanced_site_forest(shuffled(D))}
    r, p = H.run(models, 'batch1_cmh_checks')
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    for a in models:
        print(' ', H.paired(p, a, 'RF (scikit-learn)', ref), '| ABIDE II', H.paired(p, a, 'RF (scikit-learn)', ref, target=1).split(': ')[1])
    print('inside ABIDE II')
    r2, p2 = H.run({'RF (scikit-learn)': H.ref_rf, 'CMH forest, MH leaf value': cmh_forest_mh}, 'batch1_cmh_checks_inside', data=H.data2)
    print(' ', H.paired(p2, 'CMH forest, MH leaf value', 'RF (scikit-learn)', data=H.data2))
