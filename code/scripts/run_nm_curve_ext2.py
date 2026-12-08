"""Learning curve beyond 222 rows for the conditional-expectation models (same folds as run_nm_curve_ext.py)."""
import numpy as np
import pandas as pd

import nm_harness as H
import run_nm_curve_ext as E
import run_nm_condterm2 as C

MODELS = {'quadratic-IQ GLM': H.ref_glm, 'CE pairs (full)': C.ce(), 'CE pairs, no covariance correction': C.ce(cov=False),
          'CE linear terms, products by zero rule': C.ce(products='zero')}

if __name__ == '__main__':
    pn = H.pn
    rows = []
    y = H.hg.data()['y']
    for seed in range(5):
        tr, va, _ = pn.random_split(1112, seed)
        D0 = E.build(seed, tr, va)
        base = {name: np.asarray(fn(D0), float) for name, fn in MODELS.items()}
        for K, reps in ((2, 3), (4, 2)):
            for rep in range(reps):
                rng = np.random.RandomState(9000 + 100 * seed + 10 * K + rep)
                fold = np.empty(len(va), int)
                for c in (0, 1):
                    i = rng.permutation(np.flatnonzero(y[va] == c))
                    fold[i] = np.arange(len(i)) % K
                for k in range(K):
                    held, moved = va[fold == k], va[fold != k]
                    D = E.build(seed, np.concatenate([tr, moved]), held)
                    for name, fn in MODELS.items():
                        s = np.asarray(fn(D), float)
                        rows.append(dict(model=name, seed=seed, K=K, rep=rep, fold=k, n_train=len(D['tr']),
                                         auc_more=pn.auroc(y[held], s[held]), auc_222=pn.auroc(y[held], base[name][held])))
        print('seed', seed, 'done', flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(H.os.path.join(H.OUT, 'curve_ext2.csv'), index=False)
    r['gain'] = r.auc_more - r.auc_222
    per_seed = r.groupby(['model', 'K', 'seed'], sort=False)[['n_train', 'auc_222', 'auc_more', 'gain']].mean().reset_index()
    t = per_seed.groupby(['model', 'K'], sort=False).agg(n_train=('n_train', 'mean'), auc_222=('auc_222', 'mean'),
                                                           auc_more=('auc_more', 'mean'), gain=('gain', 'mean'),
                                                           gain_sd=('gain', 'std'), seeds_up=('gain', lambda v: int((v > 0).sum())))
    pd.set_option('display.width', 200)
    print(t.round(3).to_string())
