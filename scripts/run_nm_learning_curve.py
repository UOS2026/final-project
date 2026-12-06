"""Learning curve on the leak-removed inputs (validation only).

The stage-4 curve (2026-11-25) was made before the measurement-process leak was removed and read "not saturated,
+.03 AUROC per doubling".  This repeats it on the leak-free table.

  [1] ABIDE I    random subsets of the 222 training rows (55 / 111 / 166 / 222), scored on the same 222 val rows
  [2] ABIDE II   appendix: the same question with more rows.  Val = a fixed 222 ABIDE II rows, training subsets of
                 111 / 222 / 444 / 892 of the other ABIDE II rows.  Nothing is selected here.

Models: linear logistic and quadratic-IQ GLM (four columns), RF, PCF (fractional, 150 trees).  Code by Claude.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import nm_harness as H
import run_nm_ablation as A

A.TREES = 150


def linear(D):
    X, _ = H.impute(D, [D['names'].index(c) for c in ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd')])
    Z = (X - X[D['tr']].mean(0)) / X[D['tr']].std(0)
    return LogisticRegression(C=1e6, max_iter=2000).fit(Z[D['tr']], D['y'][D['tr']]).decision_function(Z)


MODELS = {'linear logistic (4 columns)': linear, 'quadratic-IQ GLM': H.ref_glm, 'RF': H.ref_rf,
          'PCF (fractional)': lambda D: A.forest(D, 'cmh', 'frac', 'conditional')}


def curve(tag, get, sizes, reps):
    rows = []
    for seed in range(5):
        D, pool, va = get(seed)
        for n in sizes:
            for rep in range(1 if n == len(pool) else reps):
                sub = pool if n == len(pool) else np.random.RandomState(7000 + 100 * seed + rep).choice(pool, n, replace=False)
                D2 = dict(D)
                D2['tr'], D2['va'] = sub, va
                for name, fn in MODELS.items():
                    try:
                        s = np.asarray(fn(D2), float)
                        rows.append(dict(table=tag, model=name, seed=seed, n=n, rep=rep, auc=H.pn.auroc(D['y'][va], s[va]),
                                         within=H.pn.within_site_auroc(D['y'][va], s[va], D['site'][va])))
                    except Exception as e:                                       # e.g. a column never measured in a small subset
                        rows.append(dict(table=tag, model=name, seed=seed, n=n, rep=rep, auc=np.nan, within=np.nan))
        print(' ', tag, 'seed', seed, 'done', flush=True)
    return pd.DataFrame(rows)


def abide1(seed):
    D = H.data(seed)
    return D, D['tr'], D['va']


def abide2(seed):
    D = H.data2(seed)
    return D, np.concatenate([D['tr'], D['va'][222:]]), D['va'][:222]


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    out = []
    if what in ('all', '1'):
        out.append(curve('ABIDE I', abide1, (55, 111, 166, 222), 5))
    if what in ('all', '2'):
        out.append(curve('inside ABIDE II', abide2, (111, 222, 444, 892), 3))
    r = pd.concat(out)
    f = H.os.path.join(H.OUT, f'learning_curve_{what}.csv')
    r.to_csv(f, index=False)
    per_seed = r.groupby(['table', 'model', 'n', 'seed']).auc.mean().reset_index()
    t = per_seed.groupby(['table', 'model', 'n'], sort=False).auc.agg(['mean', 'std']).round(3)
    print(t.unstack('n').to_string())
