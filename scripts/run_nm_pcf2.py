"""PCF, part 2: numerical check of the two properties, inside ABIDE II, and PCF on top of the quadratic-IQ GLM."""
import numpy as np
import pandas as pd

import nm_harness as H
import run_nm_pcf as P
from run_nm_sitecond import glm_features, pairs_glm


def check_properties():
    """Property 2: the in-bag mean of a tree's output is 0 over the measured rows and over the unmeasured rows of
    every split.  Property 1: a stratum with one class among the measured rows contributes nothing."""
    D = P.planted(H.data(0))
    keep = []
    P.pcf(D, trees=30, keep=keep)
    worst = 0.0
    for t, bag, cols in keep:
        X = D['X'][:, cols]

        def rec(node, rows):
            nonlocal worst
            if node is None or len(rows) == 0:
                return
            out = np.zeros(len(X))
            P.walk(node, X, rows, out)
            x = X[rows, node[0]]
            for grp in (rows[~np.isnan(x)], rows[np.isnan(x)]):
                if len(grp):
                    worst = max(worst, abs(out[grp].mean()))
            m = ~np.isnan(x)
            rec(node[4], rows[m][x[m] <= node[1]])
            rec(node[5], rows[m][x[m] > node[1]])
            rec(node[6], rows[~m])
        rec(t, bag)
    print(f'[property 2] largest |in-bag mean of the tree output| over the measured and the unmeasured rows of any '
          f'split, 30 trees on the planted-leak table: {worst:.1e}')
    # property 1 on a toy node: one stratum where only ASD rows are measured
    rng = np.random.RandomState(0)
    n = 200
    y = (rng.rand(n) < 0.5).astype(float)
    x = rng.randn(n)
    strata = rng.randint(0, 4, n)
    excl = strata == 0
    x[excl & (y == 0)] = np.nan                                         # stratum 0: measured for ASD only
    X = x[:, None]
    a = P.best_split(X, y, [strata], np.arange(n), [0])
    b = P.best_split(X, y, [strata], np.flatnonzero(~excl), [0])
    print(f'[property 1] split chosen with the exclusive stratum present {a} and with its rows removed {b}')


def pcf_on_glm(D, conditional=True):
    from sklearn.linear_model import LogisticRegression
    F = glm_features(D)
    m = LogisticRegression(C=1e6, max_iter=2000).fit(F[D['tr']], D['y'][D['tr']])
    p = m.predict_proba(F)[:, 1]
    return p + P.pcf(D, conditional, resp=D['y'] - p)


def rank_avg(*fns):
    return lambda D: sum(pd.Series(f(D)).rank().to_numpy() for f in fns)


if __name__ == '__main__':
    check_properties()
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    models = {'PCF on GLM residuals, conditional': pcf_on_glm,
              'PCF on GLM residuals, raw increments': lambda D: pcf_on_glm(D, False),
              'rank average: PCF + quadratic-IQ GLM': rank_avg(P.pcf, H.ref_glm),
              'rank average: PCF + within-site pairs GLM': rank_avg(P.pcf, pairs_glm)}
    r, p = H.run(models, 'batch2_pcf_glm')
    for a in models:
        for b in ('RF (scikit-learn)', 'quadratic-IQ GLM', 'rank average GLM + RF'):
            print(' ', H.paired(p, a, b, ref), '| ABIDE II', H.paired(p, a, b, ref, target=1).split(': ')[1])
    print('inside ABIDE II')
    inside = {'RF (scikit-learn)': H.ref_rf, 'quadratic-IQ GLM': H.ref_glm, 'PCF, conditional increments': P.pcf,
              'PCF, raw increments': lambda D: P.pcf(D, False), 'PCF on GLM residuals, conditional': pcf_on_glm,
              'PCF on GLM residuals, raw increments': lambda D: pcf_on_glm(D, False)}
    r2, p2 = H.run(inside, 'batch2_pcf_inside', data=H.data2)
    for a in list(inside)[2:]:
        print(' ', H.paired(p2, a, 'RF (scikit-learn)', data=H.data2))
