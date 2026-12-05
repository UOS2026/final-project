"""New-model attempts, batch 4: three designs built on the multi-site structure (validation only).

Designs proposed by an independent sub-agent with a literature check (each "neighbouring, not the same"); specifications
fixed there, implemented here without tuning.

  SOOB   site-out-of-bag forest.  Every tree is grown on a bootstrap of sites; a subject of a training site is scored
         only by the trees that never saw that site; a subject of a new site is scored by all trees.
  MTF    mask-transplant forest.  In training a row is shown, with probability 0.5, under the observation pattern of
         a row from another site (cells the donor lacks are deleted); missing flags are inputs.  Scoring averages the
         subject's own pattern with 20 transplanted ones.
  DEP    depletion prior.  If a site cohort is balanced by design, a training surplus of ASD at a site implies a
         deficit among its remaining subjects.  score = b(x) - l0 e0 - l1 e1 with a site term e0 and a same-site,
         same-sex, similar-age partner term e1; l fitted on the training rows (leave-one-out terms, cross-fitted
         base), set to 0 unless positive and more than 2 standard errors from 0.

Code by Claude (on request).
"""
import numpy as np
import pandas as pd

import nm_harness as H
from run_nm_sitecond import glm_features


def flagged(D):
    cols = np.flatnonzero((D['kind'] != 'site') & ((~np.isnan(D['X'][D['tr']])).sum(0) > 0))
    X = D['X'][:, cols]
    return X, np.nanmedian(X[D['tr']], 0), np.flatnonzero(np.isnan(X[D['tr']]).any(0))


def soob(D, B=2000):
    from sklearn.tree import DecisionTreeClassifier
    X, med, fl = flagged(D)
    Xi = np.column_stack([np.where(np.isnan(X), med, X), np.isnan(X[:, fl]).astype(float)])
    tr, y, site = D['tr'], D['y'], D['site']
    lev = np.unique(site[tr])
    rng = np.random.RandomState(D['seed'])
    num, den = np.zeros(len(X)), np.zeros(len(X))
    for _ in range(B):
        pick = rng.choice(lev, len(lev), replace=True)
        rows = np.concatenate([tr[site[tr] == s] for s in pick])
        rows = rng.choice(rows, len(rows), replace=True)
        if len(np.unique(y[rows])) < 2:
            continue
        p = DecisionTreeClassifier(min_samples_leaf=5, max_features='sqrt', random_state=rng.randint(1 << 30)) \
            .fit(Xi[rows], y[rows]).predict_proba(Xi)[:, 1]
        vote = ~np.isin(site, pick)                                   # rows of unseen sites always vote
        num += p * vote
        den += vote
    return num / np.maximum(den, 1)


def mtf(D, B=1000, q=0.5, K=20):
    from sklearn.tree import DecisionTreeClassifier
    X, med, fl = flagged(D)
    tr, y, site = D['tr'], D['y'], D['site']
    M = ~np.isnan(X)
    rng = np.random.RandomState(D['seed'])

    def design(rows, mask):
        Xm = np.where(mask, X[rows], med)
        return np.column_stack([Xm, (~mask[:, fl]).astype(float)])
    F = np.zeros(len(X))
    allq = np.arange(len(X))
    for _ in range(B):
        rows = rng.choice(tr, len(tr), replace=True)
        mask = M[rows].copy()
        for a in np.flatnonzero(rng.rand(len(rows)) < q):
            other = tr[site[tr] != site[rows[a]]]
            mask[a] &= M[rng.choice(other)]
        t = DecisionTreeClassifier(min_samples_leaf=5, max_features='sqrt', random_state=rng.randint(1 << 30)) \
            .fit(design(rows, mask), y[rows])
        own = t.predict_proba(design(allq, M))[:, 1]
        donor = M[rng.choice(tr, len(X))]                             # one random donor per subject and tree
        F += 0.5 * own + 0.5 * t.predict_proba(design(allq, M & donor))[:, 1]
    return F / B                                                      # averaging over trees replaces the K donors


def dep(D):
    from sklearn.linear_model import LogisticRegression
    Fg = glm_features(D)
    tr, y, site = D['tr'], D['y'], D['site']
    age = H.col(D, 'AGE_AT_SCAN')
    sex = D['X'][:, [j for j, n in enumerate(D['names']) if n.startswith('SEX=')][0]]
    pi = y[tr].mean()
    fit = lambda rows: LogisticRegression(C=1e6, max_iter=2000).fit(Fg[rows], y[rows])
    b = fit(tr).decision_function(Fg)
    folds = np.array_split(np.random.RandomState(D['seed']).permutation(tr), 5)
    for k in range(5):
        b[folds[k]] = fit(np.concatenate([folds[i] for i in range(5) if i != k])).decision_function(Fg[folds[k]])
    is_tr = np.zeros(len(y), bool)
    is_tr[tr] = True
    e0, e1 = np.zeros(len(y)), np.zeros(len(y))
    for i in range(len(y)):
        same = tr[(site[tr] == site[i]) & (tr != i)]                  # leave-one-out for training rows
        if len(same) == 0:
            continue
        e0[i] = (y[same].sum() - pi * len(same)) / (len(same) + 5)
        par = same[sex[same] == sex[i]]
        kap = np.exp(-(age[par] - age[i]) ** 2 / 2)
        e1[i] = (kap * (y[par] - pi)).sum() / (1 + kap.sum())
    Z = np.column_stack([np.ones(len(tr)), e0[tr], e1[tr]])
    w = np.zeros(3)
    for _ in range(50):                                               # Newton, offset b
        p = 1 / (1 + np.exp(-(b[tr] + Z @ w)))
        Hs = Z.T @ ((p * (1 - p))[:, None] * Z)
        w = w + np.linalg.solve(Hs, Z.T @ (y[tr] - p))
    se = np.sqrt(np.diag(np.linalg.inv(Hs)))
    lam = np.where((-w[1:] > 0) & (-w[1:] > 2 * se[1:]), -w[1:], 0.0)
    D.setdefault('_dep', {})[D['seed']] = (w, se, lam)
    print(f"   DEP seed {D['seed']}: coefficient (se) site {w[1]:+.2f} ({se[1]:.2f}), partner {w[2]:+.2f} ({se[2]:.2f}); "
          f"used lambda {lam[0]:.2f}, {lam[1]:.2f}")
    return b - lam[0] * e0 - lam[1] * e1, b - (-w[1]) * e0 - (-w[2]) * e1


if __name__ == '__main__':
    models = {'SOOB (site-out-of-bag forest)': soob, 'MTF (mask-transplant forest)': mtf,
              'DEP (depletion prior), thresholded': lambda D: dep(D)[0],
              'DEP, fitted coefficients as they are': lambda D: dep(D)[1]}
    r, p = H.run(models, 'batch4_multisite')
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    for a in models:
        for b in ('RF (scikit-learn)', 'quadratic-IQ GLM'):
            print(' ', H.paired(p, a, b, ref), '| ABIDE II', H.paired(p, a, b, ref, target=1).split(': ')[1])
    print('inside ABIDE II')
    r2, p2 = H.run({'RF (scikit-learn)': H.ref_rf, 'SOOB (site-out-of-bag forest)': soob, 'MTF (mask-transplant forest)': mtf},
                   'batch4_inside', data=H.data2)
    for a in ('SOOB (site-out-of-bag forest)', 'MTF (mask-transplant forest)'):
        print(' ', H.paired(p2, a, 'RF (scikit-learn)', data=H.data2))
