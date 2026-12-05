"""New-model attempts, batch 1: models that compare subjects only within a site (validation only).

  balanced-site forest     every tree sees each site with the same number of ASD and control rows (sites with one
                           class are left out), so the site mean of the label is constant inside every tree
  within-site pairs GLM    conditional-logistic form of the quadratic-IQ GLM: logistic regression on the feature
                           differences of all (ASD, control) pairs of the same site, no intercept
  within-site ranking      LightGBM lambdarank with the site as the query group
  CMH forest               split statistic = Cochran-Mantel-Haenszel chi-square stratified by site:
                           (sum_s (a_s - E_s))^2 / sum_s V_s, a_s = ASD rows of site s sent left, E_s and V_s its
                           hypergeometric mean and variance given the site margins; leaf value = mean of the
                           site-centred label

All are known families (matched sampling, conditional logistic regression, grouped ranking, blocked tests); they are
run to see whether exact conditioning on the site beats the penalties.  Code by Claude (on request).
"""
import numpy as np
import pandas as pd

import nm_harness as H

TREES = 500


def balanced_site_forest(D):
    from sklearn.tree import DecisionTreeClassifier
    X, _ = H.impute(D)
    tr, y, site = D['tr'], D['y'], D['site']
    rng = np.random.RandomState(D['seed'])
    groups = [(tr[(site[tr] == s) & (y[tr] == 1)], tr[(site[tr] == s) & (y[tr] == 0)]) for s in np.unique(site[tr])]
    groups = [(a, b) for a, b in groups if len(a) and len(b)]
    F = np.zeros(len(X))
    for _ in range(TREES):
        rows = []
        for a, b in groups:
            k = max(1, int(round(0.7 * min(len(a), len(b)))))
            rows += [rng.choice(a, k, replace=False), rng.choice(b, k, replace=False)]
        rows = np.concatenate(rows)
        t = DecisionTreeClassifier(min_samples_leaf=5, max_features='sqrt', random_state=rng.randint(1 << 30))
        F += t.fit(X[rows], y[rows]).predict_proba(X)[:, 1]
    return F / TREES


def glm_features(D):
    X, _ = H.impute(D, [D['names'].index(c) for c in ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd')])
    Z = (X - X[D['tr']].mean(0)) / X[D['tr']].std(0)
    return np.column_stack([Z, Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 0] * Z[:, 1]])


def pairs_glm(D):
    from sklearn.linear_model import LogisticRegression
    F = glm_features(D)
    tr, y, site = D['tr'], D['y'], D['site']
    diffs = []
    for s in np.unique(site[tr]):
        a, b = tr[(site[tr] == s) & (y[tr] == 1)], tr[(site[tr] == s) & (y[tr] == 0)]
        if len(a) and len(b):
            d = (F[a][:, None, :] - F[b][None, :, :]).reshape(-1, F.shape[1])
            diffs.append(d / np.sqrt(len(a) * len(b)) * np.sqrt(len(a) + len(b)))      # a site counts by its size
    d = np.vstack(diffs)
    m = LogisticRegression(C=1e6, fit_intercept=False, max_iter=5000).fit(np.vstack([d, -d]),
                                                                         np.r_[np.ones(len(d)), np.zeros(len(d))])
    return F @ m.coef_[0]


def site_ranking(D):
    import lightgbm as lgb
    X = D['X'][:, D['kind'] != 'site']
    tr, y, site = D['tr'], D['y'], D['site']
    o = tr[np.argsort(site[tr], kind='stable')]
    grp = pd.Series(site[o]).value_counts(sort=False).reindex(pd.unique(site[o])).to_numpy()
    ds = lgb.Dataset(X[o], y[o].astype(int), group=grp)
    bst = lgb.train(dict(objective='lambdarank', learning_rate=0.05, max_depth=3, num_leaves=8, min_data_in_leaf=5,
                         lambdarank_truncation_level=100, verbose=-1, seed=D['seed'], bagging_fraction=0.8,
                         bagging_freq=1, feature_fraction=0.5), ds, num_boost_round=200)
    return bst.predict(X)


def cmh_split(X, y, S, rows, cols, min_child=5):
    """S: one-hot site matrix.  Returns (column, threshold) maximising the site-stratified CMH chi-square."""
    Sr, yr = S[rows], y[rows]
    use = Sr.sum(0) > 1
    Sr = Sr[:, use]
    n_s, m_s = Sr.sum(0), Sr.T @ yr
    vfac = m_s * (n_s - m_s) / (n_s ** 2 * (n_s - 1))
    best, out = 1e-9, None
    for j in cols:
        x = X[rows, j]
        o = np.argsort(x, kind='stable')
        xs = x[o]
        cut = np.flatnonzero(xs[1:] != xs[:-1])                      # left = positions 0..cut
        cut = cut[(cut + 1 >= min_child) & (len(rows) - cut - 1 >= min_child)]
        if len(cut) == 0:
            continue
        nL = np.cumsum(Sr[o], 0)[cut]                                # (cuts, sites)
        aL = np.cumsum(Sr[o] * yr[o][:, None], 0)[cut]
        num = (aL - nL * m_s / n_s).sum(1) ** 2
        den = (nL * (n_s - nL) * vfac).sum(1)
        stat = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
        k = int(np.argmax(stat))
        if stat[k] > best:
            best, out = stat[k], (j, (xs[cut[k]] + xs[cut[k] + 1]) / 2)
    return out


def cmh_tree(X, y, yc, S, rows, depth, rng, mtry):
    if depth == 0 or len(rows) < 10:
        return yc[rows].mean()
    sp = cmh_split(X, y, S, rows, rng.choice(X.shape[1], mtry, replace=False))
    if sp is None:
        return yc[rows].mean()
    left = X[rows, sp[0]] <= sp[1]
    return sp + (cmh_tree(X, y, yc, S, rows[left], depth - 1, rng, mtry),
                 cmh_tree(X, y, yc, S, rows[~left], depth - 1, rng, mtry))


def predict(t, X, q, out):
    if not isinstance(t, tuple):
        out[q] += t
        return
    left = X[q, t[0]] <= t[1]
    predict(t[2], X, q[left], out)
    predict(t[3], X, q[~left], out)


def cmh_forest(D, centred_leaf=True):
    X, _ = H.impute(D, np.flatnonzero(D['kind'] != 'site'))
    tr, y, site = D['tr'], D['y'], D['site']
    lev = np.unique(site[tr])
    S = (site[:, None] == lev[None, :]).astype(float)
    off = pd.Series(y[tr]).groupby(site[tr]).transform('mean').to_numpy() - y[tr].mean()
    yc = y.copy()
    if centred_leaf:
        yc[tr] = y[tr] - off
    rng = np.random.RandomState(D['seed'])
    mtry = int(round(np.sqrt(X.shape[1])))
    F = np.zeros(len(X))
    for _ in range(TREES):
        bag = tr[rng.choice(len(tr), len(tr) // 2, replace=False)]
        predict(cmh_tree(X, y, yc, S, bag, 12, rng, mtry), X, np.arange(len(X)), F)
    return F / TREES


if __name__ == '__main__':
    r, p = H.run({'balanced-site forest': balanced_site_forest, 'within-site pairs GLM': pairs_glm,
                  'within-site ranking (lambdarank)': site_ranking, 'CMH forest': cmh_forest,
                  'CMH forest, raw leaf labels': lambda D: cmh_forest(D, False)}, 'batch1_sitecond')
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    for a in dict.fromkeys(k[0] for k in p):
        for b in ('RF (scikit-learn)', 'quadratic-IQ GLM'):
            print(' ', H.paired(p, a, b, ref), '| ABIDE II', H.paired(p, a, b, ref, target=1).split(': ')[1])
