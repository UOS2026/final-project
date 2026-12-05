"""New-model attempts, batch 3: three designs for "one tight class inside one diffuse class" (validation only).

Designs proposed by an independent sub-agent with a literature check (each "neighbouring, not the same" or "not found
in that search"); specifications fixed there, implemented here without tuning.

  ICS   inflated-control surrogates.  The positive class is not learned from the ASD rows.  Control rows are copied
        and perturbed by a 5-parameter shock law; a forest separates controls from perturbed controls; the real ASD
        training rows are used only to choose the 5 parameters (inner 5-fold over controls).
  SCAD  same-site control-anchored difference learner.  Rows are (subject, same-site training control) pairs with
        absolute differences as features; a new subject is scored by the mean logit over its anchors.
  SEP   sorted exceedance profile.  Per group of columns, the k smallest control-referenced tail probabilities,
        calibrated for the number of measured cells by a Beta CDF; non-negative logistic regression on 15 features.

Code by Claude (on request).
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats

import nm_harness as H

MOTION = ('func_mean_fd', 'func_num_fd', 'func_perc_fd', 'func_outlier', 'func_dvars')


def numeric_cols(D):
    return [j for j in range(len(D['names'])) if D['kind'][j] in ('num', 'gap') and (~np.isnan(D['X'][D['tr'], j])).sum() >= 10]


def group_of(name):
    if name in MOTION:
        return 'motion'
    if name in ('FIQ', 'VIQ', 'PIQ', 'VIQ_minus_PIQ', 'FIQ_minus_meanVP') or name.startswith('WISC_IV_'):
        return 'iq'
    return 'rest'


# ----------------------------------------------------------------------------- ICS
def ics(D, n_theta=30, copies=10, kappa=10.0):
    from sklearn.ensemble import RandomForestClassifier
    cols = numeric_cols(D)
    X, tr, y, site = D['X'][:, cols], D['tr'], D['y'], D['site']
    names = [D['names'][j] for j in cols]
    grp = np.array([group_of(n) for n in names])
    tc = tr[y[tr] == 0]
    asd = tr[y[tr] == 1]
    pool_med = np.nanmedian(X[tc], 0)
    mad = np.nanmedian(np.abs(X[tc] - pool_med), 0) * 1.4826
    mad = np.where(mad > 0, mad, 1.0)
    centre = np.tile(pool_med, (len(X), 1))
    for s in np.unique(site[tc]):
        rows = tc[site[tc] == s]
        n = (~np.isnan(X[rows])).sum(0)
        with np.errstate(all='ignore'):
            med = np.where(n > 0, np.nanmedian(X[rows], 0), pool_med)
        centre[site == s] = (n * med + kappa * pool_med) / (n + kappa)
    Zn = (X - centre) / mad                                            # NaN where unmeasured
    Z = np.where(np.isnan(Zn), 0.0, Zn)
    rng = np.random.RandomState(D['seed'])

    def surrogates(rows, th, r):
        rho, tau, q = dict(iq=th[0], motion=th[1], rest=th[2]), th[3], dict(iq=th[4], motion=1.0, rest=0.5)
        base = np.repeat(rows, copies)
        out = Z[base].copy()
        meas = ~np.isnan(Zn[base])
        for g in ('iq', 'motion', 'rest'):
            cg = grp == g
            hit = r.rand(len(base)) < rho[g]
            sign = np.where(r.rand(len(base)) < q[g], 1.0, -1.0)
            shock = sign[:, None] * tau * r.exponential(1.0, (len(base), cg.sum()))
            out[:, cg] += shock * (hit[:, None] & meas[:, cg])
        return out

    def forest(rows, th, r, trees):
        S = surrogates(rows, th, r)
        m = RandomForestClassifier(n_estimators=trees, min_samples_leaf=10, n_jobs=-1, random_state=r.randint(1 << 30))
        return m.fit(np.vstack([Z[rows], S]), np.r_[np.zeros(len(rows)), np.ones(len(S))])

    thetas = [(rng.choice([.25, .5, .75]), rng.choice([.25, .5, .75]), rng.choice([.25, .5, .75]),
               rng.choice([.5, 1., 2.]), rng.choice([.25, .5, .75])) for _ in range(n_theta)]
    folds = np.array_split(rng.permutation(tc), 5)
    auc = []
    for th in thetas:
        a = []
        for k in range(5):
            fit_rows = np.concatenate([folds[i] for i in range(5) if i != k])
            m = forest(fit_rows, th, rng, 100)
            rows = np.concatenate([folds[k], asd])
            a.append(H.pn.auroc(np.r_[np.zeros(len(folds[k])), np.ones(len(asd))], m.predict_proba(Z[rows])[:, 1]))
        auc.append(np.mean(a))
    top = np.argsort(auc)[::-1][:5]
    F = np.zeros(len(X))
    for i in top:
        F += forest(tc, thetas[i], rng, 200).predict_proba(Z)[:, 1]
    D.setdefault('_ics', {})[D['seed']] = (float(np.max(auc)), float(np.min(auc)), [thetas[i] for i in top])
    return F / len(top)


# ----------------------------------------------------------------------------- SCAD
def scad(D, linear=False, n_anchor=15):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    cols = numeric_cols(D)
    X, tr, y, site = D['X'][:, cols], D['tr'], D['y'], D['site']
    names = [D['names'][j] for j in cols]
    tc = tr[y[tr] == 0]
    mad = np.nanmedian(np.abs(X[tc] - np.nanmedian(X[tc], 0)), 0) * 1.4826
    mad = np.where(mad > 0, mad, 1.0)
    age = H.col(D, 'AGE_AT_SCAN')
    sex = H.col(D, 'SEX=1') if 'SEX=1' in D['names'] else D['X'][:, [j for j, n in enumerate(D['names']) if n.startswith('SEX=')][0]]
    mot = np.array([n in MOTION for n in names])
    rng = np.random.RandomState(D['seed'])

    def anchors(i):
        a = tc[(site[tc] == site[i]) & (tc != i)]
        if len(a) > n_anchor:
            a = rng.choice(a, n_anchor, replace=False)
        if len(a) < 5:
            rest = tc[(site[tc] != site[i]) & (tc != i)]
            near = rest[np.argsort(np.abs(age[rest] - age[i]))[:5 - len(a)]]
            a = np.concatenate([a, near])
        return a

    def feats(i, a):
        d = (X[i][None, :] - X[a]) / mad
        f = np.where(mot[None, :], d, np.abs(d))
        return np.column_stack([f, np.abs(age[i] - age[a]), (sex[i] == sex[a]).astype(float),
                                (site[i] == site[a]).astype(float)])

    A = {i: anchors(i) for i in range(len(X))}
    P = np.vstack([feats(i, A[i]) for i in tr])
    owner = np.concatenate([np.full(len(A[i]), k) for k, i in enumerate(tr)])
    w = np.concatenate([np.full(len(A[i]), 1.0 / len(A[i])) for i in tr])
    yp = y[tr][owner]
    models = []
    if linear:
        Pz = np.where(np.isnan(P), 0.0, P)
        models.append(LogisticRegression(C=1.0, max_iter=2000).fit(Pz, yp, sample_weight=w))
    else:
        for b in range(10):
            boot = rng.randint(0, len(tr), len(tr))
            idx = np.concatenate([np.flatnonzero(owner == k) for k in boot])
            models.append(HistGradientBoostingClassifier(max_depth=2, max_iter=60, learning_rate=0.05, min_samples_leaf=50,
                                                         random_state=b).fit(P[idx], yp[idx], sample_weight=w[idx]))
    F = np.zeros(len(X))
    for i in range(len(X)):
        f = feats(i, A[i])
        if linear:
            f = np.where(np.isnan(f), 0.0, f)
        F[i] = np.mean([m.decision_function(f).mean() for m in models])
    return F


# ----------------------------------------------------------------------------- SEP
def sep(D, K=3):
    cols = numeric_cols(D)
    X, tr, y = D['X'][:, cols], D['tr'], D['y']
    names = [D['names'][j] for j in cols]
    tc = tr[y[tr] == 0]
    is_tc = np.zeros(len(X), bool)
    is_tc[tc] = True
    med = np.nanmedian(X[tc], 0)
    U = np.full(X.shape, np.nan)
    for j, nm in enumerate(names):
        dev = (X[:, j] - med[j]) if nm in MOTION else np.abs(X[:, j] - med[j])
        ref = dev[tc]
        ref = ref[~np.isnan(ref)]
        ge = (ref[None, :] >= dev[:, None]).sum(1).astype(float)
        nj = np.full(len(X), float(len(ref)))
        own = is_tc & ~np.isnan(dev)                                   # leave-one-out for the training controls
        ge[own] -= 1
        nj[own] -= 1
        U[:, j] = np.where(np.isnan(dev), np.nan, (1 + ge) / (nj + 1))

    def grp(nm):
        if nm in MOTION:
            return 'motion'
        if nm.startswith('anat_'):
            return 'anat'
        if nm.startswith('func_'):
            return 'func'
        return 'iq' if group_of(nm) == 'iq' else 'other'
    g = np.array([grp(n) for n in names])
    B = []
    for name in ('iq', 'motion', 'anat', 'func', 'other'):
        u = np.sort(np.where(np.isnan(U[:, g == name]), np.inf, U[:, g == name]), 1)
        m = np.isfinite(u).sum(1)
        for k in range(1, K + 1):
            b = np.zeros(len(X))
            ok = m >= k
            if u.shape[1] >= k:
                b[ok] = -np.log(np.maximum(stats.beta.cdf(u[ok, k - 1], k, m[ok] - k + 1), 1e-12))
            B.append(b)
    B = np.column_stack(B)
    sd = B[tr].std(0)
    B = B / np.where(sd > 0, sd, 1.0)

    def loss(w):
        z = w[0] + B[tr] @ w[1:]
        p = 1 / (1 + np.exp(-z))
        l = -np.mean(y[tr] * np.log(p + 1e-12) + (1 - y[tr]) * np.log(1 - p + 1e-12)) + 0.5 * (w[1:] ** 2).sum() / len(tr)
        gr = np.r_[np.mean(p - y[tr]), B[tr].T @ (p - y[tr]) / len(tr) + w[1:] / len(tr)]
        return l, gr
    res = optimize.minimize(loss, np.zeros(B.shape[1] + 1), jac=True, method='L-BFGS-B',
                            bounds=[(None, None)] + [(0, None)] * B.shape[1])
    return B @ res.x[1:]


if __name__ == '__main__':
    models = {'SEP (sorted exceedance profile)': sep, 'SCAD (pair forest of boosters)': scad,
              'SCAD, linear ablation': lambda D: scad(D, True), 'ICS (inflated-control surrogates)': ics}
    r, p = H.run(models, 'batch3_twosided')
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    for a in models:
        for b in ('RF (scikit-learn)', 'quadratic-IQ GLM'):
            print(' ', H.paired(p, a, b, ref), '| ABIDE II', H.paired(p, a, b, ref, target=1).split(': ')[1])
