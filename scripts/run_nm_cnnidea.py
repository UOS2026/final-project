"""Borrowing the ideas of a CNN for the table, and the subject as a matrix (validation only).

A CNN has two ideas: the SAME small filter is applied at every position (weight sharing), and the responses are
pooled so that it does not matter WHERE the pattern occurred.  On this table a "position" is a column: after every
column is written as a deviation from the training controls, "this value is unusual" means the same thing in every
column, and ASD rows are unusual in different columns for different subjects.

  SFP   shared filter + pooling.  z = (x - control median) / control MAD.  Four hinge filters relu(w z + b), the same
        for every column (8 parameters, learned).  Pooling: mean and max over the measured columns of a group (IQ,
        motion, anatomical QC, functional QC, other).  Linear read-out on 5 x 4 x 2 pooled responses (weight decay).
        A row's unmeasured columns are simply not pooled.
        ablation: fixed filters relu(z), relu(-z), relu(z - 1.5), relu(-z - 1.5), read-out only.

  LRQ   the subject as a matrix M = z z' (control-centred).  A linear classifier on M is a quadratic model; the
        quadratic-IQ GLM is one with three free entries.  Here the weight matrix is low rank: directions u from the
        generalised eigenproblem A1 u = lambda A0 u of the two classes' second-moment matrices about the control
        centre (the directions where ASD rows have the most / the least energy relative to controls), features
        (u.z)^2 and u.z for the top two and the bottom one, logistic read-out.
        variants: all numeric columns measured in >= 70 % of the training rows; the four GLM columns only.

Neighbours (not checked in depth): Deep Sets / per-feature shared encoders, normative-deviation counts (SFP);
common spatial patterns, Fukunaga-Koontz transform, factorisation machines (LRQ).  Code by Claude (on request).
"""
import numpy as np
import pandas as pd
from scipy import linalg, optimize
from sklearn.linear_model import LogisticRegression

import nm_harness as H
from run_nm_batch3 import MOTION

FIXED = np.array([[1.0, -1.0, 1.0, -1.0], [0.0, 0.0, -1.5, -1.5]])


def group(nm):
    if nm in MOTION:
        return 1
    if nm in ('FIQ', 'VIQ', 'PIQ', 'VIQ_minus_PIQ', 'FIQ_minus_meanVP') or nm.startswith('WISC_IV_'):
        return 0
    return 2 if nm.startswith('anat_') else 3 if nm.startswith('func_') else 4


def control_z(D, min_frac=0.0):
    cols = [j for j in range(len(D['names'])) if D['kind'][j] in ('num', 'gap')
            and (~np.isnan(D['X'][D['tr'], j])).sum() >= max(10, min_frac * len(D['tr']))]
    X = D['X'][:, cols]
    c0 = D['tr'][D['y'][D['tr']] == 0]
    med = np.nanmedian(X[c0], 0)
    mad = np.nanmedian(np.abs(X[c0] - med), 0) * 1.4826
    Z = np.clip((X - med) / np.where(mad > 0, mad, 1.0), -6, 6)
    return Z, np.array([group(D['names'][j]) for j in cols]), [D['names'][j] for j in cols]


def pooled(Z, grp, F):
    """F: 2 x C filter parameters.  Returns (n, 5 * C * 2)."""
    M = ~np.isnan(Z)
    Hh = np.maximum(np.nan_to_num(Z)[:, :, None] * F[0] + F[1], 0) * M[:, :, None]
    out = []
    for g in range(5):
        k = grp == g
        cnt = np.maximum(M[:, k].sum(1), 1)[:, None]
        out += [Hh[:, k].sum(1) / cnt, Hh[:, k].max(1) if k.any() else np.zeros((len(Z), F.shape[1]))]
    return np.column_stack(out)


def sfp(D, learn=True, inits=5, wd=0.02):
    Z, grp, _ = control_z(D)
    tr, y = D['tr'], D['y'][D['tr']]
    Zt = Z[tr]

    def unpack(w):
        return w[:8].reshape(2, 4), w[8:-1], w[-1]

    def loss(w):
        F, v, v0 = unpack(w)
        z = pooled(Zt, grp, F) @ v + v0
        return np.mean(np.logaddexp(0, z) - y * z) + wd * (v ** 2).sum()
    if not learn:
        B = pooled(Z, grp, FIXED)
        return LogisticRegression(C=1 / (2 * wd * len(tr)), max_iter=5000).fit(B[tr], y).decision_function(B)
    out = np.zeros(len(Z))
    for i in range(inits):
        rng = np.random.RandomState(100 * D['seed'] + i)
        w0 = np.r_[(FIXED + 0.2 * rng.randn(2, 4)).ravel(), np.zeros(40), 0.0]
        w = optimize.minimize(loss, w0, method='L-BFGS-B', options=dict(maxiter=120)).x
        F, v, v0 = unpack(w)
        out += pooled(Z, grp, F) @ v + v0
        D.setdefault('_sfp', {})[(D['seed'], i)] = F
    return out / inits


def lrq(D, glm_cols=False, gamma=0.3):
    if glm_cols:
        X = np.column_stack([H.col(D, c) for c in ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd')])
        X[:, 3] = np.log(np.maximum(X[:, 3], 1e-6))
    else:
        cols = [j for j in range(len(D['names'])) if D['kind'][j] in ('num', 'gap')
                and (~np.isnan(D['X'][D['tr'], j])).mean() >= 0.7]
        X = D['X'][:, cols]
    tr, y = D['tr'], D['y'][D['tr']]
    c0 = tr[y == 0]
    sd = np.nanstd(X[c0], 0)
    Z = np.clip(np.nan_to_num((X - np.nanmean(X[c0], 0)) / np.where(sd > 0, sd, 1.0)), -6, 6)
    A = [Z[tr][y == k].T @ Z[tr][y == k] / (y == k).sum() for k in (0, 1)]
    A = [(1 - gamma) * a + gamma * np.eye(len(a)) for a in A]
    lam, U = linalg.eigh(A[1], A[0])
    U = U[:, [-1, -2, 0]] if Z.shape[1] > 3 else U[:, [-1, 0]]
    P = Z @ U
    B = np.column_stack([P ** 2, P])
    B = (B - B[tr].mean(0)) / B[tr].std(0)
    D.setdefault('_lrq', {})[(D['seed'], glm_cols)] = lam[[-1, -2, 0]]
    return LogisticRegression(C=1.0, max_iter=5000).fit(B[tr], y).decision_function(B)


if __name__ == '__main__':
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    models = {'SFP, learned shared filter': sfp, 'SFP, fixed filters': lambda D: sfp(D, False),
              'LRQ, all numeric columns': lrq, 'LRQ, four GLM columns': lambda D: lrq(D, True)}
    r, p = H.run(models, 'batch12_cnnidea')
    for a in models:
        for b in ('RF (scikit-learn)', 'quadratic-IQ GLM'):
            print(' ', H.paired(p, a, b, ref), '| ABIDE II', H.paired(p, a, b, ref, target=1).split(': ')[1])
    D = H.data(0)
    print('learned filters (w; b), seed 0, first init:', np.round(D['_sfp'][(0, 0)], 2).tolist())
    print('generalised eigenvalues (top two, bottom), seed 0:', {k[1]: np.round(v, 2).tolist() for k, v in D['_lrq'].items()})
    print('inside ABIDE II')
    H.run({'quadratic-IQ GLM': H.ref_glm, **models}, 'batch12_inside', data=H.data2)
