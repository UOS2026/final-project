"""New-model attempts, batch 8: three tiny structured models (validation only).

Designs proposed by an independent sub-agent with a literature check; specifications fixed there, no tuning.
Verdicts of that check: none is new in principle.

  SUB   subtype-anchored log-sum-exp.  Training-only fine labels from DSM_IV_TR (1 = autistic disorder; 2, 3, 4 =
        Asperger / PDD-NOS; ASD rows with another or no code = unknown subtype).  Two linear scores, softmax with the
        control score fixed at 0, unknown-subtype rows use p1 + p2.  Output 1 - p0.  The column is never an input.
        (Fine-grained training + superset labels; neighbouring published work.)
  PROP  shift + inflation Gaussian likelihood ratio on the observed block of each row (proportional discrimination,
        Flury & Schmid 1992: a published method).
  HINGE sign-constrained flat-core hinge logistic: lower and upper tails outside the pooled quartiles of VIQ, PIQ,
        FIQ, VIQ - PIQ, plus linear motion; all slopes >= 0; missing = 0.  (A special case of shape-constrained
        additive models.)

Code by Claude (on request).
"""
import numpy as np
import pandas as pd
from scipy import optimize

import nm_harness as H

_DSM = None


def dsm(D):
    global _DSM
    if _DSM is None:
        _DSM = pd.to_numeric(H.hg.data()['df']['DSM_IV_TR'], errors='coerce').to_numpy()
    out = np.full(len(D['y']), np.nan)
    if len(_DSM) == D['n1'] and len(D['q2']):          # ABIDE I rows first (the layout of H.data)
        out[:D['n1']] = _DSM
    return out


def zcols(D, logfd=True):
    X = np.column_stack([H.col(D, c) for c in ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd')])
    if logfd:
        X[:, 3] = np.log(np.maximum(X[:, 3], 1e-6))
    tr = D['tr']
    return (X - np.nanmean(X[tr], 0)) / np.nanstd(X[tr], 0)


def sub(D):
    Z = np.nan_to_num(zcols(D))
    tr, y = D['tr'], D['y']
    code = dsm(D)[tr]
    c = np.where(y[tr] == 0, 0, np.where(code == 1, 1, np.where(np.isin(code, (2, 3, 4)), 2, -1)))
    if min((c == 1).sum(), (c == 2).sum()) < 15:
        c = np.where(c == 0, 0, 1)
    Zt = Z[tr]

    def scores(w, Zx):
        return np.column_stack([np.zeros(len(Zx)), w[0] + Zx @ w[1:5], w[5] + Zx @ w[6:10]])

    def loss(w):
        s = scores(w, Zt)
        lse = np.logaddexp.reduce(s, 1)
        both = np.logaddexp(s[:, 1], s[:, 2])
        ll = np.where(c == 0, s[:, 0], np.where(c == 1, s[:, 1], np.where(c == 2, s[:, 2], both))) - lse
        return -ll.sum() + 0.5 * ((w[1:5] ** 2).sum() + (w[6:10] ** 2).sum())
    w = optimize.minimize(loss, np.zeros(10), method='L-BFGS-B').x
    s = scores(w, Z)
    return np.logaddexp(s[:, 1], s[:, 2])


def prop(D):
    Z = zcols(D)
    tr, y = D['tr'], D['y']
    M = ~np.isnan(Z)
    mu = [np.nanmean(Z[tr][y[tr] == k], 0) for k in (0, 1)]
    R = Z - np.where(y[:, None] == 1, mu[1], mu[0])

    def maha(Zx, m, S):
        out, cnt = np.zeros(len(Zx)), np.zeros(len(Zx))
        for i in range(len(Zx)):
            o = ~np.isnan(Zx[i])
            if o.any():
                d = Zx[i, o] - m[o]
                out[i], cnt[i] = d @ np.linalg.solve(S[np.ix_(o, o)], d), o.sum()
        return out, cnt
    rho2 = 1.0
    for _ in range(3):
        Rt = R[tr] / np.where(y[tr][:, None] == 1, np.sqrt(rho2), 1.0)
        S = np.zeros((4, 4))
        for a in range(4):
            for b in range(4):
                ok = M[tr][:, a] & M[tr][:, b]
                S[a, b] = (Rt[ok, a] * Rt[ok, b]).mean()
        S = S + 0.05 * np.eye(4)
        val, vec = np.linalg.eigh(S)
        S = (vec * np.maximum(val, 1e-3)) @ vec.T
        cases = tr[y[tr] == 1]
        d1, n1 = maha(Z[cases], mu[1], S)
        rho2 = d1.sum() / n1.sum()
    d0, n = maha(Z, mu[0], S)
    d1, _ = maha(Z, mu[1], S)
    D.setdefault('_prop', {})[D['seed']] = rho2
    return 0.5 * (d0 - d1 / rho2) - n / 2 * np.log(rho2)


def hinge(D):
    tr, y = D['tr'], D['y']
    V, P, F = (H.col(D, c) for c in ('VIQ', 'PIQ', 'FIQ'))
    B = []
    for x in (V, P, F, V - P):
        q25, q75 = np.nanpercentile(x[tr], [25, 75])
        B += [np.maximum(q25 - x, 0) / (q75 - q25), np.maximum(x - q75, 0) / (q75 - q25)]
    m = np.log(np.maximum(H.col(D, 'func_mean_fd'), 1e-6))
    q25, q50, q75 = np.nanpercentile(m[tr], [25, 50, 75])
    B = np.nan_to_num(np.column_stack(B + [(m - q50) / (q75 - q25)]))

    def loss(w):
        z = w[0] + B[tr] @ w[1:]
        p = 1 / (1 + np.exp(-z))
        return (-(y[tr] * np.log(p + 1e-12) + (1 - y[tr]) * np.log(1 - p + 1e-12)).sum(),
                np.r_[(p - y[tr]).sum(), B[tr].T @ (p - y[tr])])
    w = optimize.minimize(loss, np.zeros(B.shape[1] + 1), jac=True, method='L-BFGS-B',
                          bounds=[(None, None)] + [(0, None)] * B.shape[1]).x
    return B @ w[1:]


if __name__ == '__main__':
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    models = {'SUB (subtype-anchored log-sum-exp)': sub, 'PROP (shift + inflation Gaussian)': prop,
              'HINGE (sign-constrained flat-core)': hinge}
    r, p = H.run(models, 'batch8_tiny')
    for a in models:
        for b in ('RF (scikit-learn)', 'quadratic-IQ GLM'):
            print(' ', H.paired(p, a, b, ref), '| ABIDE II', H.paired(p, a, b, ref, target=1).split(': ')[1])
    print('rho^2 of PROP per seed:', [round(H.data(s).get('_prop', {}).get(s, np.nan), 2) for s in range(5)])
    print('inside ABIDE II (PROP and HINGE; SUB needs the ABIDE I subtype column)')
    H.run({'quadratic-IQ GLM': H.ref_glm, 'PROP (shift + inflation Gaussian)': prop, 'HINGE (sign-constrained flat-core)': hinge},
          'batch8_inside', data=H.data2)
