"""Conditional-expectation terms, second look (validation only).

  [1] ablation    which ingredient gives the +.008 over the quadratic-IQ GLM
  [2] where       AUROC on the val rows with all four columns measured vs with at least one missing
  [3] planted A   why the model gains when FIQ is blanked for half of the ASD rows: coefficients from one table,
                  rows scored on the other (training path vs scoring path), and where the blanked rows land
  [5] vs S+T+H    paired comparison with the team candidate on the stored validation predictions

Code by Claude (on request).
"""
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

import nm_harness as H
import run_nm_ablation as A
import run_nm_pcglm as G
import run_nm_sitecond as S1

p4 = len(G.BASE)


def cond_terms(D, cov=True, products='ce', controls_only=False, spec=G.TERMS):
    """products: 'ce' conditional expectation, 'zero' = 0 (training mean) unless every column of the product is measured."""
    X = np.column_stack([H.col(D, c) for c in G.BASE])
    tr = D['tr']
    Z = (X - np.nanmean(X[tr], 0)) / np.nanstd(X[tr], 0)
    src = tr[D['y'][tr] == 0] if controls_only else tr
    S = pd.DataFrame(Z[src]).corr(min_periods=20).fillna(0).to_numpy().copy()
    np.fill_diagonal(S, 1.0)
    w, U = np.linalg.eigh(S)
    S = (U * np.maximum(w, 1e-3)) @ U.T
    Zh, V = np.nan_to_num(Z).copy(), np.zeros((len(Z), p4, p4))
    M = ~np.isnan(Z)
    for pat in np.unique(M, axis=0):
        rows = np.flatnonzero((M == pat).all(1))
        o, m = np.flatnonzero(pat), np.flatnonzero(~pat)
        if len(m) == 0:
            continue
        if len(o) == 0:
            C = S[np.ix_(m, m)]
        else:
            B = S[np.ix_(m, o)] @ np.linalg.inv(S[np.ix_(o, o)])
            Zh[np.ix_(rows, m)] = Z[np.ix_(rows, o)] @ B.T
            C = S[np.ix_(m, m)] - B @ S[np.ix_(o, m)]
        V[np.ix_(rows, m, m)] = C
    cols = []
    for k in spec:
        if len(k) == 1:
            cols.append(Zh[:, k[0]])
        else:
            t = Zh[:, k[0]] * Zh[:, k[1]] + (V[:, k[0], k[1]] if cov else 0.0)
            if products == 'zero':
                ok = M[:, k[0]] & M[:, k[1]]
                t = np.where(ok, t, t[tr][ok[tr]].mean())
            cols.append(t)
    T = np.column_stack(cols)
    return T - T[tr].mean(0)


def beta_pairs(T, D):
    tr, y, site = D['tr'], D['y'], D['site']
    diffs = []
    for s in np.unique(site[tr]):
        a, b = tr[(site[tr] == s) & (y[tr] == 1)], tr[(site[tr] == s) & (y[tr] == 0)]
        if len(a) and len(b):
            d = (T[a][:, None, :] - T[b][None, :, :]).reshape(-1, T.shape[1])
            diffs.append(d / np.sqrt(len(a) * len(b)) * np.sqrt(len(a) + len(b)))
    d = np.vstack(diffs)
    return LogisticRegression(C=1e6, fit_intercept=False, max_iter=5000).fit(
        np.vstack([d, -d]), np.r_[np.ones(len(d)), np.zeros(len(d))]).coef_[0]


def ce(**kw):
    def f(D):
        T = cond_terms(D, **kw)
        return T @ beta_pairs(T, D)
    return f


VARIANTS = {'quadratic-IQ GLM (median imputation)': H.ref_glm, 'within-site pairs GLM (median imputation)': S1.pairs_glm,
            'PC-GLM (strict pairs, zero rule)': G.pc_glm, 'CE pairs (full)': ce(),
            'CE pairs, no covariance correction': ce(cov=False), 'CE linear terms, products by zero rule': ce(products='zero'),
            'CE pairs, correlation from controls only': ce(controls_only=True),
            'CE pairs, linear terms only (4 coefficients)': ce(spec=G.TERMS[:4])}


def auc(y, s):
    return H.pn.auroc(y, s) if len(set(y)) == 2 else np.nan


if __name__ == '__main__':
    print('[1] ablation')
    r, p = H.run(VARIANTS, 'batch21_condterm_ablation')
    for a in list(VARIANTS)[4:]:
        print(' ', H.paired(p, a, 'CE pairs (full)'), '| ABIDE II', H.paired(p, a, 'CE pairs (full)', target=1).split(': ')[1])

    print('\n[2] val rows by completeness of the four columns (mean over seeds)')
    rows = []
    for s in range(5):
        D = H.data(s)
        va = D['va']
        full = ~np.isnan(np.column_stack([H.col(D, c) for c in G.BASE])[va]).any(1)
        for m in list(VARIANTS)[:4]:
            sc = p[(m, s)][0]
            rows.append(dict(model=m, n_complete=full.sum(), auc_complete=auc(D['y'][va][full], sc[full]),
                             n_incomplete=(~full).sum(), auc_incomplete=auc(D['y'][va][~full], sc[~full]), auc_all=auc(D['y'][va], sc)))
    print(pd.DataFrame(rows).groupby('model', sort=False).mean().round(3).to_string())

    print('\n[3] planted A: coefficients from one table, rows scored on the other')
    rows = []
    for s in range(5):
        D = H.data(s)
        Da = A.plant_a(D)
        va, y = D['va'], D['y'][D['va']]
        blank = np.isnan(H.col(Da, 'FIQ')[va]) & ~np.isnan(H.col(D, 'FIQ')[va])
        for name, kw in (('CE pairs (full)', {}), ('CE pairs, no covariance correction', dict(cov=False)),
                         ('CE linear terms, products by zero rule', dict(products='zero'))):
            T = {'clean': cond_terms(D, **kw), 'planted': cond_terms(Da, **kw)}
            b = {'clean': beta_pairs(T['clean'], D), 'planted': beta_pairs(T['planted'], Da)}
            for fit in ('clean', 'planted'):
                for score in ('clean', 'planted'):
                    sc = (T[score] @ b[fit])[va]
                    pct = (rankdata(sc) / len(sc))[blank & (y == 1)].mean()
                    rows.append(dict(model=name, coefficients=fit, rows=score, auc=auc(y, sc), blanked_asd_pct=pct, n_blank=blank.sum()))
    t = pd.DataFrame(rows).groupby(['model', 'coefficients', 'rows'], sort=False).mean()
    print(t.round(3).to_string())
    t.to_csv(H.os.path.join(H.OUT, 'batch21_planted_paths.csv'))

    print('\n[5] against the team candidate S + T + H (rank average inside the val rows)')
    Q = pickle.load(open(H.os.path.join(H.pn.ROOT, 'results', 'leakfree', 'stats3', 'stats3_preds.pkl'), 'rb'))
    P = pickle.load(open(H.os.path.join(H.pn.ROOT, 'results', 'leakfree', 'hiergen', 'hiergen_preds.pkl'), 'rb'))
    R = lambda v: rankdata(v) / len(v)
    Y = {s: H.data(s)['y'][H.data(s)['va']] for s in range(5)}
    S = {}
    for s in range(5):
        mem = [Q[('glmq_avg', 'equal', s)], Q[('pattern', 'median_fallback', s)], Q[('final_rf', 'same_inputs', s)], P[('hier key4', s)]]
        S[('S+T+H', s)] = sum(R(v) for v in mem) / 4
        S[('CE pairs', s)] = p[('CE pairs (full)', s)][0]
        S[('S+T+H + CE pairs (5 members)', s)] = (sum(R(v) for v in mem) + R(S[('CE pairs', s)])) / 5
        S[('CE pairs + final RF', s)] = (R(S[('CE pairs', s)]) + R(mem[2])) / 2

    def paired(a, b, draws=2000):
        rng = np.random.RandomState(0)
        f = lambda ix: np.mean([auc(Y[s][ix[s]], S[(a, s)][ix[s]]) - auc(Y[s][ix[s]], S[(b, s)][ix[s]]) for s in range(5)])
        d = [f({s: rng.randint(0, len(Y[s]), len(Y[s])) for s in range(5)}) for _ in range(draws)]
        per = [auc(Y[s], S[(a, s)]) - auc(Y[s], S[(b, s)]) for s in range(5)]
        return f'{a} - {b}: {np.mean(per):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}], seeds up {sum(x > 0 for x in per)}/5'
    for n in dict.fromkeys(k for k, _ in S):
        a = [auc(Y[s], S[(n, s)]) for s in range(5)]
        print(f'  {n:32s} {np.mean(a):.3f}  ' + ' '.join(f'{x:.3f}' for x in a))
    print(' ', paired('CE pairs', 'S+T+H'))
    print(' ', paired('S+T+H + CE pairs (5 members)', 'S+T+H'))
    print(' ', paired('CE pairs + final RF', 'S+T+H'))
