"""Graded version of the PC-GLM zero rule: a term's conditional expectation given the row's measured columns.

PC-GLM sets a term to 0 (its training mean) when a column it needs is missing: confidence 0 or 1.  Confidence-based
feature imputation on graphs grades this: an imputed value counts as far as it can be recovered.  The tabular
counterpart, with the row's own measured columns as the only source (no neighbours, so it stays inductive):

  z            the four GLM columns, standardised on the measured training rows
  S            their correlation matrix on the training rows (pairwise complete, labels not used)
  linear term  E[z_a | measured z] = S_mo S_oo^-1 z_o            (shrinks to 0 as the correlation falls)
  product term E[z_a z_b | measured z] = zhat_a zhat_b + conditional covariance(a, b)
  nothing measured -> every term is its mean (the zero rule).

Fits: within-site pairs (as PC-GLM) and ordinary logistic.  Leak check with planted A / B as before.  Validation only.
Code by Claude (on request).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import nm_harness as H
import run_nm_ablation as A
import run_nm_pcglm as G


def cond_terms(D, cols=G.BASE, spec=G.TERMS):
    X = np.column_stack([H.col(D, c) for c in cols])
    tr = D['tr']
    Z = (X - np.nanmean(X[tr], 0)) / np.nanstd(X[tr], 0)
    S = pd.DataFrame(Z[tr]).corr(min_periods=20).fillna(0).to_numpy().copy()
    np.fill_diagonal(S, 1.0)
    w, U = np.linalg.eigh(S)
    S = (U * np.maximum(w, 1e-3)) @ U.T
    p = Z.shape[1]
    Zh, V = np.nan_to_num(Z).copy(), np.zeros((len(Z), p, p))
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
    T = np.column_stack([Zh[:, k[0]] if len(k) == 1 else Zh[:, k[0]] * Zh[:, k[1]] + V[:, k[0], k[1]] for k in spec])
    return T - T[tr].mean(0)


def fit_pairs(T, D):
    tr, y, site = D['tr'], D['y'], D['site']
    diffs = []
    for s in np.unique(site[tr]):
        a, b = tr[(site[tr] == s) & (y[tr] == 1)], tr[(site[tr] == s) & (y[tr] == 0)]
        if len(a) and len(b):
            d = (T[a][:, None, :] - T[b][None, :, :]).reshape(-1, T.shape[1])
            diffs.append(d / np.sqrt(len(a) * len(b)) * np.sqrt(len(a) + len(b)))
    d = np.vstack(diffs)
    m = LogisticRegression(C=1e6, fit_intercept=False, max_iter=5000).fit(np.vstack([d, -d]), np.r_[np.ones(len(d)), np.zeros(len(d))])
    return T @ m.coef_[0]


def ce_pairs(D):
    return fit_pairs(cond_terms(D), D)


def ce_logistic(D):
    T = cond_terms(D)
    return LogisticRegression(C=1e6, max_iter=5000).fit(T[D['tr']], D['y'][D['tr']]).decision_function(T)


MODELS = {'quadratic-IQ GLM (median imputation)': H.ref_glm, 'PC-GLM (strict pairs, zero rule)': G.pc_glm,
          'conditional-expectation terms, logistic': ce_logistic, 'conditional-expectation terms, within-site pairs': ce_pairs,
          'rank average: cond.-exp. pairs + PCF': G.rank_avg(ce_pairs, G.pcf_frac)}

if __name__ == '__main__':
    out = []
    for tag, tf in (('clean', lambda D: D), ('planted A', A.plant_a), ('planted B', A.plant_b)):
        print(f'[{tag}]')
        r, p = H.run({k: (lambda D, f=f: f(tf(D))) for k, f in MODELS.items()}, f'batch20_condterm_{tag.replace(" ", "_")}')
        r['table'] = tag
        out.append(r)
        if tag == 'clean':
            for a in list(MODELS)[2:]:
                for b in list(MODELS)[:2]:
                    print(' ', H.paired(p, a, b), '| ABIDE II', H.paired(p, a, b, target=1).split(': ')[1])
    r = pd.concat(out)
    w = r.pivot_table(index='model', columns='table', values='val_auc').reindex(list(MODELS))
    w['A - clean'], w['B - clean'] = w['planted A'] - w['clean'], w['planted B'] - w['clean']
    w['ABIDE II (clean)'] = r[r.table == 'clean'].groupby('model').abide2_auc.mean()
    print('\nval AUROC, mean over seeds')
    print(w[['clean', 'planted A', 'A - clean', 'planted B', 'B - clean', 'ABIDE II (clean)']].round(3).to_string())
