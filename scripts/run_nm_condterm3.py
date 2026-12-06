"""Conditional-expectation terms, third look: is the gain on the incomplete rows real information?  Validation only.

In the leak-free table the four GLM columns are incomplete for whole sites (KKI, MAX_MUN, OHSU, OLIN have FIQ only;
LEUVEN_2 has no FIQ; SBL has no IQ), so a row's missingness pattern says nothing about its diagnosis inside its site.

  [a] real table     AUROC inside the incomplete rows: pooled and within site
  [b] coefficients   what the median-imputed GLM does to a FIQ-only row
  [c] site blanking  VIQ and PIQ are blanked for every row (both classes, training and validation) of four randomly
                     chosen complete sites; the same rows are also scored with the true values (oracle).  No leak is
                     possible here, and the truth is known.
  [d] paired         the variants against the quadratic-IQ GLM and the team candidate

Code by Claude (on request).
"""
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

import nm_harness as H
import run_nm_condterm2 as C
import run_nm_pcglm as G
import run_nm_sitecond as S1

MODELS = {'quadratic-IQ GLM (median imputation)': H.ref_glm, 'within-site pairs GLM (median imputation)': S1.pairs_glm,
          'PC-GLM (strict pairs, zero rule)': G.pc_glm, 'CE pairs (full)': C.ce(), 'CE pairs, no covariance correction': C.ce(cov=False)}
VP = ('VIQ', 'PIQ', 'VIQ_minus_PIQ', 'FIQ_minus_meanVP', 'VIQ_dev', 'PIQ_dev')


def auc(y, s):
    return H.pn.auroc(y, s) if len(set(y)) == 2 else np.nan


def within(y, s, g):
    num = den = 0.0
    for k in np.unique(g):
        m = g == k
        w = y[m].sum() * (1 - y[m]).sum()
        if w > 0:
            num, den = num + w * H.pn.auroc(y[m], s[m]), den + w
    return num / den if den else np.nan


def blank_sites(D, sites):
    D2, X = dict(D), D['X'].copy()
    hit = np.isin(D['site'], sites)
    for nm in VP:
        X[hit, D['names'].index(nm)] = np.nan
    D2['X'] = X
    return D2, hit


if __name__ == '__main__':
    pd.set_option('display.width', 220)
    print('[a] real table: val rows with an incomplete column set')
    rows = []
    for s in range(5):
        D = H.data(s)
        va, y, site = D['va'], D['y'][D['va']], D['site'][D['va']]
        inc = np.isnan(np.column_stack([H.col(D, c) for c in G.BASE])[va]).any(1)
        for m, fn in MODELS.items():
            sc = np.asarray(fn(D), float)[va]
            rows.append(dict(model=m, n=inc.sum(), pooled=auc(y[inc], sc[inc]), within_site=within(y[inc], sc[inc], site[inc]),
                             complete_pooled=auc(y[~inc], sc[~inc]), complete_within=within(y[~inc], sc[~inc], site[~inc])))
    print(pd.DataFrame(rows).groupby('model', sort=False).mean().round(3).to_string())

    print('\n[b] quadratic-IQ GLM coefficients (standardised columns), mean over seeds')
    co = []
    for s in range(5):
        D = H.data(s)
        X, _ = H.impute(D, [D['names'].index(c) for c in G.BASE])
        Z = (X - X[D['tr']].mean(0)) / X[D['tr']].std(0)
        F = np.column_stack([Z, Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 0] * Z[:, 1]])
        b = LogisticRegression(C=1e6, max_iter=2000).fit(F[D['tr']], D['y'][D['tr']]).coef_[0]
        zmed = (np.nanmedian(H.col(D, 'VIQ')[D['tr']]) - X[D['tr'], 0].mean()) / X[D['tr'], 0].std()
        S = pd.DataFrame(Z[D['tr']][~np.isnan(np.column_stack([H.col(D, c) for c in G.BASE])[D['tr']]).any(1)]).corr().to_numpy()
        co.append(dict(VIQ=b[0], FIQ=b[1], PIQ=b[2], FD=b[3], VIQ2=b[4], FIQ2=b[5], VIQxFIQ=b[6],
                       slope_FIQ_only_median=b[1] + b[6] * zmed, slope_FIQ_only_ce=b[1] + S[0, 1] * b[0] + S[2, 1] * b[2],
                       corr_VF=S[0, 1], corr_PF=S[2, 1]))
    print(pd.DataFrame(co).agg(['mean', 'min', 'max']).round(2).to_string())

    print('\n[c] VIQ and PIQ blanked for all rows of four complete sites (3 draws per seed); scores on the blanked val rows')
    rows = []
    for s in range(5):
        D = H.data(s)
        n1, va = D['n1'], D['va']
        full_sites = [k for k in np.unique(D['site'][:n1])
                      if not np.isnan(np.column_stack([H.col(D, c) for c in G.BASE])[:n1][D['site'][:n1] == k]).any()]
        oracle = {m: np.asarray(fn(D), float) for m, fn in MODELS.items()}
        for rep in range(3):
            sites = np.random.RandomState(300 + 10 * s + rep).choice(full_sites, 4, replace=False)
            Db, hit = blank_sites(D, sites)
            q = va[hit[va]]
            y, g = D['y'][q], D['site'][q]
            for m, fn in MODELS.items():
                sc = np.asarray(fn(Db), float)
                rows.append(dict(model=m, n=len(q), blanked_pooled=auc(y, sc[q]), blanked_within=within(y, sc[q], g),
                                 oracle_pooled=auc(y, oracle[m][q]), oracle_within=within(y, oracle[m][q], g),
                                 val_all=auc(D['y'][va], sc[va]), val_all_oracle=auc(D['y'][va], oracle[m][va]), seed=s))
    r = pd.DataFrame(rows)
    r.to_csv(H.os.path.join(H.OUT, 'batch22_site_blanking.csv'), index=False)
    t = r.groupby(['model', 'seed'], sort=False).mean().groupby('model', sort=False).mean()
    t['loss_pooled'] = t.blanked_pooled - t.oracle_pooled
    t['loss_within'] = t.blanked_within - t.oracle_within
    t['loss_val_all'] = t.val_all - t.val_all_oracle
    print(t.round(3).to_string())

    print('\n[d] paired differences on the real table (val)')
    p = pd.read_pickle(H.os.path.join(H.OUT, 'batch21_condterm_ablation_preds.pkl'))
    for a in ('CE pairs (full)', 'CE pairs, no covariance correction'):
        for b in ('quadratic-IQ GLM (median imputation)', 'within-site pairs GLM (median imputation)', 'PC-GLM (strict pairs, zero rule)'):
            print(' ', H.paired(p, a, b), '| ABIDE II', H.paired(p, a, b, target=1).split(': ')[1])
    Q = pickle.load(open(H.os.path.join(H.pn.ROOT, 'results', 'leakfree', 'stats3', 'stats3_preds.pkl'), 'rb'))
    P = pickle.load(open(H.os.path.join(H.pn.ROOT, 'results', 'leakfree', 'hiergen', 'hiergen_preds.pkl'), 'rb'))
    R = lambda v: rankdata(v) / len(v)
    Y = {s: H.data(s)['y'][H.data(s)['va']] for s in range(5)}
    S = {}
    for s in range(5):
        mem = dict(glm=Q[('glmq_avg', 'equal', s)], pat=Q[('pattern', 'median_fallback', s)], rf=Q[('final_rf', 'same_inputs', s)],
                   H=P[('hier key4', s)])
        S[('S+T+H', s)] = sum(R(v) for v in mem.values()) / 4
        S[('T: pattern submodels', s)] = np.asarray(mem['pat'], float)
        S[('CE no-cov', s)] = p[('CE pairs, no covariance correction', s)][0]
        S[('CE full', s)] = p[('CE pairs (full)', s)][0]
        S[('S+T+H with T replaced by CE no-cov', s)] = (R(mem['glm']) + R(S[('CE no-cov', s)]) + R(mem['rf']) + R(mem['H'])) / 4

    def paired(a, b, draws=2000):
        rng = np.random.RandomState(0)
        f = lambda ix: np.mean([auc(Y[s][ix[s]], S[(a, s)][ix[s]]) - auc(Y[s][ix[s]], S[(b, s)][ix[s]]) for s in range(5)])
        d = [f({s: rng.randint(0, len(Y[s]), len(Y[s])) for s in range(5)}) for _ in range(draws)]
        per = [auc(Y[s], S[(a, s)]) - auc(Y[s], S[(b, s)]) for s in range(5)]
        return f'{a} - {b}: {np.mean(per):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}], seeds up {sum(x > 0 for x in per)}/5'
    for n in dict.fromkeys(k for k, _ in S):
        a = [auc(Y[s], S[(n, s)]) for s in range(5)]
        print(f'  {n:38s} {np.mean(a):.3f}  ' + ' '.join(f'{x:.3f}' for x in a))
    for a, b in (('CE no-cov', 'S+T+H'), ('CE no-cov', 'T: pattern submodels'), ('CE full', 'T: pattern submodels'),
                 ('S+T+H with T replaced by CE no-cov', 'S+T+H')):
        print(' ', paired(a, b))
