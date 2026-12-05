"""New-model attempt, batch 7: process-conditional GLM (PC-GLM) and its ensemble with PCF.  Validation only.

The process-conditional rules of PCF carried over to the small quadratic model that scores best on this table.

  terms       VIQ, FIQ, PIQ, mean FD (standardised on the measured training rows) + VIQ^2, FIQ^2, VIQ*FIQ.
              A term is defined for a row only if every column it needs is measured.  Each term is centred on the
              training rows where it is defined; where it is not defined it is 0 ("no information", never a value).
  likelihood  within-site ASD-control pairs (conditional logistic form): P(the ASD row is the ASD row) =
              sigmoid(beta . d), d = term differences.  Site never enters as an input.
  strict      d_k is set to 0 unless the term is defined for BOTH rows of the pair.  A pair then compares two subjects
              only on what was measured for both; a site where a column was measured for one class only contributes
              nothing for that column.
  score       beta . terms(x); no intercept, no site term, no missing indicator.

Variants: 'strict' as above; 'zero' = same terms and zero rule but ordinary pair differences (ablation).
Code and derivation by Claude (on request).
"""
import numpy as np
import pandas as pd

import nm_harness as H
import run_nm_ablation as A
import run_nm_pcf as P
import run_nm_sitecond as S1

BASE = ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd')
TERMS = ((0,), (1,), (2,), (3,), (0, 0), (1, 1), (0, 1))


def terms(D, cols=BASE, spec=TERMS):
    X = np.column_stack([H.col(D, c) for c in cols])
    tr = D['tr']
    Z = (X - np.nanmean(X[tr], 0)) / np.nanstd(X[tr], 0)
    T = np.column_stack([np.prod(Z[:, list(k)], 1) for k in spec])
    M = ~np.isnan(T)
    T = T - np.nanmean(T[tr], 0)
    return np.where(M, T, 0.0), M


def pc_glm(D, strict=True, cols=BASE, spec=TERMS, C=1e6):
    from sklearn.linear_model import LogisticRegression
    T, M = terms(D, cols, spec)
    tr, y, site = D['tr'], D['y'], D['site']
    diffs = []
    for s in np.unique(site[tr]):
        a, b = tr[(site[tr] == s) & (y[tr] == 1)], tr[(site[tr] == s) & (y[tr] == 0)]
        if len(a) and len(b):
            d = T[a][:, None, :] - T[b][None, :, :]
            if strict:
                d = d * (M[a][:, None, :] & M[b][None, :, :])
            d = d.reshape(-1, T.shape[1])
            diffs.append(d / np.sqrt(len(a) * len(b)) * np.sqrt(len(a) + len(b)))
    d = np.vstack(diffs)
    m = LogisticRegression(C=C, fit_intercept=False, max_iter=5000).fit(np.vstack([d, -d]),
                                                                       np.r_[np.ones(len(d)), np.zeros(len(d))])
    return T @ m.coef_[0]


def rank_avg(*fns):
    return lambda D: sum(pd.Series(f(D)).rank().to_numpy() for f in fns)


pcf_frac = lambda D: A.forest(D, 'cmh', 'frac', 'conditional')
MODELS = {'quadratic-IQ GLM (median imputation)': H.ref_glm, 'within-site pairs GLM (median imputation)': S1.pairs_glm,
          'PC-GLM, zero rule only': lambda D: pc_glm(D, False), 'PC-GLM (strict pairs)': pc_glm,
          'PCF (fractional)': pcf_frac, 'PC ensemble: rank average PC-GLM + PCF': rank_avg(pc_glm, pcf_frac)}

if __name__ == '__main__':
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    out = []
    for tag, tf in (('clean', lambda D: D), ('planted A', A.plant_a), ('planted B', A.plant_b)):
        print(f'[{tag}]')
        r, p = H.run({k: (lambda D, f=f: f(tf(D))) for k, f in MODELS.items()}, f'batch7_pcglm_{tag.replace(" ", "_")}')
        r['table'] = tag
        out.append(r)
        if tag == 'clean':
            for a in list(MODELS)[2:]:
                for b in ('RF (scikit-learn)', 'quadratic-IQ GLM', 'rank average GLM + RF'):
                    print(' ', H.paired(p, a, b, ref), '| ABIDE II', H.paired(p, a, b, ref, target=1).split(': ')[1])
    r = pd.concat(out)
    w = r.pivot_table(index='model', columns='table', values='val_auc').reindex(list(MODELS))
    w['A - clean'], w['B - clean'] = w['planted A'] - w['clean'], w['planted B'] - w['clean']
    w['ABIDE II (clean)'] = r[r.table == 'clean'].groupby('model').abide2_auc.mean()
    print('\nval AUROC, mean over seeds')
    print(w[['clean', 'planted A', 'A - clean', 'planted B', 'B - clean', 'ABIDE II (clean)']].round(3).to_string())
    print('\n[raw table, no cell blanking]')
    no_instr = lambda D: {**D, 'X': D['X'][:, D['kind'] != 'instr'], 'names': [n for n, k in zip(D['names'], D['kind']) if k != 'instr'],
                          'kind': D['kind'][D['kind'] != 'instr']}
    r, p = H.run({k: (lambda D, f=f: f(no_instr(D))) for k, f in MODELS.items()}, 'batch7_pcglm_rawtable', data=P.data_raw)
    for a in list(MODELS)[2:]:
        print(' ', H.paired(p, a, 'quadratic-IQ GLM', ref), '(GLM on the leak-free table) | ABIDE II',
              H.paired(p, a, 'quadratic-IQ GLM', ref, target=1).split(': ')[1])
    print('\n[inside ABIDE II]')
    H.run({'RF (scikit-learn)': H.ref_rf, **MODELS}, 'batch7_pcglm_inside', data=H.data2)
