"""Second probe, TRAINING ROWS ONLY: do couplings between measures differ by diagnosis?

For every unordered pair, the partial correlation (age, sex removed with the control-fit node model) is computed
among training controls and among training ASD rows of each seed. Reported: mean difference r_ASD - r_TC over the
5 seeds, its sd over seeds, sign agreement. Also: how much a multivariate squared-deviation score adds when the
control correlations are used (Mahalanobis) versus ignored (sum of squared node deviations) - both from training
controls only, scored on training rows with leave-one-out for controls.
"""
import os
import sys
import warnings

FINAL = sys.argv[1]
sys.path.insert(0, os.path.join(FINAL, 'scripts'))
warnings.filterwarnings('ignore')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import abide_lab as L  # noqa: E402
import leakfree as LF  # noqa: E402

CSV = os.path.join(FINAL, 'data_option3', 'abide.csv')
COLS = ['FIQ', 'VIQ', 'PIQ', 'func_mean_fd', 'func_num_fd', 'func_perc_fd', 'func_quality', 'func_outlier',
        'func_dvars', 'func_efc', 'func_fber', 'func_fwhm', 'func_gsr', 'anat_cnr', 'anat_efc', 'anat_fber',
        'anat_fwhm', 'anat_qi1', 'anat_snr']
SETS = {'IQ3': ['FIQ', 'VIQ', 'PIQ'], 'IQ2+motion': ['VIQ', 'PIQ', 'func_mean_fd'],
        'IQ2+motion+quality': ['VIQ', 'PIQ', 'func_mean_fd', 'func_quality'],
        'scan10': ['func_mean_fd', 'func_num_fd', 'func_perc_fd', 'func_quality', 'func_outlier', 'func_dvars',
                   'func_efc', 'func_fber', 'func_fwhm', 'func_gsr']}

pairs, mah = [], []
for seed in range(5):
    df = L.load_raw(CSV)
    tr, _, _ = L.random_split(len(df), seed)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()[tr]
    d = LF.leakfree_df(df, tr).iloc[tr].reset_index(drop=True)
    X = d[COLS].astype(float).copy()
    for c in COLS:
        v = X.loc[y == 0, c].dropna()
        if v.min() >= 0 and v.skew() > 1.5:
            X[c] = np.log1p(X[c])
    la = np.log(d['AGE_AT_SCAN'].astype(float).to_numpy())
    male = (d['SEX'].astype(float).to_numpy() == 1).astype(float)
    C = np.column_stack([np.ones(len(d)), la - la.mean(), (la - la.mean()) ** 2, male])
    tc = y == 0
    Z = pd.DataFrame(index=X.index, columns=COLS, dtype=float)
    for c in COLS:  # control-fit node model, residual in control SD units (in-sample for controls)
        o = X[c].notna().to_numpy()
        beta = np.linalg.lstsq(C[o & tc], X.loc[o & tc, c].to_numpy(), rcond=None)[0]
        r = X[c].to_numpy() - C @ beta
        Z[c] = r / np.nanstd(r[tc])
    for a in range(len(COLS)):
        for b in range(a + 1, len(COLS)):
            ja, jb = COLS[a], COLS[b]
            o = (Z[ja].notna() & Z[jb].notna()).to_numpy()
            if (o & tc).sum() < 30 or (o & ~tc).sum() < 30:
                continue
            rt = np.corrcoef(Z.loc[o & tc, ja], Z.loc[o & tc, jb])[0, 1]
            ra = np.corrcoef(Z.loc[o & ~tc, ja], Z.loc[o & ~tc, jb])[0, 1]
            pairs.append((seed, ja, jb, rt, ra, ra - rt))
    for name, cols in SETS.items():
        Zs = Z[cols].dropna()
        yt = y[Zs.index]
        A = Zs.to_numpy()
        t_idx = np.where(yt == 0)[0]
        d_m, d_e = np.zeros(len(A)), np.zeros(len(A))
        for i in range(len(A)):  # leave-one-out for controls
            ref = A[t_idx[t_idx != i]] if yt[i] == 0 else A[t_idx]
            mu, S = ref.mean(0), np.cov(ref.T) + 1e-6 * np.eye(len(cols))
            dv = A[i] - mu
            d_m[i] = dv @ np.linalg.solve(S, dv)
            d_e[i] = np.sum(dv ** 2 / np.diag(S))
        mah.append((seed, name, len(A), roc_auc_score(yt, d_m), roc_auc_score(yt, d_e)))

pd.set_option('display.width', 200)
P = pd.DataFrame(pairs, columns=['seed', 'a', 'b', 'r_tc', 'r_asd', 'diff'])
G = P.groupby(['a', 'b']).agg(seeds=('seed', 'count'), r_tc=('r_tc', 'mean'), r_asd=('r_asd', 'mean'),
                              diff=('diff', 'mean'), diff_sd=('diff', 'std'),
                              same_sign=('diff', lambda s: max((s > 0).sum(), (s < 0).sum()))).reset_index()
G = G[G.seeds == 5]
print('pairs:', len(G), '| mean |diff|: %.3f' % G['diff'].abs().mean(),
      '| pairs with |mean diff| >= .15 and 5/5 same sign:', int(((G['diff'].abs() >= .15) & (G.same_sign == 5)).sum()))
print('expected |diff| from sampling noise alone at n~100 per group: about %.3f (per seed), %.3f (mean of 5, if independent)'
      % (np.sqrt(2 / 100) * np.sqrt(2 / np.pi), np.sqrt(2 / 100) * np.sqrt(2 / np.pi) / np.sqrt(5)))
print('\n-- 15 largest coupling differences (ASD minus control), mean of 5 seeds')
print(G.reindex(G['diff'].abs().sort_values(ascending=False).index)[['a', 'b', 'r_tc', 'r_asd', 'diff', 'diff_sd', 'same_sign']]
      .round(3).head(15).to_string(index=False))
print('\n-- IQ x scan pairs only')
iq = G[G.a.isin(['FIQ', 'VIQ', 'PIQ']) & ~G.b.isin(['FIQ', 'VIQ', 'PIQ'])]
print(iq.reindex(iq['diff'].abs().sort_values(ascending=False).index)[['a', 'b', 'r_tc', 'r_asd', 'diff', 'diff_sd', 'same_sign']]
      .round(3).head(10).to_string(index=False))
M = pd.DataFrame(mah, columns=['seed', 'set', 'n', 'auc_mahalanobis', 'auc_no_relations'])
print('\n-- distance from controls on training rows: with control correlations vs without (mean of 5 seeds)')
print(M.groupby('set').agg(n=('n', 'mean'), with_relations=('auc_mahalanobis', 'mean'),
                           without=('auc_no_relations', 'mean')).round(3).to_string())
