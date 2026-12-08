"""Feasibility probe for the typical-relation model. TRAINING ROWS ONLY (seeds 0-4), leak-free inputs, ABIDE I.

Stage-1 style relation models are fit on the training controls only:
  node  j<-0 : x_j ~ 1 + log(age) + log(age)^2 + male
  edge  j<-k : x_j ~ 1 + log(age) + log(age)^2 + male + x_k
Control residuals are leave-one-out (hat matrix), ASD residuals are out-of-fit by construction.
Reported per node / edge, averaged over seeds: partial correlation among controls, mean squared standardized
violation of the ASD training rows (1 = same spread as controls), and the AUC of |violation| (ASD vs controls).
No validation or test row is read for scoring.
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
MIN_TC, MIN_ASD = 30, 30


def block(c):
    if c in ('FIQ', 'VIQ', 'PIQ'):
        return 'IQ'
    if c in ('func_mean_fd', 'func_num_fd', 'func_perc_fd'):
        return 'motion'
    if c.startswith('func_'):
        return 'funcQ'
    if c.startswith('anat_'):
        return 'anatQ'
    return 'other'


def fit_loo(D, t):
    """OLS of t on D; returns beta, leave-one-out residuals."""
    G = np.linalg.pinv(D.T @ D)
    beta = G @ D.T @ t
    h = np.einsum('ij,jk,ik->i', D, G, D)
    return beta, (t - D @ beta) / np.clip(1 - h, 0.05, None)


rows_node, rows_edge, miss = [], [], []
for seed in range(5):
    df = L.load_raw(CSV)
    tr, _, _ = L.random_split(len(df), seed)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    d = LF.leakfree_df(df, tr).iloc[tr].reset_index(drop=True)
    ytr = y[tr]
    num, _ = L.column_lists(df)
    num = [c for c in num if not c.startswith('WISC_IV_') and c not in ('AGE_AT_SCAN', 'AGE_AT_MPRAGE')]
    X = d[num].astype(float).copy()
    for c in num:  # log for strongly right-skewed non-negative columns (decided on training controls)
        v = X.loc[ytr == 0, c].dropna()
        if len(v) > 20 and v.min() >= 0 and v.skew() > 1.5:
            X[c] = np.log1p(X[c])
    la = np.log(d['AGE_AT_SCAN'].astype(float).to_numpy())
    male = (d['SEX'].astype(float).to_numpy() == 1).astype(float)
    C = np.column_stack([np.ones(len(d)), la - la.mean(), (la - la.mean()) ** 2, male])
    tc, asd = ytr == 0, ytr == 1
    for c in num:
        miss.append((seed, c, X.loc[tc, c].isna().mean(), X.loc[asd, c].isna().mean()))
    Z = {}
    for j in num:
        o = X[j].notna().to_numpy()
        if (o & tc).sum() < MIN_TC or (o & asd).sum() < MIN_ASD:
            continue
        beta, loo = fit_loo(C[o & tc], X.loc[o & tc, j].to_numpy())
        s = loo.std()
        if s <= 0:
            continue
        ea = (X.loc[o & asd, j].to_numpy() - C[o & asd] @ beta) / s
        et = loo / s
        Z[j] = (beta, s)
        auc = roc_auc_score(np.r_[np.zeros(len(et)), np.ones(len(ea))], np.abs(np.r_[et, ea]))
        rows_node.append((seed, j, len(et), len(ea), np.mean(ea ** 2), np.mean(ea), auc))
    for j in Z:
        for k in Z:
            if j == k:
                continue
            o = (X[j].notna() & X[k].notna()).to_numpy()
            if (o & tc).sum() < MIN_TC or (o & asd).sum() < MIN_ASD:
                continue
            Dt = np.column_stack([C[o & tc], X.loc[o & tc, k].to_numpy()])
            Da = np.column_stack([C[o & asd], X.loc[o & asd, k].to_numpy()])
            beta, loo = fit_loo(Dt, X.loc[o & tc, j].to_numpy())
            s = loo.std()
            if s <= 0:
                continue
            ea = (X.loc[o & asd, j].to_numpy() - Da @ beta) / s
            et = loo / s
            # partial correlation among controls (age, sex removed from both)
            _, rj = fit_loo(C[o & tc], X.loc[o & tc, j].to_numpy())
            _, rk = fit_loo(C[o & tc], X.loc[o & tc, k].to_numpy())
            r = np.corrcoef(rj, rk)[0, 1]
            auc = roc_auc_score(np.r_[np.zeros(len(et)), np.ones(len(ea))], np.abs(np.r_[et, ea]))
            rows_edge.append((seed, j, k, len(et), len(ea), r, np.mean(ea ** 2), np.mean(ea), auc))

pd.set_option('display.width', 200)
pd.set_option('display.max_rows', 200)
M = pd.DataFrame(miss, columns=['seed', 'col', 'miss_tc', 'miss_asd']).groupby('col')[['miss_tc', 'miss_asd']].mean()
print('== missing rate on training rows (mean of 5 seeds)')
print(M.round(2).to_string())

N = pd.DataFrame(rows_node, columns=['seed', 'j', 'n_tc', 'n_asd', 'asd_e2', 'asd_shift', 'auc_abs'])
Ng = N.groupby('j').agg(seeds=('seed', 'count'), n_tc=('n_tc', 'mean'), asd_e2=('asd_e2', 'mean'),
                        asd_shift=('asd_shift', 'mean'), auc_abs=('auc_abs', 'mean')).sort_values('auc_abs', ascending=False)
print('\n== nodes (value vs age, sex): ASD squared deviation (1 = control spread), shift, AUC of |deviation|')
print(Ng.round(3).to_string())

E = pd.DataFrame(rows_edge, columns=['seed', 'j', 'k', 'n_tc', 'n_asd', 'r_tc', 'asd_e2', 'asd_shift', 'auc_abs'])
Eg = E.groupby(['j', 'k']).agg(seeds=('seed', 'count'), n_tc=('n_tc', 'mean'), r_tc=('r_tc', 'mean'),
                               asd_e2=('asd_e2', 'mean'), asd_shift=('asd_shift', 'mean'),
                               auc_abs=('auc_abs', 'mean'), auc_sd=('auc_abs', 'std')).reset_index()
Eg = Eg[Eg.seeds == 5]
Eg['bj'] = Eg.j.map(block)
Eg['bk'] = Eg.k.map(block)
node_auc = Ng.auc_abs.to_dict()
Eg['node_j'] = Eg.j.map(node_auc)
Eg['gain'] = Eg.auc_abs - Eg.node_j
print('\n== edges available in all 5 seeds:', len(Eg), '| cross-block:', int((Eg.bj != Eg.bk).sum()))
print('strong control relations |r| >= .3:', int((Eg.r_tc.abs() >= .3).sum()),
      '| of these cross-block:', int(((Eg.r_tc.abs() >= .3) & (Eg.bj != Eg.bk)).sum()))
print('\n-- cross-block control relations with |r| >= .2 (sorted by |r|)')
cb = Eg[(Eg.bj != Eg.bk) & (Eg.r_tc.abs() >= .2)].sort_values('r_tc', key=np.abs, ascending=False)
print(cb[['j', 'k', 'n_tc', 'r_tc', 'asd_e2', 'asd_shift', 'auc_abs', 'node_j', 'gain']].round(3).head(30).to_string(index=False))
print('\n-- top 20 edges by gain over the node (AUC of |violation| minus AUC of |node deviation of j|)')
print(Eg.sort_values('gain', ascending=False)[['j', 'k', 'n_tc', 'r_tc', 'asd_e2', 'auc_abs', 'auc_sd', 'node_j', 'gain']]
      .round(3).head(20).to_string(index=False))
print('\n-- gain summary over all edges: mean %.3f, share > .02: %.2f, share < -.02: %.2f'
      % (Eg.gain.mean(), (Eg.gain > .02).mean(), (Eg.gain < -.02).mean()))
print('-- gain by strength of control relation:')
Eg['rbin'] = pd.cut(Eg.r_tc.abs(), [0, .1, .3, .6, 1.0])
print(Eg.groupby('rbin', observed=True).agg(n=('gain', 'size'), gain=('gain', 'mean'), auc=('auc_abs', 'mean'),
                                           asd_e2=('asd_e2', 'mean')).round(3).to_string())
