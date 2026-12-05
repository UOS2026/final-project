"""Label-free typicality distance (validation only, inductive, ABIDE I only, leak-free inputs).

Question: how far does "distance from the typical controls" go without any ASD label, and what do ASD labels add?

Stage 1 (training CONTROLS only, no ASD label):
  node      each measure ~ 1 + log age + (log age)^2 + male;  z = residual / control SD
  relation  control correlation of z (pairwise complete, shrunk 0.2 toward identity, eigenvalues floored)
  distance  Mahalanobis D^2 over the measures a subject actually has (nothing imputed), turned into
            score = -log P(chi2_k >= D^2), k = number of observed measures (0 if nothing observed)
  variant   "no relations": same with the correlation replaced by identity
Stage 2 reference (training ASD + controls): ridge logistic on z and z^2 (missing -> 0), C = 1.
Typical range: threshold = 90th percentile of 5-fold cross-fitted scores of the training controls.
All settings fixed before running. Test rows are never read for scoring.

Usage (from final/):  python -I scripts/run_typical_dist.py data_option3/abide.csv results/typical_dist
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2, ttest_rel  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

import abide_lab as L  # noqa: E402
import leakfree as LF  # noqa: E402

IQ = ['FIQ', 'VIQ', 'PIQ']
MOT = ['func_mean_fd', 'func_num_fd', 'func_perc_fd']
FQ = ['func_quality', 'func_outlier', 'func_dvars', 'func_efc', 'func_fber', 'func_fwhm', 'func_gsr']
AQ = ['anat_cnr', 'anat_efc', 'anat_fber', 'anat_fwhm', 'anat_qi1', 'anat_snr']
SETS = {'IQ3': IQ, 'IQ2+motion': ['VIQ', 'PIQ', 'func_mean_fd'], 'IQ3+motion3': IQ + MOT,
        'scan16': MOT + FQ + AQ, 'all19': IQ + MOT + FQ + AQ}
SHRINK, EIG_FLOOR, Q = 0.2, 0.05, 0.90


def fit_stage1(X, C, rows):
    """Node models and correlation from the given control rows. Returns a function rows -> z matrix, and R."""
    p = X.shape[1]
    beta, sd, logt = np.zeros((p, C.shape[1])), np.ones(p), np.zeros(p, bool)
    Xt = X.copy()
    for j in range(p):
        v = X[rows, j]
        v = v[~np.isnan(v)]
        if v.min() >= 0 and pd.Series(v).skew() > 1.5:
            logt[j] = True
            Xt[:, j] = np.log1p(X[:, j])
        o = rows[~np.isnan(Xt[rows, j])]
        beta[j] = np.linalg.lstsq(C[o], Xt[o, j], rcond=None)[0]
        sd[j] = np.std(Xt[o, j] - C[o] @ beta[j]) or 1.0
    Z = (Xt - C @ beta.T) / sd
    R = pd.DataFrame(Z[rows]).corr(min_periods=10).fillna(0).to_numpy().copy()
    np.fill_diagonal(R, 1.0)
    R = (1 - SHRINK) * R + SHRINK * np.eye(p)
    w, V = np.linalg.eigh(R)
    R = (V * np.clip(w, EIG_FLOOR, None)) @ V.T
    return Z, R


def score(Z, R):
    out = np.zeros(len(Z))
    obs = ~np.isnan(Z)
    for i in range(len(Z)):
        o = np.where(obs[i])[0]
        if len(o):
            d2 = Z[i, o] @ np.linalg.solve(R[np.ix_(o, o)], Z[i, o])
            out[i] = -chi2.logsf(d2, len(o))
    return out


rows_out, zone_out = [], []
csv, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
for seed in range(5):
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    d = LF.leakfree_df(df, tr)
    la = np.log(d['AGE_AT_SCAN'].astype(float).to_numpy())
    la = la - la[tr].mean()
    male = (d['SEX'].astype(float).to_numpy() == 1).astype(float)
    C = np.column_stack([np.ones(len(d)), la, la ** 2, male])
    tc = tr[y[tr] == 0]
    for name, cols in SETS.items():
        X = d[cols].astype(float).to_numpy()
        Z, R = fit_stage1(X, C, tc)
        s_rel, s_ind = score(Z, R), score(Z, np.eye(len(cols)))
        F = np.column_stack([np.nan_to_num(Z), np.nan_to_num(Z) ** 2])
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(F[tr], y[tr])
        p2 = clf.predict_proba(F[va])[:, 1]
        # typical range from cross-fitted training controls
        cf = np.zeros(len(tc))
        for a, b in KFold(5, shuffle=True, random_state=seed).split(tc):
            Zf, Rf = fit_stage1(X, C, tc[a])
            cf[b] = score(Zf[tc[b]], Rf)
        thr = np.quantile(cf, Q)
        out = s_rel[va] > thr
        rows_out.append(dict(seed=seed, set=name, n_val=len(va),
                             auc_labelfree=roc_auc_score(y[va], s_rel[va]),
                             auc_labelfree_norel=roc_auc_score(y[va], s_ind[va]),
                             auc_with_labels=roc_auc_score(y[va], p2)))
        zone_out.append(dict(seed=seed, set=name, tc_outside=out[y[va] == 0].mean(),
                             asd_outside=out[y[va] == 1].mean(), outside_share=out.mean(),
                             asd_rate_outside=y[va][out].mean() if out.any() else np.nan,
                             asd_rate_inside=y[va][~out].mean()))

Rr, Zz = pd.DataFrame(rows_out), pd.DataFrame(zone_out)
Rr.to_csv(os.path.join(outdir, 'typical_dist_val.csv'), index=False)
Zz.to_csv(os.path.join(outdir, 'typical_dist_zones.csv'), index=False)
pd.set_option('display.width', 200)
print('== validation AUROC, mean +- sd over seeds 0-4')
g = Rr.groupby('set', sort=False)[['auc_labelfree', 'auc_labelfree_norel', 'auc_with_labels']]
print(pd.concat([g.mean().round(3), g.std().round(3).add_suffix('_sd')], axis=1).to_string())
print('\n== paired differences (5 seeds)')
for name in SETS:
    r = Rr[Rr.set == name]
    for a, b in (('auc_with_labels', 'auc_labelfree'), ('auc_labelfree', 'auc_labelfree_norel')):
        dlt = r[a].to_numpy() - r[b].to_numpy()
        print('%-12s %s - %s: %+.3f  better in %d/5  p=%.2f' % (name, a, b, dlt.mean(), (dlt > 0).sum(),
                                                               ttest_rel(r[a], r[b]).pvalue))
print('\n== typical range (threshold: 90th percentile of cross-fitted training controls), validation rows')
print(Zz.groupby('set', sort=False).mean(numeric_only=True).drop(columns='seed').round(3).to_string())
print('\nper-seed label-free AUROC:')
print(Rr.pivot(index='set', columns='seed', values='auc_labelfree').round(3).to_string())
