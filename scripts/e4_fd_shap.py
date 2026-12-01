"""E4 (Q3): head-motion (FD) control and SHAP attribution. Validation only; test indices never used.

FD columns: func_mean_fd, func_num_fd, func_perc_fd (framewise displacement).
Variants (F3 features, MICE-clip fit on the training split):
  full      : all columns
  dropFD    : the three FD columns (and their missingness flags) removed
  regressFD : FD removed, and every other numeric column residualised on the FD columns with a linear
              regression fit on the training rows only (applied to all rows)
  dropQC    : all MRI quality metrics anat_* / func_* removed (reference)
  FDonly    : the FD columns alone (how much signal motion carries)
Models: RF (leaf 3, sqrt; the stage-2 winner) and a fixed 4-model average (RF, ExtraTrees, HistGB, LR).
SHAP: TreeExplainer on the RF of the `full` variant, validation rows, mean |SHAP| per feature and group.

Usage: python -I e4_fd_shap.py <abide.csv> <out_dir> [n_jobs]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, roc_auc_score

import abide_lab as L

F3 = dict(clean_cats=True, derived=True, indicators=True)
FD = ['func_mean_fd', 'func_num_fd', 'func_perc_fd']
MODELS = {'rf': dict(leaf=3, mf='sqrt', n=500), 'et': dict(leaf=3, mf='sqrt', n=500),
          'hgb': dict(lr=0.05, iters=200, depth=3, leaf=10, l2=1.0), 'lr': dict(C=0.1)}


def group_of(c):
    if c.startswith('MISS_'):
        return 'missingness flags'
    if c.startswith('SITE_ID'):
        return 'site'
    if c.startswith(('FIQ', 'VIQ', 'PIQ', 'WISC_IV')) or c in ('VIQ_minus_PIQ', 'FIQ_minus_meanVP'):
        return 'IQ'
    if c in FD:
        return 'head motion (FD)'
    if c.startswith(('anat_', 'func_')):
        return 'other MRI QC'
    if c.startswith('qc_'):
        return 'QC rater verdicts'
    return 'demographics'


def unit(csv, seed):
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)
    Xdf, y = L.preprocess_v2(df, **F3)
    cols = list(Xdf.columns)
    Xi = L.impute(Xdf.to_numpy(float), tr, 'miceclip', 'train')
    fd_idx = [cols.index(c) for c in FD]
    fd_flag = [i for i, c in enumerate(cols) if c in ('MISS_' + f for f in FD)]
    qc_idx = [i for i, c in enumerate(cols) if c.startswith(('anat_', 'func_', 'MISS_anat_', 'MISS_func_'))]
    num_cols, _ = L.column_lists(df)
    num_idx = [i for i, c in enumerate(cols) if c in num_cols + ['VIQ_minus_PIQ', 'FIQ_minus_meanVP'] and c not in FD]

    keep_all = np.arange(len(cols))
    variants = {}
    variants['full'] = (Xi, keep_all)
    variants['dropFD'] = (Xi, np.setdiff1d(keep_all, fd_idx + fd_flag))
    Xr = Xi.copy()
    reg = LinearRegression().fit(Xi[tr][:, fd_idx], Xi[tr][:, num_idx])
    Xr[:, num_idx] = Xi[:, num_idx] - reg.predict(Xi[:, fd_idx]) + reg.intercept_
    variants['regressFD'] = (Xr, np.setdiff1d(keep_all, fd_idx + fd_flag))
    variants['dropQC'] = (Xi, np.setdiff1d(keep_all, qc_idx))
    variants['FDonly'] = (Xi, np.array(fd_idx))

    rows, shap_rows = [], []
    for name, (X, keep) in variants.items():
        Xk = X[:, keep]
        probs = {}
        for m, hp in MODELS.items():
            f = L.fit_model(m, Xk[tr], y[tr], Xk[va], y[va], seed, hp)
            probs[m] = f(Xk[va])
        avg = np.mean(list(probs.values()), 0)
        for m, p in list(probs.items()) + [('avg4', avg)]:
            rows.append(dict(seed=seed, variant=name, model=m, n_feat=len(keep),
                             val_auc=roc_auc_score(y[va], p), val_acc=accuracy_score(y[va], p > 0.5)))
        if name == 'full':
            import shap
            from sklearn.ensemble import RandomForestClassifier
            rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features='sqrt',
                                        random_state=seed, n_jobs=1).fit(Xk[tr], y[tr])
            sv = shap.TreeExplainer(rf).shap_values(Xk[va], check_additivity=False)
            sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
            imp = np.abs(sv).mean(0)
            for c, v in zip(cols, imp):
                shap_rows.append(dict(seed=seed, feature=c, group=group_of(c), mean_abs_shap=v))
    # FD vs diagnosis on training rows (raw values)
    fdv = df['func_mean_fd'].to_numpy(float)
    a, b = fdv[tr][(y[tr] == 1) & ~np.isnan(fdv[tr])], fdv[tr][(y[tr] == 0) & ~np.isnan(fdv[tr])]
    print(seed, ' | '.join(f"{r['variant']}/{r['model']} {r['val_auc']:.3f}" for r in rows if r['model'] in ('rf', 'avg4')),
          flush=True)
    return rows, shap_rows, dict(seed=seed, fd_med_asd=np.median(a), fd_med_tc=np.median(b))


def main():
    csv, out = sys.argv[1], sys.argv[2]
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    os.makedirs(out, exist_ok=True)
    res = Parallel(n_jobs=n_jobs)(delayed(unit)(csv, s) for s in L.SEEDS)
    pd.DataFrame([r for a, _, _ in res for r in a]).to_csv(os.path.join(out, 'e4_fd.csv'), index=False)
    pd.DataFrame([r for _, b, _ in res for r in b]).to_csv(os.path.join(out, 'e4_shap.csv'), index=False)
    pd.DataFrame([c for _, _, c in res]).to_csv(os.path.join(out, 'e4_fd_stats.csv'), index=False)
    print('done')


if __name__ == '__main__':
    main()
