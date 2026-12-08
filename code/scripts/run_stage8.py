"""Stage 8 (validation only, inductive): cheap feature ideas on top of F3, with the stage-3 CPU model grid.

Variants (each appended to F3; every statistic comes from the training split of the seed only):
  base    F3 as in stage 3 (same configurations, for a matched comparison)
  iqz     FIQ / VIQ / PIQ z-scored within their IQ test type (WASI, WISC-IV, WAIS-III, DAS-II, ...): the sites
          use different tests, so raw scores are not on one scale. Mean / sd per test type from training rows
          (fallback to the training mean / sd when a test type has < 3 training values).
  siteTE  smoothed site target encoding: (ASD count + m * prior) / (n + m), m = 10, from training labels.
          Training rows get 5-fold out-of-fold values, so no row sees its own label.
  srshat  learning using privileged information: the SRS total (autistic-trait score, observed for about a third of
          ASD *and* TC subjects) is used only as a training *target*, never as an input. A ridge regression from
          the (imputed) F3 features to SRS is fit on the training rows that have SRS; the predicted SRS is the new
          feature (5-fold OOF for training rows). Validation subjects only contribute their F3 values.
  all     iqz + siteTE + srshat

Usage: python -I run_stage8.py <abide.csv> <out_dir> <imputer> [n_jobs]
Writes <out_dir>/s8_<imputer>.csv and _preds.pkl with keys (feat, imp, model, hp_json, seed).
"""
import json
import os
import pickle
import sys
import time

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

VARIANTS = ('base', 'iqz', 'siteTE', 'srshat', 'all')
BASE_FEAT = 'F3 clean+ind+derived'


def _kfold(tr, y, seed, k=5):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(tr, y[tr]))


def iq_by_test(df, tr):
    """FIQ/VIQ/PIQ z-scored within test type, statistics from training rows only. NaN where the IQ is missing."""
    import abide_lab as L
    out = {}
    for iq in ('FIQ', 'VIQ', 'PIQ'):
        v = pd.to_numeric(df[iq], errors='coerce')
        tt = L._clean_cat(df[f'{iq}_TEST_TYPE']).str.lower().fillna('unknown')
        g_mu, g_sd = v.iloc[tr].mean(), v.iloc[tr].std()
        z = pd.Series(np.nan, index=df.index)
        for t in tt.unique():
            m = (tt == t).to_numpy()
            ref = v.iloc[tr][m[tr]].dropna()
            mu, sd = (ref.mean(), ref.std()) if len(ref) >= 3 and ref.std() > 0 else (g_mu, g_sd)
            z[m] = (v[m] - mu) / sd
        out[f'{iq}_z_test'] = (z.clip(-4, 4) + 4) / 8  # into [0, 1] like the other features
    return pd.DataFrame(out)


def site_te(df, y, tr, seed, m=10.0):
    site = df['SITE_ID'].astype(str).to_numpy()
    te = np.zeros(len(df))

    def enc(fit_rows, rows):
        prior = y[fit_rows].mean()
        s = pd.DataFrame({'s': site[fit_rows], 'y': y[fit_rows]}).groupby('s').y.agg(['sum', 'count'])
        num = s['sum'].reindex(site[rows]).fillna(0).to_numpy()
        cnt = s['count'].reindex(site[rows]).fillna(0).to_numpy()
        return (num + m * prior) / (cnt + m)
    others = np.setdiff1d(np.arange(len(df)), tr)
    te[others] = enc(tr, others)
    for a, b in _kfold(tr, y, seed):
        te[tr[b]] = enc(tr[a], tr[b])
    return te


def srs_hat(df, Xc, tr, y, seed, alpha=10.0):
    """Privileged-information feature: ridge(F3 -> standardised SRS) on training rows with SRS; OOF for train."""
    from sklearn.linear_model import Ridge
    srs = pd.to_numeric(df['SRS_RAW_TOTAL'], errors='coerce').to_numpy()
    has = ~np.isnan(srs)
    mu, sd = srs[tr][has[tr]].mean(), srs[tr][has[tr]].std()
    t = (srs - mu) / sd
    out = np.zeros(len(df))
    fit_rows = tr[has[tr]]
    others = np.setdiff1d(np.arange(len(df)), tr)
    out[others] = Ridge(alpha=alpha).fit(Xc[fit_rows], t[fit_rows]).predict(Xc[others])
    for a, b in _kfold(tr, y, seed):
        fr = tr[a][has[tr[a]]]
        out[tr[b]] = Ridge(alpha=alpha).fit(Xc[fr], t[fr]).predict(Xc[tr[b]])
    return (np.clip(out, -3, 3) + 3) / 6


def task(csv, imp, seed, variants=VARIANTS):
    sys.path.insert(0, LIB)
    import abide_lab as L
    import run_val_improve as R
    from sklearn.metrics import accuracy_score, roc_auc_score
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)  # test indices are never used
    X, y = R.features(L, df, BASE_FEAT, tr)
    iqz = iq_by_test(df, tr)
    te = site_te(df, y, tr, seed)
    rows, preds = [], {}
    for var in variants:
        Xv = X.copy()
        if var in ('iqz', 'all'):
            Xv = pd.concat([Xv, iqz], axis=1)
        Xi = R.imputations(L, Xv, tr, imp, seed)[0]
        extra = []
        if var in ('siteTE', 'all'):
            extra.append(te)
        if var in ('srshat', 'all'):
            Xc = Xi if imp != 'none' else L.impute(Xv, tr, 'miceclip')  # ridge needs complete inputs
            extra.append(srs_hat(df, Xc, tr, y, seed))
        if extra:
            Xi = np.column_stack([Xi] + extra)
        feat = f'F3+{var}'
        for model, hps in R.CPU_MODELS.items():
            if imp == 'none' and model not in R.NATIVE_NAN:
                continue
            for hp in hps:
                p_va, oof = R.fit_with_oof(L, model, [Xi], y, tr, va, seed, hp)
                hj = json.dumps(hp)
                rows.append(dict(feat=feat, imp=imp, model=model, hp=hj, seed=seed, val_acc=accuracy_score(y[va], p_va > 0.5),
                                 val_auc=roc_auc_score(y[va], p_va), oof_auc=roc_auc_score(y[tr], oof)))
                preds[(feat, imp, model, hj, seed)] = (p_va.astype(np.float32), oof.astype(np.float32))
    return rows, preds


def main():
    csv, out, imp = sys.argv[1], sys.argv[2], sys.argv[3]
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    os.makedirs(out, exist_ok=True)
    t = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, imp, s) for s in range(5))
    rows = [r for rr, _ in res for r in rr]
    preds = {k: v for _, pp in res for k, v in pp.items()}
    pd.DataFrame(rows).to_csv(os.path.join(out, f's8_{imp}.csv'), index=False)
    with open(os.path.join(out, f's8_{imp}_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    print('rows', len(rows), 'sec %.0f' % (time.time() - t))
    print(pd.DataFrame(rows).groupby(['feat', 'model']).val_auc.mean().unstack().round(3).to_string())


if __name__ == '__main__':
    main()
