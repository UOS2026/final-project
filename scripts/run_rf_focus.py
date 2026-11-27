"""RF-only sweep over settings not tried in stages 2-15 (validation only, inductive).

New axes compared with the earlier RF grids (leaf 1-8 x max_features sqrt-.5 x 7 imputers x F1/F3/F4i):
  - imputation 'none': sklearn's RandomForest splits on NaN natively;
  - IQ-deviation features ('iqdev'): |z| and z^2 of FIQ / VIQ / PIQ, with z from the training TC rows, plus VIQ*FIQ.
    Motivation: in results/stats2 ASD has a wider IQ spread (SD ~17 vs ~12), so P(ASD) is U-shaped in IQ;
  - bootstrap size (max_samples .5), class_weight balanced_subsample, criterion entropy, larger leaves (12).

Everything is fit on the 222 training rows of each seed; validation is only scored; test is never touched.
Usage: python -I scripts/run_rf_focus.py data_option3/abide.csv results/rf_focus
"""
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abide_lab as L  # noqa: E402
from run_val_grid import FEATURES  # noqa: E402

FEAT = 'F3 clean+ind+derived'
IMPS = ('miceclip', 'missforest', 'none')
ADDS = ('base', 'iqdev')
GRID = [dict(leaf=lf, mf=mf, ms=ms, cw=cw, crit=cr)
        for lf, mf, ms, cw, cr in itertools.product((3, 5, 12), ('sqrt', 0.2), (None, 0.5),
                                                    (None, 'balanced_subsample'), ('gini', 'entropy'))]
IQ = ('FIQ', 'VIQ', 'PIQ')


def iqdev_stats(Z, cols, tr, y):
    """Mean and SD of each IQ column over the training TC rows: {col: (mu, sd)}."""
    tc = tr[y[tr] == 0]
    return {c: (float(np.nanmean(Z[tc, cols.index(c)])), float(np.nanstd(Z[tc, cols.index(c)]) + 1e-9)) for c in IQ}


def apply_iqdev(Z, cols, st):
    """Append |z|, z^2 for each IQ column (z = (x - mu) / sd from iqdev_stats) and VIQ*FIQ. NaN stays NaN."""
    extra, names = [], []
    for c in IQ:
        mu, sd = st[c]
        z = (Z[:, cols.index(c)] - mu) / sd
        extra += [np.abs(z), z * z]
        names += [f'{c}_absz', f'{c}_z2']
    extra.append(Z[:, cols.index('VIQ')] * Z[:, cols.index('FIQ')])
    names.append('VIQxFIQ')
    return np.column_stack([Z] + extra), cols + names


def add_iqdev(Z, cols, tr, y):
    return apply_iqdev(Z, cols, iqdev_stats(Z, cols, tr, y))


def fit_one(hp, Ztr, ytr, Zva, yva, seed):
    m = RandomForestClassifier(n_estimators=1000, min_samples_leaf=hp['leaf'], max_features=hp['mf'],
                               max_samples=hp['ms'], class_weight=hp['cw'], criterion=hp['crit'],
                               random_state=seed, n_jobs=1).fit(Ztr, ytr)
    p = m.predict_proba(Zva)[:, 1]
    return p, roc_auc_score(yva, p), accuracy_score(yva, (p >= .5).astype(int))


def main(csv, out):
    os.makedirs(out, exist_ok=True)
    df = L.load_raw(csv)
    X, y = L.preprocess_v2(df, **FEATURES[FEAT])
    cols0 = list(X.columns)
    Xa = X.to_numpy(float)
    rows, preds = [], {}
    for seed in range(5):
        tr, va, _ = L.random_split(len(y), seed)
        for imp in IMPS:
            t0 = time.time()
            Zi = L.impute(Xa, tr, imp)
            for add in ADDS:
                Z, cols = (Zi, cols0) if add == 'base' else add_iqdev(Zi, cols0, tr, y)
                res = Parallel(n_jobs=-1)(delayed(fit_one)(hp, Z[tr], y[tr], Z[va], y[va], seed) for hp in GRID)
                for hp, (p, auc, acc) in zip(GRID, res):
                    hpj = json.dumps(hp)
                    rows.append(dict(feat=f'{FEAT}|{add}', imp=imp, model='rf', hp=hpj, seed=seed,
                                     n_feat=Z.shape[1], val_acc=acc, val_auc=auc))
                    preds[(f'{FEAT}|{add}', imp, 'rf', hpj, seed)] = (p, None)
            print(f'seed {seed} {imp:10s} done in {time.time() - t0:.0f}s', flush=True)
        pd.DataFrame(rows).to_csv(f'{out}/rf_focus_val.csv', index=False)
        with open(f'{out}/rf_focus_preds.pkl', 'wb') as f:
            pickle.dump(preds, f)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
