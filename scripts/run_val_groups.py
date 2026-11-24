"""Where does the signal come from?  Validation-only feature-group study for one pipeline.

Usage: python -I run_val_groups.py <abide.csv> <out.csv> '<pipeline json>'
pipeline json: {"feat": {...preprocess_v2 kwargs...}, "imp": "none", "fit_on": "train", "model": "xgb", "hp": {...}}
For every group G it trains on (only G) and on (all minus G); test indices are never scored.
"""
import json
import os
import sys

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import abide_lab as L


def group_of(col):
    if col.startswith('MISS_'):
        return 'missing flags'
    if col.startswith('SITE_ID'):
        return 'site'
    if col.startswith(('FIQ', 'VIQ', 'PIQ', 'WISC_IV_')):
        return 'IQ scores + test type'
    if col.startswith(('anat_', 'func_')):
        return 'MRI QC metrics (incl. motion)'
    if col.startswith('qc_'):
        return 'QC rater verdicts'
    return 'demographics'


def task(csv, spec, cols, label, seed):
    sys.path.insert(0, LIB)
    import abide_lab as L
    df = L.load_raw(csv)
    X, y = L.preprocess_v2(df, **spec['feat'])
    X = X[cols]
    tr, va, _ = L.random_split(len(y), seed)
    Xi = L.impute(X, tr, spec['imp'], spec.get('fit_on', 'train'))
    f = L.fit_model(spec['model'], Xi[tr], y[tr], Xi[va], y[va], seed, spec['hp'])
    p = f(Xi[va])
    return dict(subset=label, seed=seed, n_cols=len(cols),
                val_acc=L.accuracy_score(y[va], p > 0.5), val_auc=L.roc_auc_score(y[va], p))


if __name__ == '__main__':
    csv, out, spec = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    df = L.load_raw(csv)
    X, _ = L.preprocess_v2(df, **spec['feat'])
    groups = pd.Series({c: group_of(c) for c in X.columns})
    subsets = [('all features', list(X.columns))]
    motion = [c for c in X.columns if c in ('func_mean_fd', 'func_perc_fd', 'func_num_fd')]
    subsets.append(('all minus motion (3 FD cols)', [c for c in X.columns if c not in motion]))
    for g in groups.unique():
        subsets.append((f'only: {g}', groups.index[groups == g].tolist()))
        subsets.append((f'all minus: {g}', groups.index[groups != g].tolist()))
    jobs = [(c, lab, s) for lab, c in subsets for s in range(5)]
    res = Parallel(n_jobs=14)(delayed(task)(csv, spec, c, lab, s) for c, lab, s in jobs)
    r = pd.DataFrame(res)
    r.to_csv(out, index=False)
    print(groups.value_counts().to_string())
    print(r.groupby('subset')[['n_cols', 'val_acc', 'val_auc']].mean().sort_values('val_auc').round(3).to_string())
