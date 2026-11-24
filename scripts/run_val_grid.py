"""Validation-only factorial study: feature set x missing-value handling x model.

Usage: python -I run_val_grid.py <abide.csv> <out.csv>
Test indices are never scored here.
"""
import itertools
import json
import os
import sys
import time

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

FEATURES = {
    'F0 baseline':           None,
    'F1 clean':              dict(clean_cats=True, derived=False, indicators=False),
    'F2 clean+ind':          dict(clean_cats=True, derived=False, indicators=True),
    'F3 clean+ind+derived':  dict(clean_cats=True, derived=True, indicators=True),
    'F4 F3+site_norm':       dict(clean_cats=True, derived=True, indicators=True, site_norm=True),
    'F5 F3-sparse':          dict(clean_cats=True, derived=True, indicators=True, drop_sparse=True),
}
IMPUTERS = [('zero', 'train'), ('mean', 'train'), ('median', 'train'), ('knn', 'train'), ('knn', 'all'),
            ('mice', 'train'), ('mice', 'all'), ('none', 'train')]
MODELS = {
    'mlp': [{}, {'alpha': 1e-2}, {'hidden': (32,), 'alpha': 1e-2}, {'hidden': (128,), 'alpha': 1e-1}],
    'lr':  [{'C': c} for c in (0.003, 0.01, 0.03, 0.1, 0.3)] + [{'C': c, 'penalty': 'l1'} for c in (0.1, 0.3)],
    'rf':  [{'leaf': l, 'mf': mf} for l in (1, 3, 5) for mf in ('sqrt', 0.3)],
    'hgb': [{'lr': 0.05, 'iters': it, 'depth': d} for it in (100, 200) for d in (2, 3)],
    'xgb': [{'depth': d, 'mcw': m} for d in (2, 3, 4) for m in (1, 5)],
}
NATIVE_NAN = {'hgb', 'xgb'}


def task(csv, feat, imp, fit_on, seed):
    sys.path.insert(0, LIB)
    import abide_lab as L
    df = L.load_raw(csv)
    X, y = L.preprocess_baseline(df) if FEATURES[feat] is None else L.preprocess_v2(df, **FEATURES[feat])
    tr, va, _ = L.random_split(len(y), seed)
    Xi = L.impute(X, tr, imp, fit_on)
    rows = []
    for model, hps in MODELS.items():
        if imp == 'none' and model not in NATIVE_NAN:
            continue
        for hp in hps:
            f = L.fit_model(model, Xi[tr], y[tr], Xi[va], y[va], seed, hp)
            p = f(Xi[va])
            rows.append(dict(feat=feat, imp=imp, fit_on=fit_on, model=model, hp=json.dumps(hp), seed=seed,
                             n_feat=X.shape[1],
                             val_acc=L.accuracy_score(y[va], p > 0.5), val_auc=L.roc_auc_score(y[va], p)))
    return rows


if __name__ == '__main__':
    csv, out = sys.argv[1], sys.argv[2]
    feats, imps = list(FEATURES), IMPUTERS
    if len(sys.argv) > 3:  # optional restriction: '{"features": [...], "imputers": [["miceclip", "train"], ...]}'
        sel = json.loads(sys.argv[3])
        feats = sel.get('features', feats)
        imps = [tuple(x) for x in sel.get('imputers', imps)]
    jobs = [(f, i, fo, s) for f in feats for (i, fo) in imps for s in range(5)]
    t = time.time()
    res = Parallel(n_jobs=14, verbose=5)(delayed(task)(csv, *j) for j in jobs)
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(out, index=False)
    print('rows', len(df), 'sec %.0f' % (time.time() - t))
