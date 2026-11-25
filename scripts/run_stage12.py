"""Stage 12 (validation only, inductive): four modelling tweaks on F3, each compared with the same plain fit.

  full     the plain fit on the whole training split (as in stage 3), for the matched comparison
  bag5     fold bagging: average of the 5 fold models' validation predictions (each fit on 4/5 of train);
           these fold models already exist for the OOF predictions, stage 3 simply discarded their val output
  fullbag  (full + bag5) / 2
  mono     XGBoost / LightGBM / CatBoost with monotone constraints: P(ASD) non-increasing in FIQ, VIQ, PIQ
           (ASD subjects score lower on average in every training split); same hyper-parameters otherwise
  rank     XGBoost with a pairwise ranking objective (optimises AUROC directly); scores mapped to probabilities by
           Platt scaling fit on the OOF training scores
  gam      generalised additive model: cubic B-splines (5 knots) on every numeric column + the one-hot / flag columns,
           L2 logistic regression (an additive model like EBM / pyGAM, built from scikit-learn)

Boosters early-stop on the validation rows as in stage 3; nothing else touches validation. Test is never used.
Usage: python -I run_stage12.py <abide.csv> <out_dir> <imputer> [n_jobs]
Keys: (feat, imp, model, hp_json, seed) with feat = 'F3|<variant>'.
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

BASE_FEAT = 'F3 clean+ind+derived'
MONO_MODELS = {'cat': [{'depth': 4, 'l2': 1.0, 'lr': 0.1}, {'depth': 6}],
               'xgb': [{'depth': 2, 'mcw': 1}, {'depth': 3, 'mcw': 1}],
               'lgbm': [{'leaves': 4, 'mcs': 10}, {'leaves': 8, 'mcs': 10}]}
RANK_HPS = [{'depth': 2}, {'depth': 3}]
GAM_HPS = [{'C': c} for c in (0.01, 0.03, 0.1)]


def fit_mono(model, Xtr, ytr, Xva, yva, seed, hp, mono):
    if model == 'xgb':
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=2000, learning_rate=hp.get('lr', 0.03), max_depth=hp.get('depth', 3),
                          subsample=0.8, colsample_bytree=hp.get('col', 0.6), min_child_weight=hp.get('mcw', 1),
                          reg_lambda=hp.get('l2', 1.0), eval_metric='logloss', early_stopping_rounds=100,
                          random_state=seed, n_jobs=1, tree_method='hist', monotone_constraints=tuple(mono))
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    elif model == 'lgbm':
        from lightgbm import LGBMClassifier, early_stopping
        m = LGBMClassifier(n_estimators=2000, learning_rate=hp.get('lr', 0.03), num_leaves=hp.get('leaves', 8),
                           min_child_samples=hp.get('mcs', 10), subsample=0.8, subsample_freq=1,
                           colsample_bytree=hp.get('col', 0.6), reg_lambda=hp.get('l2', 1.0), random_state=seed,
                           n_jobs=1, verbose=-1, monotone_constraints=list(mono))
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric='binary_logloss',
              callbacks=[early_stopping(100, verbose=False)])
    else:
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=2000, learning_rate=hp.get('lr', 0.03), depth=hp.get('depth', 4),
                               l2_leaf_reg=hp.get('l2', 3.0), random_seed=seed, verbose=0, thread_count=1,
                               allow_writing_files=False, early_stopping_rounds=100, monotone_constraints=list(mono))
        m.fit(Xtr, ytr, eval_set=(Xva, yva))
    return lambda Z: m.predict_proba(Z)[:, 1]


def fit_rank(Xtr, ytr, Xva, yva, seed, hp):
    """Returns a function X -> ranking score (not a probability)."""
    from xgboost import XGBRanker
    m = XGBRanker(objective='rank:pairwise', n_estimators=2000, learning_rate=0.03, max_depth=hp.get('depth', 2),
                  subsample=0.8, colsample_bytree=0.6, min_child_weight=1, eval_metric='auc',
                  early_stopping_rounds=100, random_state=seed, n_jobs=1, tree_method='hist')
    m.fit(Xtr, ytr, qid=np.zeros(len(ytr), int), eval_set=[(Xva, yva)], eval_qid=[np.zeros(len(yva), int)],
          verbose=False)
    return m.predict


def fit_gam(Xtr, ytr, num_idx, seed, hp):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    ct = ColumnTransformer([('spl', SplineTransformer(n_knots=5, degree=3, extrapolation='linear'), num_idx)],
                           remainder='passthrough')
    m = make_pipeline(ct, StandardScaler(), LogisticRegression(C=hp['C'], max_iter=5000, random_state=seed))
    m.fit(Xtr, ytr)
    return lambda Z: m.predict_proba(Z)[:, 1]


def task(csv, imp, seed):
    sys.path.insert(0, LIB)
    import abide_lab as L
    import run_val_improve as R
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)  # test indices are never used
    X, y = R.features(L, df, BASE_FEAT, tr)
    cols = list(X.columns)
    num_cols, _ = L.column_lists(df)
    num_idx = [i for i, c in enumerate(cols) if c in set(num_cols) | {'VIQ_minus_PIQ', 'FIQ_minus_meanVP'}]
    mono = [-1 if c in ('FIQ', 'VIQ', 'PIQ') else 0 for c in cols]
    Xi = R.imputations(L, X, tr, imp, seed)[0]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y[tr]))
    rows, preds = [], {}

    def record(variant, model, hp, p_va, oof):
        hj = json.dumps(hp)
        rows.append(dict(feat=f'F3|{variant}', imp=imp, model=model, hp=hj, seed=seed,
                         val_acc=accuracy_score(y[va], p_va > 0.5), val_auc=roc_auc_score(y[va], p_va),
                         oof_auc=roc_auc_score(y[tr], oof)))
        preds[(f'F3|{variant}', imp, model, hj, seed)] = (p_va.astype(np.float32), oof.astype(np.float32))

    def cv(fit):  # fit(Xtr, ytr) -> predict fn; returns full val, OOF, mean of fold val
        f = fit(Xi[tr], y[tr])
        oof, bag = np.zeros(len(tr)), np.zeros(len(va))
        for a, b in folds:
            g = fit(Xi[tr[a]], y[tr[a]])
            oof[b] = g(Xi[tr[b]])
            bag += g(Xi[va]) / len(folds)
        return f(Xi[va]), oof, bag

    for model, hps in R.LC_MODELS.items():
        if imp == 'none' and model not in R.NATIVE_NAN:
            continue
        for hp in hps:
            p_full, oof, p_bag = cv(lambda A, b_, m=model, h=hp: L.fit_model(m, A, b_, Xi[va], y[va], seed, h))
            record('full', model, hp, p_full, oof)
            record('bag5', model, hp, p_bag, oof)
            record('fullbag', model, hp, (p_full + p_bag) / 2, oof)
    for model, hps in MONO_MODELS.items():
        for hp in hps:
            p_full, oof, _ = cv(lambda A, b_, m=model, h=hp: fit_mono(m, A, b_, Xi[va], y[va], seed, h, mono))
            record('mono', model, hp, p_full, oof)
    for hp in RANK_HPS:
        s_full, s_oof, _ = cv(lambda A, b_, h=hp: fit_rank(A, b_, Xi[va], y[va], seed, h))
        platt = LogisticRegression().fit(s_oof[:, None], y[tr])
        record('rank', 'xgbrank', hp, platt.predict_proba(s_full[:, None])[:, 1], platt.predict_proba(s_oof[:, None])[:, 1])
    if imp != 'none':
        for hp in GAM_HPS:
            p_full, oof, _ = cv(lambda A, b_, h=hp: fit_gam(A, b_, num_idx, seed, h))
            record('gam', 'gam', hp, p_full, oof)
    return rows, preds


def main():
    csv, out, imp = sys.argv[1], sys.argv[2], sys.argv[3]
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    os.makedirs(out, exist_ok=True)
    t = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, imp, s) for s in range(5))
    rows = [r for rr, _ in res for r in rr]
    preds = {k: v for _, pp in res for k, v in pp.items()}
    pd.DataFrame(rows).to_csv(os.path.join(out, f's12_{imp}.csv'), index=False)
    with open(os.path.join(out, f's12_{imp}_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    print('rows', len(rows), 'sec %.0f' % (time.time() - t))
    print(pd.DataFrame(rows).groupby(['feat', 'model']).val_auc.mean().unstack().round(3).to_string())


if __name__ == '__main__':
    main()
