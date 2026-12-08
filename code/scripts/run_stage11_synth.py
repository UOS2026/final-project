"""Stage 11 (validation only, inductive): synthetic training data from the 222 training subjects, labelled by the
generator or by a teacher ensemble (MUNGE-style distillation).

Stage 6b added class-conditional TabDDPM / SMOTE rows with the generator's labels and found no gain. This stage
asks the question more thoroughly:

Generators (each fit on the imputed training rows of the seed only):
  ddpm     class-conditional TabDDPM-style diffusion (diffusion_tab.TabDDPM)
  copula   Gaussian copula per class: empirical marginals + shrunk normal-score correlation
  jitter   a random training row plus Gaussian noise (0.1 x column sd), the classic input-noise augmentation
  mixup    convex mix of two random training rows, lambda ~ Beta(0.4, 0.4) (Zhang et al., 2018)
Labels for the synthetic rows:
  gen      the generator's own label (class of the source rows; mixup: the mixed label)
  teacher  P(ASD) of a teacher ensemble (CatBoost + RF + XGB + LR) fit on the real training rows only.
           This is MUNGE / model compression (Bucila et al., KDD 2006): the synthetic rows carry the teacher's
           function into regions the 222 rows do not cover.
Soft labels become two weighted copies of the row: (x, 1) with weight p and (x, 0) with weight 1 - p.

Students: CatBoost, RF, ET, XGB, LGBM and LR with the learning-curve hyper-parameters. They are trained on real
plus synthetic rows, with the validation rows as the early-stopping set for the boosters, as in stage 3. The 'none'
variant trains the same students on the real rows only, for a matched comparison. No OOF predictions are made
(the generator would have to be refit in every fold).

Usage: python -I run_stage11_synth.py <abide.csv> <out_dir> <imputer> [n_jobs]
Writes <out_dir>/s11_<imputer>.csv and _preds.pkl with keys (feat, imp, model, hp_json, seed), where feat encodes
the variant: 'F3|<generator>|<labels>|x<ratio>'.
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
GENERATORS = ('ddpm', 'copula', 'jitter', 'mixup')
LABELS = ('gen', 'teacher')
RATIOS = (1.0, 5.0)
STUDENTS = {
    'cat': {'depth': 4, 'l2': 1.0, 'lr': 0.1},
    'rf': {'n': 1000, 'leaf': 3, 'mf': 'sqrt'},
    'et': {'n': 1000, 'leaf': 3, 'mf': 0.3},
    'xgb': {'depth': 2, 'mcw': 1},
    'lgbm': {'leaves': 4, 'mcs': 10},
    'lr': {'C': 0.01},
}


# ----------------------------------------------------------------------------- generators
def gen_copula(X, y, n, seed, shrink=0.3):
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    ys = (rng.random(n) < y.mean()).astype(int)
    out = np.zeros((n, X.shape[1]))
    for c in (0, 1):
        Xc = X[y == c]
        m = len(Xc)
        R = (np.argsort(np.argsort(Xc + 1e-9 * rng.standard_normal(Xc.shape), 0), 0) + 0.5) / m
        Zs = norm.ppf(R)
        C = np.corrcoef(Zs, rowvar=False)
        C = np.nan_to_num(C)
        np.fill_diagonal(C, 1.0)
        C = (1 - shrink) * C + shrink * np.eye(len(C))
        rows = np.flatnonzero(ys == c)
        Z = rng.multivariate_normal(np.zeros(len(C)), C, size=len(rows), method='eigh')
        U = norm.cdf(Z)
        for j in range(X.shape[1]):
            out[rows, j] = np.quantile(Xc[:, j], U[:, j])
    return out, ys.astype(float)


def gen_jitter(X, y, n, seed, scale=0.1):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(X), n)
    return X[i] + rng.standard_normal((n, X.shape[1])) * (scale * X.std(0)), y[i].astype(float)


def gen_mixup(X, y, n, seed, alpha=0.4):
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(X), n), rng.integers(0, len(X), n)
    lam = rng.beta(alpha, alpha, n)[:, None]
    return lam * X[i] + (1 - lam) * X[j], (lam[:, 0] * y[i] + (1 - lam[:, 0]) * y[j])


def gen_ddpm(X, y, n, seed):
    from diffusion_tab import TabDDPM
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    Xs, ys = TabDDPM(seed=seed).fit(X, y).sample(n, seed)
    return Xs, ys.astype(float)


# ----------------------------------------------------------------------------- students with sample weights
def _expose(fn, est, sc=None):
    """Attach the fitted estimator (and scaler) to the predict function, for save_models_stage3plus.py."""
    fn.est, fn.sc = est, sc
    return fn


def fit_student(model, Xtr, ytr, wtr, Xva, yva, seed, hp):
    if model == 'rf' or model == 'et':
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
        cls = RandomForestClassifier if model == 'rf' else ExtraTreesClassifier
        m = cls(n_estimators=hp['n'], min_samples_leaf=hp['leaf'], max_features=hp['mf'], random_state=seed, n_jobs=1)
        m.fit(Xtr, ytr, sample_weight=wtr)
        return _expose(lambda Z: m.predict_proba(Z)[:, 1], m)
    if model == 'lr':
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(C=hp['C'], max_iter=5000).fit(sc.transform(Xtr), ytr, sample_weight=wtr)
        return _expose(lambda Z: m.predict_proba(sc.transform(Z))[:, 1], m, sc)
    if model == 'xgb':
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=hp['depth'], subsample=0.8,
                          colsample_bytree=0.6, min_child_weight=hp['mcw'], reg_lambda=1.0, eval_metric='logloss',
                          early_stopping_rounds=100, random_state=seed, n_jobs=1, tree_method='hist')
        m.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xva, yva)], verbose=False)
        return _expose(lambda Z: m.predict_proba(Z)[:, 1], m)
    if model == 'lgbm':
        from lightgbm import LGBMClassifier, early_stopping
        m = LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=hp['leaves'], min_child_samples=hp['mcs'],
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, random_state=seed,
                           n_jobs=1, verbose=-1)
        m.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xva, yva)], eval_metric='binary_logloss',
              callbacks=[early_stopping(100, verbose=False)])
        return _expose(lambda Z: m.predict_proba(Z)[:, 1], m)
    if model == 'cat':
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=2000, learning_rate=hp['lr'], depth=hp['depth'], l2_leaf_reg=hp['l2'],
                               random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False,
                               early_stopping_rounds=100)
        m.fit(Xtr, ytr, sample_weight=wtr, eval_set=(Xva, yva))
        return _expose(lambda Z: m.predict_proba(Z)[:, 1], m)
    raise ValueError(model)


def soft_rows(Xs, ps):
    """Soft labels p -> two weighted copies (x, 1, p) and (x, 0, 1 - p)."""
    return np.vstack([Xs, Xs]), np.r_[np.ones(len(Xs)), np.zeros(len(Xs))], np.r_[ps, 1 - ps]


def task(csv, imp, seed, students=STUDENTS, generators=GENERATORS):
    sys.path.insert(0, LIB)
    import abide_lab as L
    import run_val_improve as R
    from diffusion_tab import snap
    from sklearn.metrics import accuracy_score, roc_auc_score
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)  # test indices are never used
    X, y = R.features(L, df, BASE_FEAT, tr)
    cols = list(X.columns)
    _, cat_cols = L.column_lists(df)
    Xi = R.imputations(L, X, tr, imp, seed)[0]
    Xr, yr = Xi[tr], y[tr]
    # teacher: fit on the real training rows only
    teach = [fit_student(m, Xr, yr, np.ones(len(yr)), Xi[va], y[va], seed, STUDENTS[m]) for m in ('cat', 'rf', 'xgb', 'lr')
             if m in students]
    teacher = lambda Z: np.mean([f(Z) for f in teach], 0)
    rows, preds = [], {}

    def run_variant(name, Xs, ys, ws):
        Xtr, ytr, wtr = np.vstack([Xr, Xs]), np.r_[yr, ys], np.r_[np.ones(len(yr)), ws]
        for model, hp in students.items():
            t0 = time.time()
            p_va = fit_student(model, Xtr, ytr, wtr, Xi[va], y[va], seed, hp)(Xi[va])
            hj = json.dumps(hp)
            rows.append(dict(feat=name, imp=imp, model=model, hp=hj, seed=seed, n_syn=len(Xs) // (2 if name != 'F3|none' else 1),
                             val_acc=accuracy_score(y[va], p_va > 0.5), val_auc=roc_auc_score(y[va], p_va),
                             oof_auc=np.nan, sec=time.time() - t0))
            preds[(name, imp, model, hj, seed)] = (p_va.astype(np.float32), np.full(len(tr), np.nan, np.float32))

    run_variant('F3|none', np.zeros((0, Xi.shape[1])), np.zeros(0), np.zeros(0))
    p_teacher = teacher(Xi[va])
    rows.append(dict(feat='F3|teacher', imp=imp, model='teacher', hp='{}', seed=seed, n_syn=0,
                     val_acc=accuracy_score(y[va], p_teacher > 0.5), val_auc=roc_auc_score(y[va], p_teacher),
                     oof_auc=np.nan, sec=0.0))
    n_max = int(max(RATIOS) * len(tr))
    for g in generators:
        t0 = time.time()
        Xs, ys = {'ddpm': gen_ddpm, 'copula': gen_copula, 'jitter': gen_jitter, 'mixup': gen_mixup}[g](Xr, yr, n_max, seed)
        Xs = snap(Xs, cols, cat_cols) if g in ('ddpm', 'copula', 'jitter') else np.clip(Xs, 0.0, 1.0)
        pt = teacher(Xs)
        for ratio in RATIOS:
            n = int(ratio * len(tr))
            for lab in LABELS:
                p = ys[:n] if lab == 'gen' else pt[:n]
                Xd, yd, wd = soft_rows(Xs[:n], p)
                run_variant(f'F3|{g}|{lab}|x{ratio:g}', Xd, yd, wd)
    return rows, preds


def main():
    csv, out, imp = sys.argv[1], sys.argv[2], sys.argv[3]
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    os.makedirs(out, exist_ok=True)
    t = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, imp, s) for s in range(5))
    rows = [r for rr, _ in res for r in rr]
    preds = {k: v for _, pp in res for k, v in pp.items()}
    pd.DataFrame(rows).to_csv(os.path.join(out, f's11_{imp}.csv'), index=False)
    with open(os.path.join(out, f's11_{imp}_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    print('rows', len(rows), 'sec %.0f' % (time.time() - t))
    print(pd.DataFrame(rows).groupby('feat').val_auc.mean().round(3).to_string())


if __name__ == '__main__':
    main()
