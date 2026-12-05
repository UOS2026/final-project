"""Stage 14 (validation only, inductive): data-driven feature selection inside each training split.

F3 has 161 columns for 222 training subjects. About half are missingness indicators and test-type one-hots
that carry little signal on their own (stage 3: flags-only AUROC .49). RF / ET with max_features = sqrt see about
13 random columns per split, so noise columns dilute the few strong ones (IQ, motion). The stage-3 column subsets
were hand-made groups and all lost to F3. Here the columns are ranked on the training rows only, and the students
are refit on the top k.

Rankers (training rows of the seed only; validation rows are never used for the ranking):
  uni     |AUROC - 0.5| of each column on its own
  perm    permutation importance (AUROC) of an RF on 5-fold inner CV, 5 repeats
  stab    stability selection (Meinshausen & Buhlmann 2010): selection frequency of L1 logistic regression
          (C = 0.05, standardised) over 100 half-subsamples; ties broken by mean |coef|
  boruta  Boruta-style (Kursa & Rudnicki 2010): columns whose RF importance beats the best shuffled 'shadow'
          column in at least half of 20 rounds (its own k)
k in (10, 20, 40, 80); 'all' = the 161 F3 columns (reference).

Students: mode 'cpu' -> CatBoost, RF, ET, XGB, LGBM, LR (stage-11 settings, boosters early-stop on validation);
mode 'gpu' -> TabPFN v2 and TabICL v2 (abide_lab.fit_model, 8 estimators).

Usage: python -I run_stage14_select.py <abide.csv> <out_dir> <imputer> <cpu|gpu> [n_jobs] [seeds]
Writes <out_dir>/s14_<mode>_<imputer>.csv and _preds.pkl with keys (feat, imp, model, hp_json, seed);
feat 'F3|<ranker>|k<k>', 'F3|boruta' or 'F3|all'.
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
KS = (10, 20, 40, 80)
RANKERS = ('uni', 'perm', 'stab')
CPU_STUDENTS = {
    'cat': {'depth': 4, 'l2': 1.0, 'lr': 0.1},
    'rf': {'n': 1000, 'leaf': 3, 'mf': 'sqrt'},
    'et': {'n': 1000, 'leaf': 3, 'mf': 0.3},
    'xgb': {'depth': 2, 'mcw': 1},
    'lgbm': {'leaves': 4, 'mcs': 10},
    'lr': {'C': 0.01},
}
GPU_STUDENTS = {'tabpfn': {'n': 8}, 'tabicl': {'n': 8}}


def rank_uni(X, y):
    from sklearn.metrics import roc_auc_score
    s = np.array([abs(roc_auc_score(y, X[:, j]) - 0.5) if np.ptp(X[:, j]) > 0 else 0.0 for j in range(X.shape[1])])
    return s


def rank_perm(X, y, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import StratifiedKFold
    s = np.zeros(X.shape[1])
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', random_state=seed, n_jobs=1).fit(X[a], y[a])
        s += permutation_importance(m, X[b], y[b], scoring='roc_auc', n_repeats=5, random_state=seed,
                                    n_jobs=1).importances_mean / 5
    return s


def rank_stab(X, y, seed, n=100, C=0.05):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    Z = StandardScaler().fit_transform(X)
    Z = np.nan_to_num(Z)
    freq, mag = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for _ in range(n):
        i = rng.choice(len(y), len(y) // 2, replace=False)
        if len(np.unique(y[i])) < 2:
            continue
        c = LogisticRegression(penalty='l1', C=C, solver='liblinear', max_iter=2000).fit(Z[i], y[i]).coef_[0]
        freq += c != 0
        mag += np.abs(c)
    return freq + 1e-6 * mag / (mag.max() + 1e-12)


def boruta_keep(X, y, seed, rounds=20):
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(seed)
    hits = np.zeros(X.shape[1])
    for r in range(rounds):
        S = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
        m = RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', random_state=seed + r,
                                   n_jobs=1).fit(np.hstack([X, S]), y)
        imp = m.feature_importances_
        hits += imp[:X.shape[1]] > imp[X.shape[1]:].max()
    keep = np.flatnonzero(hits >= rounds / 2)
    if len(keep) < 5:
        keep = np.argsort(-hits)[:5]
    return keep


def fit_gpu(L, model, Xtr, ytr, Xva, yva, seed, hp):
    return L.fit_model(model, Xtr, ytr, Xva, yva, seed, hp)


def task(csv, imp, seed, mode):
    sys.path.insert(0, LIB)
    import abide_lab as L
    import run_val_improve as R
    from run_stage11_synth import fit_student
    from sklearn.metrics import accuracy_score, roc_auc_score
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)  # test indices are never used
    X, y = R.features(L, df, BASE_FEAT, tr)
    cols = list(X.columns)
    Xi = R.imputations(L, X, tr, imp, seed)[0]
    Xr, yr, Xv, yv = Xi[tr], y[tr], Xi[va], y[va]
    t0 = time.time()
    scores = {'uni': rank_uni(Xr, yr), 'perm': rank_perm(Xr, yr, seed), 'stab': rank_stab(Xr, yr, seed)}
    sets = {'F3|all': np.arange(Xr.shape[1])}
    for r in RANKERS:
        order = np.argsort(-scores[r], kind='stable')
        for k in KS:
            sets[f'F3|{r}|k{k}'] = np.sort(order[:k])
    sets['F3|boruta'] = boruta_keep(Xr, yr, seed)
    t_rank = time.time() - t0
    students = CPU_STUDENTS if mode == 'cpu' else GPU_STUDENTS
    rows, preds, chosen = [], {}, {}
    for name, idx in sets.items():
        chosen[name] = [cols[j] for j in idx]
        for model, hp in students.items():
            t1 = time.time()
            if mode == 'cpu':
                f = fit_student(model, Xr[:, idx], yr, np.ones(len(yr)), Xv[:, idx], yv, seed, hp)
            else:
                f = fit_gpu(L, model, Xr[:, idx], yr, Xv[:, idx], yv, seed, hp)
            p = np.asarray(f(Xv[:, idx]), float)
            hj = json.dumps(hp)
            rows.append(dict(feat=name, imp=imp, model=model, hp=hj, seed=seed, k=len(idx), val_acc=accuracy_score(yv, p > 0.5),
                             val_auc=roc_auc_score(yv, p), oof_auc=np.nan, sec=time.time() - t1, rank_sec=t_rank))
            preds[(name, imp, model, hj, seed)] = (p.astype(np.float32), np.full(len(tr), np.nan, np.float32))
    return rows, preds, {(imp, seed): chosen}


def main():
    csv, out, imp, mode = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    seeds = [int(s) for s in sys.argv[6].split(',')] if len(sys.argv) > 6 else list(range(5))
    os.makedirs(out, exist_ok=True)
    t = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, imp, s, mode) for s in seeds)
    rows = [r for rr, _, _ in res for r in rr]
    preds = {k: v for _, pp, _ in res for k, v in pp.items()}
    chosen = {k: v for _, _, cc in res for k, v in cc.items()}
    tag = f'{mode}_{imp}' + ('' if len(seeds) == 5 else '_smoke')
    pd.DataFrame(rows).to_csv(os.path.join(out, f's14_{tag}.csv'), index=False)
    with open(os.path.join(out, f's14_{tag}_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    with open(os.path.join(out, f's14_{tag}_columns.json'), 'w') as fh:
        json.dump({f'{i}|{s}': c for (i, s), c in chosen.items()}, fh)
    d = pd.DataFrame(rows)
    print('rows', len(rows), 'sec %.0f' % (time.time() - t))
    print(d.groupby('feat').val_auc.mean().round(3).to_string())


if __name__ == '__main__':
    main()
