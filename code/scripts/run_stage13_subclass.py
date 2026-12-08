"""Stage 13 (validation only, inductive): subclass training and label cleaning on the 222 training subjects.

Every model so far learns ASD vs TC as two classes. Two ideas change only what the training rows' labels look like,
never the features and never the validation rows:

1. Subclass training ("hidden stratification"; Sohoni et al., NeurIPS 2020, 'No subclass left behind').
   ASD is heterogeneous: autistic disorder subjects have lower IQ, Asperger subjects normal or high IQ. A binary
   model must put both on one side of one boundary. Here the training rows get K > 2 subclass labels, a
   multi-class model is fit, and P(ASD) = sum of the ASD subclass probabilities.
     dsm3     TC / autistic disorder (DSM-IV-TR 1, plus ASD rows with code 0 or missing) / Asperger + PDD-NOS (2, 3, 4)
     dsm4     TC / autistic / Asperger (2) / PDD-NOS (3, 4)
              DSM_IV_TR is a diagnostic refinement of the label. It is used ONLY as a training target, like the
              stage-8 privileged SRS target; it is never a feature and never read for validation rows.
     kmcore2  k-means with k = 2 inside each class on standardised age, FIQ, VIQ, PIQ, VIQ-PIQ and mean FD
     kmcore3  the same with k = 3 inside each class
     kmiq2    k = 2 inside each class on standardised FIQ, VIQ, PIQ and VIQ-PIQ
              (k-means on all columns was dropped after the smoke test: it isolates 2-6 outlier subjects)
   'none2' is the same multi-class code path with the two original classes, to separate the effect of the
   multi-class machinery from the effect of the subclasses.
2. Label cleaning (confident learning; Northcutt et al., JAIR 2021). A teacher (RF + XGB + LR) gives 5-fold OOF
   P(ASD) on the training rows. Rows whose own label looks least likely are dropped before the students are fit.
     clean10 / clean20   drop the 10 % / 20 % of training rows with the lowest OOF probability of their own label
     cl                  confident-learning rule: drop a row when the OOF probability of the other class is at
                         least that class's mean self-confidence and above the probability of its own label

Students: CatBoost, RF, ET, XGB, LGBM and LR with the learning-curve hyper-parameters (as in stage 11). Boosters
early-stop on the validation rows with the **binary** log-loss of P(ASD), whatever the number of training classes,
so the stopping rule is the same as stage 3. 'none' is the standard binary fit (stage-11 code).

Usage: python -I run_stage13_subclass.py <abide.csv> <out_dir> <imputer> [n_jobs] [seeds, e.g. 0,1]
Writes <out_dir>/s13_<imputer>.csv and _preds.pkl with keys (feat, imp, model, hp_json, seed); feat 'F3|<variant>'.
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
CORE = {'core': ('AGE_AT_SCAN', 'FIQ', 'VIQ', 'PIQ', 'VIQ_minus_PIQ', 'func_mean_fd'),
        'iq': ('FIQ', 'VIQ', 'PIQ', 'VIQ_minus_PIQ')}
VARIANTS = ('none', 'none2', 'dsm3', 'dsm4', 'kmcore2', 'kmcore3', 'kmiq2', 'clean10', 'clean20', 'cl')
STUDENTS = {
    'cat': {'depth': 4, 'l2': 1.0, 'lr': 0.1},
    'rf': {'n': 1000, 'leaf': 3, 'mf': 'sqrt'},
    'et': {'n': 1000, 'leaf': 3, 'mf': 0.3},
    'xgb': {'depth': 2, 'mcw': 1},
    'lgbm': {'leaves': 4, 'mcs': 10},
    'lr': {'C': 0.01},
}


def _bin_ll(p, t):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))


class _CatBinLL:
    """CatBoost eval metric: binary log-loss of P(ASD) = sum of the ASD subclass probabilities."""

    def __init__(self, asd):
        self.asd = np.asarray(asd)

    def is_max_optimal(self):
        return False

    def get_final_error(self, error, weight):
        return error / (weight + 1e-38)

    def evaluate(self, approxes, target, weight):
        A = np.array([np.asarray(a, float) for a in approxes])
        A -= A.max(0)
        P = np.exp(A)
        P /= P.sum(0)
        p = np.clip(P[self.asd].sum(0), 1e-7, 1 - 1e-7)
        t = np.isin(np.asarray(target).astype(int), self.asd).astype(float)
        w = np.ones(len(t)) if weight is None else np.asarray(weight, float)
        return float(-(w * (t * np.log(p) + (1 - t) * np.log(1 - p))).sum()), float(w.sum())


def _expose(fn, est, sc, asd):
    """Attach the fitted estimator, scaler and ASD class ids to the predict function (save_models_stage3plus.py)."""
    fn.est, fn.sc, fn.asd = est, sc, list(asd)
    return fn


def fit_multi(model, Xtr, ztr, asd, Xva, yva, seed, hp):
    """Multi-class fit on subclass labels ztr (0..K-1); returns Z -> P(ASD). asd = the ASD subclass ids.
    Validation rows are given as class asd[0] (ASD) or the first TC class (TC); boosters stop on binary log-loss."""
    K = int(ztr.max()) + 1
    asd = np.asarray(asd)
    tc0 = min(set(range(K)) - set(asd.tolist()))
    zva = np.where(yva == 1, asd[0], tc0)
    pick = lambda P: P[:, asd].sum(1)
    if model in ('rf', 'et'):
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
        cls = RandomForestClassifier if model == 'rf' else ExtraTreesClassifier
        m = cls(n_estimators=hp['n'], min_samples_leaf=hp['leaf'], max_features=hp['mf'], random_state=seed,
                n_jobs=1).fit(Xtr, ztr)
        return _expose(lambda Z: m.predict_proba(Z)[:, np.isin(m.classes_, asd)].sum(1), m, None, asd)
    if model == 'lr':
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(C=hp['C'], max_iter=5000).fit(sc.transform(Xtr), ztr)
        return _expose(lambda Z: m.predict_proba(sc.transform(Z))[:, np.isin(m.classes_, asd)].sum(1), m, sc, asd)
    if model == 'xgb':
        from xgboost import XGBClassifier

        def metric(y_true, y_pred, sample_weight=None):
            P = np.asarray(y_pred)
            p = P[:, asd].sum(1) if P.ndim == 2 else P
            return _bin_ll(p, np.isin(np.asarray(y_true).astype(int), asd).astype(float))

        m = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=hp['depth'], subsample=0.8,
                          colsample_bytree=0.6, min_child_weight=hp['mcw'], reg_lambda=1.0, objective='multi:softprob',
                          num_class=K, eval_metric=metric, disable_default_eval_metric=True,
                          early_stopping_rounds=100, random_state=seed, n_jobs=1, tree_method='hist')
        m.fit(Xtr, ztr, eval_set=[(Xva, zva)], verbose=False)
        return _expose(lambda Z: pick(m.predict_proba(Z)), m, None, asd)
    if model == 'lgbm':
        from lightgbm import LGBMClassifier, early_stopping

        def metric(y_true, y_pred):
            P = np.asarray(y_pred)
            p = P[:, asd].sum(1) if P.ndim == 2 else P
            return 'binll', _bin_ll(p, np.isin(np.asarray(y_true).astype(int), asd).astype(float)), False

        m = LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=hp['leaves'], min_child_samples=hp['mcs'],
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, random_state=seed,
                           objective='multiclass', num_class=K, metric='None', n_jobs=1, verbose=-1)
        m.fit(Xtr, ztr, eval_set=[(Xva, zva)], eval_metric=metric, callbacks=[early_stopping(100, verbose=False)])
        return _expose(lambda Z: pick(m.predict_proba(Z)), m, None, asd)
    if model == 'cat':
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=2000, learning_rate=hp['lr'], depth=hp['depth'], l2_leaf_reg=hp['l2'],
                               loss_function='MultiClass', eval_metric=_CatBinLL(asd), random_seed=seed, verbose=0,
                               thread_count=1, allow_writing_files=False, early_stopping_rounds=100)
        m.fit(Xtr, ztr, eval_set=(Xva, zva))
        return _expose(lambda Z: pick(m.predict_proba(Z)), m, None, asd)
    raise ValueError(model)


# ----------------------------------------------------------------------------- subclass labels (training rows only)
def dsm_labels(dsm, y, four):
    """TC -> 0; ASD: autistic (1, or 0 / missing) -> 1; Asperger -> 2; PDD-NOS (3, 4) -> 2 (dsm3) or 3 (dsm4)."""
    z = np.zeros(len(y), int)
    z[y == 1] = 1
    z[(y == 1) & (dsm == 2)] = 2
    z[(y == 1) & np.isin(dsm, (3, 4))] = 3 if four else 2
    asd = [1, 2, 3] if four else [1, 2]
    return z, asd


def km_labels(Xr, y, cols, k, which, seed):
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    idx = [cols.index(c) for c in CORE[which] if c in cols]
    S = StandardScaler().fit_transform(Xr[:, idx])
    z = np.zeros(len(y), int)
    for c in (0, 1):
        r = np.flatnonzero(y == c)
        z[r] = c * k + KMeans(k, n_init=10, random_state=seed).fit_predict(S[r])
    return z, list(range(k, 2 * k))


def oof_teacher(Xr, yr, Xva, yva, seed):
    from sklearn.model_selection import StratifiedKFold
    from run_stage11_synth import fit_student
    oof = np.zeros(len(yr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xr, yr):
        fs = [fit_student(m, Xr[a], yr[a], np.ones(len(a)), Xva, yva, seed, STUDENTS[m]) for m in ('rf', 'xgb', 'lr')]
        oof[b] = np.mean([f(Xr[b]) for f in fs], 0)
    return oof


def clean_keep(oof, yr, rule):
    own = np.where(yr == 1, oof, 1 - oof)
    if rule.startswith('clean'):
        q = int(rule[5:]) / 100
        return own > np.quantile(own, q)
    t1, t0 = oof[yr == 1].mean(), (1 - oof[yr == 0]).mean()  # mean self-confidence per class
    flag = ((yr == 1) & (1 - oof >= t0) & (1 - oof > oof)) | ((yr == 0) & (oof >= t1) & (oof > 1 - oof))
    return ~flag


def task(csv, imp, seed, variants=VARIANTS, students=STUDENTS):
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
    dsm = df['DSM_IV_TR'].to_numpy(float)[tr]  # training rows only; a target, never a feature
    oof = oof_teacher(Xr, yr, Xv, yv, seed) if any(v.startswith(('clean', 'cl')) for v in variants) else None
    rows, preds = [], {}
    for v in variants:
        keep = np.ones(len(yr), bool)
        z, asd = yr.astype(int), [1]
        if v.startswith('dsm'):
            z, asd = dsm_labels(dsm, yr, v == 'dsm4')
        elif v.startswith('km'):
            z, asd = km_labels(Xr, yr, cols, int(v[-1]), v[2:-1], seed)
        elif v.startswith(('clean', 'cl')):
            keep = clean_keep(oof, yr, v)
        counts = np.bincount(z[keep]).tolist()
        for model, hp in students.items():
            t0 = time.time()
            if v in ('none',) or v.startswith(('clean', 'cl')):
                f = fit_student(model, Xr[keep], yr[keep], np.ones(keep.sum()), Xv, yv, seed, hp)
            else:
                f = fit_multi(model, Xr[keep], z[keep], asd, Xv, yv, seed, hp)
            p = f(Xv)
            hj = json.dumps(hp)
            rows.append(dict(feat=f'F3|{v}', imp=imp, model=model, hp=hj, seed=seed, n_train=int(keep.sum()),
                             classes=json.dumps(counts), val_acc=accuracy_score(yv, p > 0.5),
                             val_auc=roc_auc_score(yv, p), oof_auc=np.nan, sec=time.time() - t0))
            preds[(f'F3|{v}', imp, model, hj, seed)] = (p.astype(np.float32), np.full(len(tr), np.nan, np.float32))
    return rows, preds


def main():
    csv, out, imp = sys.argv[1], sys.argv[2], sys.argv[3]
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    seeds = [int(s) for s in sys.argv[5].split(',')] if len(sys.argv) > 5 else list(range(5))
    os.makedirs(out, exist_ok=True)
    t = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, imp, s) for s in seeds)
    rows = [r for rr, _ in res for r in rr]
    preds = {k: v for _, pp in res for k, v in pp.items()}
    tag = '' if len(seeds) == 5 else '_smoke'
    pd.DataFrame(rows).to_csv(os.path.join(out, f's13_{imp}{tag}.csv'), index=False)
    with open(os.path.join(out, f's13_{imp}{tag}_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    d = pd.DataFrame(rows)
    print('rows', len(rows), 'sec %.0f' % (time.time() - t))
    print(d.groupby('feat').val_auc.mean().round(3).to_string())
    print(d.groupby(['feat', 'seed']).classes.first().to_string())


if __name__ == '__main__':
    main()
