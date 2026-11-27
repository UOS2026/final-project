"""Stage 3 validation-only study: stronger imputers / models, with out-of-fold (OOF) train predictions
so that thresholds, calibration and ensembles can be fit without looking at validation labels.

Inductive only (decided 2026-11-24): every imputer and the per-site z-score (F4i) are fit on the
training split of each seed; validation/test subjects are only transformed. Test indices are never
scored here.

Usage:
  python -I run_val_improve.py <abide.csv> <out_dir> <group> [n_jobs]
    group = cpu:<imputer>   one imputer, all features x seeds, all CPU models
            gpu             TabPFN on the GPU (imputers none / miceclip / missforest)
            gpu_icl         TabICL v2 on the GPU (same imputers)
            cpu9:<imputer>  SVM / GP / kNN / LDA / TabM-style MLP (CPU9_MODELS)
            hgnn:<imputer>  inductive hypergraph network after HGNN (HGNN_MODELS)
            ptk:<imputer>   RealMLP / TabM / FT-Transformer / RealTabR / MLP-PLR / xRFM from pytabkit (PTK_MODELS)
    ABIDE_LEAKFREE=1 in the environment: leak-free inputs (scripts/leakfree.py, results/leakage_note.md)
            smoke           tiny local check (seed 0, one feature, rf + lgbm)
            smoke_srv       tiny server check (seed 0, CatBoost + TabPFN)
            lc:<imputer>    learning curve (25/50/75/100 % of the training split)
            lcm:<imputer>   ABIDE II simulation: 25/50 % core + the rest without QC / WISC columns (task_lcm)
            aug:<imputer>   augmentation of the training split: none / SMOTE / TabDDPM-style diffusion (task_aug)
    imputer 'diff' = CSDI-style diffusion imputer (diffusion_tab.py), e.g. cpu:diff
Writes <out_dir>/<tag>.csv (one row per feature, imputer, model, hp, seed) and <tag>_preds.pkl
({key: (val_prob, oof_prob)} with key = (feat, imp, model, hp_json, seed)).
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

FEATURES = {
    'F1 clean':             dict(clean_cats=True, derived=False, indicators=False),
    'F3 clean+ind+derived': dict(clean_cats=True, derived=True, indicators=True),
    'F4i F3+site_norm(train)': dict(clean_cats=True, derived=True, indicators=True, site_norm=True),
}
QC_PREFIXES = ('anat_', 'func_', 'qc_')
CORE_PREFIXES = ('AGE_AT_SCAN', 'SEX', 'HANDEDNESS', 'FIQ', 'VIQ', 'PIQ', 'EYE_STATUS', 'SITE_ID')


def _strip_miss(c):
    return c[len('MISS_'):] if c.startswith('MISS_') else c


# Stage 3b column subsets of F3 (a column's MISS_ indicator follows the column):
#   noQC  drops the image-quality / head-motion measures (anat_*, func_*, qc_* ratings), a known confound
#   noSite drops the acquisition-site one-hot
#   core  keeps demographics + IQ (+ test types, eye status, site) only
SUBSETS = {
    'F3-noQC': lambda c: not _strip_miss(c).startswith(QC_PREFIXES),
    'F3-noSite': lambda c: not _strip_miss(c).startswith('SITE_ID'),
    'F3-core': lambda c: _strip_miss(c).startswith(CORE_PREFIXES),
}
N_MI = 5  # members of the multiple imputation ('mi5')
CPU_MODELS = {
    'rf':   [{'leaf': l, 'mf': mf} for l in (1, 3, 5) for mf in ('sqrt', 0.3)],
    'et':   [{'leaf': l, 'mf': mf} for l in (1, 3) for mf in ('sqrt', 0.3)],
    'xgb':  [{'depth': d, 'mcw': m} for d in (2, 3) for m in (1, 5)],
    'lgbm': [{'leaves': lv, 'mcs': c} for lv in (4, 8) for c in (10, 20)],
    'cat':  [{'depth': d} for d in (3, 4, 6)],
    'mlp':  [{}, {'alpha': 1e-2}, {'hidden': (128,), 'alpha': 1e-1}],
    'lr':   [{'C': c} for c in (0.01, 0.03, 0.1)],
}
# Stage 3c: wider grids around the stage-3 family winners (selection later by OOF AUROC, not validation)
CPU_MODELS_3C = {
    'cat':  [{'depth': d, 'l2': l2, 'lr': lr} for d in (4, 6, 8) for l2 in (1.0, 3.0, 10.0) for lr in (0.03, 0.1)],
    'rf':   [{'n': 1000, 'leaf': l, 'mf': mf} for l in (1, 2, 3, 5, 8) for mf in ('sqrt', 0.1, 0.2, 0.3, 0.5)],
    'et':   [{'n': 1000, 'leaf': l, 'mf': mf} for l in (1, 2, 3, 5) for mf in ('sqrt', 0.3, 0.5)],
    'xgb':  [{'depth': d, 'mcw': m, 'col': c} for d in (1, 2, 3, 4) for m in (1, 5, 10) for c in (0.3, 0.6)],
    'lgbm': [{'leaves': lv, 'mcs': c} for lv in (2, 4, 8, 16) for c in (5, 10, 20, 40)],
    'mlp':  [{'hidden': h, 'alpha': a} for h in ((32,), (64,), (128,), (64, 32)) for a in (1e-3, 1e-2, 1e-1)],
    'lr':   [{'C': c} for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)]
            + [{'C': c, 'penalty': 'l1'} for c in (0.03, 0.1, 0.3)],
}
NATIVE_NAN = ('xgb', 'lgbm', 'cat')
GPU_MODELS = {'tabpfn': [{'n': 8}, {'n': 32}]}
ICL_MODELS = {'tabicl': [{'n': 8}, {'n': 32}]}  # stage 9: TabICL v2 (group 'gpu_icl')
CPU9_MODELS = {  # stage 9b: model families not tried before (group 'cpu9:<imputer>')
    'svm': [{'C': c} for c in (0.3, 1.0, 3.0)],
    'gpc': [{}],
    'knn': [{'k': k} for k in (15, 31)],
    'lda': [{}],
    'tabm': [{'hidden': h, 'dropout': dr} for h in (128, 256) for dr in (0.1, 0.3)],
}
HGNN_MODELS = {  # inductive hypergraph network (group 'hgnn:<imputer>'; scripts/hgnn_lite.py)
    'hgnn': [{'edges': e, 'k': k, 'hidden': h} for e in ('knn', 'knn+bin') for k in (5, 10) for h in (32, 64)],
}
PTK_MODELS = {m: [{}] for m in ('realmlp', 'tabm_d', 'ftt', 'realtabr', 'mlpplr', 'xrfm')}  # group 'ptk:<imputer>'
GPU_IMPUTERS = ['none', 'miceclip', 'missforest']


def features(L, df, feat, tr):
    import leakfree as LF
    if LF.enabled():  # ABIDE_LEAKFREE=1: remove measurement-process leakage (rule fit on the training rows)
        X, y = _features(L, LF.leakfree_df(df, tr), feat, tr)
        return X[LF.leakfree_cols(X.columns)], y
    return _features(L, df, feat, tr)


def _features(L, df, feat, tr):
    if feat in SUBSETS:
        X, y = L.preprocess_v2(df, **FEATURES['F3 clean+ind+derived'])
        return X[[c for c in X.columns if SUBSETS[feat](c)]], y
    kw = dict(FEATURES[feat])
    if kw.get('site_norm'):
        kw['site_rows'] = tr  # inductive: site statistics from the training split only
    return L.preprocess_v2(df, **kw)


def imputations(L, X, tr, imp, seed=0):
    if imp == 'mi5':
        return [L.impute(X, tr, f'micepost{k}', 'train') for k in range(N_MI)]
    if imp == 'grape':  # stage 4b: inductive GRAPE imputer (label-free, fit on training subjects' cells)
        from grape_inductive import grape_impute
        return [grape_impute(X.to_numpy(float), tr, seed)]
    if imp == 'diff':  # stage 6: CSDI-style diffusion imputer (label-free, fit on the training rows)
        from diffusion_tab import diff_impute
        return [diff_impute(X.to_numpy(float), tr, seed)]
    return [L.impute(X, tr, imp, 'train')]


def fit_with_oof(L, model, Xs, y, tr, va, seed, hp, k=5):
    """Val probabilities from the model fit on the whole training split, plus 5-fold OOF probabilities on
    the training rows (the same validation rows serve only as the early-stopping set, as in the baseline)."""
    from sklearn.model_selection import StratifiedKFold
    p_va, oof = np.zeros(len(va)), np.zeros(len(tr))
    folds = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(tr, y[tr]))
    for X in Xs:  # multiple imputation: average over the imputed copies
        f = L.fit_model(model, X[tr], y[tr], X[va], y[va], seed, hp)
        p_va += f(X[va]) / len(Xs)
        for a, b in folds:
            g = L.fit_model(model, X[tr[a]], y[tr[a]], X[va], y[va], seed, hp)
            oof[b] += g(X[tr[b]]) / len(Xs)
    return p_va, oof


# Learning curve: a few strong stage-3 configurations refit on a stratified fraction of the training split
LC_MODELS = {
    'cat': [{'depth': 4, 'l2': 1.0, 'lr': 0.1}, {'depth': 6}],
    'rf': [{'n': 1000, 'leaf': 3, 'mf': 'sqrt'}],
    'et': [{'n': 1000, 'leaf': 3, 'mf': 0.3}],
    'xgb': [{'depth': 2, 'mcw': 1}],
    'lgbm': [{'leaves': 4, 'mcs': 10}],
    'mlp': [{}],
    'lr': [{'C': 0.01}],
}
LC_FRACS = (0.25, 0.5, 0.75, 1.0)
LC_REPS = 3  # subsample draws per seed and fraction (1 for the full split)


def task_lc(csv, feat, imp, seed, frac, rep):
    """Learning-curve point: train rows = a stratified `frac` subsample (draw `rep`) of the seed's training
    split; imputer and models fit on those rows only; scored on the full validation split."""
    sys.path.insert(0, LIB)
    import abide_lab as L
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    df = L.load_raw(csv)
    tr_full, va, _ = L.random_split(len(df), seed)
    X, y = features(L, df, feat, tr_full)
    tr = tr_full if frac >= 1.0 else train_test_split(
        tr_full, train_size=frac, stratify=y[tr_full], random_state=1000 * seed + rep)[0]
    tr = np.sort(tr)
    if FEATURES.get(feat, {}).get('site_norm'):
        X, y = features(L, df, feat, tr)  # site statistics from the subsample only
    Xs = imputations(L, X, tr, imp, seed)
    rows, preds = [], {}
    for model, hps in LC_MODELS.items():
        if imp == 'none' and model not in NATIVE_NAN:
            continue
        for hp in hps:
            p_va, oof = fit_with_oof(L, model, Xs, y, tr, va, seed, hp)
            hj = json.dumps(hp)
            rows.append(dict(feat=feat, imp=imp, model=model, hp=hj, seed=seed, frac=frac, rep=rep, n_train=len(tr),
                             val_acc=accuracy_score(y[va], p_va > 0.5), val_auc=roc_auc_score(y[va], p_va),
                             oof_auc=roc_auc_score(y[tr], oof)))
            preds[(feat, imp, model, hj, seed, frac, rep)] = (p_va.astype(np.float32), oof.astype(np.float32))
    return rows, preds


# Stage 5 pre-check for ABIDE II (validation only): ABIDE II's phenotypic file has no QAP quality measures
# (anat_*, func_*), no qc_* ratings and no WISC-IV subscales, and comes from other site labels. Simulate adding
# such subjects: keep a stratified `frac` core of the training split as is (the same draws as the learning
# curve) and add the rest of the training split with those columns blanked ('qc'), plus a relabelled site
# ('qcsite'). Validation subjects are never altered.
LCM_FRACS = (0.25, 0.5)
LCM_MASKS = ('qc', 'qcsite')
ABIDE2_MISSING = ('anat_', 'func_', 'qc_', 'WISC_IV_')


def task_lcm(csv, feat, imp, seed, frac, rep, mask):
    sys.path.insert(0, LIB)
    import abide_lab as L
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)
    y0 = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    core = train_test_split(tr, train_size=frac, stratify=y0[tr], random_state=1000 * seed + rep)[0]
    added = np.setdiff1d(tr, core)
    df = df.copy()
    cols = [c for c in df.columns if c.startswith(ABIDE2_MISSING)]
    df.loc[added, cols] = np.nan
    if mask == 'qcsite':
        df['SITE_ID'] = df['SITE_ID'].astype(object)
        df.loc[added, 'SITE_ID'] = 'II_' + df.loc[added, 'SITE_ID'].astype(str)
    X, y = features(L, df, feat, tr)
    Xs = imputations(L, X, tr, imp, seed)
    rows, preds = [], {}
    for model, hps in LC_MODELS.items():
        if imp == 'none' and model not in NATIVE_NAN:
            continue
        for hp in hps:
            p_va, oof = fit_with_oof(L, model, Xs, y, tr, va, seed, hp)
            hj = json.dumps(hp)
            rows.append(dict(feat=feat, imp=imp, model=model, hp=hj, seed=seed, frac=frac, rep=rep, mask=mask,
                             n_core=len(core), n_train=len(tr), val_acc=accuracy_score(y[va], p_va > 0.5),
                             val_auc=roc_auc_score(y[va], p_va), oof_auc=roc_auc_score(y[tr], oof)))
            preds[(feat, imp, model, hj, seed, frac, rep, mask)] = (p_va.astype(np.float32), oof.astype(np.float32))
    return rows, preds


# Stage 6 (validation only): data augmentation of the training split. 'ddpm' = class-conditional TabDDPM-style
# diffusion with an MLP denoiser, 'smote' = classical SMOTE, 'none' = no augmentation (same configurations).
# The generator is fit on the imputed training rows of the seed only; synthetic rows join the training set of
# every model (validation rows stay the early-stopping set). No OOF predictions here (the generator would have
# to be refit inside every fold), so oof_auc is NaN.
AUG_METHODS = ('none', 'smote', 'ddpm')
AUG_RATIOS = (1.0, 2.0)  # synthetic rows per real training row


def task_aug(csv, feat, imp, seed, method):
    sys.path.insert(0, LIB)
    import abide_lab as L
    from sklearn.metrics import accuracy_score, roc_auc_score
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)
    X, y = features(L, df, feat, tr)
    cols = list(X.columns)
    Xi = imputations(L, X, tr, imp, seed)[0]
    rows, preds = [], {}
    t0 = time.time()
    if method == 'none':
        synth = {0.0: (np.zeros((0, Xi.shape[1])), np.zeros(0, int))}
    else:
        from diffusion_tab import TabDDPM, smote, snap
        n_max = int(max(AUG_RATIOS) * len(tr))
        if method == 'smote':
            Xs, ys = smote(Xi[tr], y[tr], n_max, seed)
        else:
            import torch
            torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
            Xs, ys = TabDDPM(seed=seed).fit(Xi[tr], y[tr]).sample(n_max, seed)
        _, cat_cols = L.column_lists(df)
        Xs = snap(Xs, cols, cat_cols)
        synth = {r: (Xs[:int(r * len(tr))], ys[:int(r * len(tr))]) for r in AUG_RATIOS}
    gen_sec = time.time() - t0
    for ratio, (Xs, ys) in synth.items():
        Xtr, ytr = np.vstack([Xi[tr], Xs]), np.r_[y[tr], ys]
        for model, hps in LC_MODELS.items():
            for hp in hps:
                f = L.fit_model(model, Xtr, ytr, Xi[va], y[va], seed, hp)
                p_va = f(Xi[va])
                hj = json.dumps(hp)
                rows.append(dict(feat=feat, imp=imp, model=model, hp=hj, seed=seed, method=method, ratio=ratio,
                                 n_syn=len(ys), syn_pos=float(np.mean(ys)) if len(ys) else np.nan,
                                 val_acc=accuracy_score(y[va], p_va > 0.5), val_auc=roc_auc_score(y[va], p_va),
                                 oof_auc=np.nan, gen_sec=gen_sec))
                preds[(feat, imp, model, hj, seed, method, ratio)] = (p_va.astype(np.float32),
                                                                       np.full(len(tr), np.nan, np.float32))
    return rows, preds


def task(csv, feat, imp, seed, models):
    sys.path.insert(0, LIB)
    import abide_lab as L
    from sklearn.metrics import accuracy_score, roc_auc_score
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)
    X, y = features(L, df, feat, tr)
    Xs = imputations(L, X, tr, imp, seed)
    rows, preds = [], {}
    for model, hps in models.items():
        if imp == 'none' and model not in NATIVE_NAN + ('tabpfn', 'tabicl'):
            continue
        for hp in hps:
            t = time.time()
            p_va, oof = fit_with_oof(L, model, Xs, y, tr, va, seed, hp)
            hj = json.dumps(hp)
            rows.append(dict(feat=feat, imp=imp, model=model, hp=hj, seed=seed, n_feat=X.shape[1],
                             val_acc=accuracy_score(y[va], p_va > 0.5), val_auc=roc_auc_score(y[va], p_va),
                             oof_auc=roc_auc_score(y[tr], oof), sec=time.time() - t))
            preds[(feat, imp, model, hj, seed)] = (p_va.astype(np.float32), oof.astype(np.float32))
    return rows, preds


def main():
    csv, out, group = sys.argv[1], sys.argv[2], sys.argv[3]
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    os.makedirs(out, exist_ok=True)
    if group.startswith('cpu:'):
        imp = group.split(':', 1)[1]
        jobs = [(f, imp, s, CPU_MODELS) for f in FEATURES for s in range(5)]
        tag = f'cpu_{imp}'
    elif group.startswith('cpu3c:'):  # stage 3c: wider grids, one imputer, F1/F3/F4i
        imp = group.split(':', 1)[1]
        jobs = [(f, imp, s, CPU_MODELS_3C) for f in FEATURES for s in range(5)]
        tag = f'cpu3c_{imp}'
    elif group.startswith('sub:'):  # stage 3b: F3 column subsets, one imputer
        imp = group.split(':', 1)[1]
        jobs = [(f, imp, s, CPU_MODELS) for f in SUBSETS for s in range(5)]
        tag = f'sub_{imp}'
    elif group == 'gpu':
        jobs = [(f, i, s, GPU_MODELS) for f in FEATURES for i in GPU_IMPUTERS for s in range(5)]
        tag = 'gpu_tabpfn'
    elif group.startswith('cpu9:'):
        imp = group.split(':', 1)[1]
        jobs = [(f, imp, s, CPU9_MODELS) for f in FEATURES for s in range(5)]
        tag = f'cpu9_{imp}'
    elif group.startswith('hgnn:'):
        imp = group.split(':', 1)[1]
        jobs = [(f, imp, s, HGNN_MODELS) for f in FEATURES for s in range(5)]
        tag = f'hgnn_{imp}'
    elif group.startswith('ptk:'):
        imp = group.split(':', 1)[1]
        jobs = [(f, imp, s, PTK_MODELS) for f in FEATURES for s in range(5)]
        tag = f'ptk_{imp}'
    elif group == 'gpu_icl':
        jobs = [(f, i, s, ICL_MODELS) for f in FEATURES for i in GPU_IMPUTERS for s in range(5)]
        tag = 'gpu_tabicl'
    elif group == 'smoke':
        small = {'rf': CPU_MODELS['rf'][:1], 'lgbm': CPU_MODELS['lgbm'][:1]}
        jobs = [('F4i F3+site_norm(train)', 'mi5', 0, small), ('F3 clean+ind+derived', 'missforest', 0, small)]
        tag = 'smoke'
    elif group == 'smoke_srv':  # server check of the packages that are not installed locally
        small = {'cat': CPU_MODELS['cat'][:1], 'tabpfn': GPU_MODELS['tabpfn'][:1]}
        jobs = [('F3 clean+ind+derived', 'none', 0, small), ('F4i F3+site_norm(train)', 'miceclip', 0, small)]
        tag = 'smoke_srv'
    elif not group.startswith(('lc:', 'lcm:', 'aug:')):  # handled below
        raise SystemExit(group)
    t = time.time()
    if group.startswith(('lc:', 'lcm:', 'aug:')):  # learning curve / ABIDE II simulation / augmentation; F3
        kind, imp = group.split(':', 1)
        if kind == 'aug':
            jobs = [('F3 clean+ind+derived', imp, s, m) for s in range(5) for m in AUG_METHODS]
            res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task_aug)(csv, *j) for j in jobs)
        elif kind == 'lc':
            jobs = [('F3 clean+ind+derived', imp, s, f, r) for s in range(5) for f in LC_FRACS
                    for r in range(1 if f >= 1.0 else LC_REPS)]
            res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task_lc)(csv, *j) for j in jobs)
        else:
            jobs = [('F3 clean+ind+derived', imp, s, f, r, m) for s in range(5) for f in LCM_FRACS
                    for r in range(LC_REPS) for m in LCM_MASKS]
            res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task_lcm)(csv, *j) for j in jobs)
        rows = [r for rr, _ in res for r in rr]
        preds = {k: v for _, pp in res for k, v in pp.items()}
        tag = f'{kind}_{imp}'
        pd.DataFrame(rows).to_csv(os.path.join(out, f'{tag}.csv'), index=False)
        with open(os.path.join(out, f'{tag}_preds.pkl'), 'wb') as fh:
            pickle.dump(preds, fh)
        if kind == 'aug':
            d = pd.DataFrame(rows).groupby(['model', 'method', 'ratio'])[['val_auc']].mean().unstack('model').round(3)
        else:
            keys = ['model', 'frac'] + (['mask'] if kind == 'lcm' else [])
            d = pd.DataFrame(rows).groupby(keys)[['val_auc']].mean().unstack('frac').round(3)
        print(tag, 'rows', len(rows), 'sec %.0f' % (time.time() - t))
        print(d.to_string())
        return
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, *j) for j in jobs)
    rows = [r for rr, _ in res for r in rr]
    preds = {k: v for _, pp in res for k, v in pp.items()}
    pd.DataFrame(rows).to_csv(os.path.join(out, f'{tag}.csv'), index=False)
    with open(os.path.join(out, f'{tag}_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    print(tag, 'rows', len(rows), 'sec %.0f' % (time.time() - t))
    d = pd.DataFrame(rows).groupby(['feat', 'imp', 'model', 'hp'])[['val_auc', 'val_acc', 'oof_auc']].mean()
    print(d.sort_values('val_auc', ascending=False).head(15).round(3).to_string())


if __name__ == '__main__':
    main()
