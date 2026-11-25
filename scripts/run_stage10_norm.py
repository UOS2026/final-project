"""Stage 10 (validation only, inductive): normative-model deviation features and QC-note keyword flags.

Normative modelling (Marquand et al., Biol. Psychiatry 2016; used for autism on ABIDE by Bethlehem et al.,
Nat. Commun. 2020) describes each measure in *typical* subjects as a function of covariates and scores every
subject by how far they deviate from that norm. Here, for each IQ / handedness / BMI / image-quality numeric:

    norm:  ridge regression  measure ~ age + age^2 + sex + site  fit on the training **controls (TC)** only
    z:     (value - norm prediction) / residual sd of the controls

Training rows get out-of-fold z-scores (norms from the TC rows of the other 4 folds), so a control's own value
never shapes its own norm; validation rows use norms fit on all training controls. Test rows are never used.
z is clipped to [-5, 5] and mapped to [0, 1] like the other features. Trees could in principle learn
age x site x sex x value interactions themselves, but not from 222 subjects; the norms pool that information.

QC-note flags: the free-text QC notes in df_raw (rater 1-3) are not among the notebook's features. They describe
image quality ("headmotion", "noise", "dorsal cropped", "skull-striping fail", "no func images", ...). Flags:
note present per rater column, plus keyword flags over all notes. Per subject, no fitting.

Variants appended to F3: base, norm, notes, norm+notes. Models: the stage-3 CPU grid (run_val_improve.CPU_MODELS).
Usage: python -I run_stage10_norm.py <abide.csv> <out_dir> <imputer> [n_jobs]
Writes <out_dir>/s10n_<imputer>.csv and _preds.pkl with keys (feat, imp, model, hp_json, seed).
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

VARIANTS = ('base', 'norm', 'notes', 'norm+notes')
BASE_FEAT = 'F3 clean+ind+derived'
NOTE_COLS = ['qc_notes_rater_1', 'qc_anat_notes_rater_2', 'qc_func_notes_rater_2', 'qc_anat_notes_rater_3',
             'qc_func_notes_rater_3']
KEYWORDS = {'motion': ('motion',), 'noise': ('noise',), 'crop': ('crop',), 'skull': ('skull',),
            'stripe': ('stripe',), 'missing_img': ('no func', 'no anat', 'no t1', 'no t2'), 'half_head': ('half head',)}


def _kfold(tr, y, seed, k=5):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(tr, y[tr]))


def norm_columns(df):
    cols = ['FIQ', 'VIQ', 'PIQ', 'HANDEDNESS_SCORES', 'BMI'] + [c for c in df.columns if c.startswith(('anat_', 'func_'))]
    vals = df[cols].apply(pd.to_numeric, errors='coerce')
    vals['VIQ_minus_PIQ'] = vals['VIQ'] - vals['PIQ']
    return vals


def covariates(df, tr):
    age = pd.to_numeric(df['AGE_AT_SCAN'], errors='coerce')
    age = age.fillna(age.iloc[tr].median())
    a = ((age - age.iloc[tr].mean()) / age.iloc[tr].std()).to_numpy()
    sex = (pd.to_numeric(df['SEX'], errors='coerce') == 1).astype(float).to_numpy()
    site = pd.get_dummies(df['SITE_ID'].astype(str), dtype=float).to_numpy()
    return np.column_stack([a, a ** 2, sex, site])


def normative_z(df, y, tr, seed, alpha=1.0, min_n=10):
    from sklearn.linear_model import Ridge
    V = norm_columns(df)
    C = covariates(df, tr)
    Z = np.full(V.shape, np.nan)

    def fit_score(fit_rows, rows):
        for j, c in enumerate(V.columns):
            v = V[c].to_numpy()
            f = fit_rows[~np.isnan(v[fit_rows])]
            if len(f) < min_n:
                continue
            m = Ridge(alpha=alpha).fit(C[f], v[f])
            sd = np.std(v[f] - m.predict(C[f]), ddof=1)
            if not sd > 0:
                continue
            Z[rows, j] = (v[rows] - m.predict(C[rows])) / sd
    others = np.setdiff1d(np.arange(len(df)), tr)
    fit_score(tr[y[tr] == 0], others)
    for a, b in _kfold(tr, y, seed):
        fa = tr[a]
        fit_score(fa[y[fa] == 0], tr[b])
    Z = (np.clip(Z, -5, 5) + 5) / 10  # NaN stays NaN (missing measure)
    return pd.DataFrame(Z, columns=[f'NORMZ_{c}' for c in V.columns], index=df.index)


def qc_note_flags(df):
    out = {}
    texts = []
    for c in NOTE_COLS:
        s = df[c].astype('string').str.strip().str.lower()
        s = s.mask(s.isin(['', '-9999', 'nan']))
        out[f'NOTE_{c}'] = s.notna().astype(float)
        texts.append(s.fillna(''))
    allt = texts[0]
    for t in texts[1:]:
        allt = allt + ' | ' + t
    for k, kws in KEYWORDS.items():
        out[f'NOTEKW_{k}'] = allt.apply(lambda s: float(any(w in s for w in kws)))
    return pd.DataFrame(out, index=df.index)


def task(csv, imp, seed, variants=VARIANTS, models=None):
    sys.path.insert(0, LIB)
    import abide_lab as L
    import run_val_improve as R
    from sklearn.metrics import accuracy_score, roc_auc_score
    models = models or R.CPU_MODELS
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)  # test indices are never used
    X, y = R.features(L, df, BASE_FEAT, tr)
    nz = normative_z(df, y, tr, seed)
    nf = qc_note_flags(df)
    rows, preds = [], {}
    for var in variants:
        parts = [X] + ([nz] if 'norm' in var else []) + ([nf] if 'notes' in var else [])
        Xv = pd.concat(parts, axis=1)
        Xi = R.imputations(L, Xv, tr, imp, seed)[0]
        feat = f'F3+{var}'
        for model, hps in models.items():
            if imp == 'none' and model not in R.NATIVE_NAN:
                continue
            for hp in hps:
                p_va, oof = R.fit_with_oof(L, model, [Xi], y, tr, va, seed, hp)
                hj = json.dumps(hp)
                rows.append(dict(feat=feat, imp=imp, model=model, hp=hj, seed=seed, n_feat=Xi.shape[1],
                                 val_acc=accuracy_score(y[va], p_va > 0.5), val_auc=roc_auc_score(y[va], p_va),
                                 oof_auc=roc_auc_score(y[tr], oof)))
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
    pd.DataFrame(rows).to_csv(os.path.join(out, f's10n_{imp}.csv'), index=False)
    with open(os.path.join(out, f's10n_{imp}_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    print('rows', len(rows), 'sec %.0f' % (time.time() - t))
    print(pd.DataFrame(rows).groupby(['feat', 'model']).val_auc.mean().unstack().round(3).to_string())


if __name__ == '__main__':
    main()
