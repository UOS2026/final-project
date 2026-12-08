"""Stage 15 (validation only, inductive): raw-table columns outside the notebook's feature lists.

df_raw has columns the notebook's preprocess() leaves out. The diagnostic instruments (ADOS, ADI-R, SRS, SCQ, AQ,
Vineland) and COMORBIDITY / MEDICATION_NAME are never used: they are measured because of, or only for, the
diagnosis. This stage measures two other groups:

  smp   SUB_IN_SMP and FILE_ID == 'no_filename' (inclusion in the curated preprocessed sample; QC-type flags)
  med   CURRENT_MED_STATUS as 'on medication' / 'off' / 'missing' indicators.
        WARNING, a sensitivity analysis only: in ABIDE, controls were mostly required to be medication-free, so
        'on medication' marks ASD almost by study design (134 of 136 medicated subjects are ASD). A gain here is a
        label proxy, not a phenotype signal. It must not become a headline number without a team / TA decision.

Students and settings are those of stage 11 / 13 (F3, MICE-clip or MissForest, 6 students, boosters early-stop on
the validation rows). Usage: python -I run_stage15_extra_cols.py <abide.csv> <out_dir> <imputer> [n_jobs]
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
STUDENTS = {
    'cat': {'depth': 4, 'l2': 1.0, 'lr': 0.1},
    'rf': {'n': 1000, 'leaf': 3, 'mf': 'sqrt'},
    'et': {'n': 1000, 'leaf': 3, 'mf': 0.3},
    'xgb': {'depth': 2, 'mcw': 1},
    'lgbm': {'leaves': 4, 'mcs': 10},
    'lr': {'C': 0.01},
}


def extra(df, which):
    cols = {}
    if 'smp' in which:
        cols['SUB_IN_SMP'] = pd.to_numeric(df['SUB_IN_SMP'], errors='coerce').fillna(0).to_numpy(float)
        cols['NO_FILE'] = (df['FILE_ID'] == 'no_filename').to_numpy(float)
    if 'med' in which:
        m = pd.to_numeric(df['CURRENT_MED_STATUS'], errors='coerce')  # '`' and -9999 -> NaN
        cols['MED_ON'] = (m == 1).to_numpy(float)
        cols['MED_OFF'] = (m == 0).to_numpy(float)
    return np.column_stack(list(cols.values())) if cols else np.zeros((len(df), 0))


def task(csv, imp, seed):
    sys.path.insert(0, LIB)
    import abide_lab as L
    import run_val_improve as R
    from run_stage11_synth import fit_student
    from sklearn.metrics import accuracy_score, roc_auc_score
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)  # test indices are never used
    X, y = R.features(L, df, BASE_FEAT, tr)
    Xi = R.imputations(L, X, tr, imp, seed)[0]
    rows, preds = [], {}
    for v in ('base', 'smp', 'med', 'smp+med'):
        E = extra(df, v)
        Z = np.hstack([Xi, E])
        for model, hp in STUDENTS.items():
            t0 = time.time()
            p = fit_student(model, Z[tr], y[tr], np.ones(len(tr)), Z[va], y[va], seed, hp)(Z[va])
            hj = json.dumps(hp)
            rows.append(dict(feat=f'F3+{v}', imp=imp, model=model, hp=hj, seed=seed, val_acc=accuracy_score(y[va], p > 0.5),
                             val_auc=roc_auc_score(y[va], p), oof_auc=np.nan, sec=time.time() - t0))
            preds[(f'F3+{v}', imp, model, hj, seed)] = (p.astype(np.float32), np.full(len(tr), np.nan, np.float32))
    return rows, preds


def main():
    csv, out, imp = sys.argv[1], sys.argv[2], sys.argv[3]
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    os.makedirs(out, exist_ok=True)
    t = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, imp, s) for s in range(5))
    rows = [r for rr, _ in res for r in rr]
    preds = {k: v for _, pp in res for k, v in pp.items()}
    pd.DataFrame(rows).to_csv(os.path.join(out, f's15_{imp}.csv'), index=False)
    with open(os.path.join(out, f's15_{imp}_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    print('rows', len(rows), 'sec %.0f' % (time.time() - t))
    print(pd.DataFrame(rows).groupby('feat').val_auc.mean().round(3).to_string())


if __name__ == '__main__':
    main()
