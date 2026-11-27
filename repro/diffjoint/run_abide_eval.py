"""Part 2, CPU side: classify ASD vs control on the F3 features with each missing-value treatment; validation only.

Treatments (all fit on the 222 training rows of each random_split seed; validation rows only transformed/scored):
  miceclip, missforest      abide_lab imputers (fit on training rows, applied to training + validation rows)
  diff                      stage-6 CSDI-style diffusion imputer (from run_abide_gpu.py)
  diffjoint                 Diff-Joint: imputable cells filled, MM cells NaN (boosting) or sentinel -1 + MM flags (RF/ET)
  dj_impute_all             Diff-Joint values in every missing cell (its MM decision ignored) - ablation
  none                      every missing cell NaN (boosting) or sentinel -1 (RF/ET); F3 already has MISS_ flags
Models: xgb / lgbm / hgb (native NaN), rf / et; stage-3 grids. XGB / LGBM use the validation rows as the
early-stopping set, as everywhere in this project. Test rows are never imputed, predicted or scored.

Usage: python -I run_abide_eval.py <abide.csv> <npz_dir> <out_dir> [n_jobs]
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ttest_rel
from sklearn.metrics import accuracy_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'scripts'))
import abide_dj as A  # noqa: E402
import abide_lab as L  # noqa: E402

MODELS = {
    'xgb': [{'depth': d, 'mcw': m} for d in (2, 3) for m in (1, 5)],
    'lgbm': [{'leaves': lv, 'mcs': c} for lv in (4, 8) for c in (10, 20)],
    'hgb': [{'lr': 0.05, 'iters': it, 'depth': d} for it in (100, 200) for d in (2, 3)],
    'rf': [{'leaf': lf, 'mf': mf} for lf in (1, 3, 5) for mf in ('sqrt', 0.3)],
    'et': [{'leaf': lf, 'mf': mf} for lf in (1, 3) for mf in ('sqrt', 0.3)],
}
NATIVE = ('xgb', 'lgbm', 'hgb')
IMPS = ('miceclip', 'missforest', 'diff', 'diffjoint', 'dj_impute_all', 'none')
BASE_AUC = np.array([.667, .644, .633, .654, .593])  # notebook baseline (zero fill + MLP), val AUROC per seed
SENTINEL = -1.0


def inputs(df, X3, seed, npz_dir):
    tr, va, _ = L.random_split(len(df), seed)
    rows = np.r_[tr, va]
    Xa = X3.to_numpy(float)
    d = np.load(f'{npz_dir}/abide_s{seed}.npz', allow_pickle=False)
    assert np.array_equal(d['tr'], tr) and np.array_equal(d['va'], va)
    R, names, types, levels = A.raw_table(df)
    cand = d['cand']
    out = {}
    for imp in ('miceclip', 'missforest'):
        out[imp] = L.apply_imputer(L.fit_imputer(Xa[tr], imp), Xa[rows], imp), None
    out['diff'] = d['Zdiff'], None
    out['diffjoint'] = d['Zdj'], d['C'][:, cand].astype(float)  # MM flags per candidate column
    Zall, _ = A.write_back(df, X3, rows, d['V'], np.zeros(d['C'].shape, bool), names, types, levels)
    out['dj_impute_all'] = Zall, None
    out['none'] = Xa[rows], None
    return tr, va, out


def fit_one(model, hp, Z, flags, y, ntr, seed):
    if model not in NATIVE:
        Z = np.where(np.isnan(Z), SENTINEL, Z)
        if flags is not None:
            Z = np.column_stack([Z, flags])
    f = L.fit_model(model, Z[:ntr], y[:ntr], Z[ntr:], y[ntr:], seed, hp)
    return f(Z[ntr:])


def main():
    csv, npz_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else -1
    os.makedirs(out, exist_ok=True)
    df = L.load_raw(csv)
    X3, y_all = A.f3_matrix(df)
    jobs, meta = [], []
    yv = {}
    for seed in range(5):
        tr, va, inp = inputs(df, X3, seed, npz_dir)
        y = y_all[np.r_[tr, va]]
        yv[seed] = y[len(tr):]
        for imp in IMPS:
            Z, flags = inp[imp]
            assert imp in ('diffjoint', 'none') or not np.isnan(Z).any(), imp
            for model, hps in MODELS.items():
                for hp in hps:
                    jobs.append(delayed(fit_one)(model, hp, Z, flags, y, len(tr), seed))
                    meta.append(dict(seed=seed, imp=imp, model=model, hp=json.dumps(hp)))
        print('seed', seed, 'inputs ready', flush=True)
    t = time.time()
    P = Parallel(n_jobs=n_jobs, verbose=2)(jobs)
    print(f'{len(jobs)} fits in {time.time() - t:.0f}s', flush=True)
    rows = []
    for m, p in zip(meta, P):
        yy = yv[m['seed']]
        rows.append(dict(m, val_auc=roc_auc_score(yy, p), val_acc=accuracy_score(yy, p >= .5)))
    res = pd.DataFrame(rows)
    res.to_csv(f'{out}/abide_val_configs.csv', index=False)
    preds = {(m['seed'], m['imp'], m['model'], m['hp']): p for m, p in zip(meta, P)}
    pd.to_pickle(preds, f'{out}/abide_val_preds.pkl')

    # ensembles: mean P(ASD) over the configurations of a group, per seed
    groups = {'all 22 configs': list(MODELS), 'native-NaN boosting (xgb+lgbm+hgb)': list(NATIVE),
              'rf+et': ['rf', 'et']}
    groups.update({m: [m] for m in MODELS})
    summ = []
    for g, fams in groups.items():
        per = {}
        for imp in IMPS:
            aucs, accs = [], []
            for seed in range(5):
                ps = [p for (s, i, mo, _), p in preds.items() if s == seed and i == imp and mo in fams]
                pe = np.mean(ps, 0)
                aucs.append(roc_auc_score(yv[seed], pe))
                accs.append(accuracy_score(yv[seed], pe >= .5))
            per[imp] = (np.array(aucs), np.array(accs))
        for imp in IMPS:
            a, c = per[imp]
            p = ttest_rel(a, per['miceclip'][0]).pvalue if imp != 'miceclip' else np.nan
            msc = res[(res.imp == imp) & res.model.isin(fams)].groupby('seed').val_auc.mean()
            summ.append(dict(group=g, imp=imp, auc_mean=a.mean(), auc_sd=a.std(ddof=1), acc_mean=c.mean(),
                             acc_sd=c.std(ddof=1), seeds_up=int((a > BASE_AUC).sum()),
                             d_vs_miceclip=a.mean() - per['miceclip'][0].mean(), p_vs_miceclip=p,
                             mean_single_auc=msc.mean(), per_seed_auc=' / '.join(f'{v:.3f}' for v in a)))
    S = pd.DataFrame(summ)
    S.to_csv(f'{out}/abide_val_summary.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 20, 'display.max_rows', 200):
        print(S.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
