"""Stage 7 runner: graph diffusion imputers (graph_diffusion.py), validation only, inductive.

Usage:
  python -I run_gdiff.py <abide.csv> <out_dir> tune_fp
  python -I run_gdiff.py <abide.csv> <out_dir> tune_gd <part> <n_parts>
  python -I run_gdiff.py <abide.csv> <out_dir> eval <fp|gd> '<hp_json>' <tag> [n_jobs]

tune_*: label-free selection. For seeds 0-2 (F3), 10 % of the observed cells of the training rows are hidden,
the imputer is fit on the training rows, and the RMSE on the hidden cells is reported. This is the same protocol
and the same hidden cells as ubai/diff_tune.sbatch. No labels and no validation rows are used.
eval: seeds 0-4, F3; the imputed matrix feeds the learning-curve model configurations (run_val_improve.LC_MODELS,
the same 9 configurations as results/lc at frac 1.0). Writes <out_dir>/<tag>.csv and <tag>_preds.pkl,
{(feat, imp, model, hp_json, seed): (val_prob, oof_prob)}.
"""
import itertools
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

import abide_lab as L
import run_val_improve as R
from graph_diffusion import fp_impute, gdiff_impute

FEAT = 'F3 clean+ind+derived'
FP_GRID = [dict(k=k, norm=nm, iters=40, boost=b) for k in (5, 10, 20, 40) for nm in ('sym', 'rw') for b in (0.0, 1.0)]
GD_GRID = [dict(d=d, layers=l, steps=s) for d in (64, 128) for l in (2, 3) for s in (3000, 8000)]


def pheno_codes(df):
    """Parisot-style phenotypes for edge boosting: acquisition site and sex (never the label)."""
    return np.stack([pd.factorize(df['SITE_ID'].astype(str))[0], pd.factorize(df['SEX'].astype(str))[0]], 1)


def impute(method, X, tr, seed, hp, pheno):
    if method == 'fp':
        kw = dict(hp)
        return fp_impute(X, tr, pheno=pheno if kw.get('boost', 0) > 0 else None, **kw)
    return gdiff_impute(X, tr, seed, **hp)


def tune_setups(df):
    out = []
    for seed in range(3):
        tr, _, _ = L.random_split(len(df), seed)
        X, _ = R.features(L, df, FEAT, tr)
        Xa = X.to_numpy(float).copy()
        obs = np.argwhere(~np.isnan(Xa[tr]))
        rng = np.random.default_rng(seed)
        h = obs[rng.random(len(obs)) < 0.1]
        rows_h = tr[h[:, 0]]
        truth = Xa[rows_h, h[:, 1]].copy()
        Xa[rows_h, h[:, 1]] = np.nan
        out.append((seed, tr, Xa, rows_h, h[:, 1], truth))
    return out


def tune(csv, out, method, part=0, n_parts=1):
    df = L.load_raw(csv)
    pheno = pheno_codes(df)
    setups = tune_setups(df)
    grid = (FP_GRID if method == 'fp' else GD_GRID)[part::n_parts]
    rows = []
    if method == 'fp' and part == 0:
        for name in ('miceclip', 'missforest', 'knn'):
            e = [np.sqrt(np.mean((L.impute(Xa, tr, name)[rh, hc] - t) ** 2)) for _, tr, Xa, rh, hc, t in setups]
            rows.append(dict(method=name, hp='{}', rmse=np.mean(e), rmse_sd=np.std(e), sec=0))
            print(name, '%.4f' % np.mean(e), flush=True)
    for hp in grid:
        t0 = time.time()
        e = []
        for seed, tr, Xa, rh, hc, t in setups:
            kw = dict(hp)
            if method == 'gd':
                kw['rows'] = tr  # only the training rows hold hidden cells
            Z = impute(method, Xa, tr, seed, kw, pheno)
            e.append(np.sqrt(np.mean((Z[rh, hc] - t) ** 2)))
        rows.append(dict(method=method, hp=json.dumps(hp, sort_keys=True), rmse=np.mean(e), rmse_sd=np.std(e),
                         sec=time.time() - t0))
        print(method, json.dumps(hp), '%.4f' % np.mean(e), '%.0fs' % (time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, f'tune_{method}_p{part}.csv'), index=False)


def _fit_one(Xi, y, tr, va, seed, model, hp, imp_tag):
    from sklearn.metrics import accuracy_score, roc_auc_score
    p_va, oof = R.fit_with_oof(L, model, [Xi], y, tr, va, seed, hp)
    hj = json.dumps(hp)
    row = dict(feat=FEAT, imp=imp_tag, model=model, hp=hj, seed=seed, val_acc=accuracy_score(y[va], p_va > 0.5),
               val_auc=roc_auc_score(y[va], p_va), oof_auc=roc_auc_score(y[tr], oof))
    return row, {(FEAT, imp_tag, model, hj, seed): (p_va.astype(np.float32), oof.astype(np.float32))}


def evaluate(csv, out, method, hp, tag, n_jobs):
    from joblib import Parallel, delayed
    df = L.load_raw(csv)
    pheno = pheno_codes(df)
    imp_tag = f'{method}:{json.dumps(hp, sort_keys=True)}'
    jobs = []
    for seed in range(5):
        tr, va, _ = L.random_split(len(df), seed)  # test indices are never used
        X, y = R.features(L, df, FEAT, tr)
        t0 = time.time()
        Xi = impute(method, X.to_numpy(float), tr, seed, hp, pheno)
        print(f'seed {seed} imputed in {time.time() - t0:.0f}s', flush=True)
        for model, hps in R.LC_MODELS.items():
            for h in hps:
                jobs.append((Xi, y, tr, va, seed, model, h, imp_tag))
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_fit_one)(*j) for j in jobs)
    rows = [r for r, _ in res]
    preds = {k: v for _, p in res for k, v in p.items()}
    pd.DataFrame(rows).to_csv(os.path.join(out, f'{tag}.csv'), index=False)
    with open(os.path.join(out, f'{tag}_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    d = pd.DataFrame(rows).groupby(['model', 'hp']).val_auc.mean().round(3)
    print(d.to_string())


def main():
    csv, out, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    if mode == 'tune_fp':
        tune(csv, out, 'fp')
    elif mode == 'tune_gd':
        tune(csv, out, 'gd', int(sys.argv[4]), int(sys.argv[5]))
    elif mode == 'eval':
        evaluate(csv, out, sys.argv[4], json.loads(sys.argv[5]), sys.argv[6],
                 int(sys.argv[7]) if len(sys.argv) > 7 else 16)
    else:
        raise SystemExit(mode)


if __name__ == '__main__':
    main()
