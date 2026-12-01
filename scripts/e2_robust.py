"""E2 (Q1): robustness of imputation x model when extra observed numeric cells are hidden.

Validation only. Test indices are never used (random_split's third output is discarded).
Mechanisms (applied to every subject's *observed numeric* cells, labels never used):
  mcar : each observed cell hidden with probability r
  site : for each numeric column, each acquisition site is blanked for that column with probability r
  mnar : probability rising with the value: p = min(1, 2 r q), q = within-column percentile of the value
All imputers / models are fit on the training split only (inductive). Validation labels are used only
for early stopping where the notebook baseline does so (MLP) and for scoring.

Usage: python -I e2_robust.py <abide.csv> <out_dir> trees|grape [n_jobs]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, roc_auc_score

import abide_lab as L

RATES = (0.2, 0.4, 0.6)
MECHS = ('mcar', 'site', 'mnar')
F3 = dict(clean_cats=True, derived=True, indicators=True)
IQ = ('FIQ', 'VIQ', 'PIQ')


def make_mask(df, num_cols, mech, r, seed):
    rng = np.random.RandomState(1000 + seed)
    V = df[num_cols].to_numpy(float)
    obs = ~np.isnan(V)
    if mech == 'mcar':
        hide = (rng.rand(*V.shape) < r) & obs
    elif mech == 'site':
        sites = df['SITE_ID'].astype(str).to_numpy()
        hide = np.zeros_like(obs)
        for j in range(V.shape[1]):
            for s in np.unique(sites):
                if rng.rand() < r:
                    hide[sites == s, j] = True
        hide &= obs
    elif mech == 'mnar':
        q = pd.DataFrame(V).rank(pct=True).to_numpy()
        p = np.minimum(1.0, 2 * r * np.nan_to_num(q))
        hide = (rng.rand(*V.shape) < p) & obs
    else:
        raise ValueError(mech)
    return hide


def masked_df(df, num_cols, hide):
    out = df.copy()
    V = out[num_cols].to_numpy(float, copy=True)
    V[hide] = np.nan
    out[num_cols] = V
    return out


def conditions():
    yield ('none', 0.0)
    for m in MECHS:
        for r in RATES:
            yield (m, r)


def imp_errors(df_true, df_m, Xdf_m, Ximp, hide, num_cols, rows):
    """Errors on the hidden cells of `rows`: RMSE in units of the full-data column range, and IQ points."""
    out = {}
    cols = list(Xdf_m.columns)
    Vt = df_true[num_cols].to_numpy(float)
    Vm = df_m[num_cols].to_numpy(float)
    rng_full = np.nanmax(Vt, 0) - np.nanmin(Vt, 0)
    sq, iq = [], []
    for j, c in enumerate(num_cols):
        if c not in cols:
            continue
        k = cols.index(c)
        h = rows[hide[rows, j]]
        if len(h) == 0 or not np.isfinite(rng_full[j]) or rng_full[j] == 0:
            continue
        lo, hi = np.nanmin(Vm[:, j]), np.nanmax(Vm[:, j])
        est = Ximp[h, k] * (hi - lo) + lo
        err = est - Vt[h, j]
        sq.append((err / rng_full[j]) ** 2)
        if c in IQ:
            iq.append(np.abs(err))
    out['rmse'] = float(np.sqrt(np.mean(np.concatenate(sq)))) if sq else np.nan
    out['iq_medae'] = float(np.median(np.concatenate(iq))) if iq else np.nan
    out['n_hidden'] = int(sum(len(s) for s in sq))
    return out


def unit_trees(csv, mech, r, seed):
    df = L.load_raw(csv)
    num_cols, _ = L.column_lists(df)
    tr, va, _ = L.random_split(len(df), seed)
    hide = make_mask(df, num_cols, mech, r, seed) if mech != 'none' else np.zeros((len(df), len(num_cols)), bool)
    obs = ~np.isnan(df[num_cols].to_numpy(float))
    dfm = masked_df(df, num_cols, hide)
    rows = []
    base = dict(mech=mech, r=r, seed=seed, realized=float(hide.sum() / obs.sum()),
                miss_after=float(np.isnan(dfm[num_cols].to_numpy(float)).mean()))

    def score(name, p, extra=None):
        d = dict(base, method=name, val_auc=roc_auc_score(y[va], p), val_acc=accuracy_score(y[va], p > 0.5))
        d.update(extra or {})
        rows.append(d)

    # notebook baseline: F0, zero fill, MLP with validation early stopping
    X0, y = L.preprocess_baseline(dfm)
    Xz = L.impute(X0, tr, 'zero')
    t = time.time()
    f = L.fit_model('mlp', Xz[tr], y[tr], Xz[va], y[va], seed, {})
    score('baseline zero+MLP (F0)', f(Xz[va]), dict(sec=time.time() - t,
          **{k + '_val': v for k, v in imp_errors(df, dfm, X0, Xz, hide, num_cols, va).items()}))

    Xdf, y = L.preprocess_v2(dfm, **F3)
    Xa = Xdf.to_numpy(float)
    for imp in ('miceclip', 'missforest', 'median'):
        t = time.time()
        Xi = L.impute(Xa, tr, imp, 'train')
        err = imp_errors(df, dfm, Xdf, Xi, hide, num_cols, va)
        f = L.fit_model('rf', Xi[tr], y[tr], Xi[va], y[va], seed, dict(leaf=3, mf='sqrt', n=500))
        score(f'{imp}+RF (F3)', f(Xi[va]), dict(sec=time.time() - t, **{k + '_val': v for k, v in err.items()}))
    t = time.time()
    ok = ~np.isnan(Xa[tr]).all(0)  # HistGB cannot bin a column with no observed training value
    Xh = Xa[:, ok]
    f = L.fit_model('hgb', Xh[tr], y[tr], Xh[va], y[va], seed, dict(lr=0.05, iters=200, depth=3, leaf=10, l2=1.0))
    score('native NaN+HistGB (F3)', f(Xh[va]), dict(sec=time.time() - t))
    print(mech, r, seed, ' | '.join(f"{d['method'].split()[0]} {d['val_auc']:.3f}" for d in rows), flush=True)
    return rows


def unit_grape(csv, mech, r, seed, epochs=400):
    import torch
    torch.set_num_threads(1)
    import grape_inductive as G
    df = L.load_raw(csv)
    num_cols, _ = L.column_lists(df)
    tr, va, _ = L.random_split(len(df), seed)
    hide = make_mask(df, num_cols, mech, r, seed) if mech != 'none' else np.zeros((len(df), len(num_cols)), bool)
    dfm = masked_df(df, num_cols, hide)
    X, y = L.preprocess_v2(dfm, **G.FEATURES['G2 clean+derived'])
    cells = G.Cells(X.to_numpy(float))
    hp = dict(layers=2, dim=64, dropout=0.0, aux=1.0, wd=1e-4, lr=1e-3, keep=0.5)
    t = time.time()
    model, _ = G.fit_record(cells, y, np.sort(tr), None, seed, hp, epochs, 10)
    p = G.predict(model, cells, np.sort(tr), va)
    d = dict(mech=mech, r=r, seed=seed, method=f'GRAPE (G2, {epochs} ep)', val_auc=roc_auc_score(y[va], p),
             val_acc=accuracy_score(y[va], p > 0.5), sec=time.time() - t, hp=json.dumps(hp, sort_keys=True))
    print(mech, r, seed, 'GRAPE', round(d['val_auc'], 3), round(d['sec']), flush=True)
    return [d]


def main():
    csv, out, which = sys.argv[1], sys.argv[2], sys.argv[3]
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    os.makedirs(out, exist_ok=True)
    units = [(m, r, s) for (m, r) in conditions() for s in L.SEEDS]
    if which == 'grape':  # GRAPE is ~100 s per fit on this 2-CPU machine: no-mask plus r = 0.4 only
        units = [u for u in units if u[1] in (0.0, 0.4)]
    fn = unit_trees if which == 'trees' else unit_grape
    part = os.path.join(out, f'parts_{which}')
    os.makedirs(part, exist_ok=True)

    def run(m, r, s):
        f = os.path.join(part, f'{m}_{r}_{s}.csv')
        if not os.path.exists(f):
            pd.DataFrame(fn(csv, m, r, s)).to_csv(f, index=False)
        return f

    files = Parallel(n_jobs=n_jobs, verbose=0)(delayed(run)(m, r, s) for m, r, s in units)
    rows = pd.concat([pd.read_csv(f) for f in files])
    rows.to_csv(os.path.join(out, f'e2_{which}.csv'), index=False)
    print('done', len(rows))


if __name__ == '__main__':
    main()
