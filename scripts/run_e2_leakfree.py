"""E2 on the leak-free inputs: robustness of the 12/7 test candidates to extra missingness (validation only).

Question (Q1): when more of the observed values are missing, or missing for a different reason, which of the
leak-free test candidates keeps its advantage over the notebook baseline?

Masking. For a mechanism and a rate r in {.2, .4, .6}, a further fraction of the *observed numeric* cells of every
subject (train, val and test rows alike, labels never used) is hidden before any processing:
  mcar  each observed cell independently with probability r
  site  for each numeric column, each acquisition site loses the whole column with probability r
  mnar  probability min(1, 2 r q), q = the value's within-column percentile (high values go missing more often)
The leak-free rule of scripts/leakfree.py is then fit on the masked training rows of the seed, exactly as it would be
on new data, and every model below is fit on the 222 training rows only. Validation rows are only scored; the test
rows (third output of random_split) are never used.

Models (no selection on validation; all recipes fixed before this run):
  baseline   notebook zero fill + MLP on the leak-free (harmonised, no test-type) table, as in run_leakfix.py
  glm        quadratic-IQ GLM, F1 + median imputation          } the three members of run_pattern_ensemble.py,
  pat        pattern submodels of the GLM, no imputation       } refit with members_fit_predict()
  rf         final-RF recipe (F3 + IQ deviation, MissForest)   } = test candidate (b)
  hier       site-hierarchical Gaussian model, key4 (run_hier_gen.py 'hier key4'; lam by 5-fold OOF on training)
  a: S+T     rank average glm + pat + rf, 1/3 each            = test candidate (a)*
  c: S+T+H   rank average glm + pat + rf + hier, 1/4 each     = test candidate (c)*
  * with the single median-imputed GLM in place of the 12-variant GLM average. On the unmasked leak-free inputs
    this 'equal 1/3' gives .681 vs .680 for (a) (results/leakfree/pattern_ensemble), so the substitution is close.
Imputation error on the hidden validation cells (MissForest of the RF recipe, and the GLM's training medians):
  rmse in units of the full-data column range (columns that lose every value are skipped), IQ median abs. error.

Usage (from the repo root):
  python -I scripts/run_e2_leakfree.py data_option3/abide.csv results/e2_leakfree [n_jobs]
Writes parts/<mech>_<r>_<seed>.csv (resumable), e2_leakfree_val.csv and e2_leakfree_summary.csv.
"""
import os
import sys
import time
import warnings

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
os.environ['ABIDE_LEAKFREE'] = '1'
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import rankdata, ttest_rel  # noqa: E402

RATES = (0.2, 0.4, 0.6)
MECHS = ('mcar', 'site', 'mnar')
IQ = ('FIQ', 'VIQ', 'PIQ')
MODELS = ('baseline', 'glm', 'pat', 'rf', 'hier', 'a: S+T', 'c: S+T+H')


def conditions():
    yield ('none', 0.0)
    for m in MECHS:
        for r in RATES:
            yield (m, r)


def make_mask(df, num_cols, mech, r, seed):
    """Boolean (n, len(num_cols)) matrix of observed cells to hide. Same RNG stream as scripts/e2_robust.py."""
    V = df[num_cols].to_numpy(float)
    obs = ~np.isnan(V)
    if mech == 'none':
        return np.zeros_like(obs)
    rng = np.random.RandomState(1000 + seed)
    if mech == 'mcar':
        hide = rng.rand(*V.shape) < r
    elif mech == 'site':
        sites = df['SITE_ID'].astype(str).to_numpy()
        hide = np.zeros_like(obs)
        for j in range(V.shape[1]):
            for s in np.unique(sites):
                if rng.rand() < r:
                    hide[sites == s, j] = True
    elif mech == 'mnar':
        q = pd.DataFrame(V).rank(pct=True).to_numpy()
        hide = rng.rand(*V.shape) < np.minimum(1.0, 2 * r * np.nan_to_num(q))
    else:
        raise ValueError(mech)
    return hide & obs


def R(p):
    return rankdata(p) / len(p)


def imp_errors(true_df, masked_df, Xdf, Ximp, hide, num_cols, rows):
    """Errors on the hidden cells of `rows`. Ximp is on the min-max scale of Xdf (computed on the masked table)."""
    cols = list(Xdf.columns)
    Vt = true_df[num_cols].to_numpy(float)
    Vm = masked_df[num_cols].to_numpy(float)
    rng_full = np.nanmax(Vt, 0) - np.nanmin(Vt, 0)
    sq, iq, n = [], [], 0
    for j, c in enumerate(num_cols):
        h = rows[hide[rows, j]]
        if c not in cols or len(h) == 0 or not rng_full[j] > 0:
            continue
        if np.all(np.isnan(Vm[:, j])):  # the whole column was hidden: no scale to map back, skip it
            continue
        lo, hi = np.nanmin(Vm[:, j]), np.nanmax(Vm[:, j])
        err = Ximp[h, cols.index(c)] * (hi - lo) + lo - Vt[h, j]
        ok = np.isfinite(err)
        sq.append((err[ok] / rng_full[j]) ** 2)
        n += int(ok.sum())
        if c in IQ:
            iq.append(np.abs(err[ok]))
    return dict(rmse=float(np.sqrt(np.mean(np.concatenate(sq)))) if n else np.nan,
                iq_medae=float(np.median(np.concatenate(iq))) if iq and len(np.concatenate(iq)) else np.nan,
                n_cells=n)


def hier_key4(HG, d, df, y, tr, va, seed):
    """'hier key4' of run_hier_gen.task on the table d (after the leak-free rule); lam by 5-fold OOF AUROC."""
    from run_stats3 import auc, folds
    raw = np.array(d[HG.KEY4].astype(float).to_numpy(), copy=True)
    raw[:, 3] = np.log(raw[:, 3])
    codes, si = np.unique(df['SITE_ID'].astype(str).to_numpy(), return_inverse=True)
    si = np.asarray(si).ravel()
    ns = len(codes)
    mu, sd = np.nanmean(raw[tr], 0), np.nanstd(raw[tr], 0)
    Z = (raw - mu) / sd
    yr = y[tr]
    best, best_l = -1, None
    for lam in HG.LAMS:
        oof = np.zeros(len(tr))
        for a, b in folds(yr, seed):
            m = HG.fit(Z[tr[a]], y[tr[a]], si[tr[a]], ns, lam, 'hier')
            oof[b] = HG.predict(m, Z[tr[b]], si[tr[b]])
        s = auc(yr, oof)
        if s > best:
            best, best_l = s, lam
    m = HG.fit(Z[tr], yr, si[tr], ns, best_l, 'hier')
    return HG.predict(m, Z[va], si[va]), best_l


def unit(csv, mech, r, seed):
    sys.path.insert(0, LIB)
    warnings.filterwarnings('ignore')
    import abide_lab as L
    import leakfree as LF
    import run_hier_gen as HG
    import run_pattern_ensemble as PE
    import run_stats as S
    import run_val_improve as RV
    from run_rf_focus import FEAT
    from run_val_grid import FEATURES
    from sklearn.metrics import accuracy_score, roc_auc_score
    t0 = time.time()
    df0 = L.load_raw(csv)
    num_cols, _ = L.column_lists(df0)
    tr, va, _ = L.random_split(len(df0), seed)  # the test rows are never used
    y = (df0['DX_GROUP'] == 1).astype(int).to_numpy()
    hide = make_mask(df0, num_cols, mech, r, seed)
    obs = ~np.isnan(df0[num_cols].to_numpy(float))
    df = df0.copy()
    V = df[num_cols].to_numpy(float, copy=True)
    V[hide] = np.nan
    df[num_cols] = V

    # leak-free rule on the masked training rows, then the three members exactly as run_pattern_ensemble.py
    cells = LF.detect_cells(df, y, tr)
    d = LF.harmonise(df, cells)
    X1df, _ = RV.features(L, df, 'F1 clean', tr)
    X1, cols1 = X1df.to_numpy(float), list(X1df.columns)
    X, _ = L.preprocess_v2(d, **FEATURES[FEAT])
    X = X[LF.leakfree_cols(X.columns)]
    Xa, cols = X.to_numpy(float), list(X.columns)
    P = PE.members_fit_predict(L, S, LF, df, d, X1, cols1, Xa, cols, y, tr, va, seed)
    P['hier'], lam = hier_key4(HG, d, df, y, tr, va, seed)

    # notebook baseline on the same leak-free table (run_leakfix.run_baseline, variant harmonised_no_tt)
    Xb, _ = L.preprocess_baseline(d)
    Xb = Xb[LF.keep(list(Xb.columns), drop_tt=True, drop_qc=False)].fillna(0.0).to_numpy()
    P['baseline'] = L.train_mlp(Xb[tr], y[tr], Xb[va], y[va], seed).predict_proba(Xb[va])[:, 1]

    P['a: S+T'] = (R(P['glm']) + R(P['pat']) + R(P['rf'])) / 3
    P['c: S+T+H'] = (R(P['glm']) + R(P['pat']) + R(P['rf']) + R(P['hier'])) / 4

    base = dict(mech=mech, r=r, seed=seed, realized=float(hide.sum() / obs.sum()),
                miss_after=float(np.isnan(V).mean()), n_leak_cells=len(cells), hier_lam=lam)
    rows = []
    for m in MODELS:
        p = P[m]
        acc = accuracy_score(y[va], p > 0.5) if m in ('baseline', 'glm', 'pat', 'rf') else np.nan
        rows.append(dict(base, model=m, val_auc=roc_auc_score(y[va], p), val_acc=acc))

    # imputation error on the hidden validation cells (MissForest of the RF recipe; training medians of the GLM)
    Xi = L.apply_imputer(L.fit_imputer(Xa[tr], 'missforest'), Xa, 'missforest')
    Xm = np.where(np.isnan(Xa), np.nanmedian(Xa[tr], 0), Xa)
    for name, Xh in (('missforest', Xi), ('median', Xm)):
        e = imp_errors(df0, d, X, Xh, hide, num_cols, va)
        rows.append(dict(base, model=f'imputer: {name}', **{f'{k}_val': v for k, v in e.items()}))
    print(mech, r, seed, f'{time.time() - t0:.0f}s',
          ' | '.join(f"{x['model']} {x['val_auc']:.3f}" for x in rows if 'val_auc' in x), flush=True)
    return rows


def summarise(d):
    m = d[d.model.isin(MODELS)]
    piv = m.pivot_table(index=['mech', 'r', 'seed'], columns='model', values='val_auc')
    out = []
    for (mech, r), g in piv.groupby(level=[0, 1]):
        for mod in MODELS:
            diff = g[mod] - g['baseline']
            out.append(dict(mech=mech, r=r, model=mod, val_auc=g[mod].mean(), sd=g[mod].std(ddof=1),
                            d_baseline=diff.mean(), seeds_above_baseline=int((diff > 0).sum()),
                            p_baseline=ttest_rel(g[mod], g['baseline']).pvalue if mod != 'baseline' else np.nan,
                            d_rf=(g[mod] - g['rf']).mean()))
    s = pd.DataFrame(out)
    e = d[d.model.str.startswith('imputer')].groupby(['mech', 'r', 'model'])[['rmse_val', 'iq_medae_val']].mean()
    return s, e.reset_index()


def main():
    csv, out = sys.argv[1], sys.argv[2]
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    part = os.path.join(out, 'parts')
    os.makedirs(part, exist_ok=True)
    units = [(m, r, s) for (m, r) in conditions() for s in range(5)]

    def run(m, r, s):
        f = os.path.join(part, f'{m}_{r}_{s}.csv')
        if not os.path.exists(f):
            pd.DataFrame(unit(csv, m, r, s)).to_csv(f, index=False)
        return f

    files = Parallel(n_jobs=n_jobs)(delayed(run)(m, r, s) for m, r, s in units)
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(os.path.join(out, 'e2_leakfree_val.csv'), index=False)
    s, e = summarise(d)
    s.to_csv(os.path.join(out, 'e2_leakfree_summary.csv'), index=False)
    e.to_csv(os.path.join(out, 'e2_leakfree_imputation_error.csv'), index=False)
    pd.set_option('display.width', 220)
    print(s.pivot_table(index=['mech', 'r'], columns='model', values='val_auc', sort=False).round(3).to_string())
    print(e.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
