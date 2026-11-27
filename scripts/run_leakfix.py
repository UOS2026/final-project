"""Final RF and notebook baseline after removing measurement-process leakage (validation only, inductive).

Leakage here means: whether a column was measured, or which IQ test was given, depended on the diagnosis at a
site (e.g. SBL measured IQ for ASD only; UCLA_1 gave the WISC-IV mostly to ASD; UM_2 gave the WASI to TC only).
The value of a column measured the same way for everyone (IQ score, age, sex, QC metrics) is not leakage.

Harmonisation rule, fixed before looking at validation scores and applied per seed on the 222 training rows only:
  for every (site, column) pair, look at "process states": MISSING / OBSERVED for any column, and the test name
  for FIQ/VIQ/PIQ_TEST_TYPE. If a state is held by >= K training subjects of one group and by none of the other
  group (which has >= K training subjects at that site), the column is set to missing for *every* subject of that
  site (train, val and test alike). After that, the column's missingness and test name carry no label at that site.

Variants (final RF recipe: F3 + IQ-deviation features, MissForest, 1000 trees, leaf 5, sqrt, max_samples .5,
entropy; imputer, IQ-deviation statistics and forest fit on training rows only):
  full            : the final RF as saved (must reproduce models/final_rf/index.csv)
  no_tt           : drop all IQ test-type columns and their MISS_ flags (as in ablation_testtype)
  harmonised      : the rule above, everything else kept
  harmonised_no_tt: harmonised, and also drop all IQ test-type columns (the rule sees only ~11 training
                    subjects per site, so it can miss a site in some seeds; this closes that gap)
  harmonised_noqc : harmonised, and also drop every anat_* / func_* / qc_* column (head motion and scan quality
                    are a known confound in ASD imaging; sensitivity only)
  strict          : no_tt + harmonised + no QC (demographics and IQ scores only)
The notebook baseline (zero fill + MLP) is run on the original and on the harmonised table, so the gain over the
baseline is reported like for like. The test split is never touched.

Usage (from final/): python -I scripts/run_leakfix.py data_option3/abide.csv results/leakfix
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ttest_rel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abide_lab as L  # noqa: E402
from run_rf_focus import FEAT, apply_iqdev, iqdev_stats  # noqa: E402
from run_val_grid import FEATURES  # noqa: E402

K = 2
TT = ('FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE')
QC = ('anat_', 'func_', 'qc_')
RF_VARIANTS = ('full', 'no_tt', 'harmonised', 'harmonised_no_tt', 'harmonised_noqc', 'strict')
BASE_VARIANTS = ('full', 'no_tt', 'harmonised', 'harmonised_no_tt')
HARM = ('harmonised', 'harmonised_no_tt', 'harmonised_noqc', 'strict')
NO_TT = ('no_tt', 'harmonised_no_tt', 'strict')


def process_state(df, col):
    if col in TT:
        return L._clean_cat(df[col]).str.lower().fillna('MISSING').astype(str).to_numpy()
    miss = L._clean_cat(df[col]).isna() if df[col].dtype == object else df[col].isna()
    return np.where(miss.to_numpy(), 'MISSING', 'OBSERVED')


def detect_cells(df, y, rows, k=K):
    """(site, column) pairs whose process state is exclusive to one group, from the given (training) rows only."""
    num, cat = L.column_lists(df)
    site = L._clean_cat(df['SITE_ID']).astype(str).to_numpy()
    cells = []
    for col in num + cat:
        if col == 'SITE_ID':
            continue
        d = pd.DataFrame({'st': process_state(df, col)[rows], 'site': site[rows], 'y': y[rows]})
        for s, g in d.groupby('site'):
            n_by = g.y.value_counts()
            for state, gg in g.groupby('st'):
                c = gg.y.value_counts()
                if any(c.get(a, 0) >= k and c.get(b, 0) == 0 and n_by.get(b, 0) >= k for a, b in ((1, 0), (0, 1))):
                    cells.append((s, col, state))
    return cells


def harmonise(df, cells):
    out = df.copy()
    site = L._clean_cat(df['SITE_ID']).astype(str)
    for s, col, _ in cells:
        out.loc[site == s, col] = np.nan
    return out


def keep(cols, drop_tt, drop_qc):
    def bad(c):
        base = c[5:] if c.startswith('MISS_') else c
        if drop_tt and base.startswith(TT):
            return True
        return drop_qc and base.startswith(QC)
    return [c for c in cols if not bad(c)]


def run_rf(df, y, variant, seed):
    tr, va, _ = L.random_split(len(y), seed)
    cells = detect_cells(df, y, tr) if variant in HARM else []
    X, _ = L.preprocess_v2(harmonise(df, cells), **FEATURES[FEAT])
    cols = keep(list(X.columns), drop_tt=variant in NO_TT,
                drop_qc=variant in ('harmonised_noqc', 'strict'))
    Xa = X[cols].to_numpy(float)
    Xi = L.apply_imputer(L.fit_imputer(Xa[tr], 'missforest'), Xa, 'missforest')
    Z, _ = apply_iqdev(Xi, cols, iqdev_stats(Xi, cols, tr, y))
    rf = RandomForestClassifier(n_estimators=1000, min_samples_leaf=5, max_features='sqrt', max_samples=0.5,
                                criterion='entropy', random_state=seed, n_jobs=1).fit(Z[tr], y[tr])
    p = rf.predict_proba(Z[va])[:, 1]
    return dict(model='rf', variant=variant, seed=seed, n_feat=Z.shape[1], n_cells=len(cells),
                cells='; '.join(f'{s}:{c}:{st}' for s, c, st in cells),
                val_auc=roc_auc_score(y[va], p), val_acc=accuracy_score(y[va], (p >= .5).astype(int)))


def run_baseline(df, y, variant, seed):
    tr, va, _ = L.random_split(len(y), seed)
    cells = detect_cells(df, y, tr) if variant in HARM else []
    X, _ = L.preprocess_baseline(harmonise(df, cells))
    X = X[keep(list(X.columns), drop_tt=variant in NO_TT, drop_qc=False)]
    Xz = X.fillna(0.0).to_numpy()
    m = L.train_mlp(Xz[tr], y[tr], Xz[va], y[va], seed)
    p = m.predict_proba(Xz[va])[:, 1]
    return dict(model='baseline', variant=variant, seed=seed, n_feat=Xz.shape[1], n_cells=len(cells),
                cells='; '.join(f'{s}:{c}:{st}' for s, c, st in cells),
                val_auc=roc_auc_score(y[va], p), val_acc=accuracy_score(y[va], (p >= .5).astype(int)))


def summarise(res, ref_variant):
    rows = []
    for (m, v), g in res.groupby(['model', 'variant'], sort=False):
        g = g.set_index('seed').sort_index()
        r = res[(res.model == m) & (res.variant == ref_variant)].set_index('seed').sort_index()
        d = g.val_auc - r.val_auc
        rows.append(dict(model=m, variant=v, n_feat=int(g.n_feat.median()), n_cells=g.n_cells.mean(),
                         val_auc=g.val_auc.mean(), auc_sd=g.val_auc.std(), val_acc=g.val_acc.mean(),
                         d_vs_full=d.mean(), p=ttest_rel(g.val_auc, r.val_auc).pvalue if v != ref_variant else np.nan,
                         seeds_lower=int((d < 0).sum()), per_seed=' / '.join(f'{a:.3f}' for a in g.val_auc)))
    return pd.DataFrame(rows)


def main(csv, out):
    os.makedirs(out, exist_ok=True)
    df = L.load_raw(csv)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    jobs = [delayed(run_rf)(df, y, v, s) for v in RF_VARIANTS for s in L.SEEDS]
    jobs += [delayed(run_baseline)(df, y, v, s) for v in BASE_VARIANTS for s in L.SEEDS]
    res = pd.DataFrame(Parallel(n_jobs=-1)(jobs))
    res.to_csv(os.path.join(out, 'leakfix_val.csv'), index=False)

    ref = pd.read_csv('models/final_rf/index.csv').set_index('seed').sort_index()
    full = res[(res.model == 'rf') & (res.variant == 'full')].set_index('seed').sort_index()
    print('rf full reproduces models/final_rf:', bool(np.allclose(full.val_auc, ref.val_auc, atol=5e-5)))
    base = res[(res.model == 'baseline') & (res.variant == 'full')].set_index('seed').sort_index()
    print('baseline full reproduces .638:', round(base.val_auc.mean(), 4))
    summ = summarise(res, 'full')
    summ.to_csv(os.path.join(out, 'leakfix_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(summ.round(4).to_string(index=False))
    print('\ncells blanked per seed (harmonised RF):')
    for _, r in res[(res.model == 'rf') & (res.variant == 'harmonised')].sort_values('seed').iterrows():
        print(f'  seed {r.seed}: {r.cells}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
