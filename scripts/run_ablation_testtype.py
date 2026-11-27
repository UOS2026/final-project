"""Ablation: does the final RF lean on the IQ test-type columns? (validation only, inductive)

Background: FIQ/VIQ/PIQ_TEST_TYPE are notebook inputs, but at some sites the test depended on the diagnosis
(e.g. UCLA_1 WISC-IV 36 ASD vs 1 TC, UCLA_2 10 vs 0, UM_1 DAS-II 10 vs 0, SBL GIT 8 vs 0, TRINITY 6 vs 0).
An RF on the test-type one-hots alone reaches validation AUROC ~.585 (site alone .499), so they are a weak shortcut.

Variants, all with the final RF recipe (F3 + IQ-deviation features, MissForest, 1000 trees, leaf 5, sqrt,
max_samples .5, entropy); the imputer, IQ-deviation statistics and forest are fit on the 222 training rows only:
  full        : the final RF as saved (must reproduce models/final_rf/index.csv)
  no_tt_onehot: drop the test-type one-hot columns, keep their MISS_ flags
  no_tt       : drop the test-type one-hot columns and their MISS_ flags
Validation is scored; the test split is never touched.

Usage (from final/): python -I scripts/run_ablation_testtype.py data_option3/abide.csv results/ablation_testtype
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

TT = ('FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE')
HP = dict(leaf=5, mf='sqrt', ms=0.5, cw=None, crit='entropy')


def keep_columns(cols, variant):
    onehot = [c for c in cols if c.startswith(tuple(t + '_' for t in TT))]
    flags = [c for c in cols if c in tuple('MISS_' + t for t in TT)]
    drop = {'full': [], 'no_tt_onehot': onehot, 'no_tt': onehot + flags}[variant]
    return [c for c in cols if c not in drop], len(onehot), len(flags)


def run(X, y, variant, seed):
    cols, _, _ = keep_columns(list(X.columns), variant)
    Xa = X[cols].to_numpy(float)
    tr, va, _ = L.random_split(len(y), seed)
    Xi = L.apply_imputer(L.fit_imputer(Xa[tr], 'missforest'), Xa, 'missforest')
    Z, _ = apply_iqdev(Xi, cols, iqdev_stats(Xi, cols, tr, y))
    rf = RandomForestClassifier(n_estimators=1000, min_samples_leaf=HP['leaf'], max_features=HP['mf'],
                                max_samples=HP['ms'], class_weight=HP['cw'], criterion=HP['crit'],
                                random_state=seed, n_jobs=1).fit(Z[tr], y[tr])
    p = rf.predict_proba(Z[va])[:, 1]
    return dict(variant=variant, seed=seed, n_feat=Z.shape[1], val_auc=roc_auc_score(y[va], p),
                val_acc=accuracy_score(y[va], (p >= .5).astype(int)))


def main(csv, out):
    os.makedirs(out, exist_ok=True)
    df = L.load_raw(csv)
    X, y = L.preprocess_v2(df, **FEATURES[FEAT])
    _, n_onehot, n_flags = keep_columns(list(X.columns), 'full')
    print(f'test-type one-hot columns: {n_onehot}, MISS_ flags: {n_flags}', flush=True)
    jobs = [(v, s) for v in ('full', 'no_tt_onehot', 'no_tt') for s in range(5)]
    res = pd.DataFrame(Parallel(n_jobs=-1)(delayed(run)(X, y, v, s) for v, s in jobs))
    res.to_csv(os.path.join(out, 'ablation_testtype_val.csv'), index=False)

    ref = pd.read_csv('models/final_rf/index.csv').set_index('seed')
    full = res[res.variant == 'full'].set_index('seed')
    print('full reproduces models/final_rf:', bool(np.allclose(full.val_auc, ref.val_auc, atol=5e-5)))
    rows = []
    for v, g in res.groupby('variant', sort=False):
        g = g.set_index('seed').loc[full.index]
        d = g.val_auc - full.val_auc
        p = ttest_rel(g.val_auc, full.val_auc).pvalue if v != 'full' else np.nan
        rows.append(dict(variant=v, n_feat=int(g.n_feat.iloc[0]), val_auc=g.val_auc.mean(), auc_sd=g.val_auc.std(),
                         val_acc=g.val_acc.mean(), d_auc=d.mean(), p=p, seeds_lower=int((d < 0).sum()),
                         per_seed=' / '.join(f'{a:.3f}' for a in g.val_auc)))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out, 'ablation_testtype_summary.csv'), index=False)
    print(summ.round(4).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
