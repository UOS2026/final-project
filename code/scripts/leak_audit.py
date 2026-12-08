"""Leakage audit of the 49 notebook input columns (no test labels).

For every seed, only that seed's training and validation rows are used (444 subjects); the test rows are never
read for labels. Numbers are the mean over seeds 0-4.

Per column:
  miss_asd / miss_tc : fraction missing in each group (train + val rows)
  excl_n             : subjects in "exclusive cells": inside one site, a state (a category level, or MISSING /
                       OBSERVED for numeric columns) held by >= 3 subjects of one group and by none of the other
                       group, where the other group has >= 3 subjects at that site (train + val rows)
  excl_sites         : sites that had an exclusive cell in at least 3 of the 5 seeds
  auc_col            : validation AUROC of a small gradient-boosting model on this column alone (fit on train)
  auc_miss           : validation AUROC of the missing indicator alone (direction chosen on train)
  auc_col_site       : the same model on this column + site one-hots; compare with auc_site (site alone)

Usage (from final/): python -I scripts/leak_audit.py data_option3/abide.csv results/leak_audit
"""
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abide_lab as L  # noqa: E402

MIN_CELL = 3


def column_block(df, col, cat):
    """Raw features for one column: numeric value (NaN kept) or one-hots (all NaN when missing)."""
    if not cat:
        return df[[col]].astype(float).to_numpy()
    v = L._clean_cat(df[col])
    oh = pd.get_dummies(v, prefix=col, dtype=float)
    oh[v.isna().to_numpy()] = np.nan
    return oh.to_numpy()


def states(df, col, cat):
    if cat:
        return L._clean_cat(df[col]).fillna('MISSING').astype(str).to_numpy()
    return np.where(df[col].isna(), 'MISSING', 'OBSERVED')


def hgb(seed):
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=10,
                                          random_state=seed)


def val_auc(F, y, tr, va, seed):
    m = hgb(seed).fit(F[tr], y[tr])
    return roc_auc_score(y[va], m.predict_proba(F[va])[:, 1])


def exclusive(st, site, y, rows):
    n, sites = 0, set()
    d = pd.DataFrame({'st': st[rows], 'site': site[rows], 'y': y[rows]})
    for s, g in d.groupby('site'):
        n_by = g.y.value_counts()
        for state, gg in g.groupby('st'):
            c = gg.y.value_counts()
            for a, b in ((1, 0), (0, 1)):
                if c.get(a, 0) >= MIN_CELL and c.get(b, 0) == 0 and n_by.get(b, 0) >= MIN_CELL:
                    n += c.get(a, 0)
                    sites.add(f'{s}:{state}:{"ASD" if a == 1 else "TC"}')
    return n, sites


def main(csv, out):
    os.makedirs(out, exist_ok=True)
    df = L.load_raw(csv)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    num, cat = L.column_lists(df)
    site = L._clean_cat(df['SITE_ID']).astype(str).to_numpy()
    S = column_block(df, 'SITE_ID', True)
    rows = []
    site_auc = []
    for seed in L.SEEDS:
        tr, va, _ = L.random_split(len(y), seed)
        site_auc.append(val_auc(S, y, tr, va, seed))
    for col in num + cat:
        is_cat = col in cat
        F = column_block(df, col, is_cat)
        st = states(df, col, is_cat)
        miss = df[col].isna().to_numpy() if not is_cat else L._clean_cat(df[col]).isna().to_numpy()
        r = dict(column=col, kind='cat' if is_cat else 'num', miss_all=miss.mean())
        acc = {k: [] for k in ('miss_asd', 'miss_tc', 'excl_n', 'auc_col', 'auc_miss', 'auc_col_site')}
        cnt = Counter()
        for seed in L.SEEDS:
            tr, va, _ = L.random_split(len(y), seed)
            tv = np.concatenate([tr, va])
            acc['miss_asd'].append(miss[tv][y[tv] == 1].mean())
            acc['miss_tc'].append(miss[tv][y[tv] == 0].mean())
            n, s = exclusive(st, site, y, tv)
            acc['excl_n'].append(n)
            cnt.update(s)
            acc['auc_col'].append(val_auc(F, y, tr, va, seed) if col != 'SITE_ID' else site_auc[seed])
            if 0 < miss[tr].mean() < 1 and 0 < miss[va].mean() < 1:
                a_tr = roc_auc_score(y[tr], miss[tr])
                a = roc_auc_score(y[va], miss[va])
                acc['auc_miss'].append(a if a_tr >= .5 else 1 - a)
            else:
                acc['auc_miss'].append(np.nan)
            acc['auc_col_site'].append(val_auc(np.hstack([F, S]), y, tr, va, seed) if col != 'SITE_ID'
                                       else site_auc[seed])
        for k, v in acc.items():
            r[k] = float(np.nanmean(v)) if not np.all(np.isnan(v)) else np.nan
        r['auc_col_sd'] = float(np.std(acc['auc_col'], ddof=1))
        r['excl_sites'] = '; '.join(sorted(k for k, c in cnt.items() if c >= 3))
        rows.append(r)
        print(f"{col:28s} miss {r['miss_asd']:.2f}/{r['miss_tc']:.2f} excl {r['excl_n']:5.1f} "
              f"auc {r['auc_col']:.3f} miss_auc {r['auc_miss']:.3f} +site {r['auc_col_site']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res['auc_site'] = float(np.mean(site_auc))
    res.to_csv(os.path.join(out, 'leak_audit.csv'), index=False)
    print(f'\nsite alone: {np.mean(site_auc):.3f}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
