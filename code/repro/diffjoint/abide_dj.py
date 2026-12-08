"""Part 2 helpers: Diff-Joint on the ABIDE phenotypic table (validation only, inductive).

The diffusion works on the raw columns of abide_lab.column_lists: 37 numeric ('cont') and 12 categorical ('cat',
cleaned and case-folded exactly like preprocess_v2). MM candidates are the columns that at least one acquisition
site never measured among its training rows (site with >= 3 training rows, all missing) - computed from the
training split of each seed; this gives the same 24 columns on every seed (WISC-IV x 14, FIQ / VIQ / PIQ,
HANDEDNESS_SCORES / _CATEGORY, AGE_AT_MPRAGE, BMI, the three *_TEST_TYPE columns).
The result is written back into the F3 feature matrix (preprocess_v2 clean + indicators + derived): cells judged
imputable get the Diff-Joint value (min-max scaled like F3, categorical -> one-hot), MM cells stay NaN.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'scripts'))
import abide_lab as L  # noqa: E402

F3 = dict(clean_cats=True, derived=True, indicators=True)


def cat_values(df, c):
    v = L._clean_cat(df[c])
    if c.endswith('_TEST_TYPE'):
        v = v.str.lower()
    return v


def raw_table(df):
    """(R (n x 49) float with NaN, names, types, levels {col: list of category strings})."""
    num, cat = L.column_lists(df)
    cols, types, levels = [], [], {}
    for c in num:
        cols.append(df[c].astype(float).to_numpy())
        types.append('cont')
    for c in cat:
        v = cat_values(df, c)
        lv = sorted(v.dropna().unique())  # pd.get_dummies orders levels the same way
        levels[c] = lv
        code = v.map({s: i for i, s in enumerate(lv)}).astype(float).to_numpy()
        cols.append(code)
        types.append('cat')
    return np.column_stack(cols), num + cat, types, levels


def candidates(R, names, site, tr, min_rows=3):
    """Column is an MM candidate if some site with >= min_rows training rows has it missing in all of them."""
    out = np.zeros(len(names), bool)
    s = site[tr]
    for j in range(len(names)):
        m = pd.Series(np.isnan(R[tr, j])).groupby(s)
        ok = (m.size() >= min_rows) & (m.mean() == 1)
        out[j] = bool(ok.any())
    return out


def f3_matrix(df):
    X, y = L.preprocess_v2(df, **F3)
    return X, y


def write_back(df, X3, rows, V, C, names, types, levels):
    """F3 rows `rows` with missing raw cells filled from V where C is False and left NaN where C is True.
    Returns (Z (len(rows) x F3 cols), mm_cell (same shape, True where the F3 cell is an MM NaN))."""
    num, _ = L.column_lists(df)
    rawnum = df[num].astype(float).copy()
    rawnum['VIQ_minus_PIQ'] = rawnum['VIQ'] - rawnum['PIQ']
    rawnum['FIQ_minus_meanVP'] = rawnum['FIQ'] - rawnum[['VIQ', 'PIQ']].mean(axis=1, skipna=False)
    lo, hi = rawnum.min(), rawnum.max()  # preprocess_v2's min-max (all rows, label-free)
    cols = list(X3.columns)
    Z = X3.to_numpy(float)[rows].copy()
    mm = np.zeros(Z.shape, bool)
    Rr = {}
    for j, (c, t) in enumerate(zip(names, types)):
        miss = np.isnan(Z[:, cols.index(c)]) if t == 'cont' else None
        if t == 'cont':
            k = cols.index(c)
            raw = V[:, j]
            fill = miss & ~C[:, j]
            Z[fill, k] = (raw[fill] - lo[c]) / (hi[c] - lo[c])
            mm[miss & C[:, j], k] = True
            Rr[c] = np.where(C[:, j], np.nan, raw)
        else:
            ks = [cols.index(f'{c}_{lv}') for lv in levels[c]]
            blk = Z[:, ks]
            miss = np.isnan(blk).any(1)
            fill = miss & ~C[:, j]
            code = np.nan_to_num(V[:, j]).astype(int)
            oh = np.zeros((len(Z), len(ks)))
            oh[np.arange(len(Z)), np.clip(code, 0, len(ks) - 1)] = 1.0
            blk[fill] = oh[fill]
            blk[miss & C[:, j]] = np.nan
            Z[:, ks] = blk
            mm[np.ix_(miss & C[:, j], ks)] = True
    viq, piq, fiq = Rr['VIQ'], Rr['PIQ'], Rr['FIQ']
    for c, val in (('VIQ_minus_PIQ', viq - piq), ('FIQ_minus_meanVP', fiq - (viq + piq) / 2)):
        k = cols.index(c)
        miss = np.isnan(Z[:, k])
        Z[miss, k] = (val[miss] - lo[c]) / (hi[c] - lo[c])
        mm[miss & np.isnan(val), k] = True
    return Z, mm
