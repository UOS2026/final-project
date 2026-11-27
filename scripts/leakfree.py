"""Leak-free inputs: remove measurement-process leakage from the notebook inputs (see results/leakage_note.md).

Leakage here means: whether a column was measured, or which IQ test was given, depended on the diagnosis at a
site. Two steps, both fit on the training rows of a seed only (inductive):
  1. harmonise: for every (site, column) pair, look at "process states" (MISSING / OBSERVED for any column, the
     test name for FIQ/VIQ/PIQ_TEST_TYPE). If a state is held by >= K training subjects of one group and by none of
     the other group (which has >= K training subjects at that site), the column is set to missing for *every*
     subject of that site (train, val and test alike).
  2. drop the three IQ test-type columns and their MISS_ flags everywhere (the rule sees ~11 training subjects
     per site and can miss a leaking site in some seeds).

Use:
    df_lf = harmonise(df, detect_cells(df, y, tr))      # before any preprocessing
    X = X[keep(list(X.columns), drop_tt=True)]           # after preprocessing
or simply `leakfree_df(df, tr)` / `leakfree_cols(cols)`.
Setting the environment variable ABIDE_LEAKFREE=1 switches run_val_improve.py (and the scripts built on its
`features`) to these inputs.
"""
import os

import numpy as np
import pandas as pd

import abide_lab as L

K = 2
TT = ('FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE')
QC = ('anat_', 'func_', 'qc_')


def enabled():
    return os.environ.get('ABIDE_LEAKFREE', '0') == '1'


def process_state(df, col):
    if col in TT:
        return L._clean_cat(df[col]).str.lower().fillna('MISSING').astype(str).to_numpy()
    miss = L._clean_cat(df[col]).isna() if df[col].dtype == object else df[col].isna()
    return np.where(miss.to_numpy(), 'MISSING', 'OBSERVED')


def detect_cells(df, y, rows, k=K):
    """(site, column, state) triples whose process state is exclusive to one group, from the given rows only."""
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


def keep(cols, drop_tt=True, drop_qc=False):
    def bad(c):
        base = c[5:] if c.startswith('MISS_') else c
        if drop_tt and base.startswith(TT):
            return True
        return drop_qc and base.startswith(QC)
    return [c for c in cols if not bad(c)]


def leakfree_df(df, tr):
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    return harmonise(df, detect_cells(df, y, tr))


def leakfree_cols(cols):
    return keep(list(cols), drop_tt=True, drop_qc=False)
