"""Load the five UCI datasets of IICN Table 3 with their natural missingness.

Preprocessing follows the paper's footnote: drop ID / free-text / >80 %-missing columns, integer-encode categorical
features (NaN stays NaN), factorise labels. Dataset-specific choices (the paper does not name the files):
  mammo     UCI mammographic_masses.data, 5 features (BI-RADS, age, shape, margin, density), label = severity
  credit    UCI crx.data, 15 features A1-A15 (9 categorical integer-encoded), label = A16
  diabetes  Pima Indians Diabetes (OpenML 37 = the former UCI file), 8 features; a 0 in ANY feature column is read
            as missing. This reproduces the paper's #Comp = 336 and P_miss = .2207 exactly (zeros in only the 5
            physiological columns would give 392 complete rows).
  hepatitis UCI hepatitis.data, 19 features, label = class (die / live)
  thyroid   UCI thyroid-disease sick.data + sick.test (2800 + 972 = 3772 rows). 21 features = the 16 binary /
            demographic columns + TSH, T3, TT4, T4U, FTI (the ann-thyroid feature set); dropped: TBG (100 % missing),
            the six *_measured flags (they are the missingness mask itself) and referral_source. label = sick vs
            negative ('thyroid'); 'thyroid_hypo' uses the allhypo labels of the same rows (4 classes).
Usage: python -I uci_data.py <data_dir>   (prints rows / features / complete rows / P_miss)
"""
import os
import sys

import numpy as np
import pandas as pd


def _encode(df, cat_cols):
    out = df.copy()
    for c in cat_cols:
        s = out[c]
        codes, _ = pd.factorize(s.where(s.notna()), sort=True)
        out[c] = np.where(s.isna(), np.nan, codes).astype(float)
    return out.astype(float)


def _finish(X, y):
    keep = X.columns[X.isna().mean() <= 0.8]
    X = X[keep]
    yc, _ = pd.factorize(pd.Series(y).astype(str), sort=True)
    return X.to_numpy(float), yc.astype(int), list(keep)


def load(name, d):
    if name == 'mammo':
        df = pd.read_csv(os.path.join(d, 'mammographic_masses.data'), header=None, na_values='?')
        df.columns = ['birads', 'age', 'shape', 'margin', 'density', 'severity']
        return _finish(df.iloc[:, :5].astype(float), df['severity'])
    if name == 'credit':
        df = pd.read_csv(os.path.join(d, 'crx.data'), header=None, na_values='?')
        df.columns = [f'A{i}' for i in range(1, 17)]
        cat = ['A1', 'A4', 'A5', 'A6', 'A7', 'A9', 'A10', 'A12', 'A13']
        return _finish(_encode(df.iloc[:, :15], cat), df['A16'])
    if name == 'diabetes':
        rows, data = [], False
        with open(os.path.join(d, 'diabetes.arff')) as f:
            for line in f:
                line = line.strip()
                if data and line and not line.startswith('%'):
                    rows.append(line.split(','))
                elif line.lower() == '@data':
                    data = True
        df = pd.DataFrame(rows)
        X = df.iloc[:, :8].astype(float).replace(0.0, np.nan)
        return _finish(X, df.iloc[:, 8].str.strip("' "))
    if name == 'hepatitis':
        df = pd.read_csv(os.path.join(d, 'hepatitis.data'), header=None, na_values='?')
        return _finish(df.iloc[:, 1:].astype(float), df.iloc[:, 0])
    if name in ('thyroid', 'thyroid_hypo'):
        stem = 'sick' if name == 'thyroid' else 'allhypo'
        df = pd.concat([pd.read_csv(os.path.join(d, f'{stem}.{ext}'), header=None, na_values='?')
                        for ext in ('data', 'test')], ignore_index=True)
        cols = ['age', 'sex', 'on_thyroxine', 'query_on_thyroxine', 'on_antithyroid_medication', 'sick', 'pregnant',
                'thyroid_surgery', 'I131_treatment', 'query_hypothyroid', 'query_hyperthyroid', 'lithium', 'goitre',
                'tumor', 'hypopituitary', 'psych', 'TSH_measured', 'TSH', 'T3_measured', 'T3', 'TT4_measured', 'TT4',
                'T4U_measured', 'T4U', 'FTI_measured', 'FTI', 'TBG_measured', 'TBG', 'referral_source', 'cls']
        df.columns = cols
        y = df['cls'].str.split('.').str[0].str.strip()
        feats = cols[:16] + ['TSH', 'T3', 'TT4', 'T4U', 'FTI']
        cat = [c for c in cols[:16] if c != 'age']
        return _finish(_encode(df[feats], cat), y)
    raise ValueError(name)


DATASETS = ('mammo', 'credit', 'diabetes', 'hepatitis', 'thyroid')
PAPER = {'mammo': (961, 5, 831, .2473), 'credit': (690, 15, 653, .1207), 'diabetes': (768, 8, 336, .2207),
         'hepatitis': (155, 19, 80, .1001), 'thyroid': (3772, 21, 2642, .0966), 'thyroid_hypo': (3772, 21, 2642, .0966)}


def describe(name, d):
    X, y, cols = load(name, d)
    M = np.isnan(X)
    inc = M.any(1)
    p_miss = M[inc].mean() if inc.any() else 0.0
    return dict(dataset=name, rows=len(X), feat=X.shape[1], complete=int((~inc).sum()), p_miss=round(p_miss, 4),
                cell_miss=round(M.mean(), 4), classes=int(y.max() + 1),
                majority=round(np.bincount(y).max() / len(y), 4),
                paper_rows=PAPER[name][0], paper_feat=PAPER[name][1], paper_comp=PAPER[name][2],
                paper_pmiss=PAPER[name][3])


if __name__ == '__main__':
    print(pd.DataFrame([describe(n, sys.argv[1]) for n in DATASETS + ('thyroid_hypo',)]).to_string(index=False))
