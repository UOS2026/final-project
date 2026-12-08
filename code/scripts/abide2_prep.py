"""ABIDE II in the ABIDE I (abide.csv) input schema, with the leakage found by abide2_leak_audit.py removed.

ABIDE II is evaluation-only data for the generalisation appendix. Nothing here is fitted for a model, and no
diagnostic model is trained or scored. See results/abide2_leakage_note.md for why each step exists.

Outputs (default folder: <a2_dir>/prepared/). All files share the same row order; ROW is the join key.
  abide2_inputs.csv            the 49 notebook inputs, label-free steps only:
                                 - no SUB_ID, rows shuffled        (SUB_ID and the file order carry the diagnosis)
                                 - no instrument / symptom columns (only the notebook inputs are written)
                                 - IQ test-type columns empty      (they depend on the diagnosis; leakfree.py drops them)
                                 - values recoded to the ABIDE I conventions
                                 - QC measures whose scale differs from ABIDE I left empty
                                 - SITE_ID keeps the 'ABIDEII-' prefix, so no ABIDE II site matches an ABIDE I site
  abide2_inputs_cellblank.csv  the same, plus every site x column emptied whose missingness is associated with the
                               diagnosis inside the site (Fisher exact, BH q < ALPHA). This rule reads the ABIDE II
                               labels, so it is test-side preprocessing chosen with test labels; it only removes
                               information. Use it as a sensitivity analysis, or say so if it is the main table.
  abide2_keys.csv              ROW, SUB_ID, site and reporting strata. Never model inputs.
  abide2_labels.csv            ROW, SUB_ID, DX_GROUP (1 = ASD, 2 = TC), kept apart from the inputs.
  cells_tested.csv             every site x column missingness test
  qc_scale_check.csv           ABIDE I vs ABIDE II quantiles of the QC measures
  prep_report.json, check.txt  what was done, and the leak re-check of the two tables

ABIDE I is read for its SUB_ID list, its column names and its input values (QC scale check, value vocabularies).
Its labels are never read.

The ABIDE I pipeline (abide_lab.preprocess_v2) min-max scales and one-hot encodes inside the dataframe it is given.
When a finished ABIDE I model is applied to these tables, the min/max and the dummy columns must come from ABIDE I.

Usage (from final/):
    python -I scripts/abide2_prep.py data_abide2 data_option3/abide.csv
    df = abide2_prep.load_prepared('data_abide2/prepared')              # inputs in the abide.csv dtypes
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # -I drops the script folder from sys.path
import abide2_leak_audit as A   # noqa: E402
import abide_lab as L   # noqa: E402

SEED = 20261205            # row shuffle
ALPHA = 0.05               # BH level of the site x column missingness test
K = 2                      # leakfree.py's exclusive-cell size, reported only
SITE_PREFIX = 'ABIDEII-'
TT = A.TT
HAND = {'1': 'R', '2': 'L', '3': 'Ambi'}     # legend: 1 right, 2 left, 3 mixed; ABIDE I legend: R, L, Ambi
QC_RATIO = (0.5, 2.0)      # median(ABIDE II) / median(ABIDE I) outside this range -> not the same scale
INT_CAT = ('SEX', 'EYE_STATUS_AT_SCAN')
IQ = ('FIQ', 'VIQ', 'PIQ')


# ----------------------------------------------------------------------------- reading
def read_pheno(a2_dir, a1_csv):
    df = pd.read_csv(os.path.join(a2_dir, 'phenotypic', 'ABIDEII_Composite_Phenotypic.csv'), dtype=str,
                     encoding='latin-1')
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(A.clean)
    sub = pd.to_numeric(df['SUB_ID']).astype(int)
    assert sub.is_unique, 'duplicate SUB_ID'
    assert df['DX_GROUP'].isin(['1', '2']).all()
    assert df['SITE_ID'].str.startswith(SITE_PREFIX).all()
    a1_ids = set(pd.to_numeric(pd.read_csv(a1_csv, usecols=['SUB_ID'])['SUB_ID'], errors='coerce').dropna()
                 .astype(int))
    assert not (set(sub) & a1_ids), 'ABIDE I subjects in the composite file'
    return df, sub


def read_qc(a2_dir, sub):
    """One QC row per subject: the earliest session and the first series (session_1 / anat_1, rest_1), which is
    what ABIDE I reports. Subjects outside the composite file (the longitudinal re-scans of ABIDE I) are dropped."""
    qdir = os.path.join(a2_dir, 'quality_metrics_unzipped', 'ABIDEII_MRI_Quality_Metrics')
    vals, picked = {}, {}
    for fname, ren, tag in (('anat_qap.csv', A.QC_ANAT, 'ANAT'), ('functional_qap.csv', A.QC_FUNC, 'FUNC')):
        q = pd.read_csv(os.path.join(qdir, fname), low_memory=False)
        q = q[q['Sub_ID'].isin(set(sub))].sort_values(['Sub_ID', 'Session', 'Series'])
        assert not q.duplicated(['Sub_ID', 'Session', 'Series']).any()
        first = q.drop_duplicates('Sub_ID').set_index('Sub_ID')
        for src, dst in ren.items():
            vals[dst] = pd.to_numeric(sub.map(first[src]), errors='coerce').to_numpy()
        picked[tag + '_QC_ROW'] = sub.map(first['Session'] + '/' + first['Series']).to_numpy()
    return pd.DataFrame(vals, index=sub.index), pd.DataFrame(picked, index=sub.index)


def qc_scale(a1_csv, qc):
    """Quantiles of each QC measure in both releases (input values only). A measure is kept when the ABIDE II
    median lies inside the ABIDE I 5-95 % range and the two medians differ by less than a factor of two."""
    a1 = pd.read_csv(a1_csv, usecols=list(qc.columns), low_memory=False).replace(-9999, np.nan)
    rows = []
    for c in qc.columns:
        x1, x2 = a1[c].astype(float).dropna(), qc[c].dropna()
        lo, med, hi = x1.quantile([.05, .5, .95])
        lo2, med2, hi2 = x2.quantile([.05, .5, .95])
        ratio = med2 / med if med else np.nan
        rows.append(dict(column=c, a1_q05=lo, a1_median=med, a1_q95=hi, a2_q05=lo2, a2_median=med2, a2_q95=hi2,
                         median_ratio=ratio, a2_inside_a1_90=float(((x2 >= lo) & (x2 <= hi)).mean()),
                         same_scale=bool(lo <= med2 <= hi and QC_RATIO[0] <= ratio <= QC_RATIO[1])))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- tables
def numeric(s, name):
    v = pd.to_numeric(s, errors='coerce')
    assert int((v.isna() & s.notna()).sum()) == 0, f'non-numeric values in {name}'
    return v.astype(float)


def build(a2_dir, a1_csv):
    """(inputs, keys, labels, qc_table, absent) in the file order; shuffling comes later."""
    df, sub = read_pheno(a2_dir, a1_csv)
    cols1 = pd.read_csv(a1_csv, nrows=0).columns
    num, cat = L.column_lists(pd.DataFrame(columns=cols1))
    order = [c for c in cols1 if c in set(num) | set(cat)]
    qc, picked = read_qc(a2_dir, sub)
    scale = qc_scale(a1_csv, qc)
    bad_scale = set(scale.loc[~scale.same_scale, 'column'])

    X, absent = pd.DataFrame(index=df.index), []
    for c in order:
        if c == 'SITE_ID':
            X[c] = df[c].astype('string')
        elif c in TT:
            X[c] = pd.array([pd.NA] * len(df), dtype='string')
        elif c in qc.columns:
            X[c] = np.nan if c in bad_scale else qc[c]
        elif c == 'SEX':
            assert df[c].isin(['1', '2']).all()
            X[c] = df[c].astype(int).astype('Int64')
        elif c == 'EYE_STATUS_AT_SCAN':
            assert df[c].dropna().isin(['0', '1', '2']).all()
            X[c] = df[c].where(df[c].isin(['1', '2'])).astype('Int64')     # 0 (SU_2, U_MIA_1) is not in the legend
        elif c == 'HANDEDNESS_CATEGORY':
            assert df[c].dropna().isin(list(HAND)).all()
            X[c] = df[c].map(HAND).astype('string')
        elif c in num and c in df.columns:
            X[c] = numeric(df[c], c)
        else:                                                           # WISC_IV_*, qc raters: not in ABIDE II
            absent.append(c)
            X[c] = np.nan if c in num else pd.array([pd.NA] * len(df), dtype='string')
    keys = pd.DataFrame({'SUB_ID': sub, 'SITE': df['SITE_ID'].str[len(SITE_PREFIX):]})
    keys = pd.concat([keys, picked], axis=1)
    labels = pd.DataFrame({'SUB_ID': sub, 'DX_GROUP': df['DX_GROUP'].astype(int)})
    return X, keys, labels, scale, absent


def cell_tests(X, y, site):
    """Is a column's missingness associated with the diagnosis inside a site? One Fisher test per site x column
    that is partly missing at a site with both groups; BH over all of them."""
    rows = []
    for col in X.columns:
        if col == 'SITE_ID':
            continue
        miss = X[col].isna().to_numpy()
        for s in np.unique(site):
            m = site == s
            n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
            a, t = int((miss & m & (y == 1)).sum()), int((miss & m & (y == 0)).sum())
            if a + t == 0 or a + t == n1 + n0 or min(n1, n0) < K:
                continue                    # one state for the whole site, or a single-group site
            excl = any(u >= K and v == 0 for u, v in ((a, t), (t, a), (n1 - a, n0 - t), (n0 - t, n1 - a)))
            rows.append(dict(site=s, column=col, missing_asd=a, missing_tc=t, n_asd=n1, n_tc=n0,
                             p=fisher_exact([[a, n1 - a], [t, n0 - t]])[1], exclusive_k2=excl))
    cells = pd.DataFrame(rows)
    cells['q'] = A.bh(cells['p'])
    cells['blank'] = cells['q'] < ALPHA
    return cells.sort_values('p').reset_index(drop=True)


def blank(X, site, cells):
    out = X.copy()
    for s, col in cells.loc[cells.blank, ['site', 'column']].itertuples(index=False):
        out.loc[site == s, col] = pd.NA if str(out[col].dtype) in ('string', 'Int64') else np.nan
    return out


def iq_pattern(X):
    return np.array([''.join(f'{c[0]}{int(v)}' for c, v in zip(IQ, r)) for r in X[list(IQ)].isna().to_numpy()])


def load_prepared(prep_dir, cellblank=False, with_labels=False):
    """The prepared inputs with abide.csv dtypes (SEX and EYE_STATUS_AT_SCAN as integers, so that their one-hot
    names match ABIDE I). DX_GROUP is added only on request."""
    name = 'abide2_inputs_cellblank.csv' if cellblank else 'abide2_inputs.csv'
    head = pd.read_csv(os.path.join(prep_dir, name), nrows=0).columns
    num, cat = L.column_lists(pd.DataFrame(columns=head))
    dtype = {c: ('Int64' if c in INT_CAT else 'string') for c in cat}
    dtype.update({c: float for c in num})
    df = pd.read_csv(os.path.join(prep_dir, name), dtype=dtype)
    if with_labels:
        lab = pd.read_csv(os.path.join(prep_dir, 'abide2_labels.csv'))
        assert (lab['ROW'] == df['ROW']).all()
        df['DX_GROUP'] = lab['DX_GROUP'].to_numpy()
    return df


# ----------------------------------------------------------------------------- checks
def process_signal(X, y, site):
    """How much label information the missingness alone carries (audit-style, not a diagnostic model)."""
    F = X.drop(columns=['SITE_ID']).isna().astype(float)
    F = F.loc[:, F.nunique() > 1].to_numpy()
    state = np.array([''.join(map(str, r.astype(int))) for r in F])
    over, _ = A.cv_auc(F, y, site)
    obs, null, p = A.perm_process(state, site, y)
    return dict(flags_auc=over, within_obs=obs, within_null=null, within_p=p, n_flags=int(F.shape[1]))


def check(prep_dir, a1_csv, say):
    lab = pd.read_csv(os.path.join(prep_dir, 'abide2_labels.csv'))
    keys = pd.read_csv(os.path.join(prep_dir, 'abide2_keys.csv'))
    y, site = (lab['DX_GROUP'] == 1).astype(int).to_numpy(), keys['SITE'].to_numpy()
    two = keys['TWO_GROUP_SITE'].to_numpy()
    cols1 = pd.read_csv(a1_csv, nrows=0).columns
    num, cat = L.column_lists(pd.DataFrame(columns=cols1))
    a1 = pd.read_csv(a1_csv, usecols=num + cat, low_memory=False).replace(-9999, np.nan)
    res = {}
    for cb in (False, True):
        name = 'cellblank' if cb else 'inputs'
        X = load_prepared(prep_dir, cellblank=cb)
        assert list(X.columns) == ['ROW'] + [c for c in cols1 if c in set(num) | set(cat)], 'schema'
        assert (X['ROW'] == np.arange(len(X))).all() and (keys['ROW'] == X['ROW']).all()
        say(f'\n[{name}] {X.shape[0]} rows, {X.shape[1] - 1} input columns, same names and order as abide.csv')
        for c in cat:                                   # value vocabularies, cleaned the way preprocess_v2 does
            if c == 'SITE_ID':
                assert not set(L._clean_cat(X[c]).dropna()) & set(L._clean_cat(a1[c]).dropna()), 'site collision'
                continue
            new = set(L._clean_cat(X[c]).dropna()) - set(L._clean_cat(a1[c]).dropna())
            assert not new, f'{c}: values unknown to ABIDE I {new}'
        say('  categorical values are all ABIDE I values; no ABIDE II site code equals an ABIDE I site code')
        outside = {c: int(((X[c] < a1[c].min()) | (X[c] > a1[c].max())).sum()) for c in num if X[c].notna().any()}
        say(f'  numeric values outside the ABIDE I min-max range: {({c: n for c, n in outside.items() if n} or "none")}')
        order_auc, _ = A.cv_auc(X['ROW'].to_numpy(float), y, site)
        say(f'  row order alone: AUROC {order_auc:.3f}')
        sig = process_signal(X.drop(columns=['ROW']), y, site)
        sig2 = process_signal(X.drop(columns=['ROW'])[two], y[two], site[two])
        say(f'  missing flags alone ({sig["n_flags"]} flags): AUROC {sig["flags_auc"]:.3f} all sites, '
            f'{sig2["flags_auc"]:.3f} two-group sites')
        say(f'  missing pattern inside sites: {sig["within_obs"]:.3f} vs permutation null {sig["within_null"]:.3f} '
            f'(p {sig["within_p"]:.3f})')
        per = {}
        for s in sorted(set(keys.loc[keys.CELL_FLAGGED_SITE, 'SITE'])):
            m = site == s
            F = X.drop(columns=['ROW', 'SITE_ID'])[m].isna().astype(int)
            state = np.array([''.join(map(str, r)) for r in F.loc[:, F.nunique() > 1].to_numpy()])
            per[s] = A.perm_process(state if len(state[0]) else np.zeros(m.sum(), int), site[m], y[m])
            say(f'    {s}: {per[s][0]:.3f} vs {per[s][1]:.3f} (p {per[s][2]:.3f})')
        cells = cell_tests(X.drop(columns=['ROW']), y, site)
        say(f'  site x column missingness tests: {len(cells)}, q < {ALPHA}: {int(cells.blank.sum())}, '
            f'smallest p {cells.p.min():.2g}')
        res[name] = dict(row_order_auc=order_auc, all_sites=sig, two_group_sites=sig2,
                         flagged_sites={s: dict(obs=v[0], null=v[1], p=v[2]) for s, v in per.items()},
                         cells_q_below_alpha=int(cells.blank.sum()), outside_abide1_range=outside)
    return res


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


# ----------------------------------------------------------------------------- main
def main(a2_dir, a1_csv, out=None):
    out = out or os.path.join(a2_dir, 'prepared')
    os.makedirs(out, exist_ok=True)
    lines = []

    def say(s):
        print(s)
        lines.append(s)

    X, keys, labels, scale, absent = build(a2_dir, a1_csv)
    perm = np.random.RandomState(SEED).permutation(len(X))            # the file is sorted by site and diagnosis
    X, keys, labels = (d.iloc[perm].reset_index(drop=True) for d in (X, keys, labels))
    y, site = (labels['DX_GROUP'] == 1).astype(int).to_numpy(), keys['SITE'].to_numpy()

    cells = cell_tests(X, y, site)
    Xb = blank(X, site, cells)
    flagged = sorted(set(cells.loc[cells.blank, 'site']))
    by_site = pd.DataFrame({'site': site, 'y': y}).groupby('site').y.agg(['sum', 'size'])
    two = set(by_site.index[(by_site['sum'] >= K) & (by_site['size'] - by_site['sum'] >= K)])
    keys['N_SITE'] = keys['SITE'].map(by_site['size'])
    keys['TWO_GROUP_SITE'] = keys['SITE'].isin(two)
    keys['CELL_FLAGGED_SITE'] = keys['SITE'].isin(flagged)
    keys['IQ_MISS_PATTERN'] = iq_pattern(X)
    keys['STRATUM'] = keys['SITE'] + '|' + keys['IQ_MISS_PATTERN']
    for d in (X, Xb, keys, labels):
        d.insert(0, 'ROW', np.arange(len(d)))

    files = {'abide2_inputs.csv': X, 'abide2_inputs_cellblank.csv': Xb, 'abide2_keys.csv': keys,
             'abide2_labels.csv': labels, 'cells_tested.csv': cells, 'qc_scale_check.csv': scale}
    for name, d in files.items():
        d.to_csv(os.path.join(out, name), index=False)

    say(f'ABIDE II prepared: {len(X)} subjects, {keys.SITE.nunique()} sites, row shuffle seed {SEED}')
    say(f'columns not in ABIDE II (left empty): {len(absent)} {absent}')
    say(f'IQ test-type columns left empty: {list(TT)}')
    say('QC measures left empty (scale differs from ABIDE I): ' + str(list(scale.loc[~scale.same_scale, "column"])))
    say(scale.round(4).to_string(index=False))
    qc_rows = {c: keys[c].value_counts(dropna=False).to_dict() for c in ('ANAT_QC_ROW', 'FUNC_QC_ROW')}
    say(f'QC row used per subject: {qc_rows}')
    say(f'\nsingle-group sites: {sorted(set(site) - two)}')
    say(f'site x column missingness tests: {len(cells)}; q < {ALPHA}: {int(cells.blank.sum())}; '
        f'exclusive by the leakfree.py rule (K = {K}): {int(cells.exclusive_k2.sum())}')
    say(cells[(cells.q < .2) | cells.exclusive_k2].to_string(index=False))
    changed = {c: int((X[c].notna() & Xb[c].isna()).sum()) for c in X.columns if (X[c].notna() & Xb[c].isna()).any()}
    say(f'values emptied in abide2_inputs_cellblank.csv: {changed}')

    res = check(out, a1_csv, say)
    report = dict(n=len(X), seed=SEED, alpha=ALPHA, absent_columns=absent, test_type_columns_emptied=list(TT),
                  qc_emptied=list(scale.loc[~scale.same_scale, 'column']), qc_row_used=qc_rows,
                  single_group_sites=sorted(set(site) - two), cells_tested=len(cells),
                  cells_blanked=cells.loc[cells.blank].to_dict('records'), values_emptied=changed, check=res,
                  sha256={n: sha256(os.path.join(out, n)) for n in files})
    with open(os.path.join(out, 'prep_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    with open(os.path.join(out, 'check.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    say('\ndone')


if __name__ == '__main__':
    main(*sys.argv[1:4])
