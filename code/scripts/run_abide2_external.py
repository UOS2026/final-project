"""ABIDE II external test of the leak-free models (results/final_test/PLAN.md section 8; report appendix).

Every model is fit once per seed on the 222 ABIDE I training rows, with the settings of the ABIDE I test
(scripts/run_final_test.py).  The same fit predicts the ABIDE I validation + test rows and the ABIDE II subjects
(two input tables: 'main' = label-free preparation, 'cellblank' = sensitivity table whose three label-associated
site x column cells were emptied with the ABIDE II labels in view).  ABIDE II is never used for fitting, selection,
calibration or thresholds.

Gates
  1. before any ABIDE II label is read: the ABIDE I predictions of the same fit must equal the ones stored by the
     test run (final_test_preds.pkl), and the validation AUROC must match the repository value within .005
  2. after scoring: the five models whose ABIDE II transfer AUROC is already in the repository must reproduce it
     within .005 (reported, with the cause, if not)

How rows of a site that is not in the ABIDE I training rows are handled is not changed here: each pipeline does to
the ABIDE II rows what it does to an ABIDE I site without training rows (see the comments at ext_*).

Usage (from final/):
    python -I scripts/run_abide2_external.py data_option3/abide.csv results/final_test --predict-only
    python -I scripts/run_abide2_external.py data_option3/abide.csv results/final_test
Code by Claude (on request).
"""
import argparse
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('PYTHONWARNINGS', 'ignore')
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'nb_builders'))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import run_final_test as R  # noqa: E402

PREP = os.path.join(ROOT, 'data_abide2', 'prepared')
TABLES = ('main', 'cellblank')
ONE_GROUP = ('KUL_3', 'NYU_2')
GATE, SEEDS = 0.005, range(5)
RES, PREDS, GATELOG = 'abide2_external.csv', 'abide2_external_preds.pkl', 'abide2_external_gate.csv'
BASELINE = 'L1 baseline (zero fill + MLP)'
REF_RF = 'ref RF (scikit-learn, nm_harness.ref_rf)'
MEMBER_NAMES = {'glm': 'member S (average of 12 quadratic GLMs), alone', 'pat': 'member T (pattern submodels), alone',
                'H': 'member H (site-hierarchical Gaussian), alone'}
MEMBER_VAL = {'glm': [0.6292, 0.7034, 0.6261, 0.7150, 0.6758], 'pat': [0.6289, 0.7222, 0.6613, 0.7203, 0.6474],
              'H': [0.6477, 0.6974, 0.6562, 0.6935, 0.6931]}        # scripts/reproduce_sth.py EXPECTED
HARNESS = {'L5': 'L5 quadratic GLM (7 coefficients)', 'L6': 'L6 PCF (fractional descent)',
           'L7': 'L7 PC-GLM (strict pairs)', 'RF': REF_RF}
CCNAME = {'L8': 'L8 plain forest', 'L9': 'L9 chance-corrected site-penalty forest, mu=4'}
L10 = 'L10 typicality distance (IQ3, label-free)'


# ----------------------------------------------------------------------------- ABIDE II inputs (no label is read)
def a2_typed(cellblank):
    """Prepared ABIDE II inputs with the abide.csv dtypes (for the S+T+H pipeline, the baseline and L10)."""
    import abide2_prep as P2
    return P2.load_prepared(PREP, cellblank=cellblank).drop(columns='ROW')


def a2_str(cellblank):
    """Prepared ABIDE II inputs as strings + the site of every row, as scripts/run_abide2_check.abide2 reads them
    (that function also loads the labels; this one does not)."""
    df = pd.read_csv(os.path.join(PREP, 'abide2_inputs_cellblank.csv' if cellblank else 'abide2_inputs.csv'), dtype=str)
    keys = pd.read_csv(os.path.join(PREP, 'abide2_keys.csv'))
    assert (keys.ROW.to_numpy() == df.ROW.astype(int).to_numpy()).all()
    return df, keys.SITE.astype(str).to_numpy()


def same(a, b):
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


# ----------------------------------------------------------------------------- S+T+H members
def ext_preprocess_v2(T, d1, d2, clean_cats=True, derived=True, indicators=True):
    """sth_lib.sth_preprocess_v2 applied to the table d2 with the min/max, the dummy columns and the missing-indicator
    columns of the ABIDE I table d1.  A category that ABIDE I does not have (every ABIDE II site) gives zeros in all
    dummy columns of that variable; a missing category gives NaN, as in sth_preprocess_v2."""
    num_cols, cat_cols = T.sth_column_lists(d1)

    def nums(d):
        num = d[num_cols].astype(float).copy()
        if derived:
            num['VIQ_minus_PIQ'] = num['VIQ'] - num['PIQ']
            num['FIQ_minus_meanVP'] = num['FIQ'] - num[['VIQ', 'PIQ']].mean(axis=1, skipna=False)
        return num

    def cats(d, col):
        v = T.sth_clean_cat(d[col]) if clean_cats else d[col].astype('string')
        return v.str.lower() if clean_cats and col.endswith('_TEST_TYPE') else v

    n1, n2 = nums(d1), nums(d2)
    lo, hi = n1.min(), n1.max()
    parts = [((n2 - lo) / (hi - lo)).replace([np.inf, -np.inf], np.nan)]
    for col in cat_cols:
        v2 = cats(d2, col)
        c1 = pd.get_dummies(cats(d1, col), prefix=col, dtype=float).columns
        oh = pd.get_dummies(v2, prefix=col, dtype=float).reindex(columns=c1, fill_value=0.0)
        oh[v2.isna().to_numpy()] = np.nan
        parts.append(oh)
    if indicators:
        def ind(d, n):
            cm = pd.DataFrame({c: (T.sth_clean_cat(d[c]) if clean_cats else d[c]).isna().to_numpy() for c in cat_cols},
                              index=n.index)
            return pd.concat([n.isna(), cm], axis=1)
        i1, i2 = ind(d1, n1), ind(d2, n2)
        parts.append(i2[i1.columns[i1.any().to_numpy()]].astype(float).add_prefix('MISS_'))
    return pd.concat(parts, axis=1)


def ext_notebook_preprocess(T, d1, d2):
    """reproduce_sth.notebook_preprocess applied to d2 with the min/max and the dummy columns of d1."""
    num_cols, cat_cols = T.sth_column_lists(d1)
    n1, n2 = d1[num_cols].astype(float), d2[num_cols].astype(float)
    lo, hi = n1.min(), n1.max()
    parts = [((n2 - lo) / (hi - lo)).replace([np.inf, -np.inf], np.nan)]
    for col in cat_cols:
        v2 = d2[col].astype('string')
        c1 = pd.get_dummies(d1[col].astype('string'), prefix=col, dtype=float).columns
        oh = pd.get_dummies(v2, prefix=col, dtype=float).reindex(columns=c1, fill_value=0.0)
        oh[v2.isna().to_numpy()] = np.nan
        parts.append(oh)
    return pd.concat(parts, axis=1)


def apply_cells(T, d2, cells):
    """The leak-free rule of the seed (site x column cells found in the ABIDE I training rows) applied to another
    table.  The cells are keyed by the ABIDE I site code, so no ABIDE II row matches; returns the number emptied."""
    out, n = d2.copy(), 0
    site = T.sth_clean_cat(d2['SITE_ID']).astype(str)
    for s, col, _ in cells:
        m = (site == s).to_numpy()
        n += int(out.loc[m, col].notna().sum())
        out.loc[m, col] = np.nan
    return out, n


def job_sth(a):
    csv, seed = a
    import reproduce_sth as RS
    T = RS.T
    df, y = R.load(csv)
    n1 = len(y)
    tr, va, te = R.split(n1, seed)
    ctx = T.sth_context(df, y, tr)                          # ABIDE I context, exactly as in the test run
    d1, cells = ctx['d'], T.sth_detect_cells(df, y, tr)
    tabs, emptied = [], 0
    for cb in (False, True):
        d2, n = apply_cells(T, a2_typed(cb), cells)
        tabs.append(d2)
        emptied += n
    n2 = len(tabs[0])
    cuts = [0, n1, n1 + n2, n1 + 2 * n2]
    info = dict(seed=seed, cells_in_rule=len(cells), abide2_values_emptied_by_rule=emptied)
    site_cols_nonzero = 0
    for k, kw in T.STH_FEATURES.items():
        X1, cols = ctx[k]
        assert same(ext_preprocess_v2(T, d1, d1, **kw)[cols].to_numpy(float), X1), 'preprocessing self-check'
        X2 = [ext_preprocess_v2(T, d1, d2, **kw)[cols].to_numpy(float) for d2 in tabs]
        sc = [i for i, c in enumerate(cols) if c.startswith('SITE_ID_')]
        site_cols_nonzero += int(sum(np.nansum(x[:, sc] != 0) for x in X2))
        ctx[k] = (np.vstack([X1] + X2), cols)
    raw2 = []
    for d2 in tabs:
        r = np.array(d2[T.STH_KEY4].astype(float).to_numpy(), copy=True)
        r[:, 3] = np.log(r[:, 3])
        raw2.append(r)
    raw = np.vstack([ctx['raw']] + raw2)
    zh = (raw - np.nanmean(raw[tr], 0)) / np.nanstd(raw[tr], 0)
    assert same(zh[:n1], ctx['Zh'])
    site1 = ctx['site']
    site = np.concatenate([site1] + [d2['SITE_ID'].astype(str).to_numpy() for d2 in tabs])   # 'ABIDEII-...' codes
    assert not set(site[n1:]) & set(site1)
    codes, si = np.unique(site, return_inverse=True)
    ctx.update(raw=raw, Zh=zh, site=site, si=np.asarray(si).ravel(), n_sites=len(codes),
               y=np.concatenate([y, np.full(2 * n2, -1)]))
    info['site_dummies_nonzero_in_abide2'] = site_cols_nonzero

    # --- two functions of sth_lib act on all rows at once; here they are wrapped so that the ABIDE I rows get
    # exactly the values of the original call and the other rows get the rule for a site without training rows
    orig_apply = T.sth_apply_imputer

    def apply_split(imp, X, how):
        X = np.asarray(X, float)
        if len(X) != cuts[-1]:
            return orig_apply(imp, X, how)
        # one transform call per table: the posterior-sampling imputers draw random numbers in transform, and the
        # draws for the ABIDE I rows must not depend on the rows that follow
        return np.vstack([orig_apply(imp, X[i:j], how) for i, j in zip(cuts[:-1], cuts[1:])])

    def combat_ext(X, trr, _site, yy, cont):
        """sth_lib.sth_combat with its parameters estimated on the ABIDE I table only (as in the original run).
        Rows after the ABIDE I table get what the original gives a site with no training row: location shift gbar
        (the mean site effect), scale 1."""
        X = X.copy()
        st = site1[trr]
        sites = np.unique(site1)
        for j in np.flatnonzero(cont):
            v = X[trr, j]
            A = np.column_stack([np.ones(len(trr)), yy[trr]])
            coef, *_ = np.linalg.lstsq(A, v, rcond=None)
            r = v - A @ coef
            sd = r.std() if r.std() > 0 else 1.0
            z = r / sd
            g_hat = np.array([z[st == s].mean() if np.any(st == s) else 0.0 for s in sites])
            d_hat = np.array([z[st == s].var() if np.sum(st == s) > 1 else 1.0 for s in sites])
            n_s = np.array([np.sum(st == s) for s in sites])
            gbar, t2 = g_hat.mean(), max(g_hat.var(), 1e-6)
            g_star = (n_s * t2 * g_hat + d_hat * gbar) / (n_s * t2 + d_hat)
            m, v2 = d_hat.mean(), max(d_hat.var(), 1e-6)
            lam, theta = m * m / v2 + 2, m ** 3 / v2 + m
            ss = np.array([np.sum((z[st == s] - g) ** 2) for s, g in zip(sites, g_star)])
            d_star = (theta + 0.5 * ss) / (n_s / 2 + lam - 1)
            d_star = np.where(n_s > 0, d_star, 1.0)
            idx = np.searchsorted(sites, site1)
            X[:n1, j] = coef[0] + (X[:n1, j] - coef[0] - sd * g_star[idx]) / np.sqrt(d_star[idx])
            X[n1:, j] = coef[0] + (X[n1:, j] - coef[0] - sd * gbar)
        return X

    T.sth_apply_imputer, T.sth_combat = apply_split, combat_ext
    pred = np.r_[va, te, np.arange(n1, cuts[-1])]
    V = T.sth_members(ctx, tr, pred, seed, n_trees=1000, n_mi=5)

    # H at a site without training rows: offset 0 (and the prior covariance T as its uncertainty)
    m = T.sth_hier_fit(ctx['Zh'][tr], y[tr], ctx['si'][tr], ctx['n_sites'], 0.5, n_iter=5)
    new = np.unique(ctx['si'][n1:])
    info['H_max_abs_offset_at_new_sites'] = float(np.abs(m['b'][new]).max())
    info['H_new_site_covariances_identical'] = bool(np.allclose(m['V'][new], m['V'][new[0]]))
    k = len(va) + len(te)
    return ('sth', seed), ({mm: v[:k] for mm, v in V.items()}, {mm: v[k:k + n2] for mm, v in V.items()},
                           {mm: v[k + n2:] for mm, v in V.items()}, info)


def job_baseline(a):
    csv, seed = a
    import reproduce_sth as RS
    T = RS.T
    df, y = R.load(csv)
    n1 = len(y)
    tr, va, te = R.split(n1, seed)
    d1 = T.sth_leakfree_df(df, y, tr)
    cells = T.sth_detect_cells(df, y, tr)
    X1 = RS.notebook_preprocess(d1)
    keep = [c for c in X1.columns if not c.startswith(T.STH_TT)]
    assert same(ext_notebook_preprocess(T, d1, d1)[keep].to_numpy(float), X1[keep].to_numpy(float))
    X2 = [ext_notebook_preprocess(T, d1, apply_cells(T, a2_typed(cb), cells)[0])[keep].fillna(0.0).to_numpy()
          for cb in (False, True)]
    X1 = X1[keep].fillna(0.0).to_numpy()
    m = RS.train_mlp(X1[tr], y[tr], X1[va], y[va], seed)          # early stopping on the ABIDE I validation rows
    p = lambda X: m.predict_proba(X)[:, 1]
    return ('base', seed), (p(X1[np.r_[va, te]]), p(X2[0]), p(X2[1]), {})


# ----------------------------------------------------------------------------- harness models and the forests
def harness_blocks(seed):
    """Leak-free harness inputs of ABIDE I and the two ABIDE II tables in one column layout (as nm_harness.data)."""
    import run_abide2_check as ac
    import run_hg_boost as hg
    import run_kp_trees as kp
    import run_pn_boost as pn
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    n1 = len(y)
    tr, va, te = pn.random_split(n1, seed)
    X1, names = pn.features(pn.harmonise(df, pn.detect_cells(df, y, tr)), 'leakfree')
    blocks, sites = [], []
    for cb in (False, True):
        d2, s2 = a2_str(cb)
        blocks.append(ac.align(d2, names))
        sites.append(s2)
    X, names2 = kp.augment(np.vstack([X1] + blocks), names, tr, np.concatenate([y, np.zeros(2 * len(s2), int)]),
                           np.concatenate([site] + sites), d['n_num'], ('gap', 'dev_iq'))
    return dict(X=X, names=names2, y=y, site=site, site_all=np.concatenate([site] + sites), n1=n1, n2=len(s2),
                tr=tr, va=va, te=te)


def job_harness(a):
    which, seed = a
    import nm_harness as H
    D = H.data(seed)
    b = harness_blocks(seed)
    n1, n2 = b['n1'], b['n2']
    assert np.array_equal(D['tr'], b['tr']) and same(b['X'][:n1 + n2], D['X']), 'harness inputs differ from the cache'
    D2 = dict(D)
    D2['X'], D2['site'] = b['X'], b['site_all']
    yy = np.full(len(b['X']), np.nan)
    yy[b['tr']] = D['y'][b['tr']]                            # only the training labels are visible to the model
    D2['y'], D2['q2'] = yy, np.arange(n1, len(b['X']))
    if which == 'L5':
        s = H.ref_glm(D2)
    elif which == 'L6':
        import run_nm_ablation as A
        s = A.forest(D2, 'cmh', 'frac', 'conditional')
    elif which == 'L7':
        import run_nm_pcglm as G
        s = G.pc_glm(D2)
    else:
        s = H.ref_rf(D2)
    s = np.asarray(s, float)
    site_cols = [i for i, k in enumerate(D['kind']) if k == 'site']
    info = dict(seed=seed, site_onehot_nonzero_in_abide2=int(np.nansum(b['X'][n1:][:, site_cols] != 0)))
    return (which, seed), (s[np.r_[b['va'], b['te']]], s[n1:n1 + n2], s[n1 + n2:], info)


def job_cc(a):
    which, seed = a
    import run_cc_trees as cc
    import run_kp_trees as kp
    b = harness_blocks(seed)
    n1, n2, tr = b['n1'], b['n2'], b['tr']
    mu, corrected = (0.0, False) if which == 'L8' else (4.0, True)
    B = kp.site_onehot(b['site'][tr])                         # the site penalty sees the training rows only
    ev = np.r_[b['va'], b['te'], np.arange(n1, len(b['X']))]
    m = cc.CCEnsemble([('hyper', B, 0.0, mu)] if mu else [], cc=corrected, site_oh=B, seed=seed,
                      **cc.MODE).fit(b['X'][tr], b['y'][tr].astype(float), b['X'][ev], None)
    s = np.asarray(m.Fv, float)
    k = len(b['va']) + len(b['te'])
    return (which, seed), (s[:k], s[k:k + n2], s[k + n2:], {})


def job_typical(a):
    csv, seed = a
    import abide_lab as L
    import leakfree as LFm
    df = L.load_raw(csv)
    n1 = len(df)
    tr, va, te = L.random_split(n1, seed)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    d = LFm.leakfree_df(df, tr)
    tabs = [d] + [a2_typed(cb) for cb in (False, True)]
    n2 = len(tabs[1])
    num = lambda c: np.concatenate([t[c].astype(float).to_numpy() for t in tabs])
    la = np.log(num('AGE_AT_SCAN'))
    la = la - la[tr].mean()
    C = np.column_stack([np.ones(len(la)), la, la ** 2, (num('SEX') == 1).astype(float)])
    X = np.column_stack([num('FIQ'), num('VIQ'), num('PIQ')])
    Z, Rm = R._td_stage1(X, C, tr[y[tr] == 0])
    s = R._td_score(Z, Rm)
    return ('L10', seed), (s[np.r_[va, te]], s[n1:n1 + n2], s[n1 + n2:], {})


# ----------------------------------------------------------------------------- scoring
def a2_metrics(y2, site2, s, rule):
    import run_pn_boost as pn
    two = ~np.isin(site2, ONE_GROUP)
    acc = {'prob': lambda v: v > .5, 'logit': lambda v: v > 0}.get(rule)
    return dict(auc=roc_auc_score(y2, s), acc=(acc(s) == y2).mean() if acc else np.nan,
                within_site_auc=pn.within_site_auroc(y2, s, site2), auc_excl_asd_only_sites=roc_auc_score(y2[two], s[two]))


def summarize(out):
    r = pd.read_csv(os.path.join(out, RES))
    rows = []
    for (inp, m), g in r.groupby(['inputs', 'model'], sort=False):
        g = g.set_index('seed')
        row = dict(model=m, inputs=inp, n_seeds=len(g))
        for c in ('auc', 'acc', 'within_site_auc', 'auc_excl_asd_only_sites', 'abide1_val_auc', 'abide1_test_auc'):
            row[c + '_mean'], row[c + '_sd'] = g[c].mean(), g[c].std()
        b = r[(r.inputs == inp) & (r.model == BASELINE)].set_index('seed')
        if m != BASELINE and len(b) == 5 and len(g) == 5:
            for c in ('auc', 'within_site_auc'):
                d = (g[c] - b[c]).to_numpy()
                row[f'{c}_minus_baseline'], row[f'{c}_seeds_above'] = d.mean(), int((d > 0).sum())
                row[f'{c}_paired_p'] = stats.ttest_1samp(d, 0).pvalue
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(out, 'abide2_external_summary.csv'), index=False)
    pd.set_option('display.width', 260)
    pd.set_option('display.max_columns', 40)
    show = ['model', 'abide1_val_auc_mean', 'abide1_test_auc_mean', 'auc_mean', 'auc_sd', 'within_site_auc_mean',
            'auc_excl_asd_only_sites_mean', 'acc_mean', 'auc_minus_baseline', 'auc_seeds_above']
    for inp in TABLES:
        print(f'\nABIDE II, {inp} table: mean over seeds 0-4')
        print(s[s.inputs == inp][show].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('out')
    ap.add_argument('--predict-only', action='store_true', help='fits + gate 1; no ABIDE II label is read')
    ap.add_argument('--jobs', type=int, default=14)
    a = ap.parse_args()
    res_file = os.path.join(a.out, RES)
    if os.path.exists(res_file) and not a.predict_only:
        sys.exit(f'{res_file} exists: ABIDE II was already scored. Nothing is scored twice.')
    import sklearn
    print(f'versions: python {sys.version.split()[0]} numpy {np.__version__} pandas {pd.__version__} sklearn '
          f'{sklearn.__version__} | predict_only={a.predict_only} | {time.strftime("%Y-%m-%d %H:%M:%S")}', flush=True)

    keys = pd.read_csv(os.path.join(PREP, 'abide2_keys.csv'))
    ids1 = set(pd.to_numeric(pd.read_csv(a.csv, usecols=['SUB_ID'])['SUB_ID'], errors='coerce').dropna().astype(int))
    assert len(keys) == 1114 and not set(keys.SUB_ID) & ids1
    print(f'ABIDE II: {len(keys)} subjects, {keys.SITE.nunique()} sites, SUB_ID {keys.SUB_ID.min()}-{keys.SUB_ID.max()}; '
          f'subjects that share a SUB_ID with ABIDE I (the 38 longitudinal re-scans would): 0', flush=True)
    site2 = keys.SITE.astype(str).to_numpy()

    pp = os.path.join(a.out, PREDS)
    P = pickle.load(open(pp, 'rb')) if os.path.exists(pp) else {}
    jobs = []
    for s in SEEDS:
        jobs += [(job_sth, (a.csv, s))] if ('sth', s) not in P else []
        jobs += [(job_baseline, (a.csv, s))] if ('base', s) not in P else []
        jobs += [(job_harness, (w, s)) for w in HARNESS if (w, s) not in P]
        jobs += [(job_cc, (w, s)) for w in CCNAME if (w, s) not in P]
        jobs += [(job_typical, (a.csv, s))] if ('L10', s) not in P else []
    if jobs:
        t0 = time.time()
        print(f'{len(jobs)} prediction jobs on {a.jobs} workers', flush=True)
        with ProcessPoolExecutor(a.jobs) as ex:
            for fu in [ex.submit(f, arg) for f, arg in jobs]:
                k, v = fu.result()
                P[k] = v
                pickle.dump(P, open(pp, 'wb'))
        print(f'predictions done in {time.time() - t0:.0f} s', flush=True)

    # ------------------------------------------------------------------ gate 1 (ABIDE I only)
    df, y = R.load(a.csv)
    old = pickle.load(open(os.path.join(a.out, R.PREDS), 'rb'))
    done = pd.read_csv(os.path.join(a.out, R.RES)).set_index(['model', 'seed'])
    nv = len(R.split(len(y), 0)[1])
    gate = []

    def gate1(name, new_by_seed, old_by_seed, expect_val, val_scores):
        diff = max(float(np.abs(np.asarray(new_by_seed[s], float) - np.asarray(old_by_seed[s], float)).max())
                   for s in SEEDS) if old_by_seed is not None else np.nan
        val = np.array([roc_auc_score(y[R.split(len(y), s)[1]], val_scores[s][:nv]) for s in SEEDS])
        d = val.mean() - float(np.mean(expect_val))
        ok = abs(d) <= GATE and (old_by_seed is None or diff <= 1e-6)
        gate.append(dict(gate='1 ABIDE I', model=name, inputs='', repo=float(np.mean(expect_val)), got=val.mean(), diff=d,
                         max_abs_pred_diff=diff, passed=ok, predict_only=a.predict_only))
        print(f'[gate 1 {"PASS" if ok else "FAIL"}] {name}: ABIDE I val AUROC {val.mean():.4f} vs {np.mean(expect_val):.4f}'
              + (f', largest difference to the stored ABIDE I predictions {diff:.2e}' if old_by_seed is not None else ''),
              flush=True)
        return ok

    exp = lambda name: [done.loc[(name, s), 'val_auc'] for s in SEEDS]
    units = []          # (name, {table: {seed: scores}}, accuracy rule, {seed: ABIDE I val+test scores})
    import reproduce_sth as RS
    # S+T+H read-outs
    ok_members = all(gate1(f'S+T+H member {m} (predictions)', {s: P[('sth', s)][0][m] for s in SEEDS},
                           {s: old[('sth', s, 'eval', None)][m] for s in SEEDS},
                           MEMBER_VAL.get(m, [.6415, .6303, .6510, .7002, .6722]),
                           {s: P[('sth', s)][0][m] for s in SEEDS}) for m in ('glm', 'pat', 'rf', 'H'))
    if ok_members:
        for fam, mem in R.FAMILIES.items():
            ps, team, a1p, a1t = {t: {} for t in TABLES}, {t: {} for t in TABLES}, {}, {}
            for s in SEEDS:
                tr = R.split(len(y), s)[0]
                O = {m: np.zeros(len(tr)) for m in mem}
                for k, (_, b) in enumerate(RS.T.sth_folds(y[tr], s)):
                    for m in mem:
                        O[m][b] = old[('sth', s, 'oof', k)][m]
                a1p[s], _ = R.per_subject(mem, O, P[('sth', s)][0], y[tr])
                a1t[s] = R.team_rank(mem, P[('sth', s)][0], nv)
                for ti, t in enumerate(TABLES):
                    V2 = P[('sth', s)][1 + ti]
                    ps[t][s], _ = R.per_subject(mem, O, V2, y[tr])
                    team[t][s] = np.mean([rankdata(V2[m]) / len(V2[m]) for m in mem], 0)
            if len(mem) == 1:
                if gate1(fam, a1p, None, exp(fam), a1p):
                    units.append((fam, ps, 'prob', a1p))
            else:
                if gate1(fam + ', per-subject', a1p, None, exp(fam + ', per-subject'), a1p):
                    units.append((fam + ', per-subject', ps, 'prob', a1p))
                if gate1(fam + ', team rank average', a1t, None, exp(fam + ', team rank average'), a1t):
                    units.append((fam + ', team rank average', team, None, a1t))
        for m, name in MEMBER_NAMES.items():
            units.append((name, {t: {s: P[('sth', s)][1 + ti][m] for s in SEEDS} for ti, t in enumerate(TABLES)}, None,
                          {s: P[('sth', s)][0][m] for s in SEEDS}))
    simple = [('base', BASELINE, 'prob')] + [(k, n, {'L5': 'logit'}.get(k)) for k, n in HARNESS.items()] \
        + [(k, n, 'logit') for k, n in CCNAME.items()] + [('L10', L10, None)]
    ref = pd.read_csv(os.path.join(ROOT, 'results', 'new_models', 'reference.csv'))
    ref_rf_val = ref[ref.model == 'RF (scikit-learn)'].sort_values('seed').val_auc.to_numpy()
    for key, name, rule in simple:
        new = {s: P[(key, s)][0] for s in SEEDS}
        if key == 'RF':
            ok = gate1(name, new, None, ref_rf_val, new)
        else:
            ok = gate1(name, new, {s: old[(key, s)] for s in SEEDS}, exp(name), new)
        if ok:
            units.append((name, {t: {s: P[(key, s)][1 + ti] for s in SEEDS} for ti, t in enumerate(TABLES)}, rule, new))

    info = pd.DataFrame([P[('sth', s)][3] for s in SEEDS])
    print('\nnew-site handling, checked in the fits (per seed):')
    print(info.to_string(index=False))
    print('site one-hot entries that are non-zero in the ABIDE II rows of the harness inputs:',
          [P[('L5', s)][3]['site_onehot_nonzero_in_abide2'] for s in SEEDS])

    gf = os.path.join(a.out, GATELOG)
    if a.predict_only:
        pd.DataFrame(gate).to_csv(gf, mode='a', header=not os.path.exists(gf), index=False)
        print('\npredict-only run: no ABIDE II label was read.')
        return

    # ------------------------------------------------------------------ ABIDE II labels are read here, once
    lab = pd.read_csv(os.path.join(PREP, 'abide2_labels.csv'))
    assert (lab.ROW.to_numpy() == keys.ROW.to_numpy()).all()
    y2 = (lab.DX_GROUP == 1).astype(int).to_numpy()
    rows = []
    for name, by_table, rule, a1 in units:
        for t in TABLES:
            for s in SEEDS:
                va, te = R.split(len(y), s)[1:]
                rows.append(dict(model=name, inputs=t, seed=s, **a2_metrics(y2, site2, np.asarray(by_table[t][s], float), rule),
                                 abide1_val_auc=roc_auc_score(y[va], a1[s][:nv]),
                                 abide1_test_auc=done.loc[(name, s), 'test_auc'] if (name, s) in done.index else np.nan))
    r = pd.DataFrame(rows)
    r.to_csv(res_file, index=False)

    # ------------------------------------------------------------------ gate 2 (stored ABIDE II transfer values)
    nm = lambda f, m: pd.read_csv(os.path.join(ROOT, 'results', 'new_models', f)).query('model == @m') \
        .sort_values('seed').abide2_auc.to_numpy()
    ck = pd.read_csv(os.path.join(ROOT, 'results', 'abide2_check', 'abide2_val.csv'))
    pf = lambda t: ck[(ck.exp == 'transfer') & (ck.table == t) & (ck.method == 'plain forest')].sort_values('seed').pooled.to_numpy()
    stored = [(HARNESS['L5'], 'main', nm('reference.csv', 'quadratic-IQ GLM')), (REF_RF, 'main', nm('reference.csv', 'RF (scikit-learn)')),
              (HARNESS['L6'], 'main', nm('ablation_clean_frac.csv', 'cmh | frac | conditional')),
              (HARNESS['L7'], 'main', nm('batch7_pcglm_clean.csv', 'PC-GLM (strict pairs)')),
              (CCNAME['L8'], 'main', pf('main')), (CCNAME['L8'], 'cellblank', pf('cellblank'))]
    for name, t, e in stored:
        g = r[(r.model == name) & (r.inputs == t)].sort_values('seed').auc.to_numpy()
        if len(g) != 5:
            print(f'[gate 2 n/a] {name} ({t}): not scored')
            continue
        d = g.mean() - e.mean()
        gate.append(dict(gate='2 ABIDE II', model=name, inputs=t, repo=e.mean(), got=g.mean(), diff=d,
                         max_abs_pred_diff=float(np.abs(g - e).max()), passed=abs(d) <= GATE, predict_only=False))
        print(f'[gate 2 {"PASS" if abs(d) <= GATE else "FAIL"}] {name} ({t}): ABIDE II AUROC {g.mean():.4f} vs repository '
              f'{e.mean():.4f} (largest per-seed difference {np.abs(g - e).max():.4f})', flush=True)
    pd.DataFrame(gate).to_csv(gf, mode='a', header=not os.path.exists(gf), index=False)
    summarize(a.out)


if __name__ == '__main__':
    main()
