"""Leakage audit of the ABIDE II phenotypic file (external data for the generalisation appendix).

What is read
  - Every ABIDE II label (1,114 subjects). ABIDE II is not part of the official ABIDE I split.
  - ABIDE I is read for its SUB_ID list only, to drop the longitudinal re-scans from the QC table. Its labels are
    never read.
No diagnostic model is trained or evaluated. The small gradient-boosting models below only measure how much label
information one column, or the measurement process, carries (5-fold out-of-fold AUROC, mean of REPEATS shuffles).

The four questions follow results/leakage_note.md:
  1. label or outcome  -> instruments.csv  (diagnostic instruments and symptom scales that are not inputs)
  2. process           -> inputs.csv, cells.csv  (was a column measured, and with which test, depending on diagnosis?)
  3. artefact          -> sub_id_runs.csv, printed  (SUB_ID, row order)
  4. site              -> sites.csv  (single-group sites, site alone)
plus value-level checks (group-mean fills) and confound context (IQ, head motion).

"within-site AUROC" = per-site AUROC of the same scores, averaged with weights n_ASD x n_TC over sites that have at
least 5 subjects of each group. It removes what the site base rate alone explains.
Process states (measured or not, which test) are tested inside sites by permutation (perm_process). Out-of-fold
models with site one-hots are biased below .5 inside a site, so they are not used for this.

Usage (from final/):
    python -I scripts/abide2_leak_audit.py data_abide2 data_option3/abide.csv results/abide2_leak_audit
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

MIN_CELL = 3
REPEATS = 3
N_PERM = 1000
MISS = {'', 'nan', 'NaN', 'NA', 'N/A', 'n/a', '#N/A', '-9999', '-9999.0'}
NUM = ['AGE_AT_SCAN', 'HANDEDNESS_SCORES', 'FIQ', 'VIQ', 'PIQ', 'AGE_AT_MPRAGE', 'BMI']
CAT = ['SEX', 'HANDEDNESS_CATEGORY', 'FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE', 'EYE_STATUS_AT_SCAN']
TT = ('FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE')
QC_ANAT = {'CNR': 'anat_cnr', 'EFC': 'anat_efc', 'FBER': 'anat_fber', 'Smoothness_of_Voxels': 'anat_fwhm',
           'Qi1': 'anat_qi1', 'SNR': 'anat_snr'}
QC_FUNC = {'EFC': 'func_efc', 'FBER': 'func_fber', 'Smoothness_of_Voxels': 'func_fwhm', 'DVARS': 'func_dvars',
           'Outliers': 'func_outlier', 'Median_Distance_Index': 'func_quality', 'mFD': 'func_mean_fd',
           'NumFD_greater_than_0.20': 'func_num_fd', 'PercentFD_greater_than_0.20': 'func_perc_fd',
           'GSR': 'func_gsr'}
GROUPS = [('PDD_DSM_IV_TR', ('PDD_DSM_IV_TR',)), ('ASD_DSM_5', ('ASD_DSM_5',)), ('ADI-R', ('ADI_R',)),
          ('ADOS', ('ADOS',)), ('SRS', ('SRS',)), ('SCQ', ('SCQ',)), ('AQ', ('AQ_',)), ('Vineland', ('VINELAND',)),
          ('RBS-R', ('RBSR',)), ('CSI-4', ('CSI_',)), ('CASI-4R', ('CASI',)), ('CBCL 6-18', ('CBCL_6-18',)),
          ('CBCL 1.5-5', ('CBCL_1.5-5',)), ('BRIEF', ('BRIEF',)), ('MASC', ('MASC',)), ('BASC-2', ('BASC2',)),
          ('CPRS', ('CPRS',)), ('BDI', ('BDI',)), ('CELF', ('CELF',)), ('WIAT-II-A', ('WIAT',)), ('VMI', ('VMI',)),
          ('comorbidity', ('NONASD_PSYDX',)), ('medication', ('CURRENT_MED',)),
          ('off stimulants', ('OFF_STIMULANTS',)), ('NDAR_GUID', ('NDAR_GUID',))]


# ----------------------------------------------------------------------------- loading
def clean(s):
    s = s.astype('string').str.replace('\xa0', ' ', regex=False).str.strip()
    return s.mask(s.isin(MISS))


def load(a2_dir, a1_csv):
    df = pd.read_csv(os.path.join(a2_dir, 'phenotypic', 'ABIDEII_Composite_Phenotypic.csv'), dtype=str,
                     encoding='latin-1')
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(clean)
    df['SITE_ID'] = df['SITE_ID'].str.replace('ABIDEII-', '', regex=False)
    assert set(df['DX_GROUP'].dropna().unique()) <= {'1', '2'} and df['DX_GROUP'].notna().all()
    sub = pd.to_numeric(df['SUB_ID']).astype(int)
    a1_ids = set(pd.to_numeric(pd.read_csv(a1_csv, usecols=['SUB_ID'])['SUB_ID'], errors='coerce').dropna()
                 .astype(int))
    assert not (set(sub) & a1_ids), 'ABIDE I subjects in the composite file'
    qdir = os.path.join(a2_dir, 'quality_metrics_unzipped', 'ABIDEII_MRI_Quality_Metrics')
    new = {}
    for fname, ren, cnt in (('anat_qap.csv', QC_ANAT, 'anat_n_series'),
                            ('functional_qap.csv', QC_FUNC, 'func_n_series')):
        q = pd.read_csv(os.path.join(qdir, fname), low_memory=False)
        q = q[~q['Sub_ID'].isin(a1_ids)].sort_values(['Sub_ID', 'Session', 'Series'])
        first = q.drop_duplicates('Sub_ID').set_index('Sub_ID')[list(ren)].rename(columns=ren)
        for c in first.columns:
            new[c] = sub.map(first[c]).to_numpy()
        new[cnt] = sub.map(q.groupby('Sub_ID').size()).to_numpy()
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    return df, sub.to_numpy()


# ----------------------------------------------------------------------------- helpers
def hgb(seed):
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=10,
                                          random_state=seed)


def within_site(score, y, site, min_n=5):
    num = den = 0.0
    for s in np.unique(site):
        ok = (site == s) & ~np.isnan(score)
        n1, n0 = y[ok].sum(), (1 - y[ok]).sum()
        if n1 < min_n or n0 < min_n:
            continue
        num, den = num + roc_auc_score(y[ok], score[ok]) * n1 * n0, den + n1 * n0
    return num / den if den else np.nan


def _usable(col):
    """HGB's binning needs at least two distinct values (a NaN counts as one)."""
    v = col[~np.isnan(col)]
    return len(np.unique(v)) + int(len(v) < len(col)) >= 2 and len(v) > 0


def cv_auc(F, y, site):
    """(overall, within-site) out-of-fold AUROC of a small model on F, mean over REPEATS shuffles."""
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F[:, None]
    F = F[:, [j for j in range(F.shape[1]) if _usable(F[:, j])]]
    if F.shape[1] == 0:
        return np.nan, np.nan
    over, inner = [], []
    for seed in range(REPEATS):
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(F, y):
            keep = [j for j in range(F.shape[1]) if _usable(F[tr, j])]
            if not keep:
                p[te] = y[tr].mean()
                continue
            Ftr, Fte = F[tr][:, keep].copy(), F[te][:, keep].copy()
            for j in range(Ftr.shape[1]):                 # one observed value + NaN: keep it as a 0/1 flag
                if len(np.unique(Ftr[:, j][~np.isnan(Ftr[:, j])])) == 1:
                    Ftr[:, j], Fte[:, j] = np.isnan(Ftr[:, j]), np.isnan(Fte[:, j])
            p[te] = hgb(seed).fit(Ftr, y[tr]).predict_proba(Fte)[:, 1]
        over.append(roc_auc_score(y, p))
        inner.append(within_site(p, y, site))
    return float(np.mean(over)), float(np.mean(inner))


def _cell_auc(codes, k, yb):
    """In-sample AUROC when every subject is scored by the ASD rate of its cell."""
    a = np.bincount(codes, weights=yb, minlength=k)
    n = np.bincount(codes, minlength=k)
    t = n - a
    _, inv = np.unique(a / n, return_inverse=True)
    A, T = np.bincount(inv, weights=a), np.bincount(inv, weights=t)
    return float((A * (np.cumsum(T) - T + .5 * T)).sum() / (a.sum() * t.sum()))


def perm_process(state, site, y, seed=0):
    """Does a process state carry the label inside sites?

    Statistic: within-site in-sample AUROC of the (site x state) ASD rate, weighted by n_ASD x n_TC.
    Null: labels permuted inside each site. Returns (observed, null mean, p). The in-sample optimism is the same
    in both, so observed - null mean is the excess.
    """
    rng = np.random.default_rng(seed)
    obs = den = 0.0
    null = np.zeros(N_PERM)
    for s in np.unique(site):
        m = site == s
        ys = y[m].astype(float)
        n1, n0 = ys.sum(), len(ys) - ys.sum()
        if n1 < 5 or n0 < 5:
            continue
        codes = pd.factorize(state[m])[0]
        k, w = codes.max() + 1, n1 * n0
        den += w
        if k == 1:
            obs += .5 * w
            null += .5 * w
            continue
        obs += _cell_auc(codes, k, ys) * w
        for b in range(N_PERM):
            null[b] += _cell_auc(codes, k, rng.permutation(ys)) * w
    obs, null = obs / den, null / den
    return float(obs), float(null.mean()), float((1 + (null >= obs - 1e-12).sum()) / (N_PERM + 1))


def perm_rank(v, site, y, seed=0):
    """Folded within-site AUROC of a raw value (e.g. SUB_ID) against its within-site permutation null."""
    rng = np.random.default_rng(seed)
    obs = den = 0.0
    null = np.zeros(N_PERM)
    for s in np.unique(site):
        m = site == s
        ys = y[m].astype(bool)
        n1, n0 = int(ys.sum()), int((~ys).sum())
        if n1 < 5 or n0 < 5:
            continue
        r = rankdata(v[m])

        def auc(pos):
            a = (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
            return max(a, 1 - a)
        w = n1 * n0
        den += w
        obs += auc(ys) * w
        for b in range(N_PERM):
            null[b] += auc(rng.permutation(ys)) * w
    obs, null = obs / den, null / den
    return float(obs), float(null.mean()), float((1 + (null >= obs - 1e-12).sum()) / (N_PERM + 1))


def onehot(v, nan_missing=True):
    oh = pd.get_dummies(v, dtype=float)
    if nan_missing:
        oh[v.isna().to_numpy()] = np.nan
    return oh.to_numpy()


def states(df, col):
    if col in CAT:
        v = df[col].str.lower() if col in TT else df[col]
        return v.fillna('MISSING').astype(str).to_numpy()
    return np.where(df[col].isna(), 'MISSING', 'OBSERVED')


def cells_for(col, st, site, y):
    """Process cells of one column: exclusive states and a Fisher test of every state against the diagnosis."""
    out = []
    d = pd.DataFrame({'st': st, 'site': site, 'y': y})
    for s, g in d.groupby('site'):
        n1, n0 = int(g.y.sum()), int((1 - g.y).sum())
        if n1 < MIN_CELL or n0 < MIN_CELL:
            continue
        levels = sorted(g.st.unique())
        binary = set(levels) <= {'MISSING', 'OBSERVED'}
        for state in (['MISSING', 'OBSERVED'] if binary else levels):
            a = int(((g.st == state) & (g.y == 1)).sum())
            t = int(((g.st == state) & (g.y == 0)).sum())
            if a + t == 0 or a + t == n1 + n0:
                continue
            tested = not (binary and state == 'OBSERVED')          # complementary states: test once
            out.append(dict(column=col, site=s, state=state, asd=a, tc=t, n_asd=n1, n_tc=n0,
                            exclusive=(a >= MIN_CELL and t == 0) or (t >= MIN_CELL and a == 0),
                            exclusive_k2=(a >= 2 and t == 0) or (t >= 2 and a == 0),
                            p=fisher_exact([[a, n1 - a], [t, n0 - t]])[1] if tested else np.nan))
    return out


def bh(p):
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    idx = np.where(~np.isnan(p))[0]
    idx = idx[np.argsort(p[idx])]
    m, prev = len(idx), 1.0
    for rank in range(m, 0, -1):
        i = idx[rank - 1]
        prev = min(prev, p[i] * m / rank)
        q[i] = prev
    return q


def folded(y, v):
    ok = ~np.isnan(v)
    if y[ok].sum() < 10 or (1 - y[ok]).sum() < 10 or np.nanmax(v) == np.nanmin(v):
        return np.nan
    a = roc_auc_score(y[ok], v[ok])
    return max(a, 1 - a)


# ----------------------------------------------------------------------------- main
def main(a2_dir, a1_csv, out):
    os.makedirs(out, exist_ok=True)
    df, sub = load(a2_dir, a1_csv)
    y = (df['DX_GROUP'] == '1').astype(int).to_numpy()
    site = df['SITE_ID'].astype(str).to_numpy()
    S = onehot(df['SITE_ID'], nan_missing=False)
    n = len(y)
    summary = dict(n=n, n_asd=int(y.sum()), n_tc=int(n - y.sum()), n_sites=int(len(np.unique(site))))
    print(f"ABIDE II: {n} subjects, {summary['n_asd']} ASD / {summary['n_tc']} TC, {summary['n_sites']} sites")

    num_all = NUM + list(QC_ANAT.values()) + list(QC_FUNC.values())
    for c in num_all + ['anat_n_series', 'func_n_series']:
        v = pd.to_numeric(df[c], errors='coerce')
        bad = int((df[c].notna() & v.isna()).sum())
        if bad:
            print(f'  note: {c} has {bad} non-numeric cells -> treated as missing')
        df[c] = v.astype(float)

    # ---- 4. site ---------------------------------------------------------------------------------------------
    st = pd.DataFrame({'site': site, 'y': y}).groupby('site').y.agg(n='size', asd='sum')
    st['tc'] = st.n - st.asd
    st['asd_share'] = (st.asd / st.n).round(3)
    st.sort_values('n', ascending=False).to_csv(os.path.join(out, 'sites.csv'))
    single = st[(st.asd == 0) | (st.tc == 0)]
    site_auc, _ = cv_auc(S, y, site)
    two = ~np.isin(site, single.index)
    site_auc_two, _ = cv_auc(S[two], y[two], site[two])
    share = st.asd_share[st.index.difference(single.index)]
    summary.update(site_auc=site_auc, site_auc_two_group_sites=site_auc_two,
                   single_group_sites={k: int(v) for k, v in single.n.items()},
                   asd_share_range=[float(share.min()), float(share.max())])
    print(f'\n[site] single-group sites: {summary["single_group_sites"]}')
    print(f'[site] site alone AUROC {site_auc:.3f}; without the single-group sites {site_auc_two:.3f}; '
          f'ASD share at two-group sites {summary["asd_share_range"]}')

    # ---- 2. process: inputs ----------------------------------------------------------------------------------
    rows, cells = [], []
    for col in num_all + CAT:
        is_cat = col in CAT
        miss = df[col].isna().to_numpy()
        F = onehot(df[col].str.lower() if col in TT else df[col]) if is_cat else df[col].to_numpy(float)[:, None]
        a_col, w_col = cv_auc(F, y, site)
        a_miss = cv_auc(miss.astype(float), y, site)[0] if 0 < miss.mean() < 1 else np.nan
        stt = states(df, col)
        p_obs, p_null, p_p = perm_process(stt, site, y) if len(set(stt)) > 1 else (np.nan, np.nan, np.nan)
        c = cells_for(col, stt, site, y)
        cells += c
        ex = [x for x in c if x['exclusive']]
        r = dict(column=col, kind='cat' if is_cat else 'num', miss_all=miss.mean(), miss_asd=miss[y == 1].mean(),
                 miss_tc=miss[y == 0].mean(), excl_n=sum(x['asd'] + x['tc'] for x in ex),
                 excl_cells='; '.join(f"{x['site']}:{x['state']}:{'ASD' if x['tc'] == 0 else 'TC'}"
                                      f"({x['asd'] + x['tc']})" for x in ex),
                 auc_col=a_col, auc_col_within=w_col, auc_miss=a_miss, proc_within_obs=p_obs,
                 proc_within_null=p_null, proc_p=p_p)
        rows.append(r)
        print(f"{col:22s} miss {r['miss_asd']:.2f}/{r['miss_tc']:.2f} excl {r['excl_n']:3d} auc {a_col:.3f} "
              f"within {w_col:.3f} miss_auc {a_miss:.3f} | state within-site {p_obs:.3f} vs null {p_null:.3f} "
              f"(p {p_p:.3f})", flush=True)
    for col in ('anat_n_series', 'func_n_series'):
        a_col, w_col = cv_auc(df[col].to_numpy(float), y, site)
        rows.append(dict(column=col, kind='process', miss_all=df[col].isna().mean(), auc_col=a_col,
                         auc_col_within=w_col))
        print(f'{col:22s} (scans per subject) auc {a_col:.3f} within {w_col:.3f}', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'inputs.csv'), index=False)
    cells = pd.DataFrame(cells)
    cells['q'] = bh(cells.p.to_numpy())
    cells.to_csv(os.path.join(out, 'cells.csv'), index=False)
    flagged = cells[cells.exclusive | (cells.q < .05)].sort_values(['column', 'site', 'state'])
    print(f'\n[process] cells tested {int(cells.p.notna().sum())}; exclusive (>= {MIN_CELL}) '
          f'{int(cells.exclusive.sum())}; exclusive (>= 2) {int(cells.exclusive_k2.sum())}; '
          f'Fisher q < .05: {int((cells.q < .05).sum())}; p < .01: {int((cells.p < .01).sum())}')
    print(flagged[['column', 'site', 'state', 'asd', 'tc', 'n_asd', 'n_tc', 'exclusive', 'p', 'q']]
          .to_string(index=False))
    print('\n[process] cells with p < .01 that are not flagged above')
    print(cells[(cells.p < .01) & ~(cells.exclusive | (cells.q < .05))]
          [['column', 'site', 'state', 'asd', 'tc', 'n_asd', 'n_tc', 'p', 'q']].to_string(index=False))
    summary.update(cells_tested=int(cells.p.notna().sum()), cells_exclusive=int(cells.exclusive.sum()),
                   cells_exclusive_k2=int(cells.exclusive_k2.sum()), cells_fisher_q05=int((cells.q < .05).sum()),
                   flagged_sites=sorted(flagged.site.unique()),
                   subjects_at_flagged_sites=int(np.isin(site, flagged.site.unique()).sum()))

    # ---- process-only models ---------------------------------------------------------------------------------
    varying = [c for c in num_all + CAT if 0 < df[c].isna().mean() < 1]
    flags = np.column_stack([df[c].isna().to_numpy(float) for c in varying])
    tt = np.hstack([onehot(df[c].str.lower(), nan_missing=False) for c in TT])
    sets = {'missing flags': flags, 'IQ test types': tt, 'flags + test types': np.hstack([flags, tt]),
            'site': S, 'flags + test types + site': np.hstack([flags, tt, S])}
    print('\n[process-only models] overall out-of-fold AUROC: all sites / two-group sites only')
    proc = {}
    for k, F in sets.items():
        a = cv_auc(F, y, site)[0]
        a2 = cv_auc(F[two], y[two], site[two])[0]
        proc[k] = dict(auc=a, auc_two_group_sites=a2)
        print(f'  {k:28s} {a:.3f} / {a2:.3f}', flush=True)
    pattern = np.array([''.join(r) for r in np.column_stack([np.where(df[c].isna(), 'M', 'O') for c in varying])])
    ttj = np.array(['|'.join(r) for r in np.column_stack([df[c].str.lower().fillna('MISSING').astype(str)
                                                          for c in TT])])
    joint = {'missing pattern': pattern, 'IQ test types (joint)': ttj,
             'pattern + test types': np.array([a + '#' + b for a, b in zip(pattern, ttj)])}
    print('[process, within site] in-sample AUROC of the site x state ASD rate vs within-site permutation null')
    for k, stt in joint.items():
        o, nl, pp = perm_process(stt, site, y)
        proc[k] = dict(within_obs=o, within_null=nl, p=pp, n_states=int(len(set(stt))))
        print(f'  {k:28s} {o:.3f} vs {nl:.3f} (p {pp:.3f}), {len(set(stt))} distinct states', flush=True)
    summary['process_models'] = proc

    # ---- 1. label or outcome: instruments that are not inputs -------------------------------------------------
    inst = []
    for name, prefixes in GROUPS:
        cols = [c for c in df.columns if c.startswith(prefixes)]
        if not cols:
            continue
        meas = df[cols].notna().any(axis=1).to_numpy()
        g = pd.DataFrame({'a': meas & (y == 1), 't': meas & (y == 0), 'n1': y == 1, 'n0': y == 0,
                          'site': site}).groupby('site').sum()
        col_sites = g[(g.a + g.t) > 0]
        excl = col_sites[((col_sites.a >= MIN_CELL) & (col_sites.t == 0) & (col_sites.n0 >= MIN_CELL))
                         | ((col_sites.t >= MIN_CELL) & (col_sites.a == 0) & (col_sites.n1 >= MIN_CELL))]
        best, best_col, best_n = np.nan, '', 0
        for c in cols:
            v = pd.to_numeric(df[c], errors='coerce').to_numpy(float)
            a = folded(y, v)
            if not np.isnan(a) and (np.isnan(best) or a > best):
                best, best_col, best_n = a, c, int((~np.isnan(v)).sum())
        flag_auc = roc_auc_score(y, meas.astype(float)) if 0 < meas.mean() < 1 else np.nan
        inst.append(dict(instrument=name, n_cols=len(cols), measured=int(meas.sum()),
                         measured_asd=meas[y == 1].mean(), measured_tc=meas[y == 0].mean(),
                         auc_measured_flag=max(flag_auc, 1 - flag_auc) if not np.isnan(flag_auc) else np.nan,
                         sites_collecting=len(col_sites), sites_one_group_only=len(excl),
                         one_group_sites='; '.join(f"{s}:{'ASD' if r.t == 0 else 'TC'}" for s, r in excl.iterrows()),
                         best_value_auc=best, best_value_col=best_col, best_value_n=best_n))
    inst = pd.DataFrame(inst)
    inst.to_csv(os.path.join(out, 'instruments.csv'), index=False)
    print('\n[label / outcome] instruments that are not inputs')
    print(inst.drop(columns=['one_group_sites']).round(3).to_string(index=False))

    # ---- 3. artefact: SUB_ID and row order ---------------------------------------------------------------------
    runs = []
    for s in np.unique(site):
        m = site == s
        ys = y[m][np.argsort(sub[m])]
        n1, n0 = ys.sum(), (1 - ys).sum()
        if n1 < 5 or n0 < 5:
            continue
        a = roc_auc_score(ys, np.arange(len(ys)))
        yf = y[m]                                                    # file order
        runs.append(dict(site=s, n=len(ys), runs=1 + int((ys[1:] != ys[:-1]).sum()),
                         expected=1 + 2 * n1 * n0 / len(ys), auc=max(a, 1 - a),
                         runs_file_order=1 + int((yf[1:] != yf[:-1]).sum())))
    runs = pd.DataFrame(runs)
    runs['ratio'] = runs.runs / runs.expected
    runs['ratio_file_order'] = runs.runs_file_order / runs.expected
    contiguous = int((site[1:] != site[:-1]).sum()) == len(np.unique(site)) - 1
    summary.update(file_rows_grouped_by_site=contiguous,
                   file_order_sites_two_blocks=int((runs.runs_file_order == 2).sum()),
                   file_order_runs_ratio_median=float(runs.ratio_file_order.median()))
    print(f"\n[artefact] file order: rows grouped by site {contiguous}; sites whose rows are one ASD block and one TC "
          f"block: {summary['file_order_sites_two_blocks']}/{len(runs)}; runs / expected (median) "
          f"{summary['file_order_runs_ratio_median']:.2f}")
    runs.to_csv(os.path.join(out, 'sub_id_runs.csv'), index=False)
    a_id = cv_auc(sub.astype(float), y, site)[0]
    a_row = cv_auc(np.arange(n, dtype=float), y, site)[0]
    o_id, n_id, p_id = perm_rank(sub.astype(float), site, y)
    summary.update(sub_id_auc=a_id, row_order_auc=a_row, sub_id_within_site_folded=o_id,
                   sub_id_within_site_null=n_id, sub_id_within_site_p=p_id,
                   sub_id_sites_auc_ge_090=int((runs.auc >= .9).sum()), sub_id_sites=int(len(runs)),
                   sub_id_runs_ratio_median=float(runs.ratio.median()))
    print(f"\n[artefact] model on SUB_ID alone: AUROC {a_id:.3f}; on row order alone: {a_row:.3f}")
    print(f"[artefact] SUB_ID within-site AUROC (folded) {o_id:.3f} vs permutation null {n_id:.3f} (p {p_id:.3f}); "
          f"sites >= .90: {summary['sub_id_sites_auc_ge_090']}/{len(runs)}; label runs / expected (median) "
          f"{summary['sub_id_runs_ratio_median']:.2f}")
    print(runs.round(3).to_string(index=False))

    # ---- value-level checks --------------------------------------------------------------------------------------
    print('\n[values] non-integer IQ scores and repeated values')
    val = {}
    for c in ('FIQ', 'VIQ', 'PIQ'):
        v = df[c]
        nonint = (v.notna() & (np.abs(v - v.round()) > 1e-6)).to_numpy()
        val[c] = dict(non_integer=int(nonint.sum()), by_site=pd.Series(site[nonint]).value_counts().to_dict())
        print(f'  {c}: non-integer {val[c]["non_integer"]} {val[c]["by_site"]}')
    three = df.FIQ.notna() & df.VIQ.notna() & df.PIQ.notna()
    val['fiq_equals_mean_of_viq_piq'] = int((three & (np.abs(df.FIQ - (df.VIQ + df.PIQ) / 2) < .01)).sum())
    val['with_all_three'] = int(three.sum())
    rep = []
    for c in ('FIQ', 'VIQ', 'PIQ'):
        d = pd.DataFrame({'v': df[c], 'site': site, 'y': y}).dropna()
        for (s, g), x in d.groupby(['site', 'y']):
            vc = x.v.value_counts()
            if len(vc) and vc.iloc[0] >= 4 and vc.iloc[0] / len(x) >= .25:
                rep.append(dict(col=c, site=s, group='ASD' if g == 1 else 'TC', value=float(vc.index[0]),
                                count=int(vc.iloc[0]), n=len(x)))
    val['repeated_values'] = rep
    print(f'  FIQ == (VIQ+PIQ)/2: {val["fiq_equals_mean_of_viq_piq"]} of {val["with_all_three"]} with all three; '
          f'repeated values (>= 4 and >= 25 % of a site x group): {rep}')
    summary['values'] = val
    eye0 = df.EYE_STATUS_AT_SCAN == '0'
    print('[values] EYE_STATUS_AT_SCAN == 0 by site (ASD/TC):',
          {s: (int((eye0 & (df.SITE_ID == s) & (y == 1)).sum()), int((eye0 & (df.SITE_ID == s) & (y == 0)).sum()))
           for s in df.loc[eye0, 'SITE_ID'].unique()})

    # ---- confound context ------------------------------------------------------------------------------------------
    print('\n[confound context] single value: overall AUROC (ASD higher > .5) / within-site')
    conf = {}
    for c in ('FIQ', 'VIQ', 'PIQ', 'func_mean_fd', 'func_perc_fd', 'AGE_AT_SCAN'):
        v = df[c].to_numpy(float)
        ok = ~np.isnan(v)
        conf[c] = dict(auc=float(roc_auc_score(y[ok], v[ok])), within=float(within_site(v, y, site)), n=int(ok.sum()))
        print(f'  {c:14s} {conf[c]["auc"]:.3f} / {conf[c]["within"]:.3f}  (n {conf[c]["n"]})')
    print('[confound context] within-site AUROC with the direction free per site (folded) vs permutation null')
    for c in ('AGE_AT_SCAN', 'FIQ', 'func_mean_fd'):
        v = df[c].to_numpy(float)
        ok = ~np.isnan(v)
        o, nl, pp = perm_rank(v[ok], site[ok], y[ok])
        conf[c].update(within_folded=o, within_folded_null=nl, within_folded_p=pp)
        print(f'  {c:14s} {o:.3f} vs {nl:.3f} (p {pp:.3f})')
    sex = (df.SEX == '2').to_numpy(float)
    conf['female'] = dict(asd=float(sex[y == 1].mean()), tc=float(sex[y == 0].mean()))
    print(f"  female share: ASD {conf['female']['asd']:.3f}, TC {conf['female']['tc']:.3f}")
    age = pd.DataFrame({'site': site, 'y': y, 'age': df.AGE_AT_SCAN.to_numpy(float)})
    med = age.pivot_table(index='site', columns='y', values='age', aggfunc='median').rename(columns={0: 'tc', 1: 'asd'})
    med['gap'] = med.asd - med.tc
    med.round(2).to_csv(os.path.join(out, 'age_median_by_site.csv'))
    print('  largest within-site median age gaps (ASD - TC, years):',
          med.gap.dropna().sort_values(key=np.abs, ascending=False).head(5).round(1).to_dict())
    summary['confound'] = conf

    with open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('\ndone')


if __name__ == '__main__':
    main(*sys.argv[1:4])
