"""Second-dataset check on ABIDE II: existing methods vs the site-penalised forests (no model selection here).

Every setting is fixed from ABIDE I (forest2 mode, inputs gap + dev_iq, mu values).  Nothing is chosen on ABIDE II,
so each configuration is scored once and every row is reported.  ABIDE I test rows are never read.

A. transfer   train on the 222 ABIDE I training rows of the official split (seeds 0-4, leak-free recipe), score all
              1,114 ABIDE II subjects.  ABIDE II sites are all new.  Two input tables: the label-free prepared one
              and the sensitivity table whose label-associated missing cells were emptied (abide2_prep.py).
B. within     the ABIDE I protocol repeated inside ABIDE II: random 20 % training rows per seed, leak-free recipe
              from those rows, scored on the other 80 % (std) and on held-out site groups (newsite).

Methods:  xgb (own XGBoost-style booster with learned default direction), plain forest on raw inputs, plain forest,
          centred labels (site mean of the training label removed), penalty 4 (uncorrected between-site split
          penalty), corrected 16 / 64 (chance-corrected), auto (corrected, strength from the label's site share).

ABIDE II has two ASD-only sites (KUL_3, NYU_2).  Reported: pooled AUROC over all scored rows, pooled without those
two sites, size-weighted within-site AUROC, between-site share of the scores.

Code by Claude (on request).

    python scripts/run_abide2_check.py --workers 14
    python scripts/run_abide2_check.py --summary
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_auto_site as au     # noqa: E402
import run_cc_trees as cc      # noqa: E402
import run_hg_boost as hg      # noqa: E402
import run_kp_trees as kp      # noqa: E402
import run_pn_boost as pn      # noqa: E402

OUT = os.path.join(pn.ROOT, 'results', 'abide2_check')
PREP = os.path.join(pn.ROOT, 'data_abide2', 'prepared')
ONE_GROUP = ('KUL_3', 'NYU_2')
METHODS = {                        # name -> (inputs, mu, corrected, centre labels)
    'xgb': None,
    'plain forest, raw inputs': ((), 0.0, False, False),
    'plain forest': (('gap', 'dev_iq'), 0.0, False, False),
    'centred labels': (('gap', 'dev_iq'), 0.0, False, True),
    'penalty 4': (('gap', 'dev_iq'), 4.0, False, False),
    'corrected 16': (('gap', 'dev_iq'), 16.0, True, False),
    'corrected 64': (('gap', 'dev_iq'), 64.0, True, False),
    'auto': (('gap', 'dev_iq'), -1.0, True, False),
    # added after the first run, to see whether the transfer loss comes with the IQ interval inputs (post hoc)
    'penalty 4, raw inputs': ((), 4.0, False, False),
    'corrected 16, raw inputs': ((), 16.0, True, False),
    # site one-hot columns removed from the inputs (asked afterwards: is dropping the site column enough?)
    'plain forest, no site columns': (('gap', 'dev_iq', 'nosite'), 0.0, False, False),
    'plain forest, raw inputs, no site columns': (('nosite',), 0.0, False, False),
}
BASE = 'plain forest'
_C = {}


def abide2(cellblank=False):
    key = ('a2', cellblank)
    if key not in _C:
        name = 'abide2_inputs_cellblank.csv' if cellblank else 'abide2_inputs.csv'
        df = pd.read_csv(os.path.join(PREP, name), dtype=str)
        lab = pd.read_csv(os.path.join(PREP, 'abide2_labels.csv'))
        keys = pd.read_csv(os.path.join(PREP, 'abide2_keys.csv'))
        assert (lab.ROW.to_numpy() == df.ROW.astype(int).to_numpy()).all() and (keys.ROW == lab.ROW).all()
        _C[key] = dict(df=df, y=(lab.DX_GROUP == 1).astype(int).to_numpy(), site=keys.SITE.astype(str).to_numpy())
    return _C[key]


def align(df, names):
    """Feature matrix of df in the column layout `names` produced by pn.features on another table."""
    cols, cache = [], {}
    for nm in names:
        if '=' not in nm:
            cols.append(pd.to_numeric(df[nm], errors='coerce').to_numpy(dtype=float))
            continue
        c, v = nm.split('=', 1)
        if c not in cache:
            cache[c] = pn.clean_cat(df[c]).str.lower()
        s = cache[c]
        x = (s == v).fillna(False).to_numpy(dtype=float)
        x[s.isna().to_numpy()] = np.nan
        cols.append(x)
    return np.column_stack(cols)


def fit_predict(method, Xtr, ytr, site_tr, Xev, yev, seed):
    """Fit one method on (Xtr, ytr) and return the scores of the evaluation rows plus what the rule chose."""
    if method == 'xgb':
        m = pn.PNBoost('xgb', seed=seed, **pn.HP).fit(Xtr, ytr, None, Xev, yev)
        return m.snap[pn.MAIN_T], np.nan
    _, mu, corrected, centre = METHODS[method]
    if mu < 0:
        mu, _ = au.mu_auto(ytr, site_tr, cc.MODE['subsample'])
    B = kp.site_onehot(site_tr)
    yfit = ytr - (pd.Series(ytr).groupby(site_tr).transform('mean').to_numpy() - ytr.mean()) if centre else None
    m = cc.CCEnsemble([('hyper', B, 0.0, mu)] if mu > 0 else [], cc=corrected, site_oh=B, seed=seed,
                      **cc.MODE).fit(Xtr, ytr, Xev, yev, y_fit=yfit)
    return m.Fv, mu


def scores_row(y, s, site):
    two = ~np.isin(site, ONE_GROUP)
    return dict(n=len(y), pooled=pn.auroc(y, s), pooled_two_group=pn.auroc(y[two], s[two]),
                within_site=pn.within_site_auroc(y, s, site), site_share=hg.site_share(s, site),
                site_share_two_group=hg.site_share(s[two], site[two]))


def inputs_of(method):
    return () if method == 'xgb' else METHODS[method][0]


def drop_site(X, names, method):
    if 'nosite' not in inputs_of(method):
        return X
    return X[:, [i for i, n in enumerate(names) if not n.startswith('SITE_ID=')]]


# ----------------------------------------------------------------------------- A. ABIDE I -> ABIDE II
def job_transfer(job):
    seed, method = job
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    tr, va, _ = pn.random_split(len(y), seed)
    cells = pn.detect_cells(df, y, tr)
    X1, names = pn.features(pn.harmonise(df, cells), 'leakfree')
    out = []
    for cellblank in (False, True):
        a2 = abide2(cellblank)
        X2 = align(a2['df'], names)
        n1 = len(X1)
        Xall, nm = kp.augment(np.vstack([X1, X2]), names, tr, np.concatenate([y, np.zeros(len(X2), int)]),
                              np.concatenate([site, a2['site']]), d['n_num'], inputs_of(method))
        Xall = drop_site(Xall, nm, method)
        ev = np.concatenate([va, np.arange(n1, len(Xall))])                 # ABIDE I val rows, then ABIDE II
        yev = np.concatenate([y[va], a2['y']])
        s, mu = fit_predict(method, Xall[tr], y[tr].astype(float), site[tr], Xall[ev], yev, seed)
        s1, s2 = s[:len(va)], s[len(va):]
        row = dict(exp='transfer', table='cellblank' if cellblank else 'main', seed=seed, method=method, mu=mu,
                   abide1_val=pn.auroc(y[va], s1), **scores_row(a2['y'], s2, a2['site']))
        out.append((row, ('transfer', row['table'], seed, 0, method), np.arange(len(s2)), s2))
    return out


# ----------------------------------------------------------------------------- B. inside ABIDE II
def job_within(job):
    protocol, seed, fold, method = job
    a2 = abide2(False)
    df, y, site = a2['df'], a2['y'], a2['site']
    tr, va, te = pn.random_split(len(y), seed)
    ev = np.concatenate([va, te])                                            # everything not trained on
    if protocol == 'newsite':
        held = hg.site_folds(site, seed)[fold]
        tr, ev = tr[~np.isin(site[tr], list(held))], ev[np.isin(site[ev], list(held))]
    cells = pn.detect_cells(df, y, tr)
    X, names = pn.features(pn.harmonise(df, cells), 'leakfree')
    n_num = len(pn.num_cols(df))
    X, names = kp.augment(X, names, tr, y, site, n_num, inputs_of(method))
    X = drop_site(X, names, method)
    ytr = y[tr].astype(float)
    s, mu = fit_predict(method, X[tr], ytr, site[tr], X[ev], y[ev], seed)
    S = len(np.unique(site[tr]))
    row = dict(exp='within-' + protocol, table='main', seed=seed, fold=fold, method=method, mu=mu, n_tr=len(tr),
               n_cells=len(cells), label_share=hg.site_share(ytr, site[tr]), chance=(S - 1) / (len(tr) - 1),
               **scores_row(y[ev], s, site[ev]))
    return [(row, ('within-' + protocol, 'main', seed, fold, method), ev, s)]


def run(job):
    return job_transfer(job[1:]) if job[0] == 'A' else job_within(job[1:])


# ----------------------------------------------------------------------------- summary
def boot(P, y, keys_a, keys_b, W):
    """Mean over seeds of the pooled AUROC difference a - b; rows of the held-out groups of a seed are pooled."""
    def one(w):
        out = []
        for ka, kb in zip(keys_a, keys_b):
            ev = np.concatenate([P[k][0] for k in ka])
            sa = np.concatenate([P[k][1] for k in ka])
            sb = np.concatenate([P[k][1] for k in kb])
            rep = np.arange(len(ev)) if w is None else np.repeat(np.arange(len(ev)), w[ev])
            out.append(pn.auroc(y[ev][rep], sa[rep]) - pn.auroc(y[ev][rep], sb[rep]))
        return np.mean(out)
    dr = np.array([one(w) for w in W])
    lo, hi = np.percentile(dr, [2.5, 97.5])
    return f'{one(None):+.3f} [{lo:+.3f}, {hi:+.3f}]  P(>0) {np.mean(dr > 0):.3f}'


def summary():
    pd.set_option('display.width', 250)
    r = pd.read_csv(os.path.join(OUT, 'abide2_val.csv'))
    P = {k: (ev, s) for k, ev, s in pd.read_pickle(os.path.join(OUT, 'abide2_preds.pkl'))}
    y2 = abide2()['y']
    order = list(METHODS)
    cols = ['pooled', 'pooled_two_group', 'within_site', 'site_share', 'site_share_two_group']
    for table in ('main', 'cellblank'):
        g = r[(r.exp == 'transfer') & (r.table == table)]
        t = g.groupby('method')[['abide1_val'] + cols + ['mu']].mean().reindex(order)
        t['per_seed_pooled'] = [' '.join(f'{a:.3f}' for a in g[g.method == m].sort_values('seed').pooled) for m in order]
        print(f'\n[A. ABIDE I -> ABIDE II, {table} table] trained on 222 ABIDE I rows, scored on 1,114 ABIDE II '
              'subjects, mean over seeds 0-4')
        print(t.round(3).to_string())
    g = r[r.exp == 'within-std']
    t = g.groupby('method')[cols + ['mu']].mean().reindex(order)
    t['per_seed_pooled'] = [' '.join(f'{a:.3f}' for a in g[g.method == m].sort_values('seed').pooled) for m in order]
    print('\n[B. inside ABIDE II, random split] trained on 222 rows, scored on the other 892, mean over seeds 0-4')
    print(t.round(3).to_string())
    one = g[g.method == BASE].sort_values('seed')
    print('label between-site share of the training rows per seed:', ' '.join(f'{a:.3f}' for a in one.label_share),
          '| chance', f'{one.chance.mean():.3f}', '| cells emptied by the leak-free rule:',
          ' '.join(str(int(a)) for a in one.n_cells))
    print('mu chosen by the rule per seed:', ' '.join(f'{a:.2f}' for a in g[g.method == 'auto'].sort_values('seed').mu))
    g = r[r.exp == 'within-newsite']
    rec = []
    for (seed, m), gg in g.groupby(['seed', 'method']):
        ev = np.concatenate([P[('within-newsite', 'main', seed, f, m)][0] for f in gg.fold])
        s = np.concatenate([P[('within-newsite', 'main', seed, f, m)][1] for f in gg.fold])
        rec.append(dict(method=m, **scores_row(y2[ev], s, abide2()['site'][ev])))
    print('\n[B. inside ABIDE II, held-out site groups] the held-out rows of a seed pooled, mean over seeds 0-4')
    print(pd.DataFrame(rec).groupby('method')[cols].mean().reindex(order).round(3).to_string())

    rng = np.random.RandomState(0)
    W = [np.bincount(rng.randint(0, len(y2), len(y2)), minlength=len(y2)) for _ in range(2000)]
    print('\nPooled AUROC difference to the plain forest, ABIDE II subjects resampled (2,000 draws), 95% interval')
    for exp, table, folds in (('transfer', 'main', [0]), ('transfer', 'cellblank', [0]), ('within-std', 'main', [0]),
                              ('within-newsite', 'main', range(hg.N_FOLDS))):
        print(f'  [{exp}, {table}]')
        for m in order:
            if m == BASE:
                continue
            ka = [[(exp, table, s, f, m) for f in folds] for s in range(5)]
            kb = [[(exp, table, s, f, BASE) for f in folds] for s in range(5)]
            print(f'    {m:26s} - {BASE}: {boot(P, y2, ka, kb, W)}')
        for m in ('penalty 4, raw inputs', 'corrected 16, raw inputs'):
            ka = [[(exp, table, s, f, m) for f in folds] for s in range(5)]
            kb = [[(exp, table, s, f, 'plain forest, raw inputs') for f in folds] for s in range(5)]
            print(f'    {m:26s} - plain forest, raw inputs: {boot(P, y2, ka, kb, W)}')
        ka = [[(exp, table, s, f, 'corrected 16') for f in folds] for s in range(5)]
        kb = [[(exp, table, s, f, 'penalty 4') for f in folds] for s in range(5)]
        print(f'    {"corrected 16":26s} - penalty 4: {boot(P, y2, ka, kb, W)}')
        kb = [[(exp, table, s, f, 'centred labels') for f in folds] for s in range(5)]
        print(f'    {"corrected 16":26s} - centred labels: {boot(P, y2, ka, kb, W)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.summary:
        return summary()
    os.makedirs(OUT, exist_ok=True)
    jobs = [('A', s, m) for s in range(5) for m in METHODS]
    jobs += [('B', 'std', s, 0, m) for s in range(5) for m in METHODS]
    jobs += [('B', 'newsite', s, f, m) for s in range(5) for f in range(hg.N_FOLDS) for m in METHODS]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = [x for out in ex.map(run, jobs) for x in out]
    pd.DataFrame([x[0] for x in res]).to_csv(os.path.join(OUT, 'abide2_val.csv'), index=False)
    pd.to_pickle([x[1:] for x in res], os.path.join(OUT, 'abide2_preds.pkl'))
    print(f'{len(jobs)} jobs in {time.time() - t0:.0f} s')
    summary()


if __name__ == '__main__':
    main()
