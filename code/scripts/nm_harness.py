"""Shared evaluation harness for the new-model attempts of 2026-12-06 (validation only; ABIDE I test rows are never read).

    D = data(seed)            leak-free inputs + gap + dev_iq for the ABIDE I rows followed by the ABIDE II rows
    record(name, scores)      val AUROC etc. for a model that returns one score per row of D['X']

Run with the project venv:  .venv/Scripts/python.exe scripts/<script>.py
Code by Claude (on request).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_abide2_check as ac  # noqa: E402
import run_hg_boost as hg      # noqa: E402
import run_kp_trees as kp      # noqa: E402
import run_pn_boost as pn      # noqa: E402

OUT = os.path.join(pn.ROOT, 'results', 'new_models')
CACHE = os.path.join(OUT, 'cache')
IQ = ('FIQ', 'VIQ', 'PIQ')


def data(seed):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f'seed{seed}.pkl')
    if os.path.exists(f):
        return pd.read_pickle(f)
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    a2 = ac.abide2(False)
    tr, va, _ = pn.random_split(len(y), seed)
    X1, names = pn.features(pn.harmonise(df, pn.detect_cells(df, y, tr)), 'leakfree')
    X2 = ac.align(a2['df'], names)
    n_raw = len(names)
    X, names = kp.augment(np.vstack([X1, X2]), names, tr, np.concatenate([y, np.zeros(len(X2), int)]),
                          np.concatenate([site, a2['site']]), d['n_num'], ('gap', 'dev_iq'))
    kind = np.array(['num'] * d['n_num'] + ['site' if n.startswith('SITE_ID=') else 'cat' for n in names[d['n_num']:n_raw]]
                    + ['gap', 'gap'] + ['dev'] * (len(names) - n_raw - 2))
    D = dict(seed=seed, X=X, names=names, kind=kind, tr=tr, va=va, n1=len(X1), q2=np.arange(len(X1), len(X)),
             y=np.concatenate([y, a2['y']]).astype(float), site=np.concatenate([site, a2['site']]))
    pd.to_pickle(D, f)
    return D


def data2(seed):
    """Inside ABIDE II: 222 training rows of ABIDE II, all its other rows as 'val'.  Same column layout as data()."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f'abide2_seed{seed}.pkl')
    if os.path.exists(f):
        return pd.read_pickle(f)
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    a2 = ac.abide2(False)
    tr1 = pn.random_split(len(y), seed)[0]
    _, names = pn.features(pn.harmonise(df, pn.detect_cells(df, y, tr1)), 'leakfree')
    X2 = ac.align(a2['df'], names)
    t2, v2, e2 = pn.random_split(len(X2), seed)
    n_raw = len(names)
    X, names = kp.augment(X2, names, t2, a2['y'], a2['site'], d['n_num'], ('gap', 'dev_iq'))
    kind = np.array(['num'] * d['n_num'] + ['site' if n.startswith('SITE_ID=') else 'cat' for n in names[d['n_num']:n_raw]]
                    + ['gap', 'gap'] + ['dev'] * (len(names) - n_raw - 2))
    D = dict(seed=seed, X=X, names=names, kind=kind, tr=t2, va=np.concatenate([v2, e2]), n1=len(X2),
             q2=np.arange(0), y=a2['y'].astype(float), site=a2['site'])
    pd.to_pickle(D, f)
    return D


def col(D, name):
    return D['X'][:, D['names'].index(name)]


def impute(D, cols=None):
    """Median of the training rows; columns never measured in training are dropped."""
    X = D['X'] if cols is None else D['X'][:, cols]
    ok = (~np.isnan(X[D['tr']])).sum(0) > 0
    X = X[:, ok]
    return np.where(np.isnan(X), np.nanmedian(X[D['tr']], 0), X), ok


def metrics(D, s):
    out = {}
    for target, q in (('val', D['va']), ('abide2', D['q2'])):
        if len(q) == 0 or np.isnan(s[q]).any():
            continue
        out[f'{target}_auc'] = pn.auroc(D['y'][q], s[q])
        out[f'{target}_within'] = pn.within_site_auroc(D['y'][q], s[q], D['site'][q])
        out[f'{target}_site_share'] = hg.site_share(s[q], D['site'][q]) if np.ptp(s[q]) > 0 else np.nan
    return out


def run(models, tag, seeds=range(5), data=None):
    data = data or globals()['data']
    """models: dict name -> fn(D) returning scores for every row.  Appends to results/new_models/<tag>.csv / .pkl."""
    os.makedirs(OUT, exist_ok=True)
    rows, preds = [], {}
    for seed in seeds:
        D = data(seed)
        for name, fn in models.items():
            s = np.asarray(fn(D), float)
            rows.append(dict(model=name, seed=seed, **metrics(D, s)))
            preds[(name, seed)] = (s[D['va']], s[D['q2']])
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, f'{tag}.csv'), index=False)
    pd.to_pickle(preds, os.path.join(OUT, f'{tag}_preds.pkl'))
    table(r)
    return r, preds


def table(r):
    pd.set_option('display.width', 250)
    order = list(dict.fromkeys(r.model))
    t = r.groupby('model')[[c for c in r.columns if c not in ('model', 'seed')]].mean().reindex(order)
    w = r.pivot(index='model', columns='seed', values='val_auc').reindex(order)
    t['per_seed_val'] = [' '.join(f'{a:.3f}' for a in w.loc[m]) for m in order]
    print(t.round(3).to_string())


def paired(preds, a, b, ref=None, target=0, draws=2000, data=None):
    data = data or globals()['data']
    """Mean over seeds of AUROC(a) - AUROC(b) on the val rows (target 0) or ABIDE II (1), subject-level bootstrap."""
    pb = preds if ref is None else ref
    rng = np.random.RandomState(0)
    ys = {}
    for seed in range(5):
        D = data(seed)
        ys[seed] = D['y'][D['va'] if target == 0 else D['q2']]

    def diff(ix):
        v = []
        for seed in range(5):
            i = np.arange(len(ys[seed])) if ix is None else ix[seed]
            v.append(pn.auroc(ys[seed][i], preds[(a, seed)][target][i]) - pn.auroc(ys[seed][i], pb[(b, seed)][target][i]))
        return np.mean(v)
    dr = np.array([diff([rng.randint(0, len(ys[s]), len(ys[s])) for s in range(5)]) for _ in range(draws)])
    lo, hi = np.percentile(dr, [2.5, 97.5])
    return f'{a} - {b}: {diff(None):+.3f} [{lo:+.3f}, {hi:+.3f}]'


# ----------------------------------------------------------------------------- references
def ref_rf(D):
    from sklearn.ensemble import RandomForestClassifier
    X, _ = impute(D)
    m = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features='sqrt', max_samples=0.5, n_jobs=-1,
                               random_state=D['seed']).fit(X[D['tr']], D['y'][D['tr']])
    return m.predict_proba(X)[:, 1]


def ref_glm(D):
    """Quadratic-IQ GLM of stats_classical_note: VIQ, FIQ, PIQ, mean FD + VIQ^2, FIQ^2, VIQ*FIQ; median imputation."""
    from sklearn.linear_model import LogisticRegression
    X, _ = impute(D, [D['names'].index(c) for c in ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd')])
    mu, sd = X[D['tr']].mean(0), X[D['tr']].std(0)
    Z = (X - mu) / sd
    F = np.column_stack([Z, Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 0] * Z[:, 1]])
    m = LogisticRegression(C=1e6, max_iter=2000).fit(F[D['tr']], D['y'][D['tr']])
    return m.decision_function(F)


if __name__ == '__main__':
    r, p = run({'RF (scikit-learn)': ref_rf, 'quadratic-IQ GLM': ref_glm,
                'rank average GLM + RF': lambda D: pd.Series(ref_rf(D)).rank().to_numpy()
                + pd.Series(ref_glm(D)).rank().to_numpy()}, 'reference')
    print(paired(p, 'quadratic-IQ GLM', 'RF (scikit-learn)'))
