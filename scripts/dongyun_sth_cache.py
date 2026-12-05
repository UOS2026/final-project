"""Fit candidate (c) S+T+H (leak-free) once and cache every prediction the dongyun analyses need. Validation only.

Reuses scripts/nb_builders/sth_lib.py (soyeon's S+T+H code as ported by myeonghee) unchanged. Every member is fit on
a seed's 222 training rows (or a fold of them); only validation rows and training OOF rows are predicted. Test rows
are never predicted and test labels are never read.

Jobs (each one fit of the four members glm / pat / rf / H):
  val      fit on train, predict val                                  (5)
  oof k    5-fold OOF inside train, as in generalization_study_sth    (25)
  nofd     val, members rebuilt without head motion (see below)       (5)
  perm     val with one feature group permuted across val rows        (5 groups x R repeats x 5 seeds)
  baseline the leak-free notebook baseline (zero fill + MLP), val     (5)

'nofd': the three framewise-displacement columns (func_mean_fd, func_num_fd, func_perc_fd) and their missingness
flags are removed from F1/F3, and the GLM / pattern / H members use VIQ, FIQ, PIQ only (their 4th key variable is
log mean FD in the original).

'perm': grouped permutation importance of the fitted ensemble. Validation rows of one column group are permuted
jointly (one permutation for the whole group). The members are refit on the unchanged training rows, which gives
the same fitted model (every fit uses training rows only and fixed seeds), then predict the permuted rows.

Usage: python -I dongyun_sth_cache.py <abide.csv> <out_dir> [n_jobs=4] [repeats=3]
Writes <out_dir>/sth_cache.pkl; per-job parts in <out_dir>/parts/ make the run resumable.
"""
import os
import pickle
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'nb_builders'))
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import sth_lib as S

SEEDS = range(5)
N_TREES, N_MI = 1000, 5
FD_COLS = ('func_mean_fd', 'func_num_fd', 'func_perc_fd')
KEY3 = ['VIQ', 'FIQ', 'PIQ']
GROUPS = {
    'IQ': lambda c: c in ('FIQ', 'VIQ', 'PIQ') or c.startswith('WISC_IV_'),
    'head motion (FD)': lambda c: c in FD_COLS,
    'other MRI QC': lambda c: (c.startswith(('anat_', 'func_')) and c not in FD_COLS) or c.startswith('qc_'),
    'demographics': lambda c: c in ('AGE_AT_SCAN', 'AGE_AT_MPRAGE', 'SEX', 'HANDEDNESS_CATEGORY',
                                    'HANDEDNESS_SCORES', 'BMI', 'EYE_STATUS_AT_SCAN'),
    'site': lambda c: c == 'SITE_ID',
}


def random_split(n, seed, train_ratio=0.2, val_ratio=0.2):  # notebook's split, unchanged
    perm = np.random.RandomState(seed).permutation(n)
    n_train, n_val = int(n * train_ratio), int(n * val_ratio)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


# ------------------------------------------------------------------ members without head motion (KEY3)
def _quad3(Z, idx):
    v, f, p = (Z[:, idx[c]] for c in KEY3)
    return np.column_stack([v, f, p, v * v, f * f, v * f])


def _glmq3(Xi, fit_rows, pred_rows, y, cols):
    idx = {c: cols.index(c) for c in KEY3}
    Zr, Zv = S.sth_standardise(Xi[fit_rows], Xi[pred_rows])
    f = S.sth_logit_fit(_quad3(Zr, idx), y[fit_rows])
    return S.sth_logit_predict(f, _quad3(Zv, idx))


def _glm_avg3(ctx, fit_rows, pred_rows, n_mi=N_MI):
    y, site, preds = ctx['y'], ctx['site'], []
    for feat in ('F1', 'F3'):
        X, cols0 = ctx[feat]
        imps = {'median': [S.sth_impute(X, fit_rows, 'median')], 'miceclip': [S.sth_impute(X, fit_rows, 'miceclip')],
                'mi5': [S.sth_impute(X, fit_rows, f'micepost{k}') for k in range(n_mi)]}
        for cps in imps.values():
            keep = np.all([np.ptp(c[fit_rows], axis=0) > 0 for c in cps], axis=0)
            cols = [c for c, k in zip(cols0, keep) if k]
            cps = [c[:, keep] for c in cps]
            for harm in ('none', 'combat'):
                pv = np.zeros(len(pred_rows))
                for c in cps:
                    if harm == 'combat':
                        nuniq = np.array([len(np.unique(c[fit_rows][:, j])) for j in range(c.shape[1])])
                        c = S.sth_combat(c, fit_rows, site, y, nuniq > 10)
                    pv += _glmq3(c, fit_rows, pred_rows, y, cols) / len(cps)
                preds.append(pv)
    return np.mean(preds, 0)


def _pattern3(ctx, fit_rows, pred_rows):
    y, raw = ctx['y'], ctx['raw']
    X1, cols1 = ctx['F1']
    p = np.array(_glmq3(S.sth_impute(X1, fit_rows, 'median'), fit_rows, pred_rows, y, cols1), float)
    obs = ~np.isnan(raw)
    cache = {}
    for n_i, v in enumerate(pred_rows):
        o = tuple(obs[v])
        if o not in cache:
            rows = fit_rows[np.all(obs[fit_rows][:, list(o)], 1)] if any(o) else fit_rows[:0]
            if len(rows) < 40 or not any(o):
                cache[o] = None
            else:
                oi = [k for k in range(raw.shape[1]) if o[k]]
                mu, sd = raw[rows][:, oi].mean(0), raw[rows][:, oi].std(0) + 1e-9

                def des(Zo, oi=oi):
                    pos = {c: a for a, c in enumerate(oi)}
                    c = [Zo[:, a] for a in range(len(oi))]
                    if 0 in pos:
                        c.append(Zo[:, pos[0]] ** 2)
                    if 1 in pos:
                        c.append(Zo[:, pos[1]] ** 2)
                    if 0 in pos and 1 in pos:
                        c.append(Zo[:, pos[0]] * Zo[:, pos[1]])
                    return np.column_stack(c)
                cache[o] = (oi, mu, sd, des, S.sth_logit_fit(des((raw[rows][:, oi] - mu) / sd), y[rows]))
        c = cache[o]
        if c is not None:
            oi, mu, sd, des, f = c
            p[n_i] = S.sth_logit_predict(f, des(((raw[v, oi] - mu) / sd)[None]))[0]
    return p


def nofd_context(ctx):
    c2 = dict(ctx)
    for k in ('F1', 'F3'):
        X, cols = ctx[k]
        keep = [j for j, c in enumerate(cols) if (c[5:] if c.startswith('MISS_') else c) not in FD_COLS]
        c2[k] = (X[:, keep], [cols[j] for j in keep])
    c2['raw'] = ctx['raw'][:, :3]  # STH_KEY4 = VIQ, FIQ, PIQ, log FD -> drop FD
    tr = ctx['tr']
    c2['Zh'] = (c2['raw'] - np.nanmean(c2['raw'][tr], 0)) / np.nanstd(c2['raw'][tr], 0)
    return c2


def nofd_members(ctx, fit_rows, pred_rows, seed):
    c2 = nofd_context(ctx)
    return {'glm': _glm_avg3(c2, fit_rows, pred_rows), 'pat': _pattern3(c2, fit_rows, pred_rows),
            'rf': S.sth_rf(c2, fit_rows, pred_rows, seed, N_TREES), 'H': S.sth_hier(c2, fit_rows, pred_rows, seed)}


# ------------------------------------------------------------------ leak-free notebook baseline (as in the v2 notebook)
def baseline_leakfree(df_raw, y, seed):
    import copy
    from sklearn.metrics import accuracy_score
    from sklearn.neural_network import MLPClassifier
    tr, va, _ = random_split(len(y), seed)
    d = S.sth_leakfree_df(df_raw, y, tr)
    num, cat = S.sth_column_lists(df_raw)
    n = d[num].astype(float)
    n = (n - n.min()) / (n.max() - n.min())
    blocks = []
    for col in cat:
        v = d[col].astype('string')
        oh = pd.get_dummies(v, prefix=col, dtype=float)
        oh[v.isna().to_numpy()] = np.nan
        blocks.append(oh)
    Xd = pd.concat([n] + blocks, axis=1)
    Xd = Xd[[c for c in Xd.columns if not c.startswith(S.STH_TT)]].fillna(0.0).to_numpy()
    mlp = MLPClassifier(hidden_layer_sizes=(64,), learning_rate_init=0.005, alpha=5e-4, random_state=seed)
    best, best_m, bad = -1, None, 0
    for _ in range(1000):
        mlp.partial_fit(Xd[tr], y[tr], classes=[0, 1])
        acc = accuracy_score(y[va], mlp.predict(Xd[va]))
        if acc > best:
            best, best_m, bad = acc, copy.deepcopy(mlp), 0
        else:
            bad += 1
            if bad >= 100:
                break
    return best_m.predict_proba(Xd[va])[:, 1]


# ------------------------------------------------------------------ jobs
def job(csv, seed, kind, k, out_dir):
    path = os.path.join(out_dir, 'parts', f'{seed}_{kind}_{k}.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    warnings.filterwarnings('ignore')
    t0 = time.time()
    df_raw = pd.read_csv(csv).replace(-9999, np.nan)
    y = (df_raw['DX_GROUP'] == 1).astype(int).to_numpy()
    tr, va, _ = random_split(len(y), seed)  # test indices are never used
    if kind == 'baseline':
        out = {'baseline': baseline_leakfree(df_raw, y, seed)}
    elif kind == 'perm':
        g, r = k
        cols = [c for c in df_raw.columns if GROUPS[g](c)]
        rng = np.random.RandomState(1000 * seed + 17 * r + list(GROUPS).index(g))
        d = df_raw.copy()
        d.loc[va, cols] = df_raw.loc[va[rng.permutation(len(va))], cols].to_numpy()
        out = S.sth_members(S.sth_context(d, y, tr), tr, va, seed, N_TREES, N_MI)
    else:
        ctx = S.sth_context(df_raw, y, tr)
        if kind == 'val':
            out = S.sth_members(ctx, tr, va, seed, N_TREES, N_MI)
        elif kind == 'oof':
            a, b = S.sth_folds(y[tr], seed)[k]
            out = S.sth_members(ctx, tr[a], tr[b], seed, N_TREES, N_MI)
        elif kind == 'nofd':
            out = nofd_members(ctx, tr, va, seed)
        else:
            raise ValueError(kind)
    res = dict(seed=seed, kind=kind, k=k, out=out, sec=time.time() - t0)
    with open(path + '.tmp', 'wb') as fh:
        pickle.dump(res, fh)
    os.replace(path + '.tmp', path)
    print(f'done seed {seed} {kind} {k} {res["sec"]:.0f}s', flush=True)
    return res


def main():
    csv, out_dir = sys.argv[1], sys.argv[2]
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    only = sys.argv[5].split(',') if len(sys.argv) > 5 else None  # e.g. "val" for a timing run
    os.makedirs(os.path.join(out_dir, 'parts'), exist_ok=True)
    jobs = ([(s, 'val', None) for s in SEEDS] + [(s, 'baseline', None) for s in SEEDS]
            + [(s, 'oof', k) for s in SEEDS for k in range(5)] + [(s, 'nofd', None) for s in SEEDS]
            + [(s, 'perm', (g, r)) for s in SEEDS for g in GROUPS for r in range(reps)])
    if only:
        jobs = [j for j in jobs if j[1] in only]
    t = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(job)(csv, s, kd, k, out_dir) for s, kd, k in jobs)
    if only:
        print('partial run, no cache written; %.0f s' % (time.time() - t))
        return
    df_raw = pd.read_csv(csv).replace(-9999, np.nan)
    y = (df_raw['DX_GROUP'] == 1).astype(int).to_numpy()
    C = {}
    for s in SEEDS:
        tr, va, _ = random_split(len(y), s)
        C[s] = dict(tr=tr, va=va, val=None, oof={m: np.zeros(len(tr)) for m in S.STH_MEMBERS}, nofd=None,
                    baseline=None, perm={})
    for r in res:
        s, kd, k, o = r['seed'], r['kind'], r['k'], r['out']
        if kd == 'val':
            C[s]['val'] = o
        elif kd == 'oof':
            b = S.sth_folds(y[C[s]['tr']], s)[k][1]
            for m in S.STH_MEMBERS:
                C[s]['oof'][m][b] = o[m]
        elif kd == 'nofd':
            C[s]['nofd'] = o
        elif kd == 'baseline':
            C[s]['baseline'] = o['baseline']
        else:
            C[s]['perm'][k] = o
    with open(os.path.join(out_dir, 'sth_cache.pkl'), 'wb') as fh:
        pickle.dump(dict(cache=C, groups=list(GROUPS), reps=reps), fh)
    print('cache written; %d jobs, %.0f s' % (len(res), time.time() - t))


if __name__ == '__main__':
    main()
