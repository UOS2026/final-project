"""Where does a forest's class separation come from: measured values or the collection process?  (validation only)

A measure, and a predictor that falls out of it.

Forest: an ordinary random forest (variance-reduction splits, a row with a missing split value follows a learned
default direction, so missingness can be used).  For one tree the prediction of row x telescopes along its path,

    F(x) = root mean + sum over the splits on the path of (child mean - node mean).

1. Query side.  Each path increment is filed by how x was routed at that split:
       value        x has a measured value in an ordinary column
       missing      x has no value there and followed the default direction
       site column  the split is on a site indicator
       instrument   the split is on an IQ-instrument indicator
2. Training-label side.  Every node mean is a mean of training labels, so with the structure fixed the prediction is
   linear in the label vector.  y = overall mean + site offset + within-site residual; the overall mean cancels in
   every increment, so each increment splits exactly into a site-offset part and a within-site part.
3. Together:  F(x) = const + sum over 4 routes x 2 label parts of F_km(x), exactly.
   The class separation on held-out rows, D = mean score of ASD - mean score of controls, is linear in F and
   therefore splits into the same 8 cells.  Only (value route, within-site labels) is free of the two process
   channels; process share = 1 - D[value, within] / D.
   "Strict" accounting: once a path has passed a missing / site / instrument routing, everything below it is also
   counted as process (the later splits act inside a process-defined subgroup).  Direct <= strict brackets the share.

Predictor: keep only the clean cell(s) of the same forest ("route-filtered readout"); no retraining.

Runs: ABIDE I raw inputs, leak-free inputs, leak-free + gap + dev_iq (val rows and ABIDE II transfer); inside ABIDE II
(train 222, score the rest); a planted leak (FIQ blanked for ASD rows with probability rho) as a sanity check.
Derivation and code by Claude (on request).  No test rows of ABIDE I.

    python scripts/run_route_split.py --workers 10
    python scripts/run_route_split.py --summary
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_abide2_check as ac  # noqa: E402
import run_hg_boost as hg      # noqa: E402
import run_kp_trees as kp      # noqa: E402
import run_pn_boost as pn      # noqa: E402

OUT = os.path.join(pn.ROOT, 'results', 'route_split')
TREES, DEPTH, MIN_CHILD, SUBSAMPLE = 500, 12, 5, 0.5
ROUTES = ('value', 'missing', 'site column', 'instrument')
PARTS = ('site offset', 'within site')
CONFIGS = ('raw', 'leak-free', 'leak-free + gap + dev_iq', 'inside ABIDE II', 'planted 0.2', 'planted 0.5')


# ----------------------------------------------------------------------------- forest
def best_split(X, y, rows, cols):
    n, S = len(rows), y[rows].sum()
    best, out = 1e-12, None
    for j in cols:
        x = X[rows, j]
        m = ~np.isnan(x)
        nm = int(m.sum())
        if nm == 0:
            continue
        n0, S0 = n - nm, y[rows[~m]].sum()
        o = np.argsort(x[m], kind='stable')
        xs, cs = x[m][o], np.cumsum(y[rows[m]][o])
        k = np.arange(1, nm + 1)
        valid = np.append(xs[1:] != xs[:-1], n0 > 0)          # last cut: every measured row left, missing rows right
        for dl in ((True, False) if n0 else (False,)):
            nL = k + (n0 if dl else 0)
            SL = cs + (S0 if dl else 0.0)
            nR = n - nL
            ok = valid & (nL >= MIN_CHILD) & (nR >= MIN_CHILD)
            if not ok.any():
                continue
            gain = np.where(ok, SL ** 2 / nL + (S - SL) ** 2 / np.maximum(nR, 1) - S ** 2 / n, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > best:
                best, out = gain[i], (j, xs[i] if i == nm - 1 else (xs[i] + xs[i + 1]) / 2, dl)
    return out


def route(X, rows, j, thr, dl):
    x = X[rows, j]
    miss = np.isnan(x)
    with np.errstate(invalid='ignore'):
        return np.where(miss, dl, x <= thr), miss


def grow(X, y, s, r, rows, depth, rng, mtry):
    stats = (y[rows].mean(), s[rows].mean(), r[rows].mean())
    if depth == 0 or len(rows) < 2 * MIN_CHILD or y[rows].min() == y[rows].max():
        return stats + (None,)
    sp = best_split(X, y, rows, rng.choice(X.shape[1], mtry, replace=False))
    if sp is None:
        return stats + (None,)
    left, _ = route(X, rows, *sp)
    return stats + sp + (grow(X, y, s, r, rows[left], depth - 1, rng, mtry),
                         grow(X, y, s, r, rows[~left], depth - 1, rng, mtry))


def walk(node, X, q, taint, kind, D, Dc, P):
    """D[route, part, row]: direct accounting.  Dc[part, row]: increments on paths not yet touched by the process."""
    if len(q) == 0:
        return
    if node[3] is None:
        P[q] += node[0]
        return
    j, thr, dl, L, R = node[3:]
    left, miss = route(X, q, j, thr, dl)
    cls = np.where(miss, 1, kind[j])
    for child, sel in ((L, left), (R, ~left)):
        qs, c = q[sel], cls[sel]
        if len(qs) == 0:
            continue
        ds, dr = child[1] - node[1], child[2] - node[2]
        D[c, 0, qs] += ds
        D[c, 1, qs] += dr
        t = taint[sel] | (c != 0)
        Dc[0, qs[~t]] += ds
        Dc[1, qs[~t]] += dr
        walk(child, X, qs, t, kind, D, Dc, P)


def forest(X, y, site, tr, names, seed):
    """Returns const and the per-row components for all rows of X (training rows included; use held-out rows only)."""
    ytr = y[tr].astype(float)
    off = pd.Series(ytr).groupby(site[tr]).transform('mean').to_numpy() - ytr.mean()
    yy, s, r = np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X))
    yy[tr], s[tr], r[tr] = ytr, off, ytr - ytr.mean() - off
    kind = np.array([2 if n.startswith('SITE_ID=') else 3 if n.split('=')[0] in pn.TT else 0 for n in names])
    rng = np.random.RandomState(seed)
    mtry = max(1, int(round(np.sqrt(X.shape[1]))))
    D, Dc, P = np.zeros((4, 2, len(X))), np.zeros((2, len(X))), np.zeros(len(X))
    const, q = 0.0, np.arange(len(X))
    for _ in range(TREES):
        bag = tr[rng.choice(len(tr), int(SUBSAMPLE * len(tr)), replace=False)]
        tree = grow(X, yy, s, r, bag, DEPTH, rng, mtry)
        const += tree[0]
        walk(tree, X, q, np.zeros(len(q), bool), kind, D, Dc, P)
    return const / TREES, D / TREES, Dc / TREES, P / TREES


# ----------------------------------------------------------------------------- jobs
def gap(v, y):
    return v[y == 1].mean() - v[y == 0].mean()


def readouts(const, D, Dc):
    F = const + D.sum((0, 1))
    return {'full score': F, 'value routes': D[0].sum(0), 'value routes, within-site labels': D[0, 1],
            'all routes, within-site labels': D[:, 1].sum(0), 'strict clean': Dc.sum(0),
            'strict clean, within-site labels': Dc[1], 'process part (full - clean cell)': F - D[0, 1]}


def run_job(job):
    config, seed = job
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    a2 = ac.abide2(False)
    tr, va, _ = pn.random_split(len(y), seed)
    cells = pn.detect_cells(df, y, tr)
    targets = {}
    if config == 'raw':
        X1, names = pn.features(df, 'raw')
    else:
        X1, names = pn.features(pn.harmonise(df, cells), 'leakfree')
    X2 = ac.align(a2['df'], names)
    X = np.vstack([X1, X2])
    yall, sall = np.concatenate([y, a2['y']]), np.concatenate([site, a2['site']])
    n1 = len(X1)
    if config == 'inside ABIDE II':
        t2, v2, e2 = pn.random_split(len(X2), seed)
        tr = n1 + t2
        targets['ABIDE II held-out rows'] = n1 + np.concatenate([v2, e2])
    else:
        if config == 'leak-free + gap + dev_iq':
            X, names = kp.augment(X, names, tr, np.concatenate([y, np.zeros(len(X2), int)]), sall, d['n_num'],
                                  ('gap', 'dev_iq'))
        if config.startswith('planted'):
            rho, j = float(config.split()[1]), names.index('FIQ')
            hit = (np.random.RandomState(500 + seed).rand(len(X)) < rho) & (yall == 1)
            X = X.copy()
            X[hit, j] = np.nan
        targets['ABIDE I val'] = va
        if not config.startswith('planted'):
            targets['ABIDE II'] = np.arange(n1, len(X))
    t0 = time.time()
    const, D, Dc, P = forest(X, yall, sall, tr, names, seed)
    rows, keep = [], {}
    for target, q in targets.items():
        yq, sq = yall[q], sall[q]
        total = gap(const + D.sum((0, 1))[q], yq)
        row = dict(config=config, seed=seed, target=target, n=len(q), sec=time.time() - t0,
                   exact_err=float(np.abs(P - const - D.sum((0, 1))).max()), separation=total,
                   strict_clean=gap(Dc.sum(0)[q], yq) / total, strict_clean_within=gap(Dc[1][q], yq) / total)
        for a, rt in enumerate(ROUTES):
            for b, pt in enumerate(PARTS):
                row[f'{rt} | {pt}'] = gap(D[a, b][q], yq) / total
        for name, v in readouts(const, D, Dc).items():
            vq = v[q]
            row[f'auc: {name}'] = pn.auroc(yq, vq)
            row[f'within: {name}'] = pn.within_site_auroc(yq, vq, sq)
            row[f'share: {name}'] = hg.site_share(vq, sq) if np.ptp(vq) > 0 else np.nan
        rows.append(row)
        keep[target] = (q, yq, D[:, :, q], Dc[:, q])
    return rows, (job, keep)


def summary():
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    r = pd.read_csv(os.path.join(OUT, 'route_split.csv'))
    r['setting'] = r.config + ' -> ' + r.target
    order = list(dict.fromkeys(r.setting))
    cells = [f'{rt} | {pt}' for rt in ROUTES for pt in PARTS]
    print(f'exactness: largest |leaf prediction - (const + sum of the 8 cells)| over all fits {r.exact_err.max():.1e}')
    t = r.groupby('setting')[['separation'] + cells].mean().reindex(order)
    t.columns = ['separation'] + [c.replace('site column', 'site col').replace('instrument', 'instr')
                                  .replace('site offset', 'offs').replace('within site', 'within') for c in cells]
    print('\n[1] class separation of the full score and its 8 cells as shares of it (mean over seeds 0-4)')
    print(t.round(3).to_string())
    r['process_direct'] = 1 - r['value | within site']
    r['process_strict'] = 1 - r['strict_clean_within']
    r['missing_route'] = r['missing | site offset'] + r['missing | within site']
    r['process_columns'] = r[[c for c in cells if c.startswith(('site column', 'instrument'))]].sum(1)
    r['site_offset_labels'] = r[[c for c in cells if c.endswith('site offset')]].sum(1)
    cols = ['missing_route', 'process_columns', 'site_offset_labels', 'process_direct', 'process_strict']
    print('\n[2] process share of the separation: by channel, direct total, strict total (mean over seeds; per-seed '
          'direct totals in the last column)')
    t = r.groupby('setting')[cols].mean().reindex(order)
    w = r.pivot(index='setting', columns='seed', values='process_direct').reindex(order)
    t['per_seed_direct'] = [' '.join(f'{a:.2f}' for a in w.loc[s]) for s in order]
    print(t.round(3).to_string())
    names = [c[5:] for c in r.columns if c.startswith('auc: ')]
    for pre, title in (('auc', 'pooled AUROC'), ('within', 'within-site AUROC'), ('share', 'between-site share of the score')):
        print(f'\n[3] {title} of each readout of the same forest (mean over seeds)')
        t = r.groupby('setting')[[f'{pre}: {n}' for n in names]].mean().reindex(order)
        t.columns = ['full', 'value', 'value+within', 'all+within', 'strict', 'strict+within', 'process part']
        print(t.round(3).to_string())
    P = dict(pd.read_pickle(os.path.join(OUT, 'route_split_parts.pkl')))
    rng = np.random.RandomState(0)
    print('\n[4] direct process share, subject-level bootstrap 95% interval (2,000 draws, mean over seeds)')
    for s in order:
        config, target = s.split(' -> ')
        draws = []
        for _ in range(2000):
            v = []
            for seed in range(5):
                q, yq, D, _ = P[(config, seed)][target]
                i = rng.randint(0, len(yq), len(yq))
                v.append(1 - gap(D[0, 1][i], yq[i]) / gap(D.sum((0, 1))[i], yq[i]))
            draws.append(np.mean(v))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        print(f'{s:48s} {r[r.setting == s].process_direct.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')
    W = {}
    print()
    print('[5] pooled AUROC of a filtered readout minus the full score of the same forest, same bootstrap')
    for s in order:
        config, target = s.split(' -> ')
        for name, pick in (('value routes', lambda D, Dc: D[0].sum(0)),
                           ('value routes, within-site labels', lambda D, Dc: D[0, 1]),
                           ('strict clean, within-site labels', lambda D, Dc: Dc[1])):
            def diff(draw):
                v = []
                for seed in range(5):
                    q, yq, D, Dc = P[(config, seed)][target]
                    if draw is None:
                        i = np.arange(len(yq))
                    else:
                        i = W.setdefault((len(yq), draw, seed), np.random.RandomState(1000 * draw + seed)
                                         .randint(0, len(yq), len(yq)))
                    v.append(pn.auroc(yq[i], pick(D, Dc)[i]) - pn.auroc(yq[i], D.sum((0, 1))[i]))
                return np.mean(v)
            dr = np.array([diff(b) for b in range(1000)])
            lo, hi = np.percentile(dr, [2.5, 97.5])
            print(f'{s:44s} {name:34s} {diff(None):+.3f} [{lo:+.3f}, {hi:+.3f}]')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.summary:
        return summary()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(c, s) for c in CONFIGS for s in range(5)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run_job, jobs))
    pd.DataFrame([x for rws, _ in res for x in rws]).to_csv(os.path.join(OUT, 'route_split.csv'), index=False)
    pd.to_pickle([k for _, k in res], os.path.join(OUT, 'route_split_parts.pkl'))
    print(f'{len(jobs)} forests in {time.time() - t0:.0f} s')
    summary()


if __name__ == '__main__':
    main()
