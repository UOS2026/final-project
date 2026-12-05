"""Trees whose nodes are the subjects themselves (validation only; ABIDE II transfer with fixed settings).

A decision tree has questions as nodes.  Here the training rows are the nodes and a tree connects them.

  distance      z-scored numeric columns (training mean / sd, clipped at +-4), root mean squared difference over the
                columns both rows have measured (at least MIN_COMMON).  A missing value creates no similarity.
                Site columns are not used.
  typicality    minus the mean distance to the K_TC nearest training controls ("typical first").
  undirected    minimum spanning tree of the training rows; labels are smoothed along the tree,
                f = (I + alpha L)^-1 y, and a query takes the value of its nearest training row.
  directed      every row points to the nearest row that is more typical than itself, so the root is the most
                typical subject and a path walks from the periphery to the centre.  A query is attached the same
                way.  Scores: length of the path to the root, and the labels met along the path with weights gamma^k.
  cross-site    the same trees built from edges between different sites only.
  references    typicality alone, k nearest neighbours (all sites / other sites only).

Nothing is selected: every row of the tables is reported.  Derivation and code by Claude (on request).

    python scripts/run_row_trees.py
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

OUT = os.path.join(pn.ROOT, 'results', 'row_trees')
MIN_COMMON, K_TC, K_NN = 5, 10, 15
IQ_SET = ('AGE_AT_SCAN', 'FIQ', 'VIQ', 'PIQ', 'VIQ_minus_PIQ', 'FIQ_minus_meanVP')


def zscore(X, tr):
    with np.errstate(invalid='ignore', divide='ignore'):
        mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0)
    keep = np.isfinite(sd) & (sd > 0) & ((~np.isnan(X[tr])).sum(0) >= 20)
    return np.clip((X[:, keep] - mu[keep]) / sd[keep], -4, 4), keep


def dist(A, B):
    """Root mean squared difference over commonly measured columns; inf when fewer than MIN_COMMON."""
    ma, mb = ~np.isnan(A), ~np.isnan(B)
    a, b = np.where(ma, A, 0.0), np.where(mb, B, 0.0)
    cnt = ma.astype(float) @ mb.astype(float).T
    sq = (a ** 2 * ma) @ mb.T.astype(float) + ma.astype(float) @ (b ** 2 * mb).T - 2 * a @ b.T
    with np.errstate(invalid='ignore', divide='ignore'):
        d = np.sqrt(np.maximum(sq, 0) / cnt)
    d[cnt < MIN_COMMON] = np.inf
    return d


def typicality(Dq_tc, same_row=None):
    """Minus the mean distance to the K_TC nearest controls (columns of Dq_tc are the training controls)."""
    D = Dq_tc.copy()
    if same_row is not None:
        D[same_row] = np.inf                                   # a control is not its own neighbour
    D = np.sort(D, 1)[:, :K_TC]
    D = np.where(np.isfinite(D), D, np.nan)
    with np.errstate(invalid='ignore'):
        return -np.nanmean(D, 1)


def mst(D):
    """Prim.  Returns the edge list of a minimum spanning forest (inf edges are never used)."""
    n = len(D)
    done = np.zeros(n, bool)
    edges = []
    for start in range(n):
        if done[start]:
            continue
        done[start] = True
        best, src = D[start].copy(), np.full(n, start)
        best[done] = np.inf
        while True:
            j = int(np.argmin(best))
            if not np.isfinite(best[j]):
                break
            edges.append((src[j], j))
            done[j] = True
            upd = (D[j] < best) & ~done
            best[upd], src[upd] = D[j][upd], j
            best[j] = np.inf
    return edges


def smooth_on_tree(edges, y, alpha):
    n = len(y)
    L = np.zeros((n, n))
    for a, b in edges:
        L[a, a] += 1
        L[b, b] += 1
        L[a, b] -= 1
        L[b, a] -= 1
    return np.linalg.solve(np.eye(n) + alpha * L, y)


def parents(Dtt, t, allowed):
    """Nearest more-typical row for every training row (-1 for a root)."""
    ok = (t[None, :] > t[:, None]) & allowed & np.isfinite(Dtt)
    d = np.where(ok, Dtt, np.inf)
    par = np.argmin(d, 1)
    par[~np.isfinite(d[np.arange(len(d)), par])] = -1
    return par


def path_scores(par, Dtt, ytr, first, first_d, gammas):
    """Walk from the query's first ancestor to the root."""
    length = np.zeros(len(first))
    lab = {g: np.zeros(len(first)) for g in gammas}
    for q in range(len(first)):
        j, k, tot = first[q], 0, first_d[q] if first[q] >= 0 else 0.0
        num = {g: 0.0 for g in gammas}
        den = {g: 0.0 for g in gammas}
        while j >= 0 and k < len(par) + 1:
            for g in gammas:
                num[g] += g ** k * ytr[j]
                den[g] += g ** k
            nxt = par[j]
            if nxt >= 0:
                tot += Dtt[j, nxt]
            j, k = nxt, k + 1
        length[q] = tot
        for g in gammas:
            lab[g][q] = num[g] / den[g] if den[g] > 0 else ytr.mean()
    return length, lab


def models(Ztr, ytr, site_tr, Zq, site_q):
    """All scores for the query rows.  site_q may hold sites that are not in training (then cross-site = all)."""
    Dtt, Dqt = dist(Ztr, Ztr), dist(Zq, Ztr)
    np.fill_diagonal(Dtt, np.inf)
    tc = np.flatnonzero(ytr == 0)
    self_tc = (np.arange(len(ytr))[:, None] == tc[None, :])
    t_tr, t_q = typicality(Dtt[:, tc], self_tc), typicality(Dqt[:, tc])
    t_tr = np.where(np.isnan(t_tr), np.nanmin(t_tr), t_tr)
    t_q = np.where(np.isnan(t_q), np.nanmin(t_tr), t_q)
    out = {'typicality (no tree)': -t_q}
    for tag, cross in (('', False), (', other sites only', True)):
        okt = (site_tr[:, None] != site_tr[None, :]) if cross else np.ones_like(Dtt, bool)
        okq = (site_q[:, None] != site_tr[None, :]) if cross else np.ones_like(Dqt, bool)
        Dt, Dq = np.where(okt, Dtt, np.inf), np.where(okq, Dqt, np.inf)
        # reference: k nearest neighbours
        idx = np.argsort(Dq, 1)[:, :K_NN]
        w = np.isfinite(np.take_along_axis(Dq, idx, 1))
        out[f'kNN {K_NN}{tag}'] = np.where(w.sum(1) > 0, (ytr[idx] * w).sum(1) / np.maximum(w.sum(1), 1), ytr.mean())
        # undirected: minimum spanning tree, labels smoothed along it
        edges = mst(Dt)
        near = np.argmin(Dq, 1)
        has = np.isfinite(Dq[np.arange(len(Dq)), near])
        for alpha in (2.0, 8.0):
            f = smooth_on_tree(edges, ytr, alpha)
            out[f'undirected tree, alpha={alpha:g}{tag}'] = np.where(has, f[near], ytr.mean())
        # directed: towards the more typical
        par = parents(Dtt, t_tr, okt)
        dq = np.where((t_tr[None, :] > t_q[:, None]) & okq & np.isfinite(Dqt), Dqt, np.inf)
        first = np.argmin(dq, 1)
        fd = dq[np.arange(len(dq)), first]
        first = np.where(np.isfinite(fd), first, -1)
        length, lab = path_scores(par, Dtt, ytr, first, np.where(np.isfinite(fd), fd, 0.0), (0.5, 0.8))
        out[f'directed tree, path length{tag}'] = length
        for g, s in lab.items():
            out[f'directed tree, path labels gamma={g:g}{tag}'] = s
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    a2 = ac.abide2(False)
    rows = []
    for seed in range(5):
        tr, va, _ = pn.random_split(len(y), seed)
        X1, names = pn.features(pn.harmonise(df, pn.detect_cells(df, y, tr)), 'leakfree')
        X2 = ac.align(a2['df'], names)
        Xall, nm = kp.augment(np.vstack([X1, X2]), names, tr, np.concatenate([y, np.zeros(len(X2), int)]),
                              np.concatenate([site, a2['site']]), d['n_num'], ('gap',))
        n1 = len(X1)
        for fs in ('all numeric', 'IQ and age'):
            cols = [i for i, n in enumerate(nm) if (i < d['n_num'] or n in IQ_SET) and
                    (fs == 'all numeric' or n in IQ_SET)]
            Z, keep = zscore(Xall[:, cols], tr)
            for target, q, yq, sq in (('ABIDE I val', va, y[va], site[va]),
                                      ('ABIDE II', np.arange(n1, len(Xall)), a2['y'], a2['site'])):
                sc = models(Z[tr], y[tr].astype(float), site[tr], Z[q], sq)
                for name, s in sc.items():
                    rows.append(dict(seed=seed, features=fs, n_cols=int(keep.sum()), target=target, model=name,
                                     auc=pn.auroc(yq, s), within_site=pn.within_site_auroc(yq, s, sq),
                                     site_share=hg.site_share(s, sq) if np.ptp(s) > 0 else np.nan))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, 'row_trees.csv'), index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 200)
    order = list(dict.fromkeys(r.model))
    for fs in ('all numeric', 'IQ and age'):
        g = r[r.features == fs]
        t = g.pivot_table(index='model', columns='target', values=['auc', 'within_site', 'site_share']).reindex(order)
        w = g[g.target == 'ABIDE I val'].pivot(index='model', columns='seed', values='auc').reindex(order)
        t['per_seed_val'] = [' '.join(f'{a:.3f}' for a in w.loc[m]) for m in order]
        print(f'\n[{fs}, {int(g.n_cols.iloc[0])} columns] mean over seeds 0-4 (trained on the 222 ABIDE I training rows)')
        print(t.round(3).to_string())
    print('\nreference forests (results/abide2_check): plain forest raw inputs val .616 / ABIDE II .668; plain forest '
          '.644 / .643; corrected 16 .666 / .627')


if __name__ == '__main__':
    main()
