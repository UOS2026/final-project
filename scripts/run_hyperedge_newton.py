"""The tree of XGBoost / RF replaced by a hyperedge family (validation only; ABIDE II transfer with fixed settings).

Idea kept from XGBoost: second-order objective, closed-form weights, greedy growth by the objective decrease.
Idea kept from RF: many models on random halves of the rows and random columns, averaged.
Structure changed: the leaves of a tree are disjoint row sets.  Here the row sets (hyperedges) may overlap, and a row
that has no measured value in a column belongs to none of that column's hyperedges.

  score        F = F0 + B w,  B (n x E) the incidence matrix of the hyperedges
  objective    Q(w) = g'Bw + 1/2 w'B'HBw + lam/2 w'w          (g, h: first and second derivatives of the loss at F0)
  weights      w* = -(B'HB + lam I)^-1 B'g,   Q(w*) = -1/2 G'A^-1 G   with G = B'g, A = B'HB + lam I
  growth       adding hyperedge e lowers Q by  1/2 (G_e - c'A^-1 G)^2 / (H_e + lam - c'A^-1 c),  c = B'H b_e

Checked numerically below:
  1. disjoint hyperedges        -> w_e = -G_e / (H_e + lam), the XGBoost leaf weight, and the XGBoost objective
  2. any family                 -> the growth formula equals the brute-force decrease of Q
  3. parent P plus L inside P   -> with lam = 0 the growth formula is the XGBoost split gain
                                   1/2 [G_L^2/H_L + G_R^2/H_R - G_P^2/H_P];  with h = 1 it is the RF variance decrease

Table structure = one hyperedge per (column, value bin); hypergraph structure = these plus intersections that the
growth rule chooses.  Site columns are not used.  Nothing is selected: every row of the tables is reported.
Derivation and code by Claude (on request).  No test rows.

    python scripts/run_hyperedge_newton.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_abide2_check as ac  # noqa: E402
import run_hg_boost as hg      # noqa: E402
import run_kp_trees as kp      # noqa: E402
import run_pn_boost as pn      # noqa: E402

OUT = os.path.join(pn.ROOT, 'results', 'hyperedge_newton')
MIN_SIZE, MAX_ORDER, LAM = 5, 3, 1.0
GAP = ('VIQ_minus_PIQ', 'FIQ_minus_meanVP')


# ----------------------------------------------------------------------------- formulas
def weights(B, g, h, lam):
    A = B.T @ (h[:, None] * B) + lam * np.eye(B.shape[1])
    G = B.T @ g
    w = -np.linalg.solve(A, G)
    return w, 0.5 * G @ w                                   # Q(w*) = -1/2 G'A^-1 G


def growth(Bs, Bc, g, h, lam):
    """Decrease of Q when each column of Bc is added to the family Bs (Schur complement)."""
    Gc, Hc = Bc.T @ g, Bc.T @ h
    if Bs.shape[1] == 0:
        return 0.5 * Gc ** 2 / (Hc + lam)
    Ai = np.linalg.inv(Bs.T @ (h[:, None] * Bs) + lam * np.eye(Bs.shape[1]))
    C = Bs.T @ (h[:, None] * Bc)
    num = Gc - C.T @ (Ai @ (Bs.T @ g))
    den = Hc + lam - (C * (Ai @ C)).sum(0)
    return np.where(den > 1e-10, 0.5 * num ** 2 / np.maximum(den, 1e-10), 0.0)


def checks():
    rng = np.random.RandomState(0)
    n = 300
    g, h = rng.randn(n), rng.uniform(0.05, 0.25, n)
    print('[identity checks] largest absolute error')
    leaf = rng.randint(0, 7, n)                                             # 1. a partition
    B = np.eye(7)[leaf]
    for lam in (0.0, 1.0):
        w, q = weights(B, g, h, lam)
        G, H = B.T @ g, B.T @ h
        print(f'  1. disjoint hyperedges, lam={lam:g}: weight {np.abs(w + G / (H + lam)).max():.1e}, '
              f'objective {abs(q + 0.5 * (G ** 2 / (H + lam)).sum()):.1e}')
    B = (rng.rand(n, 12) < 0.3).astype(float)                              # 2. overlapping family
    e = (rng.rand(n, 5) < 0.2).astype(float)
    for lam in (0.0, 1.0):
        brute = [weights(B, g, h, lam)[1] - weights(np.column_stack([B, e[:, [k]]]), g, h, lam)[1] for k in range(5)]
        print(f'  2. overlapping family, lam={lam:g}: growth formula vs brute force '
              f'{np.abs(growth(B, e, g, h, lam) - brute).max():.1e}')
    P = (rng.rand(n) < 0.5).astype(float)                                   # 3. a split of one node
    L = P * (rng.rand(n) < 0.4)
    R = P - L
    for name, hh in (('XGBoost gain', h), ('RF variance decrease (h = 1)', np.ones(n))):
        s = lambda m, v: (m * v).sum()
        xgb = 0.5 * (s(L, g) ** 2 / s(L, hh) + s(R, g) ** 2 / s(R, hh) - s(P, g) ** 2 / s(P, hh))
        print(f'  3. parent plus one child, lam=0, {name}: {abs(growth(P[:, None], L[:, None], g, hh, 0.0)[0] - xgb):.1e}')
    lam = 1.0
    s = lambda m, v: (m * v).sum()
    xgb = 0.5 * (s(L, g) ** 2 / (s(L, h) + lam) + s(R, g) ** 2 / (s(R, h) + lam) - s(P, g) ** 2 / (s(P, h) + lam))
    print(f'     with lam=1 the two differ (ridge on overlapping weights is not ridge on leaf weights): '
          f'{growth(P[:, None], L[:, None], g, h, lam)[0]:.4f} vs XGBoost {xgb:.4f}')


# ----------------------------------------------------------------------------- hyperedges from the table
def first_order(X, names, n_num, tr):
    """One hyperedge per (column, quartile bin of the measured training values) or (binary column, value 1)."""
    spec = []
    for j, nme in enumerate(names):
        if nme.startswith('SITE_ID='):
            continue
        x = X[tr, j]
        x = x[~np.isnan(x)]
        if j < n_num or nme in GAP:
            if len(x) < 20:
                continue
            b = np.concatenate([[-np.inf], np.unique(np.quantile(x, [0.25, 0.5, 0.75])), [np.inf]])
            spec += [(j, lo, hi) for lo, hi in zip(b[:-1], b[1:])]
        elif (x == 1).sum() >= MIN_SIZE:
            spec.append((j, 0.5, np.inf))
    with np.errstate(invalid='ignore'):
        B = np.column_stack([(X[:, j] > lo) & (X[:, j] <= hi) for j, lo, hi in spec]).astype(float)
    return B, np.array([j for j, _, _ in spec])


def grow(B1, col, g, h, lam, T, inter, allowed):
    """Greedy family under the second-order objective.  An edge is a tuple of first-order edges (their intersection)."""
    cand = [(int(e),) for e in allowed]
    seen = set(cand)
    Bc = B1[:, allowed]
    used = np.zeros(len(cand), bool)
    sel, Bs = [], np.zeros((len(g), 0))
    for _ in range(T):
        gain = growth(Bs, Bc, g, h, lam)
        gain[used | (Bc.sum(0) < MIN_SIZE)] = 0.0
        k = int(np.argmax(gain))
        if gain[k] <= 1e-12:
            break
        used[k] = True
        sel.append(cand[k])
        Bs = np.column_stack([Bs, Bc[:, k]])
        if inter and len(cand[k]) < MAX_ORDER:
            mine = {col[e] for e in cand[k]}
            new = [tuple(sorted(cand[k] + (int(f),))) for f in allowed if col[f] not in mine]
            new = [e for e in dict.fromkeys(new) if e not in seen]
            if new:
                seen.update(new)
                cand += new
                Bc = np.column_stack([Bc] + [B1[:, list(e)].prod(1) for e in new])
                used = np.concatenate([used, np.zeros(len(new), bool)])
    if not sel:
        return [], np.zeros(0)
    return sel, weights(Bs, g, h, lam)[0]


def apply(B1, sel, w):
    return sum(wk * B1[:, list(e)].prod(1) for e, wk in zip(sel, w)) if sel else np.zeros(len(B1))


def table_ridge(B, y, lam, iters=30):
    """All first-order hyperedges at once, Newton to convergence: the table structure with no growth step."""
    f0 = np.log(y.mean() / (1 - y.mean()))
    w = np.zeros(B.shape[1])
    for _ in range(iters):
        p = pn.sigmoid(f0 + B @ w)
        A = B.T @ ((p * (1 - p))[:, None] * B) + lam * np.eye(B.shape[1])
        w = w - np.linalg.solve(A, B.T @ (p - y) + lam * w)
    return f0, w


def boost(B1, col, y, tr, inter, rounds=50, eta=0.1, T=8):
    f0 = np.log(y.mean() / (1 - y.mean()))
    F = np.full(len(B1), f0)
    allowed = np.arange(B1.shape[1])
    n_edges, order = 0, []
    for _ in range(rounds):
        p = pn.sigmoid(F[tr])
        sel, w = grow(B1[tr], col, p - y, p * (1 - p), LAM, T, inter, allowed)
        F += eta * apply(B1, sel, w)
        n_edges += len(sel)
        order += [len(e) for e in sel]
    return F, dict(edges=n_edges / rounds, order=float(np.mean(order)))


def forest(B1, col, y, tr, inter, seed, bags=300, T=16):
    rng = np.random.RandomState(seed)
    cols = np.unique(col)
    F = np.zeros(len(B1))
    order, overlap = [], []
    for _ in range(bags):
        rows = rng.choice(len(tr), len(tr) // 2, replace=False)
        pick = rng.choice(cols, max(1, int(round(np.sqrt(len(cols))))), replace=False)
        allowed = np.flatnonzero(np.isin(col, pick))
        yb = y[rows]
        sel, w = grow(B1[tr][rows], col, yb.mean() - yb, np.ones(len(rows)), LAM, T, inter, allowed)
        F += yb.mean() + apply(B1, sel, w)
        order += [len(e) for e in sel]
        if sel:
            overlap.append(np.mean(sum(B1[tr][rows][:, list(e)].prod(1) for e in sel)))
    return F / bags, dict(order=float(np.mean(order)), edges_per_row=float(np.mean(overlap)))


def main():
    os.makedirs(OUT, exist_ok=True)
    checks()
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    a2 = ac.abide2(False)
    rows, t0 = [], time.time()
    for seed in range(5):
        tr, va, _ = pn.random_split(len(y), seed)
        X1, names = pn.features(pn.harmonise(df, pn.detect_cells(df, y, tr)), 'leakfree')
        X2 = ac.align(a2['df'], names)
        Xall, nm = kp.augment(np.vstack([X1, X2]), names, tr, np.concatenate([y, np.zeros(len(X2), int)]),
                              np.concatenate([site, a2['site']]), d['n_num'], ('gap',))
        B1, col = first_order(Xall, nm, d['n_num'], tr)
        ytr = y[tr].astype(float)
        q2 = np.arange(len(X1), len(Xall))
        scores = {}
        for lam in (1.0, 4.0, 16.0):
            f0, w = table_ridge(B1[tr], ytr, lam)
            scores[f'table, all bins, ridge {lam:g}'] = (f0 + B1 @ w, {})
        scores['hyperedge boosting, bins only'] = boost(B1, col, ytr, tr, False)
        scores['hyperedge boosting, with intersections'] = boost(B1, col, ytr, tr, True)
        scores['hyperedge forest, bins only'] = forest(B1, col, ytr, tr, False, seed)
        scores['hyperedge forest, with intersections'] = forest(B1, col, ytr, tr, True, seed)
        for name, (F, info) in scores.items():
            for target, q, yq, sq in (('ABIDE I val', va, y[va], site[va]), ('ABIDE II', q2, a2['y'], a2['site'])):
                rows.append(dict(seed=seed, model=name, target=target, n_first_order=B1.shape[1],
                                 auc=pn.auroc(yq, F[q]), within_site=pn.within_site_auroc(yq, F[q], sq),
                                 site_share=hg.site_share(F[q], sq), **info))
        print(f'seed {seed} done, {time.time() - t0:.0f} s', flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, 'hyperedge_newton.csv'), index=False)
    pd.set_option('display.width', 250)
    order = list(dict.fromkeys(r.model))
    t = r.pivot_table(index='model', columns='target', values=['auc', 'within_site', 'site_share']).reindex(order)
    w = r[r.target == 'ABIDE I val'].pivot(index='model', columns='seed', values='auc').reindex(order)
    t['per_seed_val'] = [' '.join(f'{a:.3f}' for a in w.loc[m]) for m in order]
    print(f'\n[{int(r.n_first_order.mean())} first-order hyperedges] mean over seeds 0-4, trained on the 222 ABIDE I '
          f'training rows')
    print(t.round(3).to_string())
    extra = [c for c in ('edges', 'order', 'edges_per_row') if c in r]
    print('\nstructure: hyperedges per round, mean number of conditions per hyperedge, hyperedges a row belongs to')
    print(r[r.target == 'ABIDE I val'].groupby('model')[extra].mean().reindex(order).round(2).to_string())
    print('\nreference forests (results/abide2_check): plain forest raw inputs val .616 / ABIDE II .668; plain forest '
          '.644 / .643; corrected 16 .666 / .627; xgb-style ABIDE II .619')


if __name__ == '__main__':
    main()
