"""Forest read as a graph operator on the training labels (ABIDE I, leak-free inputs, validation only).

What is taken from the two tree models, and nothing else:
  RF       the random partitions (which training rows share a region with a query row) and the out-of-bag rule
  XGBoost  the leaf formula  -G / H  (a Newton step from the summed gradient and curvature of a group of rows)

With stay-on-missing, zero-sum increments, constant curvature and lambda = 0 a tree's output is a telescoping sum of
label contrasts along the row's path:

    f(x) = (1/h) * sum over path nodes where x is measured of [ mean label of x's child - mean label of the node ]

so the whole forest is one signed matrix C with zero row sums:  F = f0 + C y / h.  C is a signed graph between a query
row and the training rows.  The site structure is then put on the edges of this graph instead of into the split gain:

    rho     weight of a same-site neighbour inside every mean (rho = 1 ordinary forest, rho = 0 other sites only)
    kappa   labels are centred by kappa * (site mean of the label - overall mean) before the vote
    newton  T Newton steps on the fixed graph:  F <- F + eta * C (y - p) / mean(h), training rows through the
            out-of-bag operator, so no new trees are grown after the first forest

Diagnostics of the learned graph: share of the forest-weight mass on same-site pairs and on same-label pairs, each
against chance, and the AUROC of a vote that uses same-site neighbours only or other-site neighbours only.

Derivation and code by Claude (on request).  Test rows are never touched.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_hg_boost as hg      # noqa: E402
import run_kp_trees as kp      # noqa: E402
import run_pn_boost as pn      # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'fg_vote')
FORESTS = {                                            # name -> (inputs, mu, couple, kappa of the labels the trees see)
    'raw / plain split': ('', 0.0, 'full', 0.0),
    'gap+dev_iq / plain split': ('gap+dev_iq', 0.0, 'full', 0.0),
    'gap+dev_iq / site split 4': ('gap+dev_iq', 4.0, 'split', 0.0),
    'raw / plain split / grown on centred labels': ('', 0.0, 'full', 1.0),
    'gap+dev_iq / plain split / grown on centred labels': ('gap+dev_iq', 0.0, 'full', 1.0),
    'gap+dev_iq / site split 4 / grown on centred labels': ('gap+dev_iq', 4.0, 'split', 1.0),
}
RHOS = (1.0, 0.5, 0.25, 0.0)
KAPPAS = (0.5, 1.0)
NEWTON = ((4, 0.5), (10, 0.5))                         # (steps, eta)


# ----------------------------------------------------------------------------- the graph operator
def tree_operator(tree, X, q, b, W, C, A=None):
    """Add one tree's contrast weights to C[q, b-columns].

    X: all rows (training rows first).  q: query rows.  b: in-bag training rows at this node.
    W[i, j]: weight of training row j when the query is row i.  A (optional) collects terminal-region weights 1/n.
    """
    if len(q) == 0:
        return
    if tree is None or len(b) == 0:
        if A is not None and len(b):
            A[np.ix_(q, b)] += 1.0 / len(b)
        return
    j, thr = tree[1], tree[2]
    xb, xq = X[b, j], X[q, j]
    mb, mq = ~np.isnan(xb), ~np.isnan(xq)
    with np.errstate(invalid='ignore'):
        lb, lq = mb & (xb <= thr), mq & (xq <= thr)
    bm = b[mb]
    parts = ((q[lq], b[lb]), (q[mq & ~lq], b[mb & ~lb]))
    for qs, bs in parts:
        if len(qs) == 0 or len(bs) == 0:
            continue
        wc, wn = W[np.ix_(qs, bs)], W[np.ix_(qs, bm)]
        sc, sn = wc.sum(1), wn.sum(1)
        ok = (sc > 0) & (sn > 0)
        if ok.any():
            C[np.ix_(qs[ok], bs)] += wc[ok] / sc[ok, None]
            C[np.ix_(qs[ok], bm)] -= wn[ok] / sn[ok, None]
    tree_operator(tree[5], X, parts[0][0], parts[0][1], W, C, A)
    tree_operator(tree[6], X, parts[1][0], parts[1][1], W, C, A)
    qm, bmiss = q[~mq], b[~mb]
    if len(bmiss) == 0 and A is not None and len(qm):          # nobody in the bag is missing here: stay in the node
        A[np.ix_(qm, b)] += 1.0 / len(b)
    else:
        tree_operator(tree[7], X, qm, bmiss, W, C, A)


def forest_operator(m, Xall, n_tr, W, with_A=False):
    """C (n_all x n_tr): validation rows use every tree, training rows only the trees that left them out."""
    n_all = len(Xall)
    C = np.zeros((n_all, n_tr))
    A = np.zeros((n_all, n_tr)) if with_A else None
    cnt = np.zeros(n_all)
    val = np.arange(n_tr, n_all)
    for tree, bag in zip(m.trees, m.bags):
        oob = np.ones(n_tr, bool)
        oob[bag] = False
        q = np.concatenate([np.flatnonzero(oob), val])
        cnt[q] += 1
        tree_operator(tree, Xall, q, bag, W, C, A)
    cnt = np.maximum(cnt, 1)[:, None]
    return C / cnt, (None if A is None else A / cnt)


def share(Aq, same):
    tot = Aq.sum(1)
    ok = tot > 0
    return float(((Aq * same).sum(1)[ok] / tot[ok]).mean())


def masked_vote(Aq, mask, y, fill):
    w = Aq * mask
    tot = w.sum(1)
    return np.where(tot > 0, (w @ y) / np.maximum(tot, 1e-12), fill)


# ----------------------------------------------------------------------------- experiment
def run_job(job):
    protocol, seed, fold, fname = job
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    tr, va, _ = pn.random_split(len(y), seed)
    if protocol == 'newsite':
        held = hg.site_folds(site, seed)[fold]
        tr, va = tr[~np.isin(site[tr], list(held))], va[np.isin(site[va], list(held))]
    cells = pn.detect_cells(df, y, tr)
    X, names = pn.features(pn.harmonise(df, cells), 'leakfree')
    inputs, mu, couple, kfit = FORESTS[fname]
    X, names = kp.augment(X, names, tr, y, site, d['n_num'], inputs)
    ytr, yva = y[tr].astype(float), y[va]
    str_, sva = site[tr], site[va]
    B = kp.site_onehot(str_)
    t0 = time.time()
    sm = pd.Series(ytr).groupby(str_).transform('mean').to_numpy()        # site mean of the training labels
    m = kp.KPEnsemble([('hyper', B, 0.0, mu)] if mu else [], couple=couple, site_oh=B, seed=seed,
                      **kp.MODES['forest2']).fit(X[tr], ytr, X[va], yva,
                                                 y_fit=ytr - kfit * (sm - ytr.mean()) if kfit else None)
    n_tr, n_va = len(tr), len(va)
    Xall = np.vstack([X[tr], X[va]])
    sall = np.concatenate([str_, sva])
    same = (sall[:, None] == str_[None, :]).astype(float)                 # (n_all, n_tr)
    p0 = ytr.mean()
    h0 = p0 * (1 - p0)
    two = len(np.unique(yva)) == 2
    rows, preds = [], {}

    def record(readout, s, s_oob=None):
        rows.append(dict(protocol=protocol, seed=seed, fold=fold, forest=fname, readout=readout, n_tr=n_tr, n_va=n_va,
                         val_auc=pn.auroc(yva, s) if two else np.nan,
                         within_site_auc=pn.within_site_auroc(yva, s, sva),
                         val_site_share=hg.site_share(s, sva) if np.ptp(s) > 0 else np.nan,
                         oob_auc=np.nan if s_oob is None else pn.auroc(ytr, s_oob)))
        preds[readout] = s

    record('model output', m.Fv, m.Fo)
    ops = {}
    for rho in RHOS:
        C, A = forest_operator(m, Xall, n_tr, 1.0 - (1.0 - rho) * same, with_A=(rho == 1.0))
        ops[rho] = C
        if rho == 1.0:
            A1 = A
        record(f'vote rho={rho:g}', C[n_tr:] @ ytr, C[:n_tr] @ ytr)
    C1 = ops[1.0]
    err = float(np.abs(m.f0 + C1[n_tr:] @ ytr / h0 - m.Fv).max()) if mu == 0 and not kfit else np.nan

    # labels centred by site before the vote
    for kappa in KAPPAS:
        yc = ytr - kappa * (sm - p0)
        record(f'site-centred labels kappa={kappa:g}', C1[n_tr:] @ yc, C1[:n_tr] @ yc)

    # Newton steps on the fixed graph (the forest itself is one step with eta = 1)
    for rho in (1.0, 0.0):
        C = ops[rho]
        for T, eta in NEWTON:
            Ft, Fv = np.full(n_tr, m.f0), np.full(n_va, m.f0)
            for _ in range(T):
                p = pn.sigmoid(Ft)
                r = (ytr - p) / max(float((p * (1 - p)).mean()), 1e-6)
                Ft, Fv = Ft + eta * (C[:n_tr] @ r), Fv + eta * (C[n_tr:] @ r)
            record(f'newton T={T} eta={eta:g} rho={rho:g}', Fv, Ft)

    # diagnostics of the learned graph (terminal-region weights, rho = 1)
    Ao, Av = A1[:n_tr], A1[n_tr:]
    lab = (ytr[:, None] == ytr[None, :]).astype(float)
    nself = 1.0 - np.eye(n_tr)
    cnt = pd.Series(str_).value_counts()
    diag = dict(protocol=protocol, seed=seed, fold=fold, forest=fname, check_err=err,
                oob_same_site=share(Ao, same[:n_tr]),
                oob_same_site_chance=float(((pd.Series(str_).map(cnt).to_numpy() - 1) / (n_tr - 1)).mean()),
                oob_same_label=share(Ao, lab),
                oob_same_label_chance=float(((lab * nself).sum(1) / (n_tr - 1)).mean()),
                val_same_site=share(Av, same[n_tr:]),
                val_same_site_chance=float((pd.Series(sva).map(cnt).fillna(0).to_numpy() / n_tr).mean()),
                sec=time.time() - t0)
    if two:
        diag['auc_all_neigh'] = pn.auroc(yva, Av @ ytr)
        diag['auc_same_site_only'] = pn.auroc(yva, masked_vote(Av, same[n_tr:], ytr, p0))
        diag['auc_other_site_only'] = pn.auroc(yva, masked_vote(Av, 1 - same[n_tr:], ytr, p0))
        diag['no_same_site_neigh'] = float(((Av * same[n_tr:]).sum(1) == 0).mean())
    return rows, diag, (job, va, preds)


def summary(tag=''):
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    r = pd.read_csv(os.path.join(OUT, f'fg_val{tag}.csv'))
    dg = pd.read_csv(os.path.join(OUT, f'fg_diag{tag}.csv'))
    order = list(dict.fromkeys(r.readout))
    for proto, note in (('std', 'official split, mean over seeds 0-4'),
                        ('newsite', 'held-out site groups, mean over folds then seeds')):
        g = r[r.protocol == proto]
        if not len(g):
            continue
        per = g.groupby(['forest', 'readout', 'seed'])[['val_auc', 'within_site_auc', 'val_site_share', 'oob_auc']].mean()
        s = per.groupby(['forest', 'readout']).mean()
        w = per['val_auc'].unstack('seed')
        base = {f: w.loc[(f, 'vote rho=1')] for f in w.index.get_level_values(0).unique()}
        s['d_vs_rho1'] = [(w.loc[i] - base[i[0]]).mean() for i in s.index]
        s['seeds_up'] = [int(((w.loc[i] - base[i[0]]) > 0).sum()) for i in s.index]
        s['per_seed'] = [' '.join(f'{a:.3f}' for a in w.loc[i]) for i in s.index]
        s = s.reindex([(f, o) for f in FORESTS for o in order if (f, o) in s.index])
        print(f'\n[{proto}] {note}')
        print(s.round(3).to_string())
        d = dg[dg.protocol == proto].groupby(['forest', 'seed']).mean(numeric_only=True).groupby('forest').mean()
        print(f'\n[{proto}] graph diagnostics')
        print(d.drop(columns=['fold', 'sec']).reindex([f for f in FORESTS if f in d.index]).round(3).T.to_string())
    print('\nmax |f0 + C y / h - model output| on plain-split forests:', dg.check_err.max())


PAIRS = [   # (forest, readout) a - (forest, readout) b
    (('gap+dev_iq / site split 4', 'model output'), ('gap+dev_iq / plain split', 'model output')),
    (('gap+dev_iq / plain split / grown on centred labels', 'model output'), ('gap+dev_iq / plain split', 'model output')),
    (('gap+dev_iq / plain split', 'site-centred labels kappa=1'), ('gap+dev_iq / plain split', 'model output')),
    (('gap+dev_iq / site split 4', 'model output'), ('gap+dev_iq / plain split / grown on centred labels', 'model output')),
    (('gap+dev_iq / site split 4 / grown on centred labels', 'model output'), ('gap+dev_iq / site split 4', 'model output')),
    (('gap+dev_iq / site split 4 / grown on centred labels', 'model output'),
     ('gap+dev_iq / plain split / grown on centred labels', 'model output')),
    (('raw / plain split / grown on centred labels', 'model output'), ('raw / plain split', 'model output')),
    (('gap+dev_iq / plain split', 'vote rho=0'), ('gap+dev_iq / plain split', 'vote rho=1')),
    (('gap+dev_iq / plain split', 'newton T=4 eta=0.5 rho=1'), ('gap+dev_iq / plain split', 'vote rho=1')),
]


def power(tag=''):
    """Subject-level bootstrap of the mean val AUROC difference (same draw of subjects in every seed and fold;
    newsite: mean over folds, then over seeds). 2,000 replicates."""
    y = hg.data()['y']
    P = {(j[0], j[1], j[2], j[3], r): (va, s) for j, va, pr in pd.read_pickle(os.path.join(OUT, f'fg_val_preds{tag}.pkl'))
         for r, s in pr.items()}
    rng = np.random.RandomState(0)
    W = [np.bincount(rng.randint(0, len(y), len(y)), minlength=len(y)) for _ in range(2000)]

    def diff(proto, a, b, w=None):
        out = []
        for seed in range(5):
            f = []
            for fold in (range(hg.N_FOLDS) if proto == 'newsite' else [0]):
                va, sa = P[(proto, seed, fold) + a]
                sb = P[(proto, seed, fold) + b][1]
                rep = np.arange(len(va)) if w is None else np.repeat(np.arange(len(va)), w[va])
                if len(rep) and y[va][rep].min() != y[va][rep].max():
                    f.append(pn.auroc(y[va][rep], sa[rep]) - pn.auroc(y[va][rep], sb[rep]))
            if f:
                out.append(np.mean(f))
        return np.mean(out)

    for proto in ('std', 'newsite'):
        print(f'\n[{proto}] mean val AUROC difference, subject-level bootstrap 95% interval, share of replicates above 0')
        for a, b in PAIRS:
            if (proto, 0, 0) + a not in P or (proto, 0, 0) + b not in P:
                continue
            dr = np.array([diff(proto, a, b, w) for w in W])
            lo, hi = np.percentile(dr, [2.5, 97.5])
            print(f'{" | ".join(a)}  -  {" | ".join(b)}: {diff(proto, a, b):+.3f} [{lo:+.3f}, {hi:+.3f}]  P(>0) {np.mean(dr > 0):.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--power', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--protocols', nargs='+', default=['std', 'newsite'])
    ap.add_argument('--tag', default='')
    ap.add_argument('--only', default='', help='substring filter on forest names')
    a = ap.parse_args()
    if a.summary:
        return summary(a.tag)
    if a.power:
        return power(a.tag)
    os.makedirs(OUT, exist_ok=True)
    jobs = [(p, s, f, n) for p in a.protocols for s in a.seeds
            for f in (range(hg.N_FOLDS) if p == 'newsite' else [0]) for n in FORESTS if a.only in n]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run_job, jobs))
    pd.DataFrame([x for r in res for x in r[0]]).to_csv(os.path.join(OUT, f'fg_val{a.tag}.csv'), index=False)
    pd.DataFrame([r[1] for r in res]).to_csv(os.path.join(OUT, f'fg_diag{a.tag}.csv'), index=False)
    pd.to_pickle([r[2] for r in res], os.path.join(OUT, f'fg_val_preds{a.tag}.pkl'))
    print(f'{len(jobs)} fits in {time.time() - t0:.0f} s')
    summary(a.tag)


if __name__ == '__main__':
    main()
