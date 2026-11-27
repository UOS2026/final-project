"""Part 2: GNNmim on the ABIDE phenotypic table (inductive, VALIDATION ONLY; test rows are never loaded into a model,
never scored and never looked at).

Splits: abide_lab.random_split(1112, seed), seeds 0-4 (222 train / 222 val / 668 test). Per seed:
  * Features B = preprocess_v2(clean_cats, derived, no indicators) = F3 without its MISS_ block (115 columns), then
    re-scaled with the min / max of the 222 TRAINING rows only (an affine map of the project's [0, 1] scaling).
  * Indicator M: one column per source variable (numeric column or categorical one-hot block), 1 = observed;
    variables that are constant (always or never observed) on the training rows are dropped.
  * GNNmim input: [B with NaN -> 0 | M]. GNNmi (gcnmi) input: B with NaN -> training-row column mean.
  * Graph: the stage-7 inductive population kNN graph (scripts/graph_diffusion.py logic, _knn_weights reused):
    Gaussian weights on the nan-Euclidean distance over the F3 columns (training-rescaled), sigma = median distance
    to the k nearest training neighbours, Parisot boost (1 + boost * #equal{site, sex}); training-training edges
    symmetrised (max). Each validation subject gets directed edges FROM its k nearest training subjects only (no
    val-val edges, no val -> train edges); test subjects are not nodes. With GCN normalisation (degree counted at
    the receiving node) training-node outputs therefore never depend on validation subjects.
  * Network (paper code): 2-layer GCN, hidden 128, dropout 0.5, Adam lr 0.01, no weight decay, <= 500 epochs,
    early stopping on validation macro-F1 (patience 50; the validation rows only score, as in the course
    baseline), best weights restored. MLP = the same 2-layer network without the graph.
  * Each (seed, model) is trained with 5 initialisations; the reported val AUROC / accuracy is the mean over them.
Usage: python -I abide_gnnmim.py <abide.csv> <out_dir> [n_jobs]
"""
import itertools
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(FINAL, 'scripts'))
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.metrics.pairwise import nan_euclidean_distances

import abide_lab as L
from graph_diffusion import _knn_weights

BASE = np.array([.667, .644, .633, .654, .593])  # course baseline val AUROC per seed (zero fill + MLP)
B_KW = dict(clean_cats=True, derived=True, indicators=False)
F3_KW = dict(clean_cats=True, derived=True, indicators=True)
N_INIT = 5
HEAD = dict(k=5, boost=4.0)  # stage-7 FP setting chosen label-free (held-out-cell RMSE), fixed in advance
GRAPHS = [dict(k=k, boost=b) for k in (5, 10, 20) for b in (0.0, 4.0)]


def pheno_codes(df):
    """Site and sex codes (as run_gdiff.pheno_codes); the label is never used."""
    return np.stack([pd.factorize(df['SITE_ID'].astype(str))[0], pd.factorize(df['SEX'].astype(str))[0]], 1)


def var_groups(df, cols):
    num, cat = L.column_lists(df)
    num = set(num) | {'VIQ_minus_PIQ', 'FIQ_minus_meanVP'}
    return [c if c in num else next(k for k in cat if c.startswith(k + '_')) for c in cols]


def rescale_train(X, ntr):
    lo, hi = np.nanmin(X[:ntr], 0), np.nanmax(X[:ntr], 0)
    r = hi - lo
    bad = ~np.isfinite(r) | (r <= 0)
    lo = np.where(np.isfinite(lo), lo, 0.0)
    return (X - lo) / np.where(bad, 1.0, r)


def zscore_train(X, ntr):
    mu, sd = np.nanmean(X[:ntr], 0), np.nanstd(X[:ntr], 0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return (X - mu) / sd


def inputs(Bv, groups, ntr, scale='minmax'):
    """Return (X_mim, X_mean, n_indicator) for the stacked [train; val] rows."""
    import warnings
    import common as C
    warnings.simplefilter('ignore', RuntimeWarning)
    Xs = rescale_train(Bv, ntr) if scale == 'minmax' else zscore_train(rescale_train(Bv, ntr), ntr)
    obs = ~np.isnan(Xs)
    first = {}
    for j, g in enumerate(groups):
        first.setdefault(g, j)
    ind = obs[:, list(first.values())].astype(np.float32)
    keep = ind[:ntr].min(0) != ind[:ntr].max(0)
    ind = ind[:, keep]
    x_mim = np.concatenate([np.nan_to_num(Xs, nan=0.0), ind], 1).astype(np.float32)
    x_mean = C.mean_fill(Xs, np.arange(ntr)).astype(np.float32)
    return x_mim, x_mean, int(keep.sum())


def build_graph(Fs, ntr, P, k, boost):
    """Inductive kNN population graph on [train; val] rows. Returns edge_index, edge_weight, Wq (val x train)."""
    Ft, Fv = Fs[:ntr], Fs[ntr:]
    Dtt = nan_euclidean_distances(Ft, Ft)
    kd = np.sort(np.where(np.isnan(Dtt) | (Dtt == 0), np.inf, Dtt), 1)[:, :k]
    sigma = float(np.median(kd[np.isfinite(kd)]))
    W = _knn_weights(Dtt, k, sigma, exclude_self=True)
    Wq = _knn_weights(nan_euclidean_distances(Fv, Ft), k, sigma)
    if boost > 0:
        Pt, Pv = P[:ntr], P[ntr:]
        W = W * (1 + boost * sum((Pt[:, [j]] == Pt[:, j][None]).astype(float) for j in range(P.shape[1])))
        Wq = Wq * (1 + boost * sum((Pv[:, [j]] == Pt[:, j][None]).astype(float) for j in range(P.shape[1])))
    W = np.maximum(W, W.T)
    s, d = np.nonzero(W)
    v, t = np.nonzero(Wq)
    ei = np.stack([np.concatenate([s, t]), np.concatenate([d, ntr + v])])
    ew = np.concatenate([W[s, d], Wq[v, t]])
    return ei, ew, W, Wq


def homophily(W, Wq, ytr, yva):
    """Weighted same-label share of train-train edges and of val<-train edges, and the chance level."""
    pi = np.bincount(ytr, minlength=2) / len(ytr)
    piv = np.bincount(yva, minlength=2) / len(yva)
    same_tt = (W * (ytr[:, None] == ytr[None])).sum() / W.sum()
    same_vt = (Wq * (yva[:, None] == ytr[None])).sum() / Wq.sum()
    return dict(hom_tt=same_tt, chance_tt=float((pi ** 2).sum()), hom_vt=same_vt, chance_vt=float(pi @ piv))


def one_seed(seed, Bm, F3m, groups, y, P):
    import torch
    import common as C  # torch is only needed for fitting, not for summarize()
    torch.set_num_threads(1)
    tr, va, _ = L.random_split(len(y), seed)  # the test indices are discarded here
    nodes = np.concatenate([tr, va])
    ntr = len(tr)
    yy = y[nodes]
    vai = np.arange(ntr, len(nodes))
    tri = np.arange(ntr)
    Fs = rescale_train(F3m[nodes], ntr)
    rows, probs, diag = [], {}, []
    graphs = {}
    for g in GRAPHS:
        ei, ew, W, Wq = build_graph(Fs, ntr, P[nodes], **g)
        graphs[(g['k'], g['boost'])] = (ei, ew)
        h = homophily(W, Wq, yy[:ntr], yy[ntr:])
        p_nb = Wq @ yy[:ntr] / Wq.sum(1)  # graph-only: weighted share of ASD among the training neighbours
        diag.append(dict(seed=seed, **g, **h, nbr_auc=roc_auc_score(yy[ntr:], p_nb), n_edges=len(ew)))
    feats = {}
    for scale in ('minmax', 'z'):
        x_mim, x_mean, n_ind = inputs(Bm[nodes], groups, ntr, scale)
        feats[scale] = dict(mim=x_mim, mean=x_mean)
    plan = []  # (name, scale, input, kind, graph, es)
    hk = (HEAD['k'], HEAD['boost'])
    for name, inp, kind in (('gnnmim', 'mim', 'gcn'), ('gcnmi', 'mean', 'gcn'), ('mlp_mim', 'mim', 'mlp'),
                            ('mlp_mean', 'mean', 'mlp')):
        plan.append((name, 'minmax', inp, kind, hk if kind == 'gcn' else None, 'val'))
    for gk in graphs:
        if gk != hk:
            plan += [('gnnmim', 'minmax', 'mim', 'gcn', gk, 'val'), ('gcnmi', 'minmax', 'mean', 'gcn', gk, 'val')]
    for name, inp, kind in (('gnnmim', 'mim', 'gcn'), ('gcnmi', 'mean', 'gcn'), ('mlp_mim', 'mim', 'mlp')):
        plan.append((name, 'z', inp, kind, hk if kind == 'gcn' else None, 'val'))
        for e in (20, 50):
            plan.append((name, 'minmax', inp, kind, hk if kind == 'gcn' else None, f'fixed{e}'))
        # Kipf-style regularisation (weight decay 5e-4, hidden 64), not in the paper code; a check that the
        # unregularised paper setting is not what holds the graph models back
        plan.append((name, 'minmax', inp, kind, hk if kind == 'gcn' else None, 'val_wd5e-4_h64'))
    for name, scale, inp, kind, gk, es in plan:
        x = feats[scale][inp]
        ei, ew = graphs[gk] if gk is not None else (np.zeros((2, 0), np.int64), None)
        pv = []
        for init in range(N_INIT):
            kw = dict(kind=kind, seed=1000 * seed + init)
            if es.startswith('fixed'):
                kw['fixed_epochs'] = int(es[5:])
            if '_wd' in es:
                kw.update(wd=5e-4, hidden=64)
            prob, info = C.fit_predict(x, ei, ew, yy, tri, vai, 2, **kw)
            p = prob[vai, 1]
            pv.append(p)
            rows.append(dict(seed=seed, init=init, model=name, scale=scale, graph=json.dumps(gk), es=es,
                             n_feat=x.shape[1], val_auc=roc_auc_score(yy[vai], p),
                             val_acc=accuracy_score(yy[vai], p > 0.5), **info))
        probs[f'{name}|{scale}|{json.dumps(gk)}|{es}|seed{seed}'] = np.mean(pv, 0).astype(np.float32)
    print(f'seed {seed} done ({len(rows)} fits), n_ind {n_ind}', flush=True)
    return rows, probs, diag, yy[ntr:]


def main(csv, out, n_jobs=5):
    from joblib import Parallel, delayed
    os.makedirs(out, exist_ok=True)
    df = L.load_raw(csv)
    B, y = L.preprocess_v2(df, **B_KW)
    F3, _ = L.preprocess_v2(df, **F3_KW)
    groups = var_groups(df, list(B.columns))
    print('B', B.shape, 'F3', F3.shape, 'variables', len(set(groups)), flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs)(delayed(one_seed)(s, B.to_numpy(float), F3.to_numpy(float), groups, y,
                                                    pheno_codes(df)) for s in range(5))
    rows = [r for rr, _, _, _ in res for r in rr]
    diag = [d for _, _, dd, _ in res for d in dd]
    probs = {k: v for _, pp, _, _ in res for k, v in pp.items()}
    probs.update({f'yval|seed{s}': yv for s, (_, _, _, yv) in enumerate(res)})
    pd.DataFrame(rows).to_csv(os.path.join(out, 'abide_runs.csv'), index=False)
    pd.DataFrame(diag).to_csv(os.path.join(out, 'abide_graph_diag.csv'), index=False)
    np.savez(os.path.join(out, 'abide_val_probs.npz'), **probs)
    print('min %.1f' % ((time.time() - t0) / 60))
    summarize(out)


def summarize(out):
    from scipy.stats import ttest_rel
    r = pd.read_csv(os.path.join(out, 'abide_runs.csv'), keep_default_na=False)  # graph 'null' = no graph (MLP)
    r['graph'] = r['graph'].replace('null', 'none')
    s = r.groupby(['model', 'scale', 'graph', 'es', 'seed'])[['val_auc', 'val_acc', 'best_epoch']].mean()
    z = np.load(os.path.join(out, 'abide_val_probs.npz'))
    lines = []
    for key, g in s.groupby(level=[0, 1, 2, 3]):
        a = g.val_auc.to_numpy()
        gj = 'null' if key[2] == 'none' else key[2]
        ens = np.array([roc_auc_score(z[f'yval|seed{sd}'], z[f'{key[0]}|{key[1]}|{gj}|{key[3]}|seed{sd}'])
                        for sd in range(5)])  # AUROC of the 5-initialisation probability average
        lines.append(dict(model=key[0], scale=key[1], graph=key[2], es=key[3], auc=a.mean(), auc_sd=a.std(ddof=1),
                          acc=g.val_acc.mean(), acc_sd=g.val_acc.std(ddof=1), up=int((a > BASE).sum()),
                          p=ttest_rel(a, BASE).pvalue, per_seed=' / '.join(f'{v:.3f}' for v in a),
                          auc_ens5=ens.mean(), up_ens5=int((ens > BASE).sum()), epoch=g.best_epoch.mean()))
    t = pd.DataFrame(lines).sort_values('auc', ascending=False)
    t.to_csv(os.path.join(out, 'abide_summary.csv'), index=False)
    print(t.round(3).to_string(index=False))
    d = pd.read_csv(os.path.join(out, 'abide_graph_diag.csv'))
    print(d.groupby(['k', 'boost'])[['hom_tt', 'chance_tt', 'hom_vt', 'chance_vt', 'nbr_auc']].mean().round(3))
    # paired contrasts over the 5 seeds (init-averaged val AUROC)
    a = s.val_auc
    hk = json.dumps(list((HEAD['k'], HEAD['boost'])))
    rf = np.array([.670, .627, .692, .685, .690])  # RF F3 + MICE-clip, leaf 3, sqrt (results/val_grid_miceclip.csv)
    con = [('gnnmim - mlp_mim (graph effect)', ('gnnmim', 'minmax', hk, 'val'), ('mlp_mim', 'minmax', 'none', 'val')),
           ('gcnmi - mlp_mean (graph effect)', ('gcnmi', 'minmax', hk, 'val'), ('mlp_mean', 'minmax', 'none', 'val')),
           ('gnnmim - gcnmi (indicator effect)', ('gnnmim', 'minmax', hk, 'val'), ('gcnmi', 'minmax', hk, 'val')),
           ('mlp_mim - mlp_mean (indicator, no graph)', ('mlp_mim', 'minmax', 'none', 'val'),
            ('mlp_mean', 'minmax', 'none', 'val')),
           ('gnnmim z - mlp_mim z (graph effect)', ('gnnmim', 'z', hk, 'val'), ('mlp_mim', 'z', 'none', 'val')),
           ('gnnmim z - gcnmi z (indicator effect)', ('gnnmim', 'z', hk, 'val'), ('gcnmi', 'z', hk, 'val'))]
    out_rows = []
    for name, k1, k2 in con:
        x1, x2 = a.loc[k1].to_numpy(), a.loc[k2].to_numpy()
        out_rows.append(dict(contrast=name, diff=(x1 - x2).mean(), sd=(x1 - x2).std(ddof=1), pos=int((x1 > x2).sum()),
                             p=ttest_rel(x1, x2).pvalue))
    x1 = a.loc[('gnnmim', 'minmax', hk, 'val')].to_numpy()
    out_rows.append(dict(contrast='gnnmim - RF F3+MICE-clip (reference)', diff=(x1 - rf).mean(),
                         sd=(x1 - rf).std(ddof=1), pos=int((x1 > rf).sum()), p=ttest_rel(x1, rf).pvalue))
    c = pd.DataFrame(out_rows)
    c.to_csv(os.path.join(out, 'abide_contrasts.csv'), index=False)
    print(c.round(3).to_string(index=False))


if __name__ == '__main__':
    if sys.argv[1] == 'summarize':
        summarize(sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5)
