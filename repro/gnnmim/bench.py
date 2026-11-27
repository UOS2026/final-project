"""Part 1: re-run the paper's dense-feature benchmarks with our own implementation (common.py).

Datasets
  synth_own  : our Synthetic graph, built from the paper's recipe (App. C): Barabasi-Albert graph, 1000 nodes
               (m = 5, the value found in the authors' synthetic.pt: 4975 undirected edges), 5 N(0, 1) features,
               binary labels from a fixed random 2-layer GCN (hidden 16, no bias) applied to the complete
               features, thresholded at the median score (the paper does not give the weights).
  synth_auth : the authors' data/synthetic.pt (loaded safely, see convert_data.py)
  air / electric / tadpole : the authors' data/*.pt (loaded safely). Electric gets node degree (edge_index[0]
               counts) and the clustering coefficient appended, as the released main.py does (5 -> 7 features).
Protocol (released code): stratified 70 / 10 / 20 splits from sklearn train_test_split with random_state in
seeds [1, 43, 15, 118, 222] (test 0.2, then val 0.125 of the rest); R1 regime (same mechanism and rate for every
node); U-MCAR (each entry missing w.p. mu; at least one observed value per column) and FD-MNAR (per column:
entries with z >= 0.9-quantile of the z-scored column are "high"; mu_lo = mu / (s r + 1 - s), mu_hi = r mu_lo,
r = .95 / .65, s = share of high rows, clipped to [1e-6, 1 - 1e-6]; at least one observed value per column).
Metric: test macro-F1.

Usage: python -I bench.py <npz_dir> <out_csv> [datasets, comma-separated] [n_jobs]
"""
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import common as C

SEEDS = [1, 43, 15, 118, 222]
MUS = [0.0, 0.3, 0.5, 0.7, 0.9]
MECHS = ['UMCAR', 'FDMNAR']
DATASETS = ['synth_own', 'synth_auth', 'air', 'electric', 'tadpole']
# GNNmim encoder chosen in the paper (Table 5); used for an extra encoder-matched GNNmim vs GNNmi check
PAPER_ENC = {('air', 'UMCAR'): 'sage', ('air', 'FDMNAR'): 'sage', ('electric', 'UMCAR'): 'gin',
             ('electric', 'FDMNAR'): 'gin', ('tadpole', 'FDMNAR'): 'sage'}


# ----------------------------------------------------------------------------- data
def make_synthetic(n=1000, m=5, d=5, hidden=16, seed=0):
    import networkx as nx
    g = nx.barabasi_albert_graph(n, m, seed=seed)
    e = np.array(g.edges()).T
    ei = np.concatenate([e, e[::-1]], 1)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d)).astype(np.float32)
    A = np.zeros((n, n))
    A[ei[0], ei[1]] = 1.0
    A += np.eye(n)
    dis = A.sum(1) ** -0.5
    Ah = dis[:, None] * A * dis[None]
    W1, w2 = rng.standard_normal((d, hidden)), rng.standard_normal(hidden)
    s = Ah @ (np.maximum(Ah @ x @ W1, 0) @ w2)
    y = (s > np.median(s)).astype(np.int64)
    return x, y, ei


def clustering(ei, n):
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    A.setdiag(0)
    A.eliminate_zeros()
    deg = np.asarray(A.sum(1)).ravel()
    tri = np.asarray((A @ A).multiply(A).sum(1)).ravel() / 2
    return np.where(deg >= 2, 2 * tri / np.maximum(deg * (deg - 1), 1), 0.0)


def load(name, npz_dir):
    if name == 'synth_own':
        return make_synthetic()
    z = np.load(os.path.join(npz_dir, ('synthetic' if name == 'synth_auth' else name) + '.npz'), allow_pickle=False)
    x, y, ei = z['x'].astype(np.float32), z['y'].astype(np.int64), z['edge_index'].astype(np.int64)
    if name == 'electric':
        n = len(x)
        x = np.concatenate([x, np.bincount(ei[0], minlength=n)[:, None], clustering(ei, n)[:, None]], 1)
    return x.astype(np.float32), y, ei


def split(y, seed):
    idx = np.arange(len(y))
    tv, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    tr, va = train_test_split(tv, test_size=0.125, stratify=y[tv], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


# ----------------------------------------------------------------------------- missingness
def _keep_one(mask, rng):
    for j in np.where(mask.all(0))[0]:
        mask[rng.integers(len(mask)), j] = False
    return mask


def umcar(x, mu, rng):
    return _keep_one(rng.random(x.shape) < mu, rng)


def fdmnar(x, mu, rng, q=0.9, p_hi=0.95, p_lo=0.65, eps=1e-6):
    n, d = x.shape
    sd = x.std(0)
    z = (x - x.mean(0)) / np.where(sd == 0, 1.0, np.sqrt(sd ** 2 + 1e-8))
    r = p_hi / p_lo
    mask = np.zeros((n, d), bool)
    for j in range(d):
        sig = z[:, j] >= np.quantile(z[:, j], q)
        s = sig.mean()
        if s >= 1 - 1e-12:
            hi, lo = mu, 0.0
        elif s <= 1e-12:
            lo = mu
            hi = max(lo + 1e-4, min(1.0, p_hi))
        else:
            lo = min(max(mu / (s * r + 1 - s), 0.0), 1.0)
            hi = min(r * lo, 1.0)
            if hi <= lo:
                hi = min(1.0, lo + 1e-3)
        hi, lo = np.clip(hi, eps, 1 - eps), np.clip(lo, eps, 1 - eps)
        u = rng.random(n)
        mask[:, j] = np.where(sig, u < hi, u < lo)
    return _keep_one(mask, rng)


# ----------------------------------------------------------------------------- one cell
def run_cell(name, x, y, ei, mech, mu, seed):
    torch.set_num_threads(1)
    n, n_cls = len(y), int(y.max()) + 1
    tr, va, te = split(y, seed)
    rng = np.random.default_rng(seed)
    mask = umcar(x, mu, rng) if mech == 'UMCAR' else fdmnar(x, mu, rng)
    xin = np.where(mask, np.nan, x).astype(np.float32)
    test_nodes = np.zeros(n, bool)
    test_nodes[te] = True
    runs = [('gnnmim', 'gcn', 'best'), ('gcnmi', 'gcn', 'best'), ('gnnzero', 'gcn', 'best'), ('fp', 'gcn', 'best'),
            ('mlpmim', 'mlp', 'best'), ('gnnmim', 'gcn', 'last'), ('gcnmi', 'gcn', 'last')]
    if (name, mech) in PAPER_ENC:
        enc = PAPER_ENC[(name, mech)]
        runs += [('gnnmim', enc, 'best'), ('gcnmi', enc, 'best')]
    rows = []
    for model, kind, restore in runs:
        t0 = time.time()
        kw = dict(kind=kind, restore=restore, seed=seed)
        if model in ('gnnmim', 'mlpmim'):
            feats = C.mim_input(xin)
        elif model == 'gcnmi':
            feats = C.mean_fill(xin, np.concatenate([tr, va]))
        elif model == 'gnnzero':
            feats = C.zero_fill(xin)
        else:  # fp
            feats = C.feature_propagation(xin, ei, n, no_send=test_nodes, iters=40)
            kw.update(hidden=64, max_epochs=1000, patience=40)
        prob, info = C.fit_predict(feats, ei, None, y, tr, va, n_cls, **kw)
        p = prob.argmax(1)
        rows.append(dict(dataset=name, mech=mech, mu=mu, seed=seed, model=model, conv=kind, restore=restore,
                         miss=float(mask.mean()), val_f1=f1_score(y[va], p[va], average='macro'),
                         test_f1=f1_score(y[te], p[te], average='macro'), test_acc=accuracy_score(y[te], p[te]),
                         sec=time.time() - t0, **info))
    return rows


def main(npz_dir, out, datasets=None, n_jobs=8):
    from joblib import Parallel, delayed
    datasets = datasets or DATASETS
    data = {d: load(d, npz_dir) for d in datasets}
    for d, (x, y, ei) in data.items():
        print(d, x.shape, np.bincount(y), ei.shape, flush=True)
    jobs = [(d, *data[d], m, mu, s) for d in datasets for m in MECHS for mu in MUS for s in SEEDS]
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_cell)(*j) for j in jobs)
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(out, index=False)
    print('rows', len(df), 'min %.1f' % ((time.time() - t0) / 60))
    g = df[df.restore == 'best'].groupby(['dataset', 'mech', 'model', 'conv', 'mu']).test_f1.mean().unstack('mu')
    print(g.round(3).to_string())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3].split(',') if len(sys.argv) > 3 and sys.argv[3] else None,
         int(sys.argv[4]) if len(sys.argv) > 4 else 8)
