"""Stage 7: diffusion on graphs for the ABIDE phenotypic table (validation only, inductive).

Two imputers, both fit on the training split of each seed only (label-free):

1. fp_impute: Feature Propagation (Rossi et al., LoG 2022) on a population graph (Parisot et al., MedIA 2018).
   Subjects are nodes. Edge weights are a Gaussian kernel on the nan-Euclidean distance between their observed
   features (k nearest neighbours), optionally boosted when two subjects share the acquisition site / sex as
   in Parisot's phenotypic graph. Missing features are filled by graph heat diffusion: X <- A_norm X with the
   observed values reset after every step (observed cells are the boundary condition of the heat equation).
   Inductive: the diffusion runs on the graph of training subjects only. Any other subject is linked only to
   its k nearest *training* subjects (distances from its own observed values) and takes one diffusion step
   from them; it never influences training subjects or other scored subjects.

2. gdiff_impute: conditional denoising diffusion (CSDI objective, Tashiro et al., NeurIPS 2021) whose denoiser is
   the GRAPE bipartite graph network (You et al., NeurIPS 2020; EGraphSAGE layers from grape_inductive.py),
   in the spirit of graph-conditioned diffusion imputers (PriSTI, ICDE 2023; graph-guided diffusion,
   arXiv 2406.11934). Subjects and feature columns are nodes; every observed cell is an edge carrying its
   value; every cell to impute is a *target* edge carrying its current noisy value, a target flag and the
   diffusion-time embedding. The network predicts the noise of each target edge from the edge and its two end
   nodes. Training hides a random share of the observed training cells (CSDI random strategy) and noises them.
   Inductive like grape_inductive: feature nodes receive messages only from the observed, non-target cells of
   training subjects; any scored subject receives feature -> subject messages from its own observed cells and
   its own target edges only. At inference the missing cells are sampled K times and averaged.

Feature columns are the [0, 1] min-max / one-hot / flag columns of abide_lab.preprocess_v2.
"""
import math
import os
import sys

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)

import numpy as np
from sklearn.metrics.pairwise import nan_euclidean_distances


# ----------------------------------------------------------------------------- 1. Feature Propagation
def _knn_weights(D, k, sigma, exclude_self=False):
    """Row-wise k-nearest-neighbour Gaussian weights from a distance matrix (NaN = no common column)."""
    D = np.where(np.isnan(D), np.inf, D)
    if exclude_self:
        np.fill_diagonal(D, np.inf)
    k = min(k, D.shape[1] - (1 if exclude_self else 0))
    idx = np.argpartition(D, k - 1, axis=1)[:, :k]
    d = np.take_along_axis(D, idx, 1)
    w = np.exp(-(d / sigma) ** 2)
    w[~np.isfinite(d)] = 0.0
    W = np.zeros_like(D)
    np.put_along_axis(W, idx, w, 1)
    return W


def fp_impute(X, tr, k=10, norm='sym', iters=40, pheno=None, boost=0.0):
    """Inductive Feature Propagation on a kNN population graph.

    X: all subjects (n x p) with NaN; tr: training indices. pheno: optional (n x q) array of categorical
    phenotypes (e.g. site, sex); edge weights are multiplied by (1 + boost * #equal phenotypes) (Parisot).
    Returns a dense (n x p) array; observed cells are unchanged."""
    X = np.array(X, dtype=float, copy=True)
    Xt = X[tr]
    M = ~np.isnan(Xt)
    Dtt = nan_euclidean_distances(Xt, Xt)
    kd = np.sort(np.where(np.isnan(Dtt) | (Dtt == 0), np.inf, Dtt), 1)[:, :k]
    sigma = float(np.median(kd[np.isfinite(kd)]))
    W = _knn_weights(Dtt, k, sigma, exclude_self=True)
    if pheno is not None and boost > 0:
        P = pheno[tr]
        same = sum((P[:, [j]] == P[:, j][None]).astype(float) for j in range(P.shape[1]))
        W = W * (1 + boost * same)
    W = np.maximum(W, W.T)  # undirected
    deg = W.sum(1)
    deg[deg == 0] = 1.0
    if norm == 'sym':
        A = W / np.sqrt(deg)[:, None] / np.sqrt(deg)[None]
    else:  # random walk: weighted average of the neighbours
        A = W / deg[:, None]
    mu = np.nanmean(np.where(M, Xt, np.nan), 0)
    mu = np.where(np.isnan(mu), 0.0, mu)  # columns never observed in training -> 0
    F = np.where(M, Xt, mu[None])
    for _ in range(iters):
        F = A @ F
        F[M] = Xt[M]
    out = X.copy()
    out[tr] = np.clip(F, 0.0, 1.0)
    others = np.setdiff1d(np.arange(len(X)), tr)
    if len(others):
        Xo = X[others]
        Wq = _knn_weights(nan_euclidean_distances(Xo, Xt), k, sigma)
        if pheno is not None and boost > 0:
            Pq, P = pheno[others], pheno[tr]
            same = sum((Pq[:, [j]] == P[:, j][None]).astype(float) for j in range(P.shape[1]))
            Wq = Wq * (1 + boost * same)
        s = Wq.sum(1, keepdims=True)
        fill = np.where(s > 0, Wq @ out[tr] / np.where(s > 0, s, 1.0), mu[None])
        out[others] = np.where(np.isnan(Xo), np.clip(fill, 0.0, 1.0), Xo)
    never = np.isnan(X[tr]).all(0)
    out[:, never] = np.where(np.isnan(X[:, never]), 0.0, X[:, never])
    return out


# ----------------------------------------------------------------------------- 2. graph-denoiser diffusion
def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def _schedule(T, torch):
    s = 0.008
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
    return betas.float(), torch.cumprod(1 - betas, 0).float()


def _reverse(x, eps, t, betas, ab, g, torch):
    """DDPM ancestral step through the predicted x0, clipped to [-1, 1]."""
    a_bar = ab[t]
    x0 = ((x - (1 - a_bar).sqrt() * eps) / a_bar.sqrt()).clamp(-1, 1)
    if t == 0:
        return x0
    a_prev, b = ab[t - 1], betas[t]
    mean = a_prev.sqrt() * b / (1 - a_bar) * x0 + (1 - b).sqrt() * (1 - a_prev) / (1 - a_bar) * x
    var = b * (1 - a_prev) / (1 - a_bar)
    return mean + var.sqrt() * torch.randn(x.shape, generator=g, device=x.device)


def _build_denoiser(n_subj, n_feat, d, layers, t_dim=32):
    torch, nn, F = _torch()
    from grape_inductive import EGraphSAGE

    class GraphDenoiser(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_subj, self.t_dim = n_subj, t_dim
            self.subj0 = nn.Parameter(torch.randn(d) * 0.1)
            self.feat0 = nn.Embedding(n_feat, d)
            self.edge0 = nn.Linear(2, d)
            self.tmlp = nn.Sequential(nn.Linear(t_dim, d), nn.SiLU(), nn.Linear(d, d))
            self.layers = nn.ModuleList(EGraphSAGE(d, d) for _ in range(layers))
            self.out = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, 1))

        def temb(self, t):
            half = self.t_dim // 2
            f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
            a = t.float()[:, None] * f[None]
            return torch.cat([a.sin(), a.cos()], 1)

        def forward(self, g):
            h = torch.cat([self.subj0.expand(self.n_subj, -1), self.feat0.weight], 0)
            e = F.relu(self.edge0(torch.stack([g['val'], g['is_t']], 1)) + self.tmlp(self.temb(g['t'])))
            for layer in self.layers:
                h, e = layer(h, e, g['src'], g['dst'], g['inv_deg'])
            s, f_, et = g['t_subj'], g['t_feat'], e[g['t_edge']]
            return self.out(torch.cat([h[s], h[self.n_subj + f_], et], 1))[:, 0]

    return GraphDenoiser()


def _graph(torch, n, n_feat, cond_both, cond_in, tgt, t_row, dev):
    """cond_both: (rows, cols, vals) of training cells used in both directions; cond_in: cells of scored
    subjects used feature -> subject only; tgt: (rows, cols, noisy vals) target cells, feature -> subject only.
    t_row: diffusion step of every subject (tensor n)."""
    (rb, cb, vb), (ri, ci, vi), (rt, ct, vt) = cond_both, cond_in, tgt
    src = torch.cat([rb, n + cb, n + ci, n + ct])
    dst = torch.cat([n + cb, rb, ri, rt])
    val = torch.cat([vb, vb, vi, vt])
    is_t = torch.cat([torch.zeros(2 * len(rb) + len(ri), device=dev), torch.ones(len(rt), device=dev)])
    t = torch.cat([t_row[rb], t_row[rb], t_row[ri], t_row[rt]])
    deg = torch.zeros(n + n_feat, device=dev).index_add_(0, dst, torch.ones_like(val))
    t_edge = torch.arange(len(src) - len(rt), len(src), device=dev)
    return dict(src=src, dst=dst, val=val, is_t=is_t, t=t, inv_deg=1.0 / deg.clamp(min=1.0), t_edge=t_edge,
                t_subj=rt, t_feat=ct)


def gdiff_impute(X, tr, seed=0, d=64, layers=2, steps=3000, lr=1e-3, T=50, k_samples=5, agg='mean', rows=None):
    """Inductive graph-denoiser diffusion imputation. Fit on the observed cells of the training rows `tr`;
    impute the missing cells of `rows` (default: every row) with the mean or the median (CSDI) of k_samples
    reverse-diffusion samples. Returns a dense copy of X."""
    torch, nn, F = _torch()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = np.array(X, dtype=float, copy=True)
    n, p = X.shape
    obs = ~np.isnan(X)
    r_all, c_all = np.nonzero(obs)
    in_tr = np.zeros(n, bool)
    in_tr[tr] = True
    sel = in_tr[r_all]
    R = torch.as_tensor(r_all[sel], device=dev)
    C = torch.as_tensor(c_all[sel], device=dev)
    V = torch.as_tensor(2 * X[r_all[sel], c_all[sel]] - 1, dtype=torch.float32, device=dev)
    betas, ab = (v.to(dev) for v in _schedule(T, torch))
    net = _build_denoiser(n, p, d, layers).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    empty = torch.zeros(0, dtype=torch.long, device=dev)
    emptyf = torch.zeros(0, device=dev)
    share = torch.zeros(n, device=dev)
    for _ in range(steps):
        share[torch.as_tensor(tr, device=dev)] = torch.rand(len(tr), device=dev)
        hide = torch.rand(len(R), device=dev) < share[R]
        t_row = torch.randint(0, T, (n,), device=dev)
        eps = torch.randn(int(hide.sum()), device=dev)
        a = ab[t_row[R[hide]]]
        xt = a.sqrt() * V[hide] + (1 - a).sqrt() * eps
        g = _graph(torch, n, p, (R[~hide], C[~hide], V[~hide]), (empty, empty, emptyf), (R[hide], C[hide], xt),
                   t_row, dev)
        loss = F.mse_loss(net(g), eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    rows = np.arange(n) if rows is None else np.asarray(rows)
    q = np.setdiff1d(rows, tr)  # scored non-training subjects: their observed cells feature -> subject only
    selq = np.isin(r_all, q)
    RQ = torch.as_tensor(r_all[selq], device=dev)
    CQ = torch.as_tensor(c_all[selq], device=dev)
    VQ = torch.as_tensor(2 * X[r_all[selq], c_all[selq]] - 1, dtype=torch.float32, device=dev)
    mr, mc = np.nonzero(~obs[rows])
    mr = rows[mr]
    RT, CT = torch.as_tensor(mr, device=dev), torch.as_tensor(mc, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    draws = []
    with torch.no_grad():
        for _ in range(k_samples):
            x = torch.randn(len(mr), generator=gen, device=dev)
            for t in reversed(range(T)):
                t_row = torch.full((n,), t, device=dev, dtype=torch.long)
                g = _graph(torch, n, p, (R, C, V), (RQ, CQ, VQ), (RT, CT, x), t_row, dev)
                x = _reverse(x, net(g), t, betas, ab, gen, torch)
            draws.append(x.clamp(-1, 1))
    out = X.copy()
    S = torch.stack(draws) if draws else torch.zeros(1, 0, device=dev)
    est = S.median(0).values if agg == 'median' else S.mean(0)
    out[mr, mc] = np.clip((est.cpu().numpy() + 1) / 2, 0.0, 1.0)
    never = ~obs[tr].any(0)
    out[:, never] = np.where(obs[:, never], X[:, never], 0.0)
    return out
