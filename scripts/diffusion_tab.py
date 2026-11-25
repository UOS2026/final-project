"""Stage 6: tabular diffusion models with an MLP denoiser (validation only, inductive).

Two uses, both fit on the training split of each seed only:

1. diff_impute: a CSDI-style conditional DDPM imputer (Tashiro et al., NeurIPS 2021, with an MLP instead of
   transformers). Training is self-supervised and label-free: for each training row, a random share of its
   *observed* cells is hidden and noised; the network predicts the noise from the remaining observed cells
   (values + mask). Hidden cells are chosen either at random (CSDI 'random' strategy) or by borrowing another
   training row's missingness pattern (CSDI 'historical' strategy), so targets look like real missing blocks.
   At inference every row is conditioned on its own observed cells only and its missing cells
   are sampled K times by the reverse process and averaged. Rows are imputed independently, so a validation or
   test subject's values depend only on the trained model and on that subject.

2. TabDDPM-style class-conditional generator for data augmentation (Kotelnikov et al., ICML 2023, Gaussian
   diffusion on every column). It is trained on the imputed training rows and their labels; synthetic rows
   are sampled with the training class ratio and post-processed like the real features (one-hot blocks
   snapped to their arg-max, missingness flags rounded, values clipped to [0, 1]). `smote` is the classical
   baseline for the same augmentation.

Features are the min-max scaled / one-hot / 0-1 flag columns of abide_lab.preprocess_v2, i.e. all in [0, 1];
the diffusion works on 2x-1 in [-1, 1].
"""
import math

import numpy as np

try:
    import torch
    import torch.nn as nn
    DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
except ImportError:  # smote / snap work without torch (local machine)
    torch = nn = DEV = None


def _nograd(f):
    return torch.no_grad()(f) if torch else f


def _schedule(T):
    """Cosine noise schedule (Nichol & Dhariwal, 2021): returns betas, alphas_bar as tensors."""
    s = 0.008
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
    return betas.float(), torch.cumprod(1 - betas, 0).float()


class Denoiser(nn.Module if nn else object):
    def __init__(self, d_in, d_out, hidden=512, layers=4, n_cls=0, t_dim=64):
        super().__init__()
        self.t_dim = t_dim
        self.cls = nn.Embedding(n_cls, t_dim) if n_cls else None
        dims = [d_in + t_dim] + [hidden] * layers
        self.net = nn.Sequential(*[m for a, b in zip(dims[:-1], dims[1:]) for m in (nn.Linear(a, b), nn.SiLU())],
                                 nn.Linear(hidden, d_out))

    def temb(self, t):
        half = self.t_dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], 1)

    def forward(self, h, t, c=None):
        e = self.temb(t)
        if self.cls is not None:
            e = e + self.cls(c)
        return self.net(torch.cat([h, e], 1))


# ----------------------------------------------------------------------------- 1. imputer
class DiffImputer:
    def __init__(self, T=100, hidden=512, layers=4, steps=12000, batch=64, lr=1e-3, k_samples=10, seed=0, p_hist=0.0):
        # steps=12000 / hidden=512 chosen by held-out RMSE on hidden observed training cells (ubai/diff_tune.sbatch,
        # label-free): .134 vs .159 at 4000 steps; miceclip .0735
        self.T, self.hidden, self.layers, self.steps, self.batch = T, hidden, layers, steps, batch
        self.lr, self.k, self.seed, self.p_hist = lr, k_samples, seed, p_hist

    def fit(self, X):
        """X: training rows with NaN for missing cells, values in [0, 1]."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        M = ~np.isnan(X)
        self.empty = M.sum(0) == 0  # columns never observed in the training rows -> imputed as 0
        x0 = torch.tensor(np.where(M, 2 * np.nan_to_num(X) - 1, 0.0), dtype=torch.float32, device=DEV)
        m = torch.tensor(M, dtype=torch.float32, device=DEV)
        d = X.shape[1]
        self.betas, self.ab = (v.to(DEV) for v in _schedule(self.T))
        self.net = Denoiser(3 * d, d, self.hidden, self.layers).to(DEV)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps)
        n = len(X)
        for _ in range(self.steps):
            i = torch.as_tensor(rng.integers(0, n, self.batch), device=DEV)
            xb, mb = x0[i], m[i]
            r = torch.rand(len(i), 1, device=DEV)  # share of observed cells hidden per row (CSDI random strategy)
            tgt = mb * (torch.rand_like(mb) < r).float()
            if self.p_hist > 0:  # CSDI historical strategy: hide what another training row is missing
                other = 1 - m[torch.as_tensor(rng.integers(0, n, len(i)), device=DEV)]
                use = (torch.rand(len(i), 1, device=DEV) < self.p_hist).float()
                tgt = use * mb * other + (1 - use) * tgt
            cond = mb - tgt
            t = torch.randint(0, self.T, (len(i),), device=DEV)
            eps = torch.randn_like(xb)
            a = self.ab[t][:, None]
            xt = (a.sqrt() * xb + (1 - a).sqrt() * eps) * tgt
            pred = self.net(torch.cat([xt, xb * cond, cond], 1), t)
            loss = (((pred - eps) * tgt) ** 2).sum() / tgt.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        return self

    @_nograd
    def transform(self, X):
        M = ~np.isnan(X)
        cond = torch.tensor(M, dtype=torch.float32, device=DEV)
        xc = torch.tensor(np.where(M, 2 * np.nan_to_num(X) - 1, 0.0), dtype=torch.float32, device=DEV) * cond
        tgt = 1 - cond
        g = torch.Generator(device=DEV).manual_seed(self.seed + 1)
        out = torch.zeros_like(xc)
        for _ in range(self.k):
            x = torch.randn(xc.shape, generator=g, device=DEV) * tgt
            for t in reversed(range(self.T)):
                tt = torch.full((len(x),), t, device=DEV, dtype=torch.long)
                eps = self.net(torch.cat([x, xc, cond], 1), tt)
                x = _reverse_step(x, eps, t, self.betas, self.ab, g) * tgt
            out += x.clamp(-1, 1) / self.k
        Y = np.where(M, X, (out.cpu().numpy() + 1) / 2)
        Y[:, self.empty] = np.where(M[:, self.empty], X[:, self.empty], 0.0)
        return np.clip(Y, 0.0, 1.0)


def _reverse_step(x, eps, t, betas, ab, g):
    """One DDPM ancestral step x_t -> x_{t-1} through the predicted x0, clipped to the data range [-1, 1]
    (Ho et al., 2020). Dividing by sqrt(1 - beta_t) directly blows up at the last cosine steps (beta ~ 0.999)."""
    a_bar = ab[t]
    x0 = ((x - (1 - a_bar).sqrt() * eps) / a_bar.sqrt()).clamp(-1, 1)
    if t == 0:
        return x0
    a_prev, b = ab[t - 1], betas[t]
    mean = a_prev.sqrt() * b / (1 - a_bar) * x0 + (1 - b).sqrt() * (1 - a_prev) / (1 - a_bar) * x
    var = b * (1 - a_prev) / (1 - a_bar)
    return mean + var.sqrt() * torch.randn(x.shape, generator=g, device=x.device)


def diff_impute(X, tr, seed, **kw):
    """Inductive diffusion imputation: fit on the training rows, impute every row from its own observed cells."""
    X = np.array(X, dtype=float, copy=True)
    imp = DiffImputer(seed=seed, **kw).fit(X[tr])
    return imp.transform(X)


# ----------------------------------------------------------------------------- 2. augmentation
class TabDDPM:
    def __init__(self, T=200, hidden=512, layers=4, steps=6000, batch=64, lr=1e-3, seed=0):
        self.T, self.hidden, self.layers, self.steps, self.batch, self.lr, self.seed = T, hidden, layers, steps, batch, lr, seed

    def fit(self, X, y):
        """X: complete training rows in [0, 1]; y: 0/1 labels."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        x0 = torch.tensor(2 * X - 1, dtype=torch.float32, device=DEV)
        c = torch.tensor(y, dtype=torch.long, device=DEV)
        d = X.shape[1]
        self.betas, self.ab = (v.to(DEV) for v in _schedule(self.T))
        self.net = Denoiser(d, d, self.hidden, self.layers, n_cls=2).to(DEV)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps)
        for _ in range(self.steps):
            i = torch.as_tensor(rng.integers(0, len(X), self.batch), device=DEV)
            t = torch.randint(0, self.T, (len(i),), device=DEV)
            eps = torch.randn_like(x0[i])
            a = self.ab[t][:, None]
            loss = ((self.net(a.sqrt() * x0[i] + (1 - a).sqrt() * eps, t, c[i]) - eps) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        self.d, self.p1 = d, float(np.mean(y))
        return self

    @_nograd
    def sample(self, n, seed=0):
        g = torch.Generator(device=DEV).manual_seed(seed)
        ys = (torch.rand(n, generator=g, device=DEV) < self.p1).long()
        x = torch.randn((n, self.d), generator=g, device=DEV)
        for t in reversed(range(self.T)):
            tt = torch.full((n,), t, device=DEV, dtype=torch.long)
            x = _reverse_step(x, self.net(x, tt, ys), t, self.betas, self.ab, g)
        return ((x.clamp(-1, 1) + 1) / 2).cpu().numpy(), ys.cpu().numpy()


def smote(X, y, n, seed=0, k=5):
    """Classical SMOTE: a random row, one of its k nearest same-class neighbours, a random point between them;
    classes sampled with the training class ratio."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    ys = (rng.random(n) < y.mean()).astype(int)
    out = np.zeros((n, X.shape[1]))
    for c in (0, 1):
        Xc = X[y == c]
        nn_ = NearestNeighbors(n_neighbors=min(k + 1, len(Xc))).fit(Xc)
        idx = nn_.kneighbors(Xc, return_distance=False)[:, 1:]
        rows = np.flatnonzero(ys == c)
        a = rng.integers(0, len(Xc), len(rows))
        b = idx[a, rng.integers(0, idx.shape[1], len(rows))]
        lam = rng.random((len(rows), 1))
        out[rows] = Xc[a] + lam * (Xc[b] - Xc[a])
    return out, ys


def snap(Xs, columns, cat_cols):
    """Post-process synthetic rows like real features: one-hot blocks -> arg-max one-hot, MISS_ flags -> 0/1,
    everything clipped to [0, 1]."""
    Xs = np.clip(np.array(Xs, dtype=float, copy=True), 0.0, 1.0)
    cols = list(columns)
    for c in cat_cols:
        j = [i for i, n in enumerate(cols) if n.startswith(c + '_')]
        if len(j) > 1:
            blk = Xs[:, j]
            Xs[:, j] = (blk == blk.max(1, keepdims=True)).astype(float)
            dup = Xs[:, j].sum(1) > 1  # ties: keep the first
            if dup.any():
                first = blk[dup].argmax(1)
                Xs[np.ix_(np.flatnonzero(dup), j)] = 0.0
                Xs[np.flatnonzero(dup), np.array(j)[first]] = 1.0
    miss = [i for i, n in enumerate(cols) if n.startswith('MISS_')]
    Xs[:, miss] = np.round(Xs[:, miss])
    return Xs
