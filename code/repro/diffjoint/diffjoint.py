"""Independent reimplementation of Diff-Joint (Zhang, Ouyang, Li, Zhu, Cheng, Xie; NeurIPS 2026, arXiv 2606.05073):
"Learning What Not to Impute: An Uncertainty-Aware Diffusion Framework for Meaningful Missingness".
The authors' code (github.com/lxzhang1/Diff-Joint) was empty when this was written, so every detail below comes
from the paper text (Sec. 3, Alg. 1-4, App. D.1 / Table 9) plus the choices marked "OPEN" where it is silent.

Joint state s = [x_model, c]: x_model encodes the raw columns (continuous and integer columns as one scalar
standardised as (x - mean) / (2 sd), categorical columns as {0, 1} one-hot blocks); c holds one {0, 1} scalar per
MM-candidate column (OPEN: scale of c and of one-hot blocks).

Algorithm 1 (outer loop, t = 0 .. T-1):
  init  : every missing cell <- a uniform draw from the column's observed values (OPEN: distinct values for discrete
          columns, i.e. uniform over categories; for continuous columns a random observed entry), C = 0.
  (a)   : a fresh EDM denoiser (TabDDPM-style MLP) is trained on the current joint states of the training rows.
  (b)   : K conditional samples per row with RePaint-style inpainting: Heun steps on an EDM rho-schedule,
          observed coordinates (observed x and c = 0 for observed cells) replaced by their noised values, `repeats`
          resampling passes per noise level (DiffPuter style).
  (c)   : aggregation (Alg. 4): continuous -> sample mean, discrete -> mode; uncertainty = sample sd / entropy;
          per candidate column 2-means on the uncertainty of the rows missing there, high cluster -> MM;
          c_hat = high cluster OR majority vote of the sampled c.
Out of sample: rows are sampled with the last model, each conditioned on its own observed cells only. The 2-means
step for new rows either clusters the new rows' own uncertainties ('own') or uses the threshold fitted on the
training rows ('train', strictly inductive).
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

P_MEAN, P_STD, SIGMA_DATA = -1.2, 1.2, 0.5
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80.0, 7.0


# ----------------------------------------------------------------------------- encoding
class Codec:
    """Raw table (n, p) with NaN  <->  model coordinates [x_model, c] (n, D)."""

    def __init__(self, types, cand, X_fit):
        self.types, self.cand = list(types), np.asarray(cand, bool)
        self.p = len(self.types)
        self.mu, self.sd, self.vals, self.sl = {}, {}, {}, []
        d = 0
        for j, t in enumerate(self.types):
            o = X_fit[:, j][~np.isnan(X_fit[:, j])]
            if t == 'cat':
                v = np.unique(o) if len(o) else np.array([0.0])
                self.vals[j] = v
                self.sl.append(slice(d, d + len(v)))
                d += len(v)
            else:
                self.mu[j] = float(o.mean()) if len(o) else 0.0
                s = float(o.std()) if len(o) else 0.0
                self.sd[j] = s if s > 1e-12 else 1.0
                if t == 'int':
                    self.vals[j] = np.unique(o) if len(o) else np.array([0.0])
                self.sl.append(slice(d, d + 1))
                d += 1
        self.dx = d
        self.cand_idx = np.flatnonzero(self.cand)
        self.D = d + len(self.cand_idx)

    def encode(self, V, C):
        """V: complete values (n, p); C: bool MM mask (n, p). Unseen categories -> all-zero block."""
        n = len(V)
        Z = np.zeros((n, self.D), np.float32)
        for j, t in enumerate(self.types):
            if t == 'cat':
                v = self.vals[j]
                Z[:, self.sl[j]] = (V[:, j][:, None] == v[None, :])
            else:
                Z[:, self.sl[j].start] = (V[:, j] - self.mu[j]) / (2 * self.sd[j])
        for k, j in enumerate(self.cand_idx):
            Z[:, self.dx + k] = C[:, j]
        return np.nan_to_num(Z)

    def known(self, miss):
        """Known coordinates for inpainting: x of observed cells and c (= 0) of observed candidate cells."""
        K = np.zeros((len(miss), self.D), bool)
        for j in range(self.p):
            K[:, self.sl[j]] = ~miss[:, [j]]
        for k, j in enumerate(self.cand_idx):
            K[:, self.dx + k] = ~miss[:, j]
        return K

    def decode(self, Z):
        n = len(Z)
        V = np.zeros((n, self.p))
        C = np.zeros((n, self.p), bool)
        for j, t in enumerate(self.types):
            if t == 'cat':
                V[:, j] = self.vals[j][Z[:, self.sl[j]].argmax(1)]
            else:
                x = Z[:, self.sl[j].start] * 2 * self.sd[j] + self.mu[j]
                if t == 'int':
                    v = self.vals[j]
                    x = v[np.abs(x[:, None] - v[None, :]).argmin(1)]
                V[:, j] = x
        for k, j in enumerate(self.cand_idx):
            C[:, j] = Z[:, self.dx + k] > 0.5
        return V, C


# ----------------------------------------------------------------------------- EDM denoiser
class PosEmb(nn.Module):
    def __init__(self, n, max_positions=10000):
        super().__init__()
        self.n, self.mp = n, max_positions

    def forward(self, x):
        f = torch.arange(self.n // 2, device=x.device, dtype=torch.float32) / (self.n // 2)
        f = (1.0 / self.mp) ** f
        a = x.float()[:, None] * f[None]
        return torch.cat([a.cos(), a.sin()], 1)


class MLPDiff(nn.Module):
    """TabDDPM / DiffPuter-style: input projection + sinusoidal noise embedding through a 2-layer time MLP (added),
    three fully connected SiLU layers of width `h`, linear output (OPEN: inner width; paper says hidden 1024)."""

    def __init__(self, d, h=1024):
        super().__init__()
        self.proj = nn.Linear(d, h)
        self.emb = PosEmb(h)
        self.temb = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h))
        self.mlp = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, x, c_noise):
        return self.mlp(self.proj(x) + self.temb(self.emb(c_noise)))


class EDMDenoiser(nn.Module):
    """Karras et al. 2022 preconditioning: D(x; sigma) = c_skip x + c_out F(c_in x, ln(sigma) / 4)."""

    def __init__(self, d, h=1024):
        super().__init__()
        self.F = MLPDiff(d, h)

    def forward(self, x, sigma):
        s = sigma.reshape(-1, 1)
        s2 = SIGMA_DATA ** 2
        c_skip = s2 / (s ** 2 + s2)
        c_out = s * SIGMA_DATA / (s ** 2 + s2).sqrt()
        c_in = 1 / (s2 + s ** 2).sqrt()
        return c_skip * x + c_out * self.F(c_in * x, s.log().flatten() / 4)


def train_edm(Z, h=1024, epochs=1001, patience=200, batch=4096, lr=1e-4, seed=0, min_steps=0):
    """Adam on the EDM loss over the joint states Z (n, D); early stopping on the epoch training loss
    (patience in epochs, best state kept; patience=None disables it). min_steps raises the epoch count for tiny n."""
    torch.manual_seed(seed)
    net = EDMDenoiser(Z.shape[1], h).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Zt = torch.tensor(Z, dtype=torch.float32, device=DEV)
    n = len(Zt)
    per_ep = math.ceil(n / batch)
    epochs = max(epochs, math.ceil(min_steps / per_ep))
    best, best_state, bad, ep_run = float('inf'), None, 0, 0
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        tot = torch.zeros((), device=DEV)
        for k in range(0, n, batch):
            y = Zt[perm[k:k + batch]]
            sigma = (torch.randn(len(y), 1, device=DEV) * P_STD + P_MEAN).exp()
            w = (sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2
            D = net(y + torch.randn_like(y) * sigma, sigma)
            loss = (w * (D - y) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach() * len(y)
        ep_run = ep + 1
        if patience is None:
            continue
        L = float(tot) / n
        if L < best:
            best, bad = L, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    net.epochs_run = ep_run
    return net


def edm_sigmas(steps):
    i = torch.arange(steps, dtype=torch.float64)
    t = (SIGMA_MAX ** (1 / RHO) + i / (steps - 1) * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
    return torch.cat([t, torch.zeros(1, dtype=torch.float64)]).float().tolist()


@torch.no_grad()
def inpaint(net, Z0, known, K=30, steps=50, repeats=10, seed=0, chunk=131072):
    """K conditional samples per row. Z0: (n, D) encoded rows (unknown coords arbitrary); known: (n, D) bool.
    Returns (n, K, D) numpy."""
    sig = edm_sigmas(steps)
    g = torch.Generator(device=DEV).manual_seed(seed)
    Z0t = torch.tensor(Z0, dtype=torch.float32, device=DEV).repeat_interleave(K, 0)
    Mk = torch.tensor(known, dtype=torch.float32, device=DEV).repeat_interleave(K, 0)
    out = torch.empty_like(Z0t)

    def D(x, s):
        return net(x, torch.full((len(x),), s, device=DEV))

    def heun(x, tc, tn):
        d = (x - D(x, tc)) / tc
        xn = x + (tn - tc) * d
        if tn > 0:
            d2 = (xn - D(xn, tn)) / tn
            xn = x + (tn - tc) * 0.5 * (d + d2)
        return xn

    for a in range(0, len(Z0t), chunk):
        x0, m = Z0t[a:a + chunk], Mk[a:a + chunk]
        x = torch.randn(x0.shape, generator=g, device=DEV) * sig[0]
        for i in range(steps):
            tc, tn = sig[i], sig[i + 1]
            R = repeats if i < steps - 1 else 1
            for r in range(R):
                xu = heun(x, tc, tn)
                xk = x0 + tn * torch.randn(x0.shape, generator=g, device=DEV)
                xn = m * xk + (1 - m) * xu
                if r < R - 1:  # RePaint: jump back to sigma_cur and redo the step
                    x = xn + math.sqrt(tc ** 2 - tn ** 2) * torch.randn(x0.shape, generator=g, device=DEV)
                else:
                    x = xn
        out[a:a + chunk] = x
    return out.reshape(len(Z0), K, -1).cpu().numpy()


# ----------------------------------------------------------------------------- aggregation (Alg. 4)
def aggregate(codec, X, S):
    """X: observed rows (n, p) with NaN; S: samples (n, K, D).
    Returns V (imputed values, observed cells kept), U (uncertainty, n x p), vote (majority of sampled c)."""
    n, K, Dd = S.shape
    Vs, Cs = codec.decode(S.reshape(n * K, Dd))
    Vs, Cs = Vs.reshape(n, K, -1), Cs.reshape(n, K, -1)
    miss = np.isnan(X)
    V, U = X.copy(), np.zeros(X.shape)
    for j, t in enumerate(codec.types):
        s = Vs[:, :, j]
        if t == 'cont':
            agg, unc = s.mean(1), s.std(1)
        else:
            v = codec.vals[j]
            cnt = (s[:, :, None] == v[None, None, :]).sum(1)
            agg = v[cnt.argmax(1)]
            pr = cnt / K
            unc = -(np.where(pr > 0, pr * np.log(np.where(pr > 0, pr, 1)), 0)).sum(1)
        V[miss[:, j], j] = agg[miss[:, j]]
        U[:, j] = unc
    vote = Cs.mean(1) > 0.5
    return V, U, vote


def two_means(u, seed=0):
    """1-D 2-means; returns (threshold, high-cluster labels) or (None, all False) if u has no spread."""
    from sklearn.cluster import KMeans
    u = np.asarray(u, float)
    if len(u) < 2 or np.ptp(u) < 1e-9:
        return None, np.zeros(len(u), bool)
    km = KMeans(2, n_init=10, random_state=seed).fit(u.reshape(-1, 1))
    c = km.cluster_centers_.ravel()
    hi = int(c.argmax())
    return float(c.mean()), km.labels_ == hi


# ----------------------------------------------------------------------------- Algorithm 1
class DiffJoint:
    def __init__(self, types, cand, outer=10, K=30, steps=50, repeats=10, hidden=1024, epochs=1001, patience=200,
                 batch=4096, lr=1e-4, min_steps=0, seed=0, use_cluster=True, use_vote=True, log=print):
        self.types, self.cand = list(types), np.asarray(cand, bool)
        self.outer, self.K, self.steps, self.repeats = outer, K, steps, repeats
        self.tr_kw = dict(h=hidden, epochs=epochs, patience=patience, batch=batch, lr=lr, min_steps=min_steps)
        self.seed, self.use_cluster, self.use_vote, self.log = seed, use_cluster, use_vote, log

    def _sample(self, X, seed):
        """Sample only rows with a missing cell; returns (V, U, vote) for all rows."""
        miss = np.isnan(X)
        rows = np.flatnonzero(miss.any(1))
        V, U, vote = X.copy(), np.zeros(X.shape), np.zeros(X.shape, bool)
        if len(rows):
            Vfill = np.where(miss, self.fill_value[None, :], X)
            Z0 = self.codec.encode(Vfill[rows], np.zeros((len(rows), X.shape[1]), bool))
            S = inpaint(self.net, Z0, self.codec.known(miss[rows]), self.K, self.steps, self.repeats, seed)
            V[rows], U[rows], vote[rows] = aggregate(self.codec, X[rows], S)
        return V, U, vote

    def _mm(self, miss, U, vote, thresholds=None):
        """C_hat = high-uncertainty 2-means cluster OR majority vote, per candidate column, on missing cells only.
        thresholds=None: cluster these rows (and store the thresholds); else use the given ones."""
        C = np.zeros(miss.shape, bool)
        thr = {}
        for j in np.flatnonzero(self.cand):
            m = miss[:, j]
            if not m.any():
                thr[j] = None if thresholds is None else thresholds.get(j)
                continue
            if thresholds is None:
                t, hi = two_means(U[m, j], self.seed)
            else:
                t = thresholds.get(j)
                hi = U[m, j] > t if t is not None else np.zeros(m.sum(), bool)
            thr[j] = t
            cj = np.zeros(m.sum(), bool)
            if self.use_cluster:
                cj |= hi
            if self.use_vote:
                cj |= vote[m, j]
            C[m, j] = cj
        return C, thr

    def fit(self, X, diag=None):
        """X: training rows (n, p), NaN = missing (MM or not). diag(V, C, it) is an optional per-iteration callback."""
        X = np.asarray(X, float)
        miss = np.isnan(X)
        self.codec = Codec(self.types, self.cand, X)
        rng = np.random.default_rng(self.seed)
        self.fill_value = np.array([np.nanmean(X[:, j]) if (~miss[:, j]).any() else 0.0 for j in range(X.shape[1])])
        V = X.copy()
        for j, t in enumerate(self.types):
            o = X[~miss[:, j], j]
            if not len(o):
                V[miss[:, j], j] = 0.0
                continue
            pool = o if t == 'cont' else np.unique(o)
            V[miss[:, j], j] = rng.choice(pool, miss[:, j].sum())
        C = np.zeros(X.shape, bool)
        self.history = []
        for it in range(self.outer):
            t0 = time.time()
            self.net = train_edm(self.codec.encode(V, C), seed=self.seed * 1000 + it, **self.tr_kw)
            t1 = time.time()
            V, U, vote = self._sample(X, self.seed * 1000 + it)
            C, self.thr = self._mm(miss, U, vote)
            rec = dict(it=it, epochs=self.net.epochs_run, t_train=round(t1 - t0, 1), t_sample=round(time.time() - t1, 1),
                       n_mm=int(C.sum()), n_vote=int((vote & miss).sum()))
            if diag is not None:
                rec.update(diag(V, C, it))
            self.history.append(rec)
            self.log(rec)
        self.V_train, self.C_train, self.U_train, self.vote_train = V, C, U, vote
        return self

    def transform(self, X, mode='train', seed=12345):
        """Out-of-sample rows: each conditioned on its own observed cells. mode 'train' = training thresholds
        (inductive), 'own' = 2-means on these rows' own uncertainties. Returns (V, C, U, vote)."""
        X = np.asarray(X, float)
        miss = np.isnan(X)
        V, U, vote = self._sample(X, seed)
        C, _ = self._mm(miss, U, vote, None if mode == 'own' else self.thr)
        return V, C, U, vote

    def transform_both(self, X, seed=12345):
        """One sampling pass, both 2-means variants: {'train': (V, C), 'own': (V, C)}, plus U and vote."""
        X = np.asarray(X, float)
        miss = np.isnan(X)
        V, U, vote = self._sample(X, seed)
        C_tr, _ = self._mm(miss, U, vote, self.thr)
        C_own, _ = self._mm(miss, U, vote, None)
        return dict(V=V, C_train=C_tr, C_own=C_own, U=U, vote=vote)
