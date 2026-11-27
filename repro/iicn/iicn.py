"""Independent re-implementation of IICN (Liu, Liang, Tizghadam, Albanese, NeurIPS 2026, arXiv 2610.04273 v2,
Algorithm 1) for tabular data, plus the "impute, then the same MLP" baseline.

Paper (stated):
  x_hat = x~ * m + G(x~, m, z) * (1 - m);  D(x_hat) has n + 1 outputs (n classes + "imputed"); D sees only x_hat.
  y_adv = y for complete rows, n (0-based "n+1") for incomplete rows.
  iteration t: if t mod (L1 + L2) < L1: D step on CE(D(x_hat), y_adv) with lr eta_d  (phase A, adversarial)
               else:                    D step on CE(D(x_hat), y)     with lr eta_c  (phase B, classification)
               then G step, incomplete rows only: mean_batch (1 - r) * [ -CE(D(x_hat), y_adv) + lam * MSE ],
               MSE = ||(x~ - G(x~, m, z)) * m||^2 / ||m||^2 (observed coordinates only).
  Adam, constant lr, no weight decay. UCI classifier: 4-layer FC, ReLU, 256 hidden units.
  Inference: K noise draws, average the normalised class outputs (softmax over n + 1, first n renormalised).
Not stated in the paper, chosen here (see CFG_DEFAULT / the note):
  G = MLP [x~*m, m, z] -> 256 -> 256 -> d, ReLU, sigmoid output (features are min-max scaled to [0, 1] on the
  training rows); z ~ N(0, I_d) (noise dim = d); batch 64; Adam lr 1e-3 for eta_d = eta_c = eta_g; early stopping on
  a held-out (inner) validation fold by the n-class log-loss, evaluated every 25 iterations, patience 1000 iterations,
  at most 4000 iterations; K = 5 draws while early stopping, K = 50 for the final predictions.
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CFG_DEFAULT = dict(lam=10.0, L1=1, L2=1, eta_d=1e-3, eta_c=1e-3, eta_g=1e-3, batch=64, max_iter=4000,
                   eval_every=25, patience=1000, k_val=5, k_pred=50, hidden=256, layers=4, g_hidden=256)
# small grids tuned on inner validation folds only; the first entry of each is the a-priori default.
# 'lr' sets eta_d = eta_c = eta_g (IICN) or the classifier lr (PlainMLP).
GRID = [dict(lam=lam, L1=1, L2=l2, lr=lr) for lr in (1e-3, 1e-4) for l2 in (1, 3) for lam in (10.0, 1.0, 100.0)]
MLP_GRID = [dict(lr=lr) for lr in (1e-3, 1e-4)]


def _cfg(cfg):
    cfg = cfg or {}
    c = dict(CFG_DEFAULT, **cfg)
    if 'lr' in cfg:  # shortcut for all three step sizes; an explicit eta_* in cfg still wins
        for k in ('eta_d', 'eta_c', 'eta_g'):
            c[k] = cfg.get(k, cfg['lr'])
    return c


def mlp(sizes, out_act=None):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


def classifier(d, n_out, hidden=256, layers=4):
    """'four-layer fully connected network, ReLU, 256 units per hidden layer': 4 linear layers, 3 hidden of 256."""
    return mlp([d] + [hidden] * (layers - 1) + [n_out])


class Generator(nn.Module):
    def __init__(self, d, dz, hidden=256):
        super().__init__()
        self.dz = dz
        self.net = mlp([2 * d + dz, hidden, hidden, d], nn.Sigmoid())

    def forward(self, xm, m, z):
        return self.net(torch.cat([xm, m, z], 1))


class MinMax:
    """Min-max scaling fit on the observed values of the training rows only; NaN stays NaN."""

    def fit(self, X):
        self.lo = np.nanmin(X, 0)
        hi = np.nanmax(X, 0)
        self.lo = np.where(np.isfinite(self.lo), self.lo, 0.0)
        sc = hi - self.lo
        self.sc = np.where(np.isfinite(sc) & (sc > 0), sc, 1.0)
        return self

    def transform(self, X):
        return (X - self.lo) / self.sc


def _t(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def _class_probs(logits, n_cls):
    p = torch.softmax(logits, 1)[:, :n_cls]
    return p / p.sum(1, keepdim=True).clamp_min(1e-12)


# ----------------------------------------------------------------------------- IICN
class IICN:
    def __init__(self, n_cls, cfg=None, seed=0):
        self.n_cls, self.seed = n_cls, seed
        self.cfg = _cfg(cfg)

    @torch.no_grad()
    def predict_proba(self, X, k=None, noise_seed=12345):
        """Average of the normalised n-class outputs over k imputations (fixed noise seed: deterministic)."""
        D, G = self.D, self.G
        k = k or self.cfg['k_pred']
        X = np.asarray(X, float)
        M = _t(~np.isnan(X))
        Xm = _t(np.nan_to_num(X, nan=0.0))
        gen = torch.Generator().manual_seed(noise_seed)
        D.eval(), G.eval()
        acc = torch.zeros(len(X), self.n_cls)
        if bool((M < 1).any()):
            for _ in range(k):
                z = torch.randn(len(X), G.dz, generator=gen)
                xh = Xm * M + G(Xm, M, z) * (1 - M)
                acc += _class_probs(D(xh), self.n_cls)
            acc /= k
        else:  # no missing entry: the generator output is unused, every draw is identical
            acc = _class_probs(D(Xm), self.n_cls)
        D.train(), G.train()
        return acc.numpy()

    def fit(self, Xtr, ytr, Xva=None, yva=None):
        c = self.cfg
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        Xtr = np.asarray(Xtr, float)
        N, d = Xtr.shape
        n = self.n_cls
        self.D = classifier(d, n + 1, c['hidden'], c['layers'])
        self.G = Generator(d, d, c['g_hidden'])
        optD = torch.optim.Adam(self.D.parameters(), lr=c['eta_d'])
        optG = torch.optim.Adam(self.G.parameters(), lr=c['eta_g'])
        M = _t(~np.isnan(Xtr))
        Xm = _t(np.nan_to_num(Xtr, nan=0.0))
        y = torch.as_tensor(np.asarray(ytr), dtype=torch.long)
        r = M.min(1).values > 0.5  # complete rows
        y_adv = torch.where(r, y, torch.full_like(y, n))
        H = c['L1'] + c['L2']
        B = min(c['batch'], N)
        best, best_state, last_best, self.n_iter = math.inf, None, 0, 0
        self.trace = []
        for t in range(c['max_iter']):
            idx = torch.as_tensor(rng.choice(N, B, replace=False))
            xb, mb, yb, yab, rb = Xm[idx], M[idx], y[idx], y_adv[idx], r[idx]
            z = torch.randn(B, d)
            g = self.G(xb, mb, z)
            xh = xb * mb + g * (1 - mb)
            # ---- discriminator / classifier step
            adv = (t % H) < c['L1']
            for pg in optD.param_groups:
                pg['lr'] = c['eta_d'] if adv else c['eta_c']
            lossD = F.cross_entropy(self.D(xh.detach()), yab if adv else yb)
            optD.zero_grad()
            lossD.backward()
            optD.step()
            # ---- generator step on the incomplete rows of the batch (complete rows have weight 1 - r = 0)
            w = (~rb).float()
            if w.sum() > 0:
                ce = F.cross_entropy(self.D(xh), yab, reduction='none')
                mse = (((xb - g) * mb) ** 2).sum(1) / (mb ** 2).sum(1).clamp_min(1.0)
                lossG = (w * (-ce + c['lam'] * mse)).sum() / B
                optG.zero_grad()
                lossG.backward()
                optG.step()
            # ---- early stopping on the held-out fold (n-class log-loss)
            if Xva is not None and (t + 1) % c['eval_every'] == 0:
                p = self.predict_proba(Xva, k=c['k_val'])
                ll = -np.mean(np.log(np.clip(p[np.arange(len(yva)), yva], 1e-12, 1)))
                self.trace.append((t + 1, ll))
                if ll < best - 1e-6:
                    best, last_best = ll, t + 1
                    best_state = (copy.deepcopy(self.D.state_dict()), copy.deepcopy(self.G.state_dict()))
                elif t + 1 - last_best >= c['patience']:
                    break
        self.n_iter = last_best if best_state is not None else c['max_iter']
        if best_state is not None:
            self.D.load_state_dict(best_state[0])
            self.G.load_state_dict(best_state[1])
        self.best_val_ll = best
        return self


# ----------------------------------------------------------------------------- impute-then-classify, same network
class PlainMLP:
    """The same 4-layer classifier (n outputs) trained with CE on already-imputed data, same optimiser / schedule /
    early stopping as IICN's classification phase."""

    def __init__(self, n_cls, cfg=None, seed=0):
        self.n_cls, self.seed = n_cls, seed
        self.cfg = _cfg(cfg)

    @torch.no_grad()
    def predict_proba(self, X, **_):
        self.D.eval()
        p = torch.softmax(self.D(_t(X)), 1).numpy()
        self.D.train()
        return p

    def fit(self, Xtr, ytr, Xva=None, yva=None):
        c = self.cfg
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        Xtr = np.asarray(Xtr, float)
        assert not np.isnan(Xtr).any()
        N, d = Xtr.shape
        self.D = classifier(d, self.n_cls, c['hidden'], c['layers'])
        opt = torch.optim.Adam(self.D.parameters(), lr=c['eta_c'])
        X, y = _t(Xtr), torch.as_tensor(np.asarray(ytr), dtype=torch.long)
        B = min(c['batch'], N)
        best, best_state, last_best = math.inf, None, 0
        for t in range(c['max_iter']):
            idx = torch.as_tensor(rng.choice(N, B, replace=False))
            loss = F.cross_entropy(self.D(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if Xva is not None and (t + 1) % c['eval_every'] == 0:
                p = self.predict_proba(Xva)
                ll = -np.mean(np.log(np.clip(p[np.arange(len(yva)), yva], 1e-12, 1)))
                if ll < best - 1e-6:
                    best, last_best, best_state = ll, t + 1, copy.deepcopy(self.D.state_dict())
                elif t + 1 - last_best >= c['patience']:
                    break
        self.n_iter = last_best if best_state is not None else c['max_iter']
        if best_state is not None:
            self.D.load_state_dict(best_state)
        self.best_val_ll = best
        return self
