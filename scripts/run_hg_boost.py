"""Hypergraph-coupled Newton trees (working name): one split formula for boosting, forests and their merge.
Derived and implemented by Claude on 2026-12-06. Validation only.

Objective over the training scores u = F + f (F current score, f the new tree), second-order as in XGBoost:
    J(f) = sum_i [ g_i f_i + 1/2 h_i f_i^2 ]  +  1/2 (F + f)' M (F + f)  +  lam/2 * (leaf terms)
    M    = sum over hyperedge families of  mu_w * L  +  mu_b * K
    L    = D_v - B D_e^-1 B'                     within:  sum_e sum_{i in e} (u_i - mean_e u)^2
    K    = B D_e^-1 B' - d d' / sum(d)           between: sum_e n_e (mean_e u - weighted mean u)^2
B is the row x hyperedge incidence matrix, D_e the hyperedge sizes, d the row degrees. Both L and K send a constant
score to zero. For a pairwise graph family L is the ordinary graph Laplacian. Each family is divided by its mean
row degree, so mu is on the scale of the per-row Hessian (about 0.25 for the logistic loss).

A tree is grown split by split with the two rules of scripts/run_pn_boost.py: a row whose split feature is missing
stays (increment 0), and the two child increments sum to zero over the measured rows. With n_L, n_R measured rows
on each side, v = n_R on the left rows and -n_L on the right rows, and c this tree's value so far:
    g~   = g + h*c + M (F + c)
    N    = v' g~ = n_R G~_L - n_L G~_R
    D    = n_R^2 (H_L + lam) + n_L^2 (H_R + lam) + v' M v
    d    = -N / D,   w_L = n_R d,   w_R = -n_L d,   Gain = N^2 / (2 D)
For one partition family (every row in exactly one hyperedge), with S = sum_e (n_R n_eL - n_L n_eR)^2 / n_e:
    v' K v = S,     v' L v = n_L n_R (n_L + n_R) - S
At a node that holds every row, with constant h and lam = 0, S = n_L n_R chi2 and
    Gain = Gain_0 * h / (h + mu_b phi2 + mu_w (1 - phi2)),   phi2 = chi2 / n  (hyperedge x side table)
Random forest link: with g = p - y, h constant and lam = 0, Gain_0 = n * (Gini decrease) / (4 h), and a tree
without missing values returns the centred leaf means of y divided by h. So a forest tree is this same tree started
from the prior score, and the hypergraph term enters the Gini split through the same factor.

Modes (same tree code):
    boost   200 rounds x 1 tree, eta .05, depth 3 (as run_pn_boost 'neutral' when there is no hyperedge family)
    forest  1 round x 300 trees from the prior score, averaged, deep, row subsample .632, sqrt(p) columns per node
    merge   30 rounds x 10 trees, each round's trees averaged, eta .2, depth 5
Families, all built from the training rows only, no labels:
    site    one hyperedge per site (partition)
    knn     one hyperedge per training row: the row and its 10 nearest training rows (numeric inputs, z-scored,
            mean squared difference over the columns measured in both rows)
    knng    the same neighbours as a pairwise graph (control for "hypergraph or graph")
Inputs: leak-free recipe of scripts/leakfree.py (cells found on the training rows, instrument columns dropped).
Protocols, validation rows only, test rows never predicted or read:
    std      official random_split(seed 0-4): fit on the 222 training rows, score the 222 validation rows
    newsite  sites are cut into 5 groups per seed; fit on the training rows of the other groups (recipe fitted on
             those rows), score the validation rows of the held-out group

    python scripts/run_hg_boost.py --selftest
    python scripts/run_hg_boost.py --workers 14
    python scripts/run_hg_boost.py --workers 14 --tag _ctrl --only "no site column,|none,site-between 16,site-between 64,site-residual"
    python scripts/run_hg_boost.py --summary [--tag _ctrl]
    python scripts/run_hg_boost.py --extra

Controls of the second run (--tag _ctrl): the site one-hot columns removed from the inputs; mu_b 16 and 64 (the first
grid peaked at its edge); and a residual-form penalty mu_r/2 * r' K r on r = y - p(F + f), linearised as -(g + h f),
which is an anchor-type penalty written in this code, not the published anchor boosting implementation.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import argparse
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

import run_pn_boost as pn

OUT = os.path.join(pn.ROOT, 'results', 'hg_boost')
KNN = 10
N_FOLDS = 5
MODES = dict(
    boost=dict(rounds=200, per_round=1, eta=0.05, depth=3, lam=1.0, min_child=5, subsample=0.8, colsample=0.5,
               mtry=0),
    forest=dict(rounds=1, per_round=300, eta=1.0, depth=10, lam=0.0, min_child=3, subsample=0.632, colsample=1.0,
                mtry=-1),
    merge=dict(rounds=30, per_round=10, eta=0.2, depth=5, lam=1.0, min_child=5, subsample=0.632, colsample=1.0,
               mtry=-1),
)


def variants():
    """name -> (mode, [(family, mu_w, mu_b), ...]). Fixed in advance; every row is reported."""
    v = {'xgb': ('xgb', [])}
    for mode in MODES:
        v[f'{mode}|none'] = (mode, [])
    for mu in (0.25, 1.0, 4.0):
        for mode in ('boost', 'forest'):
            v[f'{mode}|site-between {mu:g}'] = (mode, [('site', 0.0, mu)])
            v[f'{mode}|knn-within {mu:g}'] = (mode, [('knn', mu, 0.0)])
        v[f'boost|knng-within {mu:g}'] = ('boost', [('knng', mu, 0.0)])
    v['forest|knng-within 1'] = ('forest', [('knng', 1.0, 0.0)])
    for mu in (0.25, 1.0):
        v[f'boost|site-within {mu:g}'] = ('boost', [('site', mu, 0.0)])
    for mode in MODES:
        v[f'{mode}|site-between 1 + knn-within 1'] = (mode, [('site', 0.0, 1.0), ('knn', 1.0, 0.0)])
    v['merge|site-between 1'] = ('merge', [('site', 0.0, 1.0)])
    v['merge|knn-within 1'] = ('merge', [('knn', 1.0, 0.0)])
    # controls: the site one-hot columns removed from the inputs ('nosite' is an input switch, not a family)
    for mode in MODES:
        v[f'{mode}|no site column'] = (mode, [('nosite', 0.0, 0.0)])
    for mode in ('boost', 'forest'):
        v[f'{mode}|no site column + site-between 1'] = (mode, [('nosite', 0.0, 0.0), ('site', 0.0, 1.0)])
    # added after the first run: the first grid peaked at its edge, and a residual-form control
    for mode in ('boost', 'forest'):
        for mu in (16.0, 64.0):
            v[f'{mode}|site-between {mu:g}'] = (mode, [('site', 0.0, mu)])
        for r in (1.0, 4.0):
            v[f'{mode}|site-residual {r:g}'] = (mode, [('site~res', r, 0.0)])
    return v


# ----------------------------------------------------------------------------- hyperedge families
def knn_neighbours(Xnum, k=KNN, min_common=5):
    with warnings.catch_warnings():                              # columns blanked by the recipe are all-NaN
        warnings.simplefilter('ignore', RuntimeWarning)
        mu, sd = np.nanmean(Xnum, 0), np.nanstd(Xnum, 0)
    keep = np.isfinite(sd) & (sd > 0)
    Z = (Xnum[:, keep] - mu[keep]) / sd[keep]
    m = (~np.isnan(Z)).astype(float)
    Z0 = np.where(np.isnan(Z), 0.0, Z)
    d2 = (Z0 ** 2) @ m.T + m @ (Z0 ** 2).T - 2 * Z0 @ Z0.T
    cnt = m @ m.T
    d = np.where(cnt >= min_common, d2 / np.maximum(cnt, 1), np.inf)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, 1, kind='stable')[:, :k]


def build_families(X, site, n_num):
    """Incidence / adjacency matrices over one training set (rows of X). No labels are used."""
    n = len(X)
    codes, uniq = pd.factorize(site)
    Bs = np.zeros((n, len(uniq)))
    Bs[np.arange(n), codes] = 1.0
    nb = knn_neighbours(X[:, :n_num])
    Bk = np.eye(n)
    Bk[nb.ravel(), np.repeat(np.arange(n), nb.shape[1])] = 1.0       # column e = row e and its neighbours
    W = np.zeros((n, n))
    W[np.repeat(np.arange(n), nb.shape[1]), nb.ravel()] = 1.0
    W = np.maximum(W, W.T)
    return dict(site=('hyper', Bs), knn=('hyper', Bk), knng=('graph', W))


def coupling(fams, rows, n):
    """Coupling matrix M of one tree, built on its row sample and embedded in (n, n). fams: (kind, mat, mu_w, mu_b)."""
    if not fams:
        return None
    Ms = np.zeros((len(rows), len(rows)))
    for kind, mat, mu_w, mu_b in fams:
        if kind == 'graph':
            W = mat[np.ix_(rows, rows)]
            deg = W.sum(1)
            Ms += mu_w * (np.diag(deg) - W) / max(deg.mean(), 1e-12)
            continue
        B = mat[rows]
        ne = B.sum(0)
        B, ne = B[:, ne > 0], ne[ne > 0]
        A = (B / ne) @ B.T
        dv = B.sum(1)
        if mu_w:
            Ms += mu_w * (np.diag(dv) - A) / dv.mean()
        if mu_b:
            Ms += mu_b * (A - np.outer(dv, dv) / dv.sum()) / dv.mean()
    M = np.zeros((n, n))
    M[np.ix_(rows, rows)] = Ms
    return M


def residual_between(rfams, rows, n):
    """Residual-form control. Between matrix K of each family times mu_r, embedded in (n, n). The caller scales it
    by the Hessian on both sides: the penalty is mu_r/2 * r' K r with r = y - p(F + f) ~ -(g + h f)."""
    Ks = np.zeros((len(rows), len(rows)))
    for kind, mat, mu_r in rfams:
        B = mat[rows]
        ne = B.sum(0)
        B, ne = B[:, ne > 0], ne[ne > 0]
        dv = B.sum(1)
        Ks += mu_r * ((B / ne) @ B.T - np.outer(dv, dv) / dv.sum()) / dv.mean()
    K = np.zeros((n, n))
    K[np.ix_(rows, rows)] = Ks
    return K


# ----------------------------------------------------------------------------- model
class HGEnsemble(pn.PNBoost):
    def __init__(self, fams=(), rounds=200, per_round=1, eta=0.05, depth=3, lam=1.0, min_child=5, subsample=0.8,
                 colsample=0.5, mtry=0, seed=0, rfams=()):
        super().__init__('neutral', depth=depth, eta=eta, n_trees=rounds, lam=lam, min_child=min_child,
                         subsample=subsample, colsample=colsample, seed=seed)
        self.fams, self.per_round, self.mtry, self.rfams = list(fams), per_round, mtry, list(rfams)
        self.M = self.Fref = self.Mr = self.rref = self.Mq = None

    def _mq(self):
        return self.M if self.Mq is None else self.Mq

    def _quad(self, rows, c):
        """v' M v for every (cut, column); v = n_R on the left measured rows, -n_L on the right measured rows."""
        idx = rows[c['o']].T                                    # (q, m) row ids in sorted order
        mk = c['meas'].T.astype(float)
        Ms = self._mq()[idx[:, :, None], idx[:, None, :]] * mk[:, :, None] * mk[:, None, :]
        pre = np.cumsum(2 * np.tril(Ms, -1).sum(2) + np.einsum('qii->qi', Ms), 1).T      # s_L' M s_L
        rs = Ms.sum(2)
        cross = np.cumsum(rs, 1).T                               # s_L' M s_node
        tot = rs.sum(1)[None, :]                                 # s_node' M s_node
        nm, nL = c['nmeas'][None, :], c['nL']
        return np.maximum(nm ** 2 * pre[:-1] - 2 * nm * nL * cross[:-1] + nL ** 2 * tot, 0.0)

    def _best_hg(self, X, ga, h, rows, cols):
        c = self._candidates(X, ga, h, rows, cols)
        lam, GL, HL, GR, HR, nL, nR = self.lam, c['GL'], c['HL'], c['GR'], c['HR'], c['nL'], c['nR']
        den = nR ** 2 * (HL + lam) + nL ** 2 * (HR + lam)
        if self._mq() is not None:
            den = den + self._quad(rows, c)
        with np.errstate(divide='ignore', invalid='ignore'):
            gain = 0.5 * (nR * GL - nL * GR) ** 2 / den
        gain = np.where(c['valid'] & (den > 0), gain, -np.inf)
        k, q = np.unravel_index(np.argmax(gain), gain.shape)
        if not np.isfinite(gain[k, q]) or gain[k, q] <= 1e-12:
            return None
        d = -(nR[k, q] * GL[k, q] - nL[k, 0] * GR[k, q]) / den[k, q]
        return cols[q], 0.5 * (c['xs'][k, q] + c['xs'][k + 1, q]), nR[k, q] * d, -nL[k, 0] * d, gain[k, q]

    def _grow_hg(self, X, g, h, rows, cols, depth, cval):
        if depth >= self.depth or len(rows) < 2 * self.mc:
            return None
        ga = g + h * cval
        if self.M is not None:
            ga = ga + self.M @ (self.Fref + cval)
        if self.Mr is not None:
            ga = ga + self.Mr @ (self.rref + cval)
        s = None
        if self.mtry and self.mtry < len(cols):
            s = self._best_hg(X, ga, h, rows, np.sort(self.rng.choice(cols, self.mtry, replace=False)))
        if s is None:
            s = self._best_hg(X, ga, h, rows, cols)
        if s is None:
            return None
        j, thr, wl, wr, gain = s
        self.gain_used[j] += gain
        x = X[rows, j]
        nan = np.isnan(x)
        L, R, Mi = rows[~nan & (x <= thr)], rows[~nan & (x > thr)], rows[nan]
        cval[L] += wl
        cval[R] += wr
        return ('s', j, thr, wl, wr, self._grow_hg(X, g, h, L, cols, depth + 1, cval),
                self._grow_hg(X, g, h, R, cols, depth + 1, cval), self._grow_hg(X, g, h, Mi, cols, depth + 1, cval))

    def fit(self, X, y, X_val=None, y_val=None, checkpoints=()):
        n, p = X.shape
        self.gain_used = np.zeros(p)
        self.f0 = np.log(y.mean() / (1 - y.mean()))
        F = np.full(n, self.f0)
        Fv = None if X_val is None else np.full(len(X_val), self.f0)
        self.trees, self.curve, self.snap = [], {}, {}
        n_sub, n_col = int(round(self.subsample * n)), max(1, int(round(self.colsample * p)))
        if self.mtry < 0:
            self.mtry = max(1, int(round(np.sqrt(p))))
        oob_sum, oob_cnt = np.zeros(n), np.zeros(n)
        for t in range(1, self.n_trees + 1):
            pr = pn.sigmoid(F)
            g, h = pr - y, np.maximum(pr * (1 - pr), 1e-6)
            step = np.zeros(n)
            stepv = None if Fv is None else np.zeros(len(X_val))
            self.Fref = F
            for _ in range(self.per_round):
                rows = np.sort(self.rng.choice(n, n_sub, replace=False))
                cols = np.sort(self.rng.choice(p, n_col, replace=False))
                self.M = coupling(self.fams, rows, n)
                if self.rfams:
                    self.Mr = h[:, None] * residual_between(self.rfams, rows, n) * h[None, :]
                    self.rref = g / h
                    self.Mq = self.Mr if self.M is None else self.M + self.Mr
                tree = self._grow_hg(X, g, h, rows, cols, 0, np.zeros(n))
                self.trees.append(tree)
                out = self.tree_output(tree, X)
                step += out
                if self.n_trees == 1:
                    oob = np.ones(n, bool)
                    oob[rows] = False
                    oob_sum[oob] += out[oob]
                    oob_cnt[oob] += 1
                if Fv is not None:
                    stepv += self.tree_output(tree, X_val)
            F = F + self.eta * step / self.per_round
            if Fv is not None:
                Fv = Fv + self.eta * stepv / self.per_round
                if t in checkpoints:
                    self.curve[t] = pn.auroc(y_val, Fv)
                    self.snap[t] = Fv.copy()
        self.F, self.Fv = F, Fv
        self.train_auc = pn.auroc(y, F)
        ok = oob_cnt > 0
        self.oob_auc = pn.auroc(y[ok], oob_sum[ok] / oob_cnt[ok]) if self.n_trees == 1 and ok.sum() > 10 else np.nan
        return self


# ----------------------------------------------------------------------------- self-test
def selftest():
    rng = np.random.RandomState(0)
    n, p = 60, 4
    X = rng.randn(n, p)
    X[rng.rand(n, p) < .2] = np.nan
    y = (rng.rand(n) < .5).astype(float)
    Bs = np.eye(5)[rng.randint(0, 5, n)]
    Bo = (rng.rand(n, 12) < .2).astype(float)
    Bo[np.arange(n), rng.randint(0, 12, n)] = 1.0
    rows, cols = np.arange(n), np.arange(p)
    # 1. quadratic form of every cut equals v' M v computed directly (partition + overlapping family, with missing)
    fams = [('hyper', Bs, .3, 1.7), ('hyper', Bo, .9, .2)]
    m = HGEnsemble(fams, min_child=1)
    m.M = coupling(fams, rows, n)
    c = m._candidates(X, rng.randn(n), rng.rand(n) + .1, rows, cols)
    Q = m._quad(rows, c)
    worst = 0.0
    for q in range(p):
        o = c['o'][:, q][c['meas'][:, q]]
        for k in range(len(o) - 1):
            v = np.zeros(n)
            v[o[:k + 1]], v[o[k + 1:]] = len(o) - k - 1, -(k + 1)
            worst = max(worst, abs(v @ m.M @ v - Q[k, q]) / max(1.0, abs(Q[k, q])))
    print(f'selftest 1, v\'Mv of every cut vs direct, max rel diff {worst:.1e}; '
          f'M 1 = 0: {np.abs(m.M @ np.ones(n)).max():.1e}')
    # 2. partition family at a full node: between = S, within = n_L n_R n - S
    Xf = rng.randn(n, 3)
    c2 = m._candidates(Xf, rng.randn(n), np.ones(n), rows, np.arange(3))
    ref = pn.PNBoost('pn', mu=1.0, min_child=1)
    ref.E = Bs
    S = ref._penalty(rows, c2)
    m.M = coupling([('hyper', Bs, 0.0, 1.0)], rows, n)
    Qb = m._quad(rows, c2)
    m.M = coupling([('hyper', Bs, 1.0, 0.0)], rows, n)
    Qw = m._quad(rows, c2)
    nL, nR = c2['nL'], c2['nR']
    print(f'selftest 2, between vs S max diff {np.abs(Qb - S).max():.1e}; within vs n_L n_R n - S max diff '
          f'{np.abs(Qw - (nL * nR * n - S)).max():.1e}')
    # 3. Gini link and the closed-form discount (constant h, lam = 0, full node)
    p0 = y.mean()
    h0 = p0 * (1 - p0)
    g, h = p0 - y, np.full(n, h0)
    mb, mw = 0.7, 0.4
    m3 = HGEnsemble([('hyper', Bs, mw, mb)], lam=0.0, min_child=5)
    m3.M = coupling(m3.fams, rows, n)
    c3 = m3._candidates(Xf, g, h, rows, np.arange(3))
    nL, nR = c3['nL'], c3['nR']
    num = (nR * c3['GL'] - nL * c3['GR']) ** 2
    gain0 = 0.5 * num / (nR ** 2 * c3['HL'] + nL ** 2 * c3['HR'])
    gain = 0.5 * num / (nR ** 2 * c3['HL'] + nL ** 2 * c3['HR'] + m3._quad(rows, c3))
    ref.E = Bs
    phi2 = ref._penalty(rows, c3) / (nL * nR * n)
    closed = gain0 * h0 / (h0 + mb * phi2 + mw * (1 - phi2))
    gini = np.zeros_like(gain0)
    for q in range(3):
        ys = y[c3['o'][:, q]]
        for k in range(n - 1):
            a, b = ys[:k + 1].mean(), ys[k + 1:].mean()
            gini[k, q] = 2 * p0 * (1 - p0) - (k + 1) / n * 2 * a * (1 - a) - (n - k - 1) / n * 2 * b * (1 - b)
    ok = c3['valid']
    print(f'selftest 3, Gain_0 vs n*Gini decrease/(4h) max diff {np.abs(gain0 - n * gini / (4 * h0))[ok].max():.1e}; '
          f'coupled gain vs closed-form discount max diff {np.abs(gain - closed)[ok].max():.1e}; '
          f'phi2 range {phi2[ok].min():.3f}-{phi2[ok].max():.3f}')
    # 4. the chosen split minimises the coupled node objective and the drop equals the gain
    F = rng.randn(n) * .5
    pr = pn.sigmoid(F)
    g, h = pr - y, pr * (1 - pr)
    m4 = HGEnsemble(fams, lam=1.0, min_child=3)
    m4.M = coupling(fams, rows, n)
    j, thr, wl, wr, gain = m4._best_hg(X, g + m4.M @ F, h, rows, cols)
    x = X[:, j]
    Lm, Rm = ~np.isnan(x) & (x <= thr), ~np.isnan(x) & (x > thr)

    def obj(a, b):
        f = np.where(Lm, a, np.where(Rm, b, 0.0))
        return ((g * f).sum() + .5 * (h * f ** 2).sum() + .5 * (F + f) @ m4.M @ (F + f) - .5 * F @ m4.M @ F
                + .5 * m4.lam * (a ** 2 + b ** 2))

    nl, nr = Lm.sum(), Rm.sum()
    grid = [obj(nr * dd, -nl * dd) for dd in np.linspace(-3, 3, 6001) * abs(wl / nr)]
    print(f'selftest 4, zero-sum {nl * wl + nr * wr:.1e}; -J(d*) {-obj(wl, wr):.6f} vs gain {gain:.6f}; '
          f'grid min {min(grid):.6f} >= J(d*) {obj(wl, wr):.6f}')
    # 5. forest link: without missing values and with lam = 0 the tree returns centred leaf means of y over h
    p0 = y.mean()
    h0 = p0 * (1 - p0)
    m5 = HGEnsemble([], rounds=1, eta=1.0, depth=6, lam=0.0, min_child=3, subsample=1.0, colsample=1.0)
    m5.gain_used = np.zeros(3)
    tree = m5._grow_hg(Xf, p0 - y, np.full(n, h0), rows, np.arange(3), 0, np.zeros(n))
    out = m5.tree_output(tree, Xf)
    leaf = pd.Series(y).groupby(np.round(out, 9)).transform('mean').to_numpy()
    print(f'selftest 5, tree output vs (leaf mean - mean)/h, max diff {np.abs(out - (leaf - p0) / h0).max():.1e}; '
          f'{len(np.unique(np.round(out, 9)))} leaves')
    # 6. with no hyperedge family the boosting mode reproduces run_pn_boost 'neutral' on the real inputs
    df, yy = pn.load()
    tr, va, _ = pn.random_split(len(yy), 0)
    Xr, _ = pn.features(pn.harmonise(df, pn.detect_cells(df, yy, tr)), 'leakfree')
    hp = dict(pn.HP, n_trees=30)
    a = pn.PNBoost('neutral', seed=0, **hp).fit(Xr[tr], yy[tr].astype(float), None, Xr[va], yy[va], checkpoints=(30,))
    b = HGEnsemble([], seed=0, **dict(MODES['boost'], rounds=30)).fit(Xr[tr], yy[tr].astype(float), Xr[va], yy[va],
                                                                      checkpoints=(30,))
    print(f'selftest 6, HG without hyperedges vs PNBoost neutral, max abs score diff '
          f'{np.abs(a.snap[30] - b.snap[30]).max():.1e}; val AUROC {b.curve[30]:.4f}')


# ----------------------------------------------------------------------------- experiment
_CACHE = {}


def data():
    if not _CACHE:
        df, y = pn.load()
        _CACHE.update(df=df, y=y, site=pn.clean_cat(df['SITE_ID']).astype(str).to_numpy(), n_num=len(pn.num_cols(df)))
    return _CACHE


def site_folds(site, seed):
    names = np.array(sorted(set(site)))
    perm = np.random.RandomState(1000 + seed).permutation(len(names))
    return [set(names[perm[f::N_FOLDS]]) for f in range(N_FOLDS)]


def site_share(s, site):
    tot = ((s - s.mean()) ** 2).sum()
    return sum((site == v).sum() * (s[site == v].mean() - s.mean()) ** 2 for v in np.unique(site)) / tot


def run_job(job):
    protocol, seed, fold, name = job
    d = data()
    df, y, site = d['df'], d['y'], d['site']
    tr, va, _ = pn.random_split(len(y), seed)
    if protocol == 'newsite':
        held = site_folds(site, seed)[fold]
        tr, va = tr[~np.isin(site[tr], list(held))], va[np.isin(site[va], list(held))]
    cells = pn.detect_cells(df, y, tr)
    X, names = pn.features(pn.harmonise(df, cells), 'leakfree')
    ytr = y[tr].astype(float)
    mode, spec = variants()[name]
    if any(f == 'nosite' for f, _, _ in spec):
        X = X[:, [i for i, nm in enumerate(names) if not nm.startswith('SITE_ID=')]]
        spec = [s for s in spec if s[0] != 'nosite']
    t0 = time.time()
    if mode == 'xgb':
        m = pn.PNBoost('xgb', seed=seed, **dict(pn.HP, n_trees=200)).fit(X[tr], ytr, None, X[va], y[va],
                                                                         checkpoints=(200,))
        s, ftr, oob = m.snap[200], None, np.nan
    else:
        fam = build_families(X[tr], site[tr], d['n_num']) if spec else {}
        h_bar = ytr.mean() * (1 - ytr.mean())                   # residual control: r = (gamma - 1), mu_r = r / h
        rf = [(*fam[f[:-4]], r / h_bar) for f, r, _ in spec if f.endswith('~res')]
        pf = [(*fam[f], mw, mb) for f, mw, mb in spec if not f.endswith('~res')]
        m = HGEnsemble(pf, seed=seed, rfams=rf, **MODES[mode]).fit(X[tr], ytr, X[va], y[va])
        s, ftr, oob = m.Fv, m.F, m.oob_auc
    two = len(np.unique(y[va])) == 2
    row = dict(protocol=protocol, seed=seed, fold=fold, variant=name, mode=mode, n_tr=len(tr), n_va=len(va),
               n_pos=int(y[va].sum()), n_cells=len(cells), n_feat=X.shape[1],
               val_auc=pn.auroc(y[va], s) if two else np.nan,
               within_site_auc=pn.within_site_auroc(y[va], s, site[va]),
               val_site_share=site_share(s, site[va]),
               train_site_share=np.nan if ftr is None else site_share(ftr, site[tr]),
               train_auc=m.train_auc, oob_auc=oob, sec=time.time() - t0)
    return row, (job, va, s)


def summary(tag=''):
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    rows = pd.read_csv(os.path.join(OUT, f'hg_val{tag}.csv'))
    preds = pd.read_pickle(os.path.join(OUT, f'hg_val_preds{tag}.pkl'))
    d = data()
    y, site = d['y'], d['site']
    order = list(variants())
    std = rows[rows.protocol == 'std']
    print(f'inputs: leak-free, cells per seed {std.groupby("seed").n_cells.first().to_dict()}, '
          f'{int(std.n_feat.iloc[0])} columns')
    va0 = pn.random_split(len(y), 0)[1]
    print(f'site share of the label itself on the validation rows of seed 0: {site_share(y[va0].astype(float), site[va0]):.3f}')
    out = []
    if len(std):
        s = std.groupby('variant').agg(val=('val_auc', 'mean'), sd=('val_auc', 'std'),
                                       within_site=('within_site_auc', 'mean'), val_site_share=('val_site_share', 'mean'),
                                       train_site_share=('train_site_share', 'mean'), train=('train_auc', 'mean'),
                                       oob=('oob_auc', 'mean'), sec=('sec', 'mean'))
        w = std.pivot(index='seed', columns='variant', values='val_auc')
        base = {v: (f'{variants()[v][0]}|none' if v != 'xgb' else 'xgb') for v in w.columns}
        s['d_vs_none'] = [(w[v] - w[base[v]]).mean() for v in s.index]
        s['seeds_up'] = [int(((w[v] - w[base[v]]) > 0).sum()) for v in s.index]
        s = s.reindex([v for v in order if v in s.index])
        print('\n[std] official split, val AUROC mean over seeds 0-4 (d_vs_none: paired difference to the same mode '
              'without hyperedges)')
        print(s.round(3).to_string())
        out.append(s.assign(protocol='std'))
    new = rows[rows.protocol == 'newsite']
    if len(new):
        rec = []
        for (seed, name), g in new.groupby(['seed', 'variant']):
            ok = g[(g.n_pos >= 3) & (g.n_va - g.n_pos >= 3)]
            va = np.concatenate([preds[('newsite', seed, f, name)][0] for f in g.fold])
            sc = np.concatenate([preds[('newsite', seed, f, name)][1] for f in g.fold])
            rec.append(dict(seed=seed, variant=name, fold_mean=np.average(ok.val_auc, weights=ok.n_va),
                            pooled=pn.auroc(y[va], sc), folds_used=len(ok), n_va=len(va),
                            val_site_share=site_share(sc, site[va])))
        rec = pd.DataFrame(rec)
        s = rec.groupby('variant').agg(fold_mean=('fold_mean', 'mean'), sd=('fold_mean', 'std'),
                                       pooled=('pooled', 'mean'), pooled_sd=('pooled', 'std'),
                                       val_site_share=('val_site_share', 'mean'), folds_used=('folds_used', 'mean'))
        w = rec.pivot(index='seed', columns='variant', values='fold_mean')
        wp = rec.pivot(index='seed', columns='variant', values='pooled')
        base = {v: (f'{variants()[v][0]}|none' if v != 'xgb' else 'xgb') for v in w.columns}
        s['d_vs_none'] = [(w[v] - w[base[v]]).mean() for v in s.index]
        s['seeds_up'] = [int(((w[v] - w[base[v]]) > 0).sum()) for v in s.index]
        s['d_pooled'] = [(wp[v] - wp[base[v]]).mean() for v in s.index]
        s = s.reindex([v for v in order if v in s.index])
        print('\n[newsite] held-out site groups, val AUROC (fold_mean: size-weighted mean over the 5 site groups; '
              'pooled: all held-out validation rows of a seed together)')
        print(s.round(3).to_string())
        out.append(s.assign(protocol='newsite'))
    pd.concat(out).to_csv(os.path.join(OUT, f'hg_summary{tag}.csv'))


def extra():
    """From the saved validation scores of the first run: bootstrap intervals of paired AUROC differences
    (2,000 resamples of the validation rows, per seed) and AUROC over same-site / different-site ASD-TC pairs."""
    d = data()
    y, site = d['y'], d['site']
    P = pd.read_pickle(os.path.join(OUT, 'hg_val_preds.pkl'))
    rng = np.random.RandomState(0)

    def pair_auc(yv, s, sv, same):
        pos, neg = np.flatnonzero(yv == 1), np.flatnonzero(yv == 0)
        D = s[pos][:, None] - s[neg][None, :]
        W = (sv[pos][:, None] == sv[neg][None, :]) == same
        return ((D > 0) * W + 0.5 * (D == 0) * W).sum() / W.sum(), int(W.sum())

    def boot(yv, a, b, n=2000):
        out = []
        for _ in range(n):
            i = rng.randint(0, len(yv), len(yv))
            if yv[i].min() == yv[i].max():
                continue
            out.append(pn.auroc(yv[i], a[i]) - pn.auroc(yv[i], b[i]))
        return np.percentile(out, [2.5, 97.5])

    vas = [pn.random_split(len(y), s)[1] for s in range(5)]
    print('label site share on the validation rows per seed:',
          [round(float(site_share(y[v].astype(float), site[v])), 3) for v in vas])
    pairs = [('forest|site-between 1', 'forest|none'), ('forest|site-between 4', 'forest|none'),
             ('boost|site-between 4', 'boost|none'), ('merge|site-between 1', 'merge|none'),
             ('forest|knn-within 1', 'forest|none'), ('boost|site-within 0.25', 'boost|none')]
    print('\n[std] per-seed val AUROC difference with bootstrap 95% interval over validation rows')
    for a, b in pairs:
        line = []
        for seed in range(5):
            va, sa = P[('std', seed, -1, a)]
            sb = P[('std', seed, -1, b)][1]
            lo, hi = boot(y[va], sa, sb)
            line.append(f'{pn.auroc(y[va], sa) - pn.auroc(y[va], sb):+.3f} [{lo:+.3f},{hi:+.3f}]')
        print(f'{a:28s} - {b:12s}: ' + '  '.join(line))
    print('\n[std] per-seed val AUROC')
    for v in ['xgb', 'boost|none', 'forest|none', 'merge|none', 'boost|site-between 4', 'forest|site-between 1',
              'forest|site-between 4', 'merge|site-between 1']:
        print(f'{v:28s}', ' '.join(f"{pn.auroc(y[P[('std', s, -1, v)][0]], P[('std', s, -1, v)][1]):.3f}"
                                    for s in range(5)))
    print('\n[std] AUROC over ASD-TC pairs from the same site / from different sites, mean over seeds')
    for v in ['boost|none', 'boost|site-between 1', 'boost|site-between 4', 'forest|none', 'forest|site-between 1',
              'forest|site-between 4', 'merge|none', 'merge|site-between 1', 'boost|site-within 0.25',
              'forest|knn-within 1']:
        w, b = [], []
        for seed in range(5):
            va, s = P[('std', seed, -1, v)]
            aw, nw = pair_auc(y[va], s, site[va], True)
            ab, nb = pair_auc(y[va], s, site[va], False)
            w.append(aw)
            b.append(ab)
            if seed == 0:
                cnt = (nw, nb)
        print(f'{v:28s} same-site {np.mean(w):.3f}  different-site {np.mean(b):.3f}  pairs at seed 0 {cnt}')
    print('\n[newsite] per-seed pooled val AUROC difference with bootstrap 95% interval')
    for a, b in pairs[:4]:
        line = []
        for seed in range(5):
            va = np.concatenate([P[('newsite', seed, f, a)][0] for f in range(N_FOLDS)])
            sa = np.concatenate([P[('newsite', seed, f, a)][1] for f in range(N_FOLDS)])
            sb = np.concatenate([P[('newsite', seed, f, b)][1] for f in range(N_FOLDS)])
            lo, hi = boot(y[va], sa, sb)
            line.append(f'{pn.auroc(y[va], sa) - pn.auroc(y[va], sb):+.3f} [{lo:+.3f},{hi:+.3f}]')
        print(f'{a:28s} - {b:12s}: ' + '  '.join(line))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--extra', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--protocols', default='std,newsite')
    ap.add_argument('--only', default='', help='comma-separated substrings of variant names')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if a.summary:
        summary(a.tag)
        return
    if a.extra:
        extra()
        return
    os.makedirs(OUT, exist_ok=True)
    names = [v for v in variants() if not a.only or any(k in v for k in a.only.split(','))]
    jobs = []
    for prot in a.protocols.split(','):
        for seed in map(int, a.seeds.split(',')):
            for fold in (range(N_FOLDS) if prot == 'newsite' else [-1]):
                jobs += [(prot, seed, fold, v) for v in names]
    jobs.sort(key=lambda j: -(('forest' in j[3]) + ('knn' in j[3])))          # long fits first
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(run_job, jobs, chunksize=1)
    pd.DataFrame([r[0] for r in res]).to_csv(os.path.join(OUT, f'hg_val{a.tag}.csv'), index=False)
    pd.to_pickle({r[1][0]: (r[1][1], r[1][2]) for r in res}, os.path.join(OUT, f'hg_val_preds{a.tag}.pkl'))
    print(f'{len(jobs)} fits in {time.time() - t0:.0f} s; modes {MODES}; knn k = {KNN}')
    summary(a.tag)


if __name__ == '__main__':
    main()
