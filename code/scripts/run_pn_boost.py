"""Process-neutral boosting (working name). Derived and implemented by Claude on 2026-12-05. Validation only.

Second-order (Newton) gradient boosting on the logistic loss, with three changes inside each tree:
  1. stay      a row whose split feature is missing goes to neither child; its increment at that split is 0
               and it continues in a third branch (M) that can be split on other features.
  2. zero-sum  the two child increments average zero over the measured rows: n_L*w_L + n_R*w_R = 0.
  3. process   penalty (mu/2) * sum_e (sum_{i in e} f_i)^2 / n_e over process hyperedges e, counted over the
               measured rows of the node. Hyperedge families (declared in advance, no labels used): site,
               site x FIQ instrument, site x VIQ instrument, site x PIQ instrument. A split may not move the mean
               score of a process group.
Closed form at a node (G, H over measured rows; g is adjusted to g + h*c, c = this tree's value so far):
    D    = n_R^2 (H_L + lam) + n_L^2 (H_R + lam) + mu * S,   S = sum_e (n_eL*n_R - n_eR*n_L)^2 / n_e
    d    = -(n_R G_L - n_L G_R) / D,   w_L = n_R d,   w_R = -n_L d,   Gain = (n_R G_L - n_L G_R)^2 / (2 D)
S equals n_L * n_R * chi2 of the (hyperedge x side) table, summed over the families.

Variants (cumulative): xgb (standard tree, learned default direction for missing values), stay (rule 1, free
increments), neutral (rules 1+2), pn (rules 1+2+3, mu > 0), hard (rule 3 as an exact constraint, mu -> infinity
with free per-row increments: f = d * u, u = side indicator minus its least-squares projection on the process
hyperedge indicators of the node's measured rows; every process group's increment sum is exactly 0 and rule 2
follows). For hard:
    N_k = sum_i u_i g_i,   C_k = sum_i h_i u_i^2,   d = -N_k / (C_k + lam),   Gain = N_k^2 / (2 (C_k + lam)).
A new row gets f = d * (1[x <= thr] - e_row . beta), beta = pinv(E_node) s, e_row its own hyperedge indicators.
Inputs: raw (49 notebook inputs), leakfree (recipe of scripts/leakfree.py, re-implemented here because this
machine has no scikit-learn), process (every value replaced by "measured"; site and the three IQ instruments kept),
notype (raw without the three IQ instrument columns; no label-based blanking), process_notype (process without
the instrument columns).
Official splits random_split(seed 0-4). Fit on the 222 training rows, scores on the 222 validation rows.
Test rows are never predicted or read.

    python scripts/run_pn_boost.py --selftest
    python scripts/run_pn_boost.py --workers 14
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import itertools
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, 'data_option3', 'abide.csv')
OUT = os.path.join(ROOT, 'results', 'pn_boost')

TT = ('FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE')
CAT = ['SITE_ID', 'SEX', 'HANDEDNESS_CATEGORY', 'FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE',
       'EYE_STATUS_AT_SCAN', 'qc_rater_1', 'qc_anat_rater_2', 'qc_func_rater_2', 'qc_anat_rater_3',
       'qc_func_rater_3']
K_LEAK = 2
HP = dict(depth=3, eta=0.05, n_trees=300, lam=1.0, min_child=5, subsample=0.8, colsample=0.5)
CHECKPOINTS = (100, 200, 300)
MAIN_T = 200


# ----------------------------------------------------------------------------- data
def clean_cat(s):
    s = s.astype('string').str.strip()
    return s.mask(s.isin(['-9999', '-9999.0', 'nan', '']))


def load(path=CSV):
    df = pd.read_csv(path).replace(-9999, np.nan)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    return df, y


def num_cols(df):
    return (['AGE_AT_SCAN', 'HANDEDNESS_SCORES', 'FIQ', 'VIQ', 'PIQ', 'AGE_AT_MPRAGE', 'BMI']
            + [c for c in df.columns if c.startswith('WISC_IV_')]
            + [c for c in df.columns if c.startswith(('anat_', 'func_'))])


def random_split(n, seed, train_ratio=0.2, val_ratio=0.2):
    perm = np.random.RandomState(seed).permutation(n)
    n_train, n_val = int(n * train_ratio), int(n * val_ratio)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def auroc(y, s):
    y = np.asarray(y)
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def within_site_auroc(y, s, site, min_per_class=3):
    num = den = 0.0
    for v in np.unique(site):
        m = site == v
        if (y[m] == 1).sum() >= min_per_class and (y[m] == 0).sum() >= min_per_class:
            num += auroc(y[m], s[m]) * m.sum()
            den += m.sum()
    return num / den if den else np.nan


# ----------------------------------------------------------------------------- leak-free recipe (as scripts/leakfree.py)
def process_state(df, col):
    if col in TT:
        return clean_cat(df[col]).str.lower().fillna('MISSING').astype(str).to_numpy()
    s = df[col]
    miss = s.isna() if pd.api.types.is_numeric_dtype(s) else clean_cat(s).isna()
    return np.where(miss.to_numpy(), 'MISSING', 'OBSERVED')


def detect_cells(df, y, rows, k=K_LEAK):
    site = clean_cat(df['SITE_ID']).astype(str).to_numpy()
    cells = []
    for col in num_cols(df) + CAT:
        if col == 'SITE_ID':
            continue
        d = pd.DataFrame({'st': process_state(df, col)[rows], 'site': site[rows], 'y': y[rows]})
        for s, g in d.groupby('site'):
            n_by = g.y.value_counts()
            for state, gg in g.groupby('st'):
                c = gg.y.value_counts()
                if any(c.get(a, 0) >= k and c.get(b, 0) == 0 and n_by.get(b, 0) >= k for a, b in ((1, 0), (0, 1))):
                    cells.append((s, col, state))
    return cells


def harmonise(df, cells):
    out = df.copy()
    site = clean_cat(df['SITE_ID']).astype(str)
    for s, col, _ in cells:
        out.loc[site == s, col] = np.nan
    return out


# ----------------------------------------------------------------------------- features and hyperedges
def features(df, mode):
    cols, names = [], []
    for c in num_cols(df):
        x = pd.to_numeric(df[c], errors='coerce').to_numpy(dtype=float)
        if mode.startswith('process'):
            x = np.where(np.isnan(x), np.nan, 1.0)
        cols.append(x)
        names.append(c)
    for c in CAT:
        if mode in ('leakfree', 'notype', 'process_notype') and c in TT:
            continue
        s = clean_cat(df[c]).str.lower()
        miss = s.isna().to_numpy()
        if mode.startswith('process') and c not in TT and c != 'SITE_ID':
            cols.append(np.where(miss, np.nan, 1.0))
            names.append(c)
            continue
        for v in sorted(s.dropna().unique()):
            x = (s == v).fillna(False).to_numpy(dtype=float)
            x[miss] = np.nan
            cols.append(x)
            names.append(f'{c}={v}')
    return np.column_stack(cols), names


def edge_onehot(df, families='all'):
    """One-hot (n, E) over the process hyperedge families; every row has exactly one edge per family.
    families='all': site + site x each IQ instrument; 'site': site only."""
    site = clean_cat(df['SITE_ID']).str.lower().fillna('na').astype(str).to_numpy()
    fams = [site] + ([] if families == 'site' else [np.array([f'{a}|{b}' for a, b in zip(
        site, clean_cat(df[t]).str.lower().fillna('na').astype(str).to_numpy())]) for t in TT])
    blocks = []
    for f in fams:
        codes, uniq = pd.factorize(f)
        oh = np.zeros((len(f), len(uniq)))
        oh[np.arange(len(f)), codes] = 1.0
        blocks.append(oh)
    return np.hstack(blocks), len(fams)


def block_of(name):
    base = name.split('=')[0]
    if base in ('FIQ', 'VIQ', 'PIQ'):
        return 'IQ score'
    if base in TT:
        return 'IQ instrument'
    if base.startswith('WISC_IV_'):
        return 'WISC-IV'
    if base.startswith('func_'):
        return 'motion/func QC'
    if base.startswith('anat_'):
        return 'anat QC'
    if base == 'SITE_ID':
        return 'site'
    if base.startswith('qc_'):
        return 'QC rater'
    return 'basic'


# ----------------------------------------------------------------------------- model
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class PNBoost:
    def __init__(self, variant, mu=0.0, depth=3, eta=0.05, n_trees=300, lam=1.0, min_child=5, subsample=0.8,
                 colsample=0.5, seed=0):
        assert variant in ('xgb', 'stay', 'neutral', 'pn', 'hard')
        self.variant, self.mu = variant, (mu if variant == 'pn' else 0.0)
        self.depth, self.eta, self.n_trees, self.lam = depth, eta, n_trees, lam
        self.mc, self.subsample, self.colsample = min_child, subsample, colsample
        self.rng = np.random.RandomState(seed)

    # ---- split search at one node, all candidate columns at once
    def _candidates(self, X, ga, h, rows, cols):
        Xn = X[np.ix_(rows, cols)]
        o = np.argsort(Xn, axis=0, kind='stable')            # NaN last
        xs = np.take_along_axis(Xn, o, 0)
        meas = ~np.isnan(xs)
        gs = np.where(meas, ga[rows][o], 0.0)
        hs = np.where(meas, h[rows][o], 0.0)
        cg, ch = np.cumsum(gs, 0), np.cumsum(hs, 0)
        nmeas = meas.sum(0).astype(float)
        m = len(rows)
        nL = np.arange(1, m, dtype=float)[:, None]
        nR = nmeas[None, :] - nL
        with np.errstate(invalid='ignore'):
            valid = (xs[1:] - xs[:-1]) > 0
        valid &= (nL >= self.mc) & (nR >= self.mc)
        GL, HL = cg[:-1], ch[:-1]
        GR, HR = cg[-1] - GL, ch[-1] - HL
        return dict(o=o, xs=xs, meas=meas, nmeas=nmeas, nL=nL, nR=nR, valid=valid, GL=GL, HL=HL, GR=GR, HR=HR,
                    Gm=cg[-1], Hm=ch[-1])

    def _penalty(self, rows, c):
        """S = sum_e (n_eL n_R - n_eR n_L)^2 / n_e for every (cut, column)."""
        oh = self.E[rows][c['o']] * c['meas'][..., None]       # (m, q, E)
        cum = np.cumsum(oh, 0)
        ne = cum[-1]                                           # (q, E)
        D = cum[:-1] * c['nmeas'][None, :, None] - ne[None] * c['nL'][..., None]
        return np.divide(D ** 2, ne[None], out=np.zeros_like(D), where=ne[None] > 0).sum(-1)

    def _best_inc(self, X, ga, h, rows, cols):
        c = self._candidates(X, ga, h, rows, cols)
        lam, GL, HL, GR, HR, nL, nR = self.lam, c['GL'], c['HL'], c['GR'], c['HR'], c['nL'], c['nR']
        if self.variant == 'stay':
            gain = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam))
        else:
            den = nR ** 2 * (HL + lam) + nL ** 2 * (HR + lam)
            if self.mu > 0:
                den = den + self.mu * self._penalty(rows, c)
            gain = 0.5 * (nR * GL - nL * GR) ** 2 / den
        gain = np.where(c['valid'], gain, -np.inf)
        k, q = np.unravel_index(np.argmax(gain), gain.shape)
        if not np.isfinite(gain[k, q]) or gain[k, q] <= 1e-12:
            return None
        if self.variant == 'stay':
            wl, wr = -GL[k, q] / (HL[k, q] + lam), -GR[k, q] / (HR[k, q] + lam)
        else:
            d = -(nR[k, q] * GL[k, q] - nL[k, 0] * GR[k, q]) / den[k, q]
            wl, wr = nR[k, q] * d, -nL[k, 0] * d
        thr = 0.5 * (c['xs'][k, q] + c['xs'][k + 1, q])
        return cols[q], thr, wl, wr, gain[k, q]

    def _best_hard(self, X, ga, h, rows, cols):
        """Exact constraint: increments have zero sum inside every process hyperedge (measured rows of the node)."""
        best, cache, lam = None, {}, self.lam
        for j in cols:
            x = X[rows, j]
            meas = ~np.isnan(x)
            nm = int(meas.sum())
            if nm < 2 * self.mc:
                continue
            idx = np.flatnonzero(meas)
            o = idx[np.argsort(x[idx], kind='stable')]
            xs = x[o]
            cut = np.flatnonzero(np.diff(xs) > 0)
            cut = cut[(cut + 1 >= self.mc) & (nm - cut - 1 >= self.mc)]
            if not len(cut):
                continue
            key = meas.tobytes()
            if key not in cache:
                Em = self.E[rows[idx]]
                present = np.flatnonzero(Em.sum(0) > 0)
                U, s, Vt = np.linalg.svd(Em[:, present], full_matrices=False)
                keep = s > 1e-9 * s[0]
                pos = np.full(len(rows), -1)
                pos[idx] = np.arange(nm)
                cache[key] = (U[:, keep], Vt[keep].T / s[keep], present, pos)
            U, VS, present, pos = cache[key]
            Q = U[pos[o]]                                      # orthonormal basis, rows in sorted order
            gs, hs = ga[rows[o]], h[rows[o]]
            N = np.cumsum(gs - Q @ (Q.T @ gs))[cut]
            Z = np.cumsum(Q, 0)[cut]
            W = Q.T @ (hs[:, None] * Q)
            C = (np.einsum('kr,rs,ks->k', Z, W, Z) - 2 * (np.cumsum(hs[:, None] * Q, 0)[cut] * Z).sum(1)
                 + np.cumsum(hs)[cut])
            gain = 0.5 * N ** 2 / (np.maximum(C, 0.0) + lam)
            k = int(np.argmax(gain))
            if best is None or gain[k] > best[-1]:
                s_node = np.zeros(nm)
                s_node[pos[o[:cut[k] + 1]]] = 1.0
                beta = np.zeros(self.E.shape[1])
                beta[present] = VS @ (U.T @ s_node)
                best = (j, 0.5 * (xs[cut[k]] + xs[cut[k] + 1]), -N[k] / (max(C[k], 0.0) + lam), beta, gain[k])
        if best is None or best[-1] <= 1e-12:
            return None
        return best

    def _best_xgb(self, X, g, h, rows, cols):
        c = self._candidates(X, g, h, rows, cols)
        lam, GL, HL, GR, HR, nL, nR = self.lam, c['GL'], c['HL'], c['GR'], c['HR'], c['nL'], c['nR']
        G, H, m = g[rows].sum(), h[rows].sum(), len(rows)
        Gm, Hm = G - c['Gm'], H - c['Hm']                      # missing rows of each column
        nm = m - c['nmeas']
        parent = G ** 2 / (H + lam)
        gl = 0.5 * ((GL + Gm) ** 2 / (HL + Hm + lam) + GR ** 2 / (HR + lam) - parent)
        gr = 0.5 * (GL ** 2 / (HL + lam) + (GR + Gm) ** 2 / (HR + Hm + lam) - parent)
        ok = c['valid']
        gl = np.where(ok, gl, -np.inf)
        gr = np.where(ok, gr, -np.inf)
        pure = 0.5 * (c['Gm'] ** 2 / (c['Hm'] + lam) + Gm ** 2 / (Hm + lam) - parent)
        pure = np.where((c['nmeas'] >= self.mc) & (nm >= self.mc), pure, -np.inf)
        best = max((gl.max(), 'L'), (gr.max(), 'R'), (pure.max(), 'P'), key=lambda t: t[0])
        if not np.isfinite(best[0]) or best[0] <= 1e-12:
            return None
        if best[1] == 'P':
            q = int(np.argmax(pure))
            return cols[q], np.inf, False, best[0]
        arr = gl if best[1] == 'L' else gr
        k, q = np.unravel_index(np.argmax(arr), arr.shape)
        return cols[q], 0.5 * (c['xs'][k, q] + c['xs'][k + 1, q]), best[1] == 'L', best[0]

    # ---- tree growth
    def _grow_xgb(self, X, g, h, rows, cols, depth):
        if depth < self.depth and len(rows) >= 2 * self.mc:
            s = self._best_xgb(X, g, h, rows, cols)
            if s is not None:
                j, thr, miss_left, gain = s
                self.gain_used[j] += gain
                x = X[rows, j]
                nan = np.isnan(x)
                left = np.where(nan, miss_left, x <= thr)
                return ('s', j, thr, miss_left, self._grow_xgb(X, g, h, rows[left], cols, depth + 1),
                        self._grow_xgb(X, g, h, rows[~left], cols, depth + 1))
        return ('l', -g[rows].sum() / (h[rows].sum() + self.lam))

    def _grow_hard(self, X, g, h, rows, cols, depth, cval):
        if depth >= self.depth or len(rows) < 2 * self.mc:
            return None
        s = self._best_hard(X, g + h * cval, h, rows, cols)
        if s is None:
            return None
        j, thr, d, beta, gain = s
        self.gain_used[j] += gain
        x = X[rows, j]
        nan = np.isnan(x)
        mr = rows[~nan]
        cval[mr] += d * ((x[~nan] <= thr) - self.E[mr] @ beta)
        L, R, M = rows[~nan & (x <= thr)], rows[~nan & (x > thr)], rows[nan]
        return ('h', j, thr, d, beta, self._grow_hard(X, g, h, L, cols, depth + 1, cval),
                self._grow_hard(X, g, h, R, cols, depth + 1, cval), self._grow_hard(X, g, h, M, cols, depth + 1, cval))

    def _grow_inc(self, X, g, h, rows, cols, depth, cval):
        if depth >= self.depth or len(rows) < 2 * self.mc:
            return None
        ga = g + h * cval
        s = self._best_inc(X, ga, h, rows, cols)
        if s is None:
            return None
        j, thr, wl, wr, gain = s
        self.gain_used[j] += gain
        x = X[rows, j]
        nan = np.isnan(x)
        L, R, M = rows[~nan & (x <= thr)], rows[~nan & (x > thr)], rows[nan]
        cval[L] += wl
        cval[R] += wr
        return ('s', j, thr, wl, wr, self._grow_inc(X, g, h, L, cols, depth + 1, cval),
                self._grow_inc(X, g, h, R, cols, depth + 1, cval), self._grow_inc(X, g, h, M, cols, depth + 1, cval))

    def _pred(self, node, X, rows, out, E=None):
        if node is None or len(rows) == 0:
            return
        if node[0] == 'l':
            out[rows] += node[1]
            return
        x = X[rows, node[1]]
        nan = np.isnan(x)
        if node[0] == 'h':
            mr = rows[~nan]
            out[mr] += node[3] * ((x[~nan] <= node[2]) - E[mr] @ node[4])
            L, R, M = rows[~nan & (x <= node[2])], rows[~nan & (x > node[2])], rows[nan]
            self._pred(node[5], X, L, out, E)
            self._pred(node[6], X, R, out, E)
            self._pred(node[7], X, M, out, E)
            return
        if self.variant == 'xgb':
            left = np.where(nan, node[3], x <= node[2])
            self._pred(node[4], X, rows[left], out)
            self._pred(node[5], X, rows[~left], out)
            return
        L, R, M = rows[~nan & (x <= node[2])], rows[~nan & (x > node[2])], rows[nan]
        out[L] += node[3]
        out[R] += node[4]
        self._pred(node[5], X, L, out)
        self._pred(node[6], X, R, out)
        self._pred(node[7], X, M, out)

    def tree_output(self, tree, X, E=None):
        out = np.zeros(len(X))
        self._pred(tree, X, np.arange(len(X)), out, E)
        return out

    def fit(self, X, y, E, X_val=None, y_val=None, checkpoints=CHECKPOINTS, E_val=None):
        n, p = X.shape
        self.E = E
        self.gain_used = np.zeros(p)
        self.f0 = np.log(y.mean() / (1 - y.mean()))
        F = np.full(n, self.f0)
        Fv = None if X_val is None else np.full(len(X_val), self.f0)
        self.trees, self.curve, self.snap = [], {}, {}
        n_sub, n_col = int(round(self.subsample * n)), max(1, int(round(self.colsample * p)))
        for t in range(1, self.n_trees + 1):
            pr = sigmoid(F)
            g, h = pr - y, np.maximum(pr * (1 - pr), 1e-6)
            rows = np.sort(self.rng.choice(n, n_sub, replace=False))
            cols = np.sort(self.rng.choice(p, n_col, replace=False))
            if self.variant == 'xgb':
                tree = self._grow_xgb(X, g, h, rows, cols, 0)
            elif self.variant == 'hard':
                tree = self._grow_hard(X, g, h, rows, cols, 0, np.zeros(n))
            else:
                tree = self._grow_inc(X, g, h, rows, cols, 0, np.zeros(n))
            self.trees.append(tree)
            F += self.eta * self.tree_output(tree, X, E)
            if Fv is not None:
                Fv += self.eta * self.tree_output(tree, X_val, E_val)
                if t in checkpoints:
                    self.curve[t] = auroc(y_val, Fv)
                    self.snap[t] = Fv.copy()
        self.train_auc = auroc(y, F)
        return self


# ----------------------------------------------------------------------------- self-test
def selftest():
    rng = np.random.RandomState(0)
    # 1. penalty tensor equals the definition computed one cut at a time
    n, p = 40, 3
    X = rng.randn(n, p)
    X[rng.rand(n, p) < .2] = np.nan
    codes = rng.randint(0, 4, (n, 2))
    E = np.hstack([np.eye(4)[codes[:, 0]], np.eye(4)[codes[:, 1]]])
    m = PNBoost('pn', mu=2.0, min_child=1)
    m.E = E
    rows, cols = np.arange(n), np.arange(p)
    c = m._candidates(X, rng.randn(n), rng.rand(n) + .1, rows, cols)
    S = m._penalty(rows, c)
    worst = 0.0
    for q in range(p):
        o = c['o'][:, q][c['meas'][:, q]]
        for k in range(len(o) - 1):
            L, R = o[:k + 1], o[k + 1:]
            ref = sum((E[L, e].sum() * len(R) - E[R, e].sum() * len(L)) ** 2 / E[o, e].sum()
                      for e in range(E.shape[1]) if E[o, e].sum() > 0)
            worst = max(worst, abs(ref - S[k, q]))
    print(f'selftest 1, penalty vs definition, max abs diff {worst:.2e}')
    # 2. the chosen pn split: d* minimises the penalised node objective and the drop equals the gain
    y = (rng.rand(n) < .5).astype(float)
    g, h = 0.5 - y, np.full(n, .25)
    m = PNBoost('pn', mu=3.0, min_child=3)
    m.E = E
    j, thr, wl, wr, gain = m._best_inc(X, g, h, rows, cols)
    x = X[:, j]
    Lm, Rm = ~np.isnan(x) & (x <= thr), ~np.isnan(x) & (x > thr)

    def obj(a, b):
        f = np.where(Lm, a, np.where(Rm, b, 0.0))
        pen = sum((f[E[:, e] > 0] * (~np.isnan(x[E[:, e] > 0]))).sum() ** 2 / (E[:, e] * ~np.isnan(x)).sum()
                  for e in range(E.shape[1]) if (E[:, e] * ~np.isnan(x)).sum() > 0)
        return (g * f).sum() + .5 * (h * f ** 2).sum() + .5 * m.lam * (a ** 2 + b ** 2) + .5 * m.mu * pen

    nL, nR = Lm.sum(), Rm.sum()
    grid = [obj(nR * dd, -nL * dd) for dd in np.linspace(-1, 1, 4001) * abs(wl / nR) * 3]
    print(f'selftest 2, zero-sum {nL * wl + nR * wr:.1e}; -obj(d*) {-obj(wl, wr):.6f} vs gain {gain:.6f}; '
          f'grid min {min(grid):.6f} >= obj(d*) {obj(wl, wr):.6f}')
    # 3. xgb split search equals brute force on one column
    Xc = X[:, :1]
    m = PNBoost('xgb', min_child=3)
    j, thr, miss_left, gain = m._best_xgb(Xc, g, h, rows, np.array([0]))
    best = -np.inf
    xv = Xc[:, 0]
    vals = np.unique(xv[~np.isnan(xv)])
    G, H = g.sum(), h.sum()
    for t in list((vals[1:] + vals[:-1]) / 2) + [np.inf]:
        for ml in (True, False):
            left = np.where(np.isnan(xv), ml, xv <= t)
            if left.sum() < 3 or (~left).sum() < 3:
                continue
            gg = .5 * (g[left].sum() ** 2 / (h[left].sum() + 1) + g[~left].sum() ** 2 / (h[~left].sum() + 1)
                       - G ** 2 / (H + 1))
            best = max(best, gg)
    print(f'selftest 3, xgb split gain {gain:.6f} vs brute force {best:.6f}')
    # 4. hard: best gain equals a brute-force projection, increments sum to zero inside every hyperedge,
    #    and prediction reproduces the training increments
    hh = rng.rand(n) * .2 + .1
    m = PNBoost('hard', min_child=3)
    m.E = E
    j, thr, dd, beta, gain = m._best_hard(X, g, hh, rows, cols)
    best = -np.inf
    for jj in cols:
        x = X[:, jj]
        meas = ~np.isnan(x)
        vals = np.unique(x[meas])
        Em = E[meas]
        for t in (vals[1:] + vals[:-1]) / 2:
            s = (x[meas] <= t).astype(float)
            if s.sum() < 3 or (1 - s).sum() < 3:
                continue
            u = s - Em @ np.linalg.lstsq(Em, s, rcond=None)[0]
            best = max(best, .5 * (g[meas] @ u) ** 2 / ((hh[meas] * u ** 2).sum() + m.lam))
    x = X[:, j]
    meas = ~np.isnan(x)
    f = np.zeros(n)
    f[meas] = dd * ((x[meas] <= thr) - E[meas] @ beta)
    edge_sums = np.abs(E[meas].T @ f[meas]).max()
    m.trees = [('h', j, thr, dd, beta, None, None, None)]
    rep = np.abs(m.tree_output(m.trees[0], X, E) - f).max()
    print(f'selftest 4, hard gain {gain:.6f} vs brute force {best:.6f}; max |edge sum| {edge_sums:.1e}; '
          f'prediction vs increments {rep:.1e}')


# ----------------------------------------------------------------------------- experiment
_CACHE = {}


def data():
    if not _CACHE:
        df, y = load()
        _CACHE.update(df=df, y=y, E=edge_onehot(df, os.environ.get('PN_FAMILIES', 'all'))[0],
                      site=clean_cat(df['SITE_ID']).astype(str).to_numpy())
    return _CACHE


def run_job(job):
    seed, inp, variant, mu = job
    d = data()
    df, y = d['df'], d['y']
    tr, va, _ = random_split(len(y), seed)
    n_cells = 0
    if inp == 'leakfree':
        cells = detect_cells(df, y, tr)
        n_cells = len(cells)
        X, names = features(harmonise(df, cells), 'leakfree')
    else:
        X, names = features(df, inp)
    t0 = time.time()
    m = PNBoost(variant, mu=mu, seed=seed, **HP).fit(X[tr], y[tr].astype(float), d['E'][tr], X[va], y[va],
                                                     E_val=d['E'][va])
    s = m.snap[MAIN_T]
    used = pd.Series(m.gain_used, index=[block_of(nm) for nm in names]).groupby(level=0).sum()
    row = dict(seed=seed, inputs=inp, variant=variant, mu=mu, n_feat=X.shape[1], n_cells=n_cells,
               val_auc=m.curve[MAIN_T], within_site_auc=within_site_auroc(y[va], s, d['site'][va]),
               train_auc=m.train_auc, sec=time.time() - t0,
               **{f'val_auc_T{t}': v for t, v in m.curve.items()})
    usage = (used / used.sum()).rename('share').reset_index().rename(columns={'index': 'block'})
    usage = usage.assign(seed=seed, inputs=inp, variant=variant, mu=mu)
    return row, usage, (job, va, s)


def analyse(tag=''):
    """Validation AUROC split by sites with and without a leak cell. Leak sites come from the label-based detector
    run on the training rows of each seed; it is used here only to sort sites, never for training."""
    d = data()
    df, y, site = d['df'], d['y'], d['site']
    preds = pd.read_pickle(os.path.join(OUT, f'pn_val_preds{tag}.pkl'))
    leak_sites = {}
    rows = []
    for (seed, inp, variant, mu), (va, s) in preds.items():
        if inp.startswith('process'):
            continue
        if seed not in leak_sites:
            tr = random_split(len(y), seed)[0]
            leak_sites[seed] = sorted({c[0] for c in detect_cells(df, y, tr)})
        inleak = np.isin(site[va], leak_sites[seed])
        rows.append(dict(seed=seed, inputs=inp, variant=variant, mu=mu, n_leak=int(inleak.sum()),
                         leak_sites=auroc(y[va][inleak], s[inleak]), clean_sites=auroc(y[va][~inleak], s[~inleak])))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, f'pn_leaksite{tag}.csv'), index=False)
    print('leak sites per seed:', leak_sites)
    print('\nval AUROC pooled inside the leak sites and inside the other sites, mean (sd) over seeds')
    print(r.groupby(['inputs', 'variant', 'mu'])[['n_leak', 'leak_sites', 'clean_sites']].agg(['mean', 'std'])
          .round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--inputs', default='raw,leakfree,process')
    ap.add_argument('--mus', default='1,4,16,64')
    ap.add_argument('--tag', default='')
    ap.add_argument('--variants', default='')
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if a.analyse:
        analyse(a.tag)
        return
    os.makedirs(OUT, exist_ok=True)
    variants = ([('xgb', 0.0), ('stay', 0.0), ('neutral', 0.0)] + [('pn', float(u)) for u in a.mus.split(',')]
                + [('hard', 0.0)])
    if a.variants:
        variants = [v for v in variants if v[0] in a.variants.split(',')]
    jobs = [(int(s), i, v, u) for s, i, (v, u) in itertools.product(a.seeds.split(','), a.inputs.split(','),
                                                                    variants)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(run_job, jobs, chunksize=1)
    rows = pd.DataFrame([r[0] for r in res])
    usage = pd.concat([r[1] for r in res], ignore_index=True)
    preds = {r[2][0]: (r[2][1], r[2][2]) for r in res}
    rows.to_csv(os.path.join(OUT, f'pn_val{a.tag}.csv'), index=False)
    usage.to_csv(os.path.join(OUT, f'pn_usage{a.tag}.csv'), index=False)
    pd.to_pickle(preds, os.path.join(OUT, f'pn_val_preds{a.tag}.pkl'))
    pd.set_option('display.width', 200)
    print(f'{len(jobs)} fits in {time.time() - t0:.0f} s; hyperparameters {HP}; main T = {MAIN_T}')
    print('leak-free cells per seed:', rows[rows.inputs == 'leakfree'].groupby('seed').n_cells.first().to_dict())
    key = ['inputs', 'variant', 'mu']
    summ = rows.groupby(key).agg(val=('val_auc', 'mean'), sd=('val_auc', 'std'),
                                 within_site=('within_site_auc', 'mean'), train=('train_auc', 'mean'),
                                 **{f'T{t}': (f'val_auc_T{t}', 'mean') for t in CHECKPOINTS})
    print('\nval AUROC, mean over seeds (sd), T = 200 unless named')
    print(summ.round(3).to_string())
    wide = rows.pivot_table(index=['seed', 'variant', 'mu'], columns='inputs', values='val_auc')
    if {'raw', 'leakfree'} <= set(wide.columns):
        wide['raw_minus_leakfree'] = wide['raw'] - wide['leakfree']
        print('\nleak reliance: raw minus leak-free val AUROC, mean (sd) over seeds')
        print(wide.groupby(level=['variant', 'mu']).raw_minus_leakfree.agg(['mean', 'std']).round(3).to_string())
    u = usage[usage.inputs == 'raw'].groupby(['variant', 'mu', 'block']).share.mean().unstack('block').fillna(0)
    print('\nshare of total split gain by input block, raw inputs, mean over seeds')
    print(u.round(3).to_string())


if __name__ == '__main__':
    main()
