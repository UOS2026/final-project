"""Numerical check of the formulas in Appendix L of the final report (final_report/appendix_formulas.tex).

Synthetic data only: no ABIDE file is read, so this runs without the datasets.
Each block recomputes one displayed formula in a second, independent way and prints the largest difference.

  1  split update: J(t + delta v) - J(t) = a delta + c delta^2 / 2, minimum at -a/c, gain a^2 / (2c)   (eq. f-gain)
  2  v'Kv = sum_s (n_R n_sL - n_L n_sR)^2 / n_s, also at a node with missing rows                      (eq. f-S)
  3  root, constant h: Gain = Gain_0 h / (h + mu phi2) with Pearson chi2 from the table; Gini link      (eq. f-discount)
  4  moments of a random split and E0, by enumeration of every split, for an arbitrary symmetric K     (eq. f-moments, f-e0)
  5  root: tr K = E - 1, mean phi2 of a random split = (E - 1)/(m - 1)                                 (eq. f-ccdiscount)
  6  CMH statistic of the PCF code against the textbook 2x2xZ form; single-class strata add nothing     (eq. f-cmh)
  7  PCF tree: increments of every node sum to zero over its measured rows; an all-missing row scores 0 (eq. f-pcf)
  8  PC-GLM code: scores are linear in the stated terms, and the coefficients maximise the stated
     pairwise likelihood                                                                               (eq. f-pcglm)
  9  overlapping row sets: w* = -A^-1 G and Q(w*) = -G'A^-1 G / 2, against a least-squares solve       (eq. f-hw)
 10  disjoint sets: the XGBoost leaf weight and objective                                              (eq. f-hleaf)
 11  gain of one more set against the difference of the two minima; numerator = b'(g + H B w*)         (eq. f-hgain)
 12  one node plus a subset, lam = 0: XGBoost split gain; h = 1: n_P * Gini decrease / 4;
     {P, L} and {L, R} give the same scores at lam = 0 and different gains at lam > 0                  (eq. f-hsplit)

    python scripts/check_appendix_formulas.py

Code by Claude (on request), 2026-12-08.
"""
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

rng = np.random.RandomState(0)
worst = {}


def report(k, text, err, tol):
    worst[k] = (err, tol)
    print(f'{k}  {text}: {err:.1e}  (tolerance {tol:.0e})  {"ok" if err <= tol else "FAILED"}')


def site_matrix(site):
    """K = B diag(n_s)^-1 B' - 11'/n for one site per row."""
    n = len(site)
    B = (site[:, None] == np.unique(site)[None, :]).astype(float)
    return B @ np.diag(1 / B.sum(0)) @ B.T - np.ones((n, n)) / n


# ----------------------------------------------------------------------------- 1, 2: one split at an inner node
n = 60
site = rng.randint(0, 6, n)
K = site_matrix(site)
g, h = rng.randn(n), rng.rand(n) + .1
F, t = rng.randn(n), rng.randn(n) * .3
mu, lam = 2.0, 1.0
node = np.sort(rng.choice(n, 40, replace=False))                # rows of the node
meas = node[rng.rand(len(node)) > .2]                           # A: rows of the node with a measured value
x = rng.randn(n)
order = meas[np.argsort(x[meas])]
e1 = e2 = e1b = 0.0
for nL in range(3, len(order) - 2):
    L, R = order[:nL], order[nL:]
    nR = len(R)
    v = np.zeros(n)
    v[L], v[R] = nR, -nL
    gt = g + h * t + mu * K @ (F + t)
    a = v @ gt
    c = nR ** 2 * (h[L].sum() + lam) + nL ** 2 * (h[R].sum() + lam) + mu * v @ K @ v

    def J(f):
        u = F + f
        return (g * f + .5 * h * f ** 2).sum() + .5 * mu * u @ K @ u

    for delta in (-.01, .003, -a / c):
        direct = J(t + delta * v) - J(t) + .5 * lam * ((nR * delta) ** 2 + (nL * delta) ** 2)
        e1 = max(e1, abs(direct - (a * delta + .5 * c * delta ** 2)) / max(abs(direct), 1e-12))
    grid = np.linspace(-2, 2, 401) * abs(a / c)
    best = min(a * d + .5 * c * d ** 2 for d in grid)
    e1b = max(e1b, max(0.0, -(a ** 2 / (2 * c)) - best) / (a ** 2 / (2 * c)))     # no grid point below the minimum
    S = sum((nR * (site[L] == s).sum() - nL * (site[R] == s).sum()) ** 2 / (site == s).sum() for s in np.unique(site))
    e2 = max(e2, abs(v @ K @ v - S) / S)
report(1, 'J(t + delta v) - J(t) against a delta + c delta^2/2, relative', e1, 1e-9)
report('1b', 'grid search never goes below -a^2/(2c), relative', e1b, 1e-12)
report(2, "v'Kv against the per-site sum, relative", e2, 1e-10)

# ----------------------------------------------------------------------------- 3: root, constant h, Gini link
y = (rng.rand(n) < .45).astype(float)
h0, p0 = .21, y.mean()
g0 = p0 - y
order = np.argsort(x)
e3 = e3b = 0.0
for nL in range(5, n - 4):
    L, R = order[:nL], order[nL:]
    nR = n - nL
    v = np.zeros(n)
    v[L], v[R] = nR, -nL
    a = v @ g0                                                   # at the root t = 0 and K F = 0 for a constant F
    gain = a ** 2 / (2 * (h0 * (nR ** 2 * nL + nL ** 2 * nR) + mu * v @ K @ v))
    chi2 = 0.0                                                   # Pearson statistic of the site x side table
    for s in np.unique(site):
        for rows, nside in ((L, nL), (R, nR)):
            exp = (site == s).sum() * nside / n
            chi2 += ((site[rows] == s).sum() - exp) ** 2 / exp
    gain0 = a ** 2 / (2 * h0 * n * nL * nR)
    e3 = max(e3, abs(gain - gain0 * h0 / (h0 + mu * chi2 / n)) / gain0)
    gini = 2 * p0 * (1 - p0) - nL / n * 2 * y[L].mean() * (1 - y[L].mean()) - nR / n * 2 * y[R].mean() * (1 - y[R].mean())
    e3b = max(e3b, abs(gain0 - n * gini / (4 * h0)), abs(gini - 2 * nL * nR / n ** 2 * (y[L].mean() - y[R].mean()) ** 2))
report(3, 'Gain against Gain_0 h/(h + mu phi2), relative', e3, 1e-10)
report('3b', 'Gain_0 against n Gini decrease/(4h); Gini decrease against 2 nL nR/n^2 (yL - yR)^2', e3b, 1e-12)

# ----------------------------------------------------------------------------- 4: moments and E0 by enumeration
m = 10
KA = rng.randn(m, m)
KA = KA + KA.T                                                   # any symmetric matrix, not a site matrix
one = np.ones(m)
e4 = 0.0
for nL in (3, 5, 7):
    qq, q1, vv = [], [], []
    for comb in itertools.combinations(range(m), nL):
        q = np.zeros(m)
        q[list(comb)] = 1
        v = m * q - nL * one
        qq.append(q @ KA @ q)
        q1.append(q @ KA @ one)
        vv.append(v @ KA @ v)
    tr, tot = np.trace(KA), one @ KA @ one
    m_qq = nL / m * tr + nL * (nL - 1) / (m * (m - 1)) * (tot - tr)
    m_q1 = nL / m * tot
    E0 = nL * (m - nL) / (m - 1) * (m * tr - tot)
    e4 = max(e4, abs(np.mean(qq) - m_qq), abs(np.mean(q1) - m_q1), abs(np.mean(vv) - E0),
             abs(m ** 2 * m_qq - 2 * m * nL * m_q1 + nL ** 2 * tot - E0))
report(4, "E[q'Kq], E[q'K1], E[v'Kv] against the closed forms (all splits enumerated)", e4, 1e-10)

# ----------------------------------------------------------------------------- 5: root, chance level of phi2
m = 12
site5 = np.array([0] * 5 + [1] * 4 + [2] * 3)
K5 = site_matrix(site5)
E = 3
e5 = abs(np.trace(K5) - (E - 1)) + np.abs(K5 @ np.ones(m)).max()
for nL in (4, 6):
    phi2 = []
    for comb in itertools.combinations(range(m), nL):
        v = np.full(m, -float(nL))
        v[list(comb)] = m - nL
        phi2.append(v @ K5 @ v / (nL * (m - nL) * m))            # v'Kv = nL nR chi2, phi2 = chi2/m
    e5 = max(e5, abs(np.mean(phi2) - (E - 1) / (m - 1)))
report(5, 'tr K = E - 1, K1 = 0, mean phi2 over all splits = (E - 1)/(m - 1)', e5, 1e-12)

# ----------------------------------------------------------------------------- 6, 7: PCF code
import run_nm_ablation as A  # noqa: E402

nz, Z = 80, 5
strata = rng.randint(0, Z, nz)
yz = (rng.rand(nz) < .5).astype(float)
xz = rng.randn(nz)
G = np.zeros((nz, Z + 1))
G[np.arange(nz), strata] = 1.0
o = np.argsort(xz, kind='stable')
cut = np.arange(4, nz - 5)
code = A.stat_for(G, yz, o, cut)
e6 = 0.0
for k, cu in enumerate(cut):
    left = np.zeros(nz, bool)
    left[o[:cu + 1]] = True
    num = den = 0.0
    for z in range(Z):
        s = strata == z
        N = s.sum()
        if N < 2:
            continue
        row1, col1, cell = (s & left).sum(), yz[s].sum(), yz[s & left].sum()      # 2x2 table: side x class
        num += cell - row1 * col1 / N
        den += row1 * (N - row1) * col1 * (N - col1) / (N ** 2 * (N - 1))
    e6 = max(e6, abs(code[k] - num ** 2 / den))
# a stratum with one class only (all ASD) is added: the statistic must not change
extra = 12
strata2, y2, x2 = np.r_[strata, np.full(extra, Z)], np.r_[yz, np.ones(extra)], np.r_[xz, rng.randn(extra)]
G2 = np.zeros((nz + extra, Z + 1))
G2[np.arange(nz + extra), strata2] = 1.0
o2 = np.argsort(x2, kind='stable')
thr = (xz[o][cut] + xz[o][cut + 1]) / 2
cut2 = np.array([(x2 <= th).sum() - 1 for th in thr])
e6b = np.abs(A.stat_for(G2, y2, o2, cut2) - code).max()
report(6, 'CMH statistic of the code against the textbook form', e6, 1e-10)
report('6b', 'same statistic after adding a stratum with one class only', e6b, 1e-10)

npcf, p = 150, 6
Xp = rng.randn(npcf, p)
Xp[rng.rand(npcf, p) < .2] = np.nan
gid = rng.randint(0, 4, npcf)
Gp = np.zeros((npcf, 4))
Gp[np.arange(npcf), gid] = 1.0
yp = (rng.rand(npcf) < 1 / (1 + np.exp(-np.nan_to_num(Xp[:, 0])))).astype(float)
e7, nodes = 0.0, 0
trees = []
for _ in range(20):
    bag = rng.choice(npcf, npcf // 2, replace=False)
    tree = A.grow(Xp, yp, Gp, gid, bag, 8, rng, 3, 'frac', 'conditional')
    trees.append(tree)
    stack = [tree]
    while stack:
        tnode = stack.pop()
        if tnode is None:
            continue
        nodes += 1
        e7 = max(e7, abs(tnode[8] * tnode[3] + (1 - tnode[8]) * tnode[4]))       # pi w_L + (1 - pi) w_R
        stack += [tnode[5], tnode[6]]
allmiss = np.full((1, p), np.nan)
e7b = max(abs(A.value(tr_, allmiss, np.array([0]))[0]) for tr_ in trees)
report(7, f'PCF: size-weighted sum of the two increments over {nodes} nodes', e7, 1e-12)
report('7b', 'PCF: score of a row with every value missing', e7b, 0.0)

# ----------------------------------------------------------------------------- 8: PC-GLM code
import run_nm_pcglm as PG  # noqa: E402

ng = 300
names = ['VIQ', 'FIQ', 'PIQ', 'func_mean_fd']
Xg = rng.randn(ng, 4) @ np.array([[1, .6, .5, 0], [0, .8, .3, 0], [0, 0, .8, 0], [0, 0, 0, 1.0]]) * 15 + 100
siteg = rng.randint(0, 5, ng)
lin = .04 * (Xg[:, 0] - 100) - .03 * (Xg[:, 2] - 100) + .0015 * (Xg[:, 0] - 100) ** 2 - .5
yg = (rng.rand(ng) < 1 / (1 + np.exp(-lin))).astype(float)
Xg[rng.rand(ng, 4) < .15] = np.nan
Xg[(siteg == 0) & (yg == 0), 1] = np.nan                         # one site measures FIQ for ASD only
tr = np.sort(rng.choice(ng, 200, replace=False))
D = dict(X=Xg, names=names, tr=tr, y=yg, site=siteg)
score = PG.pc_glm(D)

mean, sd = np.nanmean(Xg[tr], 0), np.nanstd(Xg[tr], 0)
Zs = (Xg - mean) / sd
spec = ((0,), (1,), (2,), (3,), (0, 0), (1, 1), (0, 1))          # VIQ, FIQ, PIQ, FD, VIQ^2, FIQ^2, VIQ*FIQ
raw = np.column_stack([np.prod(Zs[:, list(k)], 1) for k in spec])
defined = ~np.isnan(raw)
psi = np.where(defined, raw - np.nanmean(raw[tr], 0), 0.0)
beta = np.linalg.lstsq(psi, score, rcond=None)[0]
e8 = np.abs(psi @ beta - score).max() / np.abs(score).max()
pairs = []
for s in np.unique(siteg[tr]):
    ia, ib = tr[(siteg[tr] == s) & (yg[tr] == 1)], tr[(siteg[tr] == s) & (yg[tr] == 0)]
    if len(ia) == 0 or len(ib) == 0:
        continue
    kappa = np.sqrt((len(ia) + len(ib)) / (len(ia) * len(ib)))
    for i in ia:
        for j in ib:
            pairs.append(kappa * defined[i] * defined[j] * (psi[i] - psi[j]))
P = np.array(pairs)


def grad_hess(b):
    """Gradient and Hessian of the stated likelihood sum log sigmoid(b . d) over the pairs."""
    sg = 1 / (1 + np.exp(-P @ b))
    return P.T @ (1 - sg), -(P * (sg * (1 - sg))[:, None]).T @ P


e8b = np.abs(grad_hess(beta)[0]).max() / np.abs(grad_hess(np.zeros(7))[0]).max()
own = beta.copy()                                               # maximise the stated likelihood by Newton steps
for _ in range(100):
    gr, hs = grad_hess(own)
    step = np.linalg.solve(hs, gr)
    own = own - step
    if np.abs(step).max() < 1e-13:
        break
e8c = np.abs(own - beta).max() / np.abs(own).max()
report(8, 'PC-GLM: code scores against beta . psi with the stated terms, relative', e8, 1e-9)
report('8b', 'PC-GLM: gradient of the stated pairwise likelihood at the fitted beta, relative to beta = 0', e8b, 1e-3)
report('8c', f'PC-GLM: fitted beta against the maximiser of the stated likelihood ({len(P)} pairs), relative', e8c, 1e-2)

# 9-12 ------------------------------------------------------------------ overlapping row sets (Appendix L.5)
# Written independently of scripts/run_hyperedge_newton.py: nothing is imported from it.
r5 = np.random.RandomState(5)
n5 = 300
g5, h5 = r5.randn(n5), r5.uniform(0.05, 0.25, n5)


def q_value(M, g, h, lam, w):
    """Q(w) = g'Mw + w'M'HMw / 2 + lam w'w / 2, written out row by row (M: membership matrix)."""
    f = M @ w
    return float((g * f).sum() + 0.5 * (h * f * f).sum() + 0.5 * lam * (w * w).sum())


def q_min(M, g, h, lam):
    """Closed form of eq. f-hw: w*, Q(w*), A, G."""
    A5 = M.T @ (h[:, None] * M) + lam * np.eye(M.shape[1])
    G5 = M.T @ g
    return -np.linalg.solve(A5, G5), -0.5 * float(G5 @ np.linalg.solve(A5, G5)), A5, G5


e9 = 0.0
for lam5 in (0.5, 1.0, 4.0):
    M5 = (r5.rand(n5, 12) < 0.3).astype(float)
    M5[r5.rand(n5) < 0.1] = 0.0                                 # rows that are in no set (unmeasured)
    w5, q5, A5, G5 = q_min(M5, g5, h5, lam5)
    lhs = np.vstack([np.sqrt(h5)[:, None] * M5, np.sqrt(lam5) * np.eye(12)])    # the same problem as least squares
    w_ls = np.linalg.lstsq(lhs, np.concatenate([-g5 / np.sqrt(h5), np.zeros(12)]), rcond=None)[0]
    e9 = max(e9, np.abs(w5 - w_ls).max(), abs(q5 - q_value(M5, g5, h5, lam5, w5)), np.abs(G5 + A5 @ w5).max())
    assert np.linalg.eigvalsh(A5).min() > 0
    assert all(q_value(M5, g5, h5, lam5, w5 + 0.1 * r5.randn(12)) > q5 for _ in range(200))
report(9, 'overlapping sets: minimiser and minimum of Q against a least-squares solve', e9, 1e-10)

e10 = 0.0
leaf5 = r5.randint(0, 7, n5)
for lam5 in (0.0, 1.0):
    w5, q5, _, _ = q_min(np.eye(7)[leaf5], g5, h5, lam5)
    Ge = np.array([g5[leaf5 == e].sum() for e in range(7)])
    He = np.array([h5[leaf5 == e].sum() for e in range(7)])
    e10 = max(e10, np.abs(w5 + Ge / (He + lam5)).max(), abs(q5 + 0.5 * (Ge ** 2 / (He + lam5)).sum()))
report(10, 'disjoint sets: XGBoost leaf weight and objective', e10, 1e-12)

e11, e11b = 0.0, 0.0
for lam5 in (0.0, 1.0):
    M5 = (r5.rand(n5, 12) < 0.3).astype(float)
    for _ in range(5):
        b5 = (r5.rand(n5) < 0.2).astype(float)
        w5, q5, A5, G5 = q_min(M5, g5, h5, lam5)
        q_new = q_min(np.column_stack([M5, b5]), g5, h5, lam5)[1]            # brute force: refit with the new set
        c5 = M5.T @ (h5 * b5)
        num = b5 @ g5 - c5 @ np.linalg.solve(A5, G5)
        schur = b5 @ (h5 * b5) + lam5 - c5 @ np.linalg.solve(A5, c5)
        assert schur > 0
        e11 = max(e11, abs(0.5 * num ** 2 / schur - (q5 - q_new)))
        e11b = max(e11b, abs(num - b5 @ (g5 + h5 * (M5 @ w5))))
report(11, 'gain of one more set against the difference of the two minima', e11, 1e-10)
report('11b', "numerator of the gain = b'(g + H B w*)", e11b, 1e-10)

node = (r5.rand(n5) < 0.5).astype(float)                        # a node P, a subset L and R = P minus L
left = node * (r5.rand(n5) < 0.4)
right = node - left


def tot(m, v):
    return float((m * v).sum())


def one_split_gain(g, h, lam):
    return q_min(node[:, None], g, h, lam)[1] - q_min(np.column_stack([node, left]), g, h, lam)[1]


GL, GR, GP, HL, HR, HP = tot(left, g5), tot(right, g5), tot(node, g5), tot(left, h5), tot(right, h5), tot(node, h5)
closed = 0.5 * (GL * HP - HL * GP) ** 2 / (HP * HL * HR)
xgb0 = 0.5 * (GL ** 2 / HL + GR ** 2 / HR - GP ** 2 / HP)
report(12, 'node plus subset, lam = 0: both forms of eq. f-hsplit against the refit',
       max(abs(one_split_gain(g5, h5, 0.0) - closed), abs(closed - xgb0)), 1e-12)
y5 = (r5.rand(n5) < 0.45).astype(float)
nL5, nR5, nP5 = left.sum(), right.sum(), node.sum()
yL5, yR5, yP5 = tot(left, y5) / nL5, tot(right, y5) / nR5, tot(node, y5) / nP5
d_gini = 2 * yP5 * (1 - yP5) - (nL5 / nP5) * 2 * yL5 * (1 - yL5) - (nR5 / nP5) * 2 * yR5 * (1 - yR5)
report('12b', 'h = 1, g = p0 - y (p0 = 0.3): gain = n_P * Gini decrease / 4',
       abs(one_split_gain(0.3 - y5, np.ones(n5), 0.0) - nP5 * d_gini / 4), 1e-12)
s_pl = np.column_stack([node, left]) @ q_min(np.column_stack([node, left]), g5, h5, 0.0)[0]
s_lr = np.column_stack([left, right]) @ q_min(np.column_stack([left, right]), g5, h5, 0.0)[0]
report('12c', 'lam = 0: the families {P, L} and {L, R} give the same scores', np.abs(s_pl - s_lr).max(), 1e-12)
xgb1 = 0.5 * (GL ** 2 / (HL + 1.0) + GR ** 2 / (HR + 1.0) - GP ** 2 / (HP + 1.0))
assert abs(one_split_gain(g5, h5, 1.0) - xgb1) > 1e-4           # lam > 0: different numbers, as the text says
print(f'     lam = 1: gain with weights on (P, L) {one_split_gain(g5, h5, 1.0):.4f}, '
      f'XGBoost gain with weights on (L, R) {xgb1:.4f} (different)')

bad = [k for k, (err, tol) in worst.items() if not err <= tol]
print('all checks passed' if not bad else f'FAILED: {bad}')
sys.exit(1 if bad else 0)
