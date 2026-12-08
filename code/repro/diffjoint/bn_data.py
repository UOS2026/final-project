"""Bayesian-network synthetic data of Diff-Joint (Zhang et al., NeurIPS 2026, arXiv 2606.05073, Appendix C.1),
observation-induced missingness (Appendix C.3), metrics and the Mean/Mode and missForest baselines.

Columns: C1, C2 (continuous), D1 (binary), D2 (3 categories), D3 (binary).
Meaningful missingness (MM, "na"):  C1 is na when C1 > 27;  D2 is na when C1 <= 26, C2 <= 55, D1 = 1;
D3 is na when D2 = 1 or D2 = na.  MM-candidate columns: C1, D2, D3.
N(a, b) is read as mean a, standard deviation b (C2's sd = 5 is what makes the paper's Mean/Mode RMSE 4.85;
C1 sd 2 vs sqrt 2 checked against the paper's Mean/Mode ACC, sd 2 is closer).
"""
import numpy as np

COLS = ['C1', 'C2', 'D1', 'D2', 'D3']
TYPES = ['cont', 'cont', 'int', 'cat', 'int']
CAND = np.array([True, False, False, True, True])
DISC = [2, 3, 4]          # discrete columns: ACC_out pools all three (see note: reproduces the Mean/Mode row)
RMSE_COLS = [1]           # continuous columns that cannot be MM: C2


def generate(n, rng):
    """Return (X_full, MM): X_full has the complete values with NaN for na; MM marks the na cells."""
    C1 = rng.normal(25, 2, n)
    C2 = rng.normal(0.1 * C1 + 50, 5)
    D1 = (rng.random(n) < .3).astype(float)
    u = rng.random(n)

    def cat(p1, p2):
        return np.where(u < p1, 0., np.where(u < p1 + p2, 1., 2.))
    hi1, hi2 = C1 > 26, C2 > 55
    D2 = np.full(n, np.nan)
    for m, (p1, p2) in [(D1 == 0, (.05, .05)), ((D1 == 1) & hi1 & hi2, (.3, .6)),
                        ((D1 == 1) & hi1 & ~hi2, (.2, .3)), ((D1 == 1) & ~hi1 & hi2, (.7, .1))]:
        D2[m] = cat(p1, p2)[m]
    v = rng.random(n)
    D3 = np.full(n, np.nan)
    D3[D2 == 0] = (v < .2)[D2 == 0]
    D3[D2 == 2] = (v < .8)[D2 == 2]
    C1o = np.where(C1 > 27, np.nan, C1)
    X = np.column_stack([C1o, C2, D1, D2, D3])
    return X, np.isnan(X)


def mask_mcar(X, p, rng):
    return rng.random(X.shape) < p


def mask_mar(X, p, rng, obs_cols=(1, 2)):
    """MAR (C.3): columns in obs_cols are never masked; every other column j is masked with
    Bernoulli(sigmoid(X_obs w_j + b_j)), w_j ~ N(0, 1) on standardised X_obs, b_j set so the mean rate is p.
    The paper does not say which columns are J_obs; C2 and D1 (never MM, so always observed) are our choice."""
    Z = X[:, list(obs_cols)]
    Z = (Z - Z.mean(0)) / Z.std(0)
    M = np.zeros(X.shape, bool)
    for j in range(X.shape[1]):
        if j in obs_cols:
            continue
        s = Z @ rng.normal(0, 1, Z.shape[1])
        lo, hi = -20., 20.
        for _ in range(60):  # bisection for b_j
            b = (lo + hi) / 2
            if (1 / (1 + np.exp(-(s + b)))).mean() > p:
                hi = b
            else:
                lo = b
        M[:, j] = rng.random(len(X)) < 1 / (1 + np.exp(-(s + b)))
    return M


def observe(X_full, M):
    """Observed table: MM cells are NaN anyway; observation-induced cells M are hidden too."""
    return np.where(M, np.nan, X_full)


# ----------------------------------------------------------------------------- metrics
def metrics(X_full, MM, X_obs, pred_val, pred_mm, rows):
    """ACC_out (pooled over missing cells of D1, D2, D3; na is a class), RMSE_out (missing C2 cells, raw scale),
    MM recall / precision over the missing cells of the candidate columns. pred_mm: bool array (False = not MM)."""
    Xf, MMr, Xo, V, P = X_full[rows], MM[rows], X_obs[rows], pred_val[rows], pred_mm[rows]
    miss = np.isnan(Xo)
    out = {}
    cor = tot = 0
    for j in DISC:
        m = miss[:, j]
        ok = np.where(MMr[m, j], P[m, j], (~P[m, j]) & (V[m, j] == Xf[m, j]))
        out[f'acc_{COLS[j]}'] = float(ok.mean()) if m.any() else np.nan
        cor += ok.sum()
        tot += m.sum()
    out['acc'] = float(cor / tot)
    cor2 = sum(out[f'acc_{COLS[j]}'] * miss[:, j].sum() for j in (3, 4))
    out['acc_D2D3'] = float(cor2 / (miss[:, 3].sum() + miss[:, 4].sum()))
    j = RMSE_COLS[0]
    m = miss[:, j]
    out['rmse'] = float(np.sqrt(np.mean((V[m, j] - Xf[m, j]) ** 2)))
    cand = np.flatnonzero(CAND)
    t = MMr[:, cand][miss[:, cand]]
    p = P[:, cand][miss[:, cand]]
    tp = (t & p).sum()
    out['mm_recall'] = float(tp / max(t.sum(), 1))
    out['mm_precision'] = float(tp / max(p.sum(), 1))
    for j in cand:
        m = miss[:, j]
        t, p = MMr[m, j], P[m, j]
        out[f'rec_{COLS[j]}'] = float((t & p).sum() / max(t.sum(), 1))
        out[f'prec_{COLS[j]}'] = float((t & p).sum() / max(p.sum(), 1))
    out['n_miss_disc'] = int(tot)
    out['share_mm_in_disc_miss'] = float(sum(MMr[miss[:, j], j].sum() for j in DISC) / tot)
    return out


# ----------------------------------------------------------------------------- baselines
def mean_mode(X_obs, tr):
    V = X_obs.copy()
    for j, t in enumerate(TYPES):
        o = X_obs[tr, j][~np.isnan(X_obs[tr, j])]
        if t == 'cont':
            fill = o.mean()
        else:
            vals, cnt = np.unique(o, return_counts=True)
            fill = vals[cnt.argmax()]
        V[np.isnan(V[:, j]), j] = fill
    return V


def missforest(X_obs, tr, seed=0, max_iter=10):
    """missForest-style (Stekhoven & Buhlmann 2012): iterative random forests, fit on the training rows and applied
    out of sample. D2 is one-hot (three RF regressions, arg-max = RF class vote), D1 / D3 are rounded.
    R missForest defaults: 100 trees, mtry = sqrt(p), node size 5."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    d2 = X_obs[:, 3]
    oh = np.column_stack([np.where(np.isnan(d2), np.nan, (d2 == k).astype(float)) for k in range(3)])
    Z = np.column_stack([X_obs[:, [0, 1, 2]], oh, X_obs[:, [4]]])
    imp = IterativeImputer(estimator=RandomForestRegressor(n_estimators=100, max_features='sqrt', min_samples_leaf=5,
                                                                 n_jobs=-1, random_state=seed),
                           max_iter=max_iter, initial_strategy='mean', random_state=seed, skip_complete=True)
    imp.fit(Z[tr])
    W = imp.transform(Z)
    V = X_obs.copy()
    V[:, 0], V[:, 1] = W[:, 0], W[:, 1]
    V[:, 2] = np.clip(np.round(W[:, 2]), 0, 1)
    V[:, 3] = np.where(np.isnan(d2), W[:, 3:6].argmax(1), d2)
    V[:, 4] = np.clip(np.round(W[:, 6]), 0, 1)
    return V
