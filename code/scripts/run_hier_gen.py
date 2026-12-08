"""Site-hierarchical Gaussian generative classifier (validation only, inductive; leak-free with ABIDE_LEAKFREE=1).

Model, fit on the 222 training rows of one seed (variables standardised on those rows):
  x_i | y_i = k, site s  ~  N(mu_k + b_s, Sigma_k),     b_s ~ N(0, T),  T a full covariance
  - b_s is a site offset shared by both groups (IQ test version, scanner, recruitment). It is estimated with
    partial pooling: sites with few training subjects are pulled towards 0. The group of every training subject is
    known, so the offset is not confused with the site's ASD share (a site one-hot in a tree model mixes the two).
    T is a full matrix because a site shifts the three IQ scores together; a diagonal T was tried first and, with
    the strongly correlated IQ scores, its EM pushed the IQ site variances to 0 (also in a simulation with a known
    shared offset). It was replaced after a one-seed smoke test; the reason is the simulation, not that seed's score.
  - Sigma_k are separate group covariances (the unequal IQ spread), shrunk towards the pooled one by lam.
  - Missing values are integrated out exactly (marginal of the normal over the observed coordinates). No imputation.
  Fit (ECM, 40 rounds): (1) one EM step for each group's mean and covariance on x - b_s (missing values replaced by
  their conditional expectation, conditional covariance added, plus the mean posterior covariance of b);
  (2) posterior mean and covariance of every b_s given the group parameters; (3) T = mean over sites of E[b_s b_s'].
  Score of a new subject at site s (training rows only; validation rows never update b_s):
      log N(x_o; mu_1 + b_s, Sigma_1 + V_s) - log N(x_o; mu_0 + b_s, Sigma_0 + V_s) + log prior odds,
  with V_s the posterior covariance of b_s. lam in {0, .25, .5, .75, 1} from 5-fold OOF AUROC on the training rows.

Variants (all reported; 'hier key4' is the main one, fixed before running):
  none key4              b = 0: the plain Gaussian model of run_stats3 (ablation)
  fixed key4             b_s per site without pooling (T = 1e6)
  hier key4              main: VIQ, FIQ, PIQ, log mean FD
  hier key6              + log age, and sex as a group-conditional Bernoulli factor
  hier key4 +site prior  + the site's ASD share in training, pooled to the overall share with 20 pseudo-subjects
  normative key4         TC-only score: chi2 CDF of the Mahalanobis distance from the site-corrected TC
                         distribution of 'hier key4' (direction-free 'how atypical'; normative modelling)
Rank-average combinations with the saved run_stats3 predictions of the same input condition (weights fixed
beforehand; H = hier key4):
  S + T            GLM average + pattern submodels + final RF, 1/3 each (reference)
  S + T + H        1/4 each
  H + pat + RF     H in place of the GLM average, 1/3 each
  H + RF           .5 / .5

Usage (from final/): [ABIDE_LEAKFREE=1] python -I scripts/run_hier_gen.py data_option3/abide.csv <out_dir> <stats3_dir>
"""
import json
import os
import pickle
import sys
import warnings

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import chi2, rankdata, ttest_rel  # noqa: E402

KEY4 = ['VIQ', 'FIQ', 'PIQ', 'func_mean_fd']
LAMS = (0, .25, .5, .75, 1)
N_ITER = 40
PSEUDO = 20


def em_step(R, mu, Sig):
    """One EM step for N(mu, Sig) on the rows of R (NaN = missing)."""
    n, p = R.shape
    obs = ~np.isnan(R)
    Xh = np.where(obs, R, 0.0)
    C = np.zeros((p, p))
    pats, inv = np.unique(obs, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for g, o in enumerate(pats):
        m = ~o
        if not m.any():
            continue
        rows = np.where(inv == g)[0]
        mi, oi = np.where(m)[0], np.where(o)[0]
        if len(oi) == 0:
            Xh[np.ix_(rows, mi)] = mu[mi]
            C[np.ix_(mi, mi)] += len(rows) * Sig[np.ix_(mi, mi)]
            continue
        K = Sig[np.ix_(mi, oi)] @ np.linalg.inv(Sig[np.ix_(oi, oi)])
        Xh[np.ix_(rows, mi)] = mu[mi] + (R[np.ix_(rows, oi)] - mu[oi]) @ K.T
        C[np.ix_(mi, mi)] += len(rows) * (Sig[np.ix_(mi, mi)] - K @ Sig[np.ix_(oi, mi)])
    mu_new = Xh.mean(0)
    D = Xh - mu_new
    return mu_new, (D.T @ D + C) / n + 1e-6 * np.eye(p)


def shrink(par, n, lam):
    pooled = ((n[0] - 1) * par[0][1] + (n[1] - 1) * par[1][1]) / (n[0] + n[1] - 2)
    return [(1 - lam) * S + lam * pooled for _, S in par]


def site_posterior(X, y, si, n_sites, mus, Sigs, T):
    """Posterior mean and covariance of every site offset b_s (Gaussian, given the group parameters)."""
    p = X.shape[1]
    prec = np.repeat(np.linalg.inv(T)[None], n_sites, 0)
    vec = np.zeros((n_sites, p))
    obs = ~np.isnan(X)
    cache = {}
    for i in range(len(X)):
        o = obs[i]
        if not o.any():
            continue
        k = y[i]
        key = (k, o.tobytes())
        if key not in cache:
            oi = np.where(o)[0]
            cache[key] = (oi, np.linalg.inv(Sigs[k][np.ix_(oi, oi)]))
        oi, Si = cache[key]
        prec[si[i]][np.ix_(oi, oi)] += Si
        vec[si[i]][oi] += Si @ (X[i, oi] - mus[k][oi])
    V = np.linalg.inv(prec)
    return np.einsum('sij,sj->si', V, vec), V


def fit(X, y, si, n_sites, lam, mode):
    keep = ~np.all(np.isnan(X), 1)
    X, y, si = X[keep], y[keep], si[keep]
    p = X.shape[1]
    b, V = np.zeros((n_sites, p)), np.zeros((n_sites, p, p))
    T = .1 * np.eye(p)
    par = [[np.nanmean(X[y == k], 0), np.diag(np.nanvar(X[y == k], 0) + 1e-3)] for k in (0, 1)]
    n = [int(np.sum(y == 0)), int(np.sum(y == 1))]
    for _ in range(N_ITER if mode != 'none' else 60):
        for k in (0, 1):
            r = y == k
            mu, S = em_step(X[r] - b[si[r]], *par[k])
            par[k] = [mu, S + V[si[r]].mean(0)]
        if mode == 'none':
            continue
        Sigs = shrink(par, n, lam)
        b, V = site_posterior(X, y, si, n_sites, [par[0][0], par[1][0]], Sigs,
                              1e6 * np.eye(p) if mode == 'fixed' else T)
        if mode == 'hier':
            seen = np.unique(si)
            T = np.mean(np.einsum('si,sj->sij', b[seen], b[seen]) + V[seen], 0) + 1e-4 * np.eye(p)
    if mode == 'fixed':  # sites without training rows: no offset, no extra variance
        unseen = np.setdiff1d(np.arange(n_sites), np.unique(si))
        V[unseen] = 0
    return dict(mus=[par[0][0], par[1][0]], Sigs=shrink(par, n, lam), b=b, V=V, T=T,
                prior=np.log(n[1] / n[0]))


def logpdf(x, mu, S):
    d = x - mu
    sign, logdet = np.linalg.slogdet(S)
    return -0.5 * (d @ np.linalg.solve(S, d) + logdet + len(mu) * np.log(2 * np.pi))


def predict(model, X, si, normative=False):
    out = np.full(len(X), model['prior'] if not normative else 0.0)
    for i, x in enumerate(X):
        o = ~np.isnan(x)
        if not o.any():
            continue
        oi = np.where(o)[0]
        xo = x[oi] - model['b'][si[i]][oi]
        Vs = model['V'][si[i]][np.ix_(oi, oi)]
        if normative:
            S = model['Sigs'][0][np.ix_(oi, oi)] + Vs
            d = xo - model['mus'][0][oi]
            out[i] = chi2.cdf(d @ np.linalg.solve(S, d), len(oi))
        else:
            ll = [logpdf(xo, mu[oi], S[np.ix_(oi, oi)] + Vs) for mu, S in zip(model['mus'], model['Sigs'])]
            out[i] += ll[1] - ll[0]
    return out


def bern(sex, y):
    return [(np.nansum(sex[y == k]) + 1) / (np.sum(~np.isnan(sex[y == k])) + 2) for k in (0, 1)]


def bern_lo(q, sex):
    return np.where(sex == 1, np.log(q[1] / q[0]), np.log((1 - q[1]) / (1 - q[0])))


def site_prior(y, si, n_sites, tr):
    pi = y[tr].mean()
    lo = np.full(n_sites, np.log(pi / (1 - pi)))
    for s in np.unique(si[tr]):
        r = tr[si[tr] == s]
        q = (y[r].sum() + PSEUDO * pi) / (len(r) + PSEUDO)
        lo[s] = np.log(q / (1 - q))
    return lo


def task(csv, seed):
    sys.path.insert(0, LIB)
    warnings.filterwarnings('ignore')
    import abide_lab as L
    import leakfree as LF
    from run_stats3 import auc, folds
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    yr = y[tr]
    d = LF.leakfree_df(df, tr) if LF.enabled() else df
    raw = np.array(d[KEY4].astype(float).to_numpy(), copy=True)
    raw[:, 3] = np.log(raw[:, 3])
    age = np.log(np.array(d['AGE_AT_SCAN'].astype(float).to_numpy(), copy=True))
    sex = (d['SEX'].astype(float).to_numpy() == 1).astype(float)
    codes, si = np.unique(df['SITE_ID'].astype(str).to_numpy(), return_inverse=True)
    si = np.asarray(si).ravel()
    ns = len(codes)
    sets = {'key4': raw, 'key6': np.column_stack([raw, age])}
    Z = {k: (A - np.nanmean(A[tr], 0)) / np.nanstd(A[tr], 0) for k, A in sets.items()}

    def score(mode, vs, fit_rows, pred_rows, lam):
        m = fit(Z[vs][fit_rows], y[fit_rows], si[fit_rows], ns, lam, mode)
        lo = predict(m, Z[vs][pred_rows], si[pred_rows])
        if vs == 'key6':
            lo = lo + bern_lo(bern(sex[fit_rows], y[fit_rows]), sex[pred_rows])
        return lo, m

    out, info = {}, {}
    fl = folds(yr, seed)
    for mode, vs in (('none', 'key4'), ('fixed', 'key4'), ('hier', 'key4'), ('hier', 'key6')):
        best, best_l = -1, None
        for lam in LAMS:
            oof = np.zeros(len(tr))
            for a, b in fl:
                oof[b] = score(mode, vs, tr[a], tr[b], lam)[0]
            s = auc(yr, oof)
            if s > best:
                best, best_l = s, lam
        lo, m = score(mode, vs, tr, va, best_l)
        key = f'{mode} {vs}'
        out[key] = lo
        info[key] = dict(lam=best_l, oof=round(best, 3), site_sd=np.sqrt(np.diag(m['T'])).round(3).tolist()
                         if mode == 'hier' else None)
        if key == 'hier key4':
            out['hier key4 +site prior'] = lo - m['prior'] + site_prior(y, si, ns, tr)[si[va]]
            out['normative key4'] = predict(m, Z['key4'][va], si[va], normative=True)
            info['hier key4 +site prior'] = info['normative key4'] = dict(lam=best_l)

    rows = [dict(model=k, seed=seed, val_auc=auc(y[va], p), info=json.dumps(info.get(k, {}))) for k, p in out.items()]
    return rows, {(k, seed): p for k, p in out.items()}


def R(p):
    return rankdata(p) / len(p)


def combos(csv, P, stats3_dir):
    import abide_lab as L
    from sklearn.metrics import roc_auc_score
    y = (L.load_raw(csv)['DX_GROUP'] == 1).astype(int).to_numpy()
    Q = pickle.load(open(os.path.join(stats3_dir, 'stats3_preds.pkl'), 'rb'))
    glm = lambda s: Q[('glmq_avg', 'equal', s)]  # noqa: E731
    pat = lambda s: Q[('pattern', 'median_fallback', s)]  # noqa: E731
    rf = lambda s: Q[('final_rf', 'same_inputs', s)]  # noqa: E731
    H = lambda s: P[('hier key4', s)]  # noqa: E731
    C = {
        'S + T (GLM avg + pattern + RF, 1/3 each)': lambda s: (R(glm(s)) + R(pat(s)) + R(rf(s))) / 3,
        'S + T + H (1/4 each)': lambda s: (R(glm(s)) + R(pat(s)) + R(rf(s)) + R(H(s))) / 4,
        'H + pattern + RF (1/3 each)': lambda s: (R(H(s)) + R(pat(s)) + R(rf(s))) / 3,
        'H + RF (.5/.5)': lambda s: (R(H(s)) + R(rf(s))) / 2,
        'final RF (same run as stats3)': rf,
    }
    per = {k: np.array([roc_auc_score(y[L.random_split(len(y), s)[1]], f(s)) for s in range(5)]) for k, f in C.items()}
    ref = per['S + T (GLM avg + pattern + RF, 1/3 each)']
    return pd.DataFrame([dict(combination=k, val_auc=v.mean(), sd=v.std(ddof=1), d_ref=(v - ref).mean(),
                              p_ref=ttest_rel(v, ref).pvalue if (v != ref).any() else np.nan,
                              seeds_above_ref=int((v > ref).sum()), per_seed=' / '.join(f'{x:.3f}' for x in v))
                         for k, v in per.items()])


def main():
    csv, out, stats3_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    res = Parallel(n_jobs=5)(delayed(task)(csv, s) for s in range(5))
    d = pd.DataFrame([r for rr, _ in res for r in rr])
    d.to_csv(os.path.join(out, 'hiergen_val.csv'), index=False)
    P = {k: v for _, pp in res for k, v in pp.items()}
    with open(os.path.join(out, 'hiergen_preds.pkl'), 'wb') as fh:
        pickle.dump(P, fh)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 120)
    g = d.groupby('model', sort=False).val_auc.agg(['mean', 'std']).round(3)
    print(g.to_string())
    print(d[d.model.isin(['hier key4', 'hier key6', 'none key4', 'fixed key4'])][['model', 'seed', 'info']].to_string(index=False))
    c = combos(csv, P, stats3_dir)
    c.to_csv(os.path.join(out, 'hiergen_combos.csv'), index=False)
    print(c.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
