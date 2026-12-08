"""Classical statistics, part 2 (validation only, inductive): site models, small-sample and Bayesian logistic
regression, latent-variable regression, hypothesis-driven non-linear / interaction models, multiple imputation.

Everything is estimated on the training split of each seed. Validation is only scored. Test is never used.

Site handling (option 'harm'):
  none     as in run_stats.py
  combat   ComBat-style harmonisation of the continuous columns (Johnson et al. 2007): per-site location / scale of the
           residuals after removing the diagnosis effect, empirical-Bayes shrunk across sites, all estimated on the
           training rows. The same site shift is then applied to training and validation rows without their labels.

Imputation: median, miceclip, mi5 (5 MICE posterior draws; every model is fit on each draw and the predicted
probabilities are averaged, i.e. multiple imputation pooled at the prediction level).

Models (columns standardised with training mean / SD):
  glmm_pre   mixed-effects logistic regression: fixed clinical set (run_stats.PRESPEC) + random site intercept,
             fitted by penalised quasi-likelihood with site variance tau2; validation subjects get their site's BLUP
  glmm_aic   the same with the forward-AIC fixed set (site one-hots excluded from the candidates)
  firth_pre  Firth bias-reduced logistic regression (Firth 1993) on the clinical set; firth_aic on the AIC set
  bayes      Bayesian logistic regression, independent Cauchy(0, s) priors on all coefficients (Gelman et al. 2008),
             posterior mode
  pcr        principal-component logistic regression on the first k PCs
  plsda      PLS discriminant analysis with k components
  glm_inter  hypothesis model: VIQ, FIQ, PIQ, mean FD, age, sex + all pairwise products of VIQ, FIQ, mean FD, age, sex
  rcs_inter  restricted cubic splines (4 knots) on VIQ, FIQ, PIQ, mean FD, age + sex + the same products, ridge penalty
  kde_nb     naive Bayes with kernel density estimates per class, on the FDR q < .2 columns
  glm_quad   IQ-variance hypothesis (ASD IQ SD ~17 vs TC ~12 on the training splits, Levene p < .05):
             VIQ, FIQ, PIQ, mean FD + VIQ^2, FIQ^2, VIQ*FIQ (7 slopes)
  glm_quad_full   all IQ squares and products + mean FD + FD^2 + sex + age (13 slopes); firth_quad_full = Firth fit
  qda_key    QDA (class-specific covariance) on VIQ, FIQ, PIQ, mean FD
  glm_pre / lasso / sgam   the run_stats.py models, re-run here under combat and mi5 for comparison

Usage: python -I run_stats2.py <abide.csv> <out_dir> [n_jobs]
Writes <out_dir>/stats2_val.csv and stats2_preds.pkl (keys (feat, imp|harm, model, hp_json, seed) -> (val_prob, None)).
"""
import json
import os
import pickle
import sys
import time
import warnings

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import run_stats as S

FEATS = ('F1 clean', 'F3 clean+ind+derived')
IMPS = ('median', 'miceclip', 'mi5')
HARMS = ('none', 'combat')
KEY = ['VIQ', 'FIQ', 'PIQ', 'func_mean_fd', 'AGE_AT_SCAN']
INTER = ['VIQ', 'FIQ', 'func_mean_fd', 'AGE_AT_SCAN', 'SEX_1']
GRID = {
    'glmm_pre': [{'tau2': t} for t in (0.1, 0.5, 2.0)],
    'glmm_aic': [{'tau2': t} for t in (0.1, 0.5)],
    'firth_pre': [{}],
    'firth_aic': [{}],
    'bayes': [{'s': s} for s in (0.25, 0.5, 1.25)],
    'pcr': [{'k': k} for k in (3, 5, 10, 20)],
    'plsda': [{'k': k} for k in (1, 2, 3, 5)],
    'glm_inter': [{}],
    'rcs_inter': [{'C': c} for c in (0.03, 0.1, 0.3)],
    'kde_nb': [{'q': 0.2}],
    'glm_quad': [{}],
    'glm_quad_full': [{}],
    'firth_quad_full': [{}],
    'qda_key': [{}],
    'glm_pre': [{}],
    'lasso': [{'C': 0.3}],
    'sgam': [{'C': 0.1}],
}


# ---------------------------------------------------------------- estimation helpers
def penalised_logit(X, y, pen, max_iter=100):
    """IRLS for logistic regression with a quadratic penalty 0.5 * sum(pen * b^2) on the slopes (intercept free).
    pen = 1 / tau2 on random-effect columns gives the penalised quasi-likelihood fit of a random-intercept GLMM."""
    n = len(y)
    Xd = np.column_stack([np.ones(n), X])
    P = np.diag(np.concatenate([[1e-8], np.asarray(pen, float) + 1e-8]))
    b = np.zeros(Xd.shape[1])
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-np.clip(Xd @ b, -30, 30)))
        H = Xd.T @ (Xd * (p * (1 - p))[:, None]) + P
        step = np.linalg.solve(H, Xd.T @ (y - p) - P @ b)
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def firth_logit(X, y, max_iter=200):
    n = len(y)
    Xd = np.column_stack([np.ones(n), X])
    b = np.zeros(Xd.shape[1])
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-np.clip(Xd @ b, -30, 30)))
        W = p * (1 - p)
        H = Xd.T @ (Xd * W[:, None]) + 1e-10 * np.eye(Xd.shape[1])
        Hi = np.linalg.inv(H)
        h = W * np.einsum('ij,jk,ik->i', Xd, Hi, Xd)
        step = Hi @ (Xd.T @ (y - p + h * (0.5 - p)))
        step = np.clip(step, -1, 1)  # step halving-like safeguard
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def bayes_logit(X, y, s):
    """Posterior mode with Cauchy(0, s) priors on the slopes and Cauchy(0, 10) on the intercept."""
    from scipy.optimize import minimize
    Xd = np.column_stack([np.ones(len(y)), X])
    sc = np.concatenate([[10.0], np.full(X.shape[1], s)])

    def f(b):
        eta = Xd @ b
        ll = np.sum(y * eta - np.logaddexp(0, eta))
        p = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
        val = -ll + np.sum(np.log1p((b / sc) ** 2))
        grad = -Xd.T @ (y - p) + 2 * b / (sc ** 2 + b ** 2)
        return val, grad

    return minimize(f, np.zeros(Xd.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter': 2000}).x


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def combat(X, tr, site, y, cont):
    """Return a copy of X whose continuous columns are site-harmonised with parameters from the training rows."""
    X = X.copy()
    st = site[tr]
    sites = np.unique(site)
    for j in np.flatnonzero(cont):
        v = X[tr, j]
        A = np.column_stack([np.ones(len(tr)), y[tr]])
        coef, *_ = np.linalg.lstsq(A, v, rcond=None)
        r = v - A @ coef
        sd = r.std() if r.std() > 0 else 1.0
        z = r / sd
        g_hat = np.array([z[st == s].mean() if np.any(st == s) else 0.0 for s in sites])
        d_hat = np.array([z[st == s].var() if np.sum(st == s) > 1 else 1.0 for s in sites])
        n_s = np.array([np.sum(st == s) for s in sites])
        gbar, t2 = g_hat.mean(), max(g_hat.var(), 1e-6)
        g_star = (n_s * t2 * g_hat + d_hat * gbar) / (n_s * t2 + d_hat)
        m, v2 = d_hat.mean(), max(d_hat.var(), 1e-6)
        lam, theta = m * m / v2 + 2, m ** 3 / v2 + m
        ss = np.array([np.sum((z[st == s] - g) ** 2) for s, g in zip(sites, g_star)])
        d_star = (theta + 0.5 * ss) / (n_s / 2 + lam - 1)
        d_star = np.where(n_s > 0, d_star, 1.0)
        idx = np.searchsorted(sites, site)
        # label-free application: shift by the site location, rescale by the site scale, around the training intercept
        X[:, j] = coef[0] + (X[:, j] - coef[0] - sd * g_star[idx]) / np.sqrt(d_star[idx])
    return X


def kde_nb_fit(Zr, yr, Zv, idx):
    from scipy.stats import gaussian_kde
    lo = np.full(len(Zv), np.log(yr.mean() / (1 - yr.mean())))
    for j in idx:
        a, b = Zr[yr == 1, j], Zr[yr == 0, j]
        vals = np.unique(Zr[:, j])
        if len(vals) <= 2:
            hi = vals.max()
            pa = (np.sum(a == hi) + 1) / (len(a) + 2)
            pb = (np.sum(b == hi) + 1) / (len(b) + 2)
            lo += np.where(Zv[:, j] == hi, np.log(pa / pb), np.log((1 - pa) / (1 - pb)))
        else:
            try:
                ka, kb = gaussian_kde(a), gaussian_kde(b)
                lo += np.log(ka(Zv[:, j]) + 1e-12) - np.log(kb(Zv[:, j]) + 1e-12)
            except np.linalg.LinAlgError:
                continue
    return sig(lo)


# ---------------------------------------------------------------- one imputed copy -> probabilities of every model
def run_copy(Xi, tr, va, y, cols, site, cont0, uq, ok_glm, harm, seed):
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import SplineTransformer
    if harm == 'combat':
        Xi = combat(Xi, tr, site, y, cont0)
    Xr, Xv, yr = Xi[tr], Xi[va], y[tr]
    mu, sd = Xr.mean(0), Xr.std(0)
    sd[sd == 0] = 1
    Zr, Zv = (Xr - mu) / sd, (Xv - mu) / sd
    ci = {c: i for i, c in enumerate(cols)}
    pre = [ci[c] for c in S.PRESPEC if c in ci and ok_glm[ci[c]]]
    nonsite = [j for j in range(len(cols)) if ok_glm[j] and not cols[j].startswith('SITE_ID_')]
    aic = S.forward_stepwise(Zr, yr, nonsite, 'aic')
    sites = np.unique(site)
    Sr = (site[tr][:, None] == sites[None, :]).astype(float)
    Sv = (site[va][:, None] == sites[None, :]).astype(float)
    out, used = {}, {}
    for model, hps in GRID.items():
        for hp in hps:
            key = (model, json.dumps(hp))
            if model.startswith('glmm'):
                fx = pre if model == 'glmm_pre' else aic
                A_r, A_v = np.hstack([Zr[:, fx], Sr]), np.hstack([Zv[:, fx], Sv])
                pen = np.concatenate([np.zeros(len(fx)), np.full(len(sites), 1 / hp['tau2'])])
                b = penalised_logit(A_r, yr, pen)
                out[key], used[key] = sig(b[0] + A_v @ b[1:]), len(fx)
            elif model.startswith('firth'):
                fx = pre if model == 'firth_pre' else aic
                b = firth_logit(Zr[:, fx], yr)
                out[key], used[key] = sig(b[0] + Zv[:, fx] @ b[1:]), len(fx)
            elif model == 'bayes':
                b = bayes_logit(Zr, yr, hp['s'])
                out[key], used[key] = sig(b[0] + Zv @ b[1:]), int(np.sum(np.abs(b[1:]) > 0.05))
            elif model == 'pcr':
                k = min(hp['k'], Zr.shape[1])
                pca = PCA(k, random_state=seed).fit(Zr)
                f = S.logit_fit(pca.transform(Zr), yr)
                out[key], used[key] = S.logit_predict(f, pca.transform(Zv)), k
            elif model == 'plsda':
                m = PLSRegression(n_components=hp['k'], scale=False).fit(Zr, yr)
                out[key], used[key] = np.clip(m.predict(Zv).ravel(), 0, 1), hp['k']
            elif model in ('glm_inter', 'rcs_inter'):
                kk = [ci[c] for c in KEY if c in ci]
                ii = [ci[c] for c in INTER if c in ci]
                prods_r = [Zr[:, a] * Zr[:, b] for n, a in enumerate(ii) for b in ii[n + 1:]]
                prods_v = [Zv[:, a] * Zv[:, b] for n, a in enumerate(ii) for b in ii[n + 1:]]
                sex = [ci['SEX_1']] if 'SEX_1' in ci else []
                if model == 'glm_inter':
                    A_r = np.column_stack([Zr[:, kk + sex]] + prods_r)
                    A_v = np.column_stack([Zv[:, kk + sex]] + prods_v)
                    f = S.logit_fit(A_r, yr)
                    out[key], used[key] = S.logit_predict(f, A_v), A_r.shape[1]
                else:
                    stf = SplineTransformer(n_knots=4, degree=3, knots='quantile', extrapolation='linear').fit(Zr[:, kk])
                    A_r = np.column_stack([stf.transform(Zr[:, kk]), Zr[:, sex]] + prods_r)
                    A_v = np.column_stack([stf.transform(Zv[:, kk]), Zv[:, sex]] + prods_v)
                    m2, s2 = A_r.mean(0), A_r.std(0)
                    s2[s2 == 0] = 1
                    m = S._lr(hp['C'], 0, seed).fit((A_r - m2) / s2, yr)
                    out[key], used[key] = m.predict_proba((A_v - m2) / s2)[:, 1], A_r.shape[1]
            elif model in ('glm_quad', 'glm_quad_full', 'firth_quad_full', 'qda_key'):
                iq = [ci[c] for c in ('VIQ', 'FIQ', 'PIQ')]
                fd = ci['func_mean_fd']
                if model == 'qda_key':
                    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
                    m = QuadraticDiscriminantAnalysis(reg_param=1e-3).fit(Zr[:, iq + [fd]], yr)
                    out[key], used[key] = m.predict_proba(Zv[:, iq + [fd]])[:, 1], 4
                    continue

                def design(Z):
                    v, f, p, d = Z[:, iq[0]], Z[:, iq[1]], Z[:, iq[2]], Z[:, fd]
                    if model == 'glm_quad':
                        return np.column_stack([v, f, p, d, v * v, f * f, v * f])
                    extra = [Z[:, ci[c]] for c in ('SEX_1', 'AGE_AT_SCAN') if c in ci]
                    return np.column_stack([v, f, p, d, v * v, f * f, p * p, v * f, v * p, f * p, d * d] + extra)

                A_r, A_v = design(Zr), design(Zv)
                if model == 'firth_quad_full':
                    b = firth_logit(A_r, yr)
                    out[key] = sig(b[0] + A_v @ b[1:])
                else:
                    out[key] = S.logit_predict(S.logit_fit(A_r, yr), A_v)
                used[key] = A_r.shape[1]
            elif model == 'kde_nb':
                idx = [j for j in np.argsort(uq) if uq[j] < hp['q'] and ok_glm[j]] or [int(np.argmin(uq))]
                out[key], used[key] = kde_nb_fit(Zr, yr, Zv, idx), len(idx)
            else:  # glm_pre / lasso / sgam from run_stats
                p, u, _ = S.fit_model(model, hp, Zr, yr, Zv, seed, cols, uq, ok_glm,
                                      np.array([len(np.unique(Zr[:, j])) > 10 for j in range(Zr.shape[1])]))
                out[key], used[key] = p, len(u)
    return out, used


def task(csv, feat, imp, harm, seed):
    sys.path.insert(0, LIB)
    warnings.filterwarnings('ignore')
    import abide_lab as L
    import run_val_improve as R
    from sklearn.metrics import accuracy_score, roc_auc_score
    t0 = time.time()
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)  # test indices are never used
    X, y = R.features(L, df, feat, tr)
    site = df['SITE_ID'].astype(str).to_numpy()
    Xraw = X.to_numpy(float)
    copies = [np.asarray(c, float) for c in R.imputations(L, X, tr, imp, seed)]
    keep = np.all([np.ptp(c[tr], axis=0) > 0 for c in copies], axis=0)
    cols = [c for c, k in zip(X.columns, keep) if k]
    copies = [c[:, keep] for c in copies]
    Xraw_r = Xraw[tr][:, keep]
    uq = S.univariate(Xraw_r, y[tr], cols)['q'].to_numpy()
    Xr0 = copies[0][tr]
    nuniq = np.array([len(np.unique(Xr0[:, j])) for j in range(Xr0.shape[1])])
    minor = np.array([min(np.sum(Xr0[:, j] == Xr0[:, j].max()), np.sum(Xr0[:, j] != Xr0[:, j].max()))
                      for j in range(Xr0.shape[1])])
    observed = (~np.isnan(Xraw_r)).mean(0) >= 0.5
    ok_glm = ((nuniq > 2) | (minor >= 10)) & observed
    cont0 = nuniq > 10
    acc_p, used = {}, {}
    for c in copies:
        o, u = run_copy(c, tr, va, y, cols, site, cont0, uq, ok_glm, harm, seed)
        for k, v in o.items():
            acc_p[k] = acc_p.get(k, 0) + v / len(copies)
        used = u
    rows, preds = [], {}
    for (model, hj), p in acc_p.items():
        rows.append(dict(feat=feat, imp=imp, harm=harm, model=model, hp=hj, seed=seed, n_used=used[(model, hj)],
                         val_acc=accuracy_score(y[va], p > 0.5), val_auc=roc_auc_score(y[va], p)))
        preds[(feat, f'{imp}|{harm}', model, hj, seed)] = (p, None)
    for r in rows:
        r['task_sec'] = time.time() - t0
    return rows, preds


def main():
    csv, out = sys.argv[1], sys.argv[2]
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    os.makedirs(out, exist_ok=True)
    jobs = [(f, i, h, s) for f in FEATS for i in IMPS for h in HARMS for s in range(5)]
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, *j) for j in jobs)
    d = pd.DataFrame([r for rr, _ in res for r in rr])
    d.to_csv(os.path.join(out, 'stats2_val.csv'), index=False)
    with open(os.path.join(out, 'stats2_preds.pkl'), 'wb') as fh:
        pickle.dump({k: v for _, pp in res for k, v in pp.items()}, fh)
    g = d.groupby(['feat', 'imp', 'harm', 'model', 'hp']).agg(auc=('val_auc', 'mean'), sd=('val_auc', 'std'),
                                                               acc=('val_acc', 'mean'), n=('seed', 'count')).reset_index()
    print(g.sort_values('auc', ascending=False).groupby('model').head(1).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
