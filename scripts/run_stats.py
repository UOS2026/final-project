"""Classical statistical classifiers (validation only, inductive): no neural nets, no trees, no foundation models.

Everything is estimated on the training split of each seed (222 subjects): imputation, standardisation, the
univariate tests, variable selection and the model coefficients. The validation split is only scored. Test is never
used.

Univariate tests (training rows only, observed values only, before imputation):
  continuous column  Welch t-test, effect = Cohen's d (ASD - TC)
  binary column      Fisher exact test, effect = log odds ratio (0.5 added to each cell)
  multiple testing   Benjamini-Hochberg FDR -> q-value
  columns observed in fewer than half of the training rows are not tested (and not used by the GLM / LDA / QDA)

Models (columns standardised with training-split mean and SD):
  glm_pre   logistic regression (maximum likelihood, IRLS) on a fixed clinical set: age, sex, FIQ, VIQ, PIQ, mean FD,
            eyes open, right-handed. Chosen before looking at any result.
  glm_fdr   logistic regression on the columns with q < q0 (q0 = .05 / .10 / .20)
  glm_aic   forward stepwise logistic regression, add a column while AIC falls
  glm_bic   the same with BIC (stricter)
  lda_fdr   Fisher LDA (no shrinkage) on the q < .10 columns
  qda_fdr   QDA on the q < .10 columns
  gnb       Gaussian naive Bayes on all columns; gnb_fdr on the q < .10 columns
  l2        ridge logistic regression
  lasso     L1 logistic regression; enet elastic net (l1_ratio .5)
  alasso    adaptive lasso (Zou 2006): columns rescaled by |ridge coef|, then L1
  sgam      additive logistic model: cubic B-splines (5 knots) on continuous columns, elastic-net penalty

Usage: python -I run_stats.py <abide.csv> <out_dir> [n_jobs]
Writes <out_dir>/stats_val.csv (one row per model x seed), stats_preds.pkl (keys (feat, imp, model, hp_json, seed)
-> (val_prob, None)), stats_univariate.csv (tests per seed) and stats_glm_coefs.csv (coefficients of the GLMs).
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

FEATS = ('F1 clean', 'F3 clean+ind+derived')
IMPS = ('median', 'miceclip')
PRESPEC = ['AGE_AT_SCAN', 'SEX_1', 'FIQ', 'VIQ', 'PIQ', 'func_mean_fd', 'EYE_STATUS_AT_SCAN_1',
           'HANDEDNESS_CATEGORY_R']
GRID = {
    'glm_pre': [{}],
    'glm_fdr': [{'q': q} for q in (0.05, 0.1, 0.2)],
    'glm_aic': [{}],
    'glm_bic': [{}],
    'lda_fdr': [{'q': 0.1}],
    'qda_fdr': [{'q': 0.1}],
    'gnb': [{}],
    'gnb_fdr': [{'q': 0.1}],
    'l2': [{'C': c} for c in (0.003, 0.01, 0.03, 0.1, 0.3)],
    'lasso': [{'C': c} for c in (0.01, 0.03, 0.1, 0.3, 1.0)],
    'enet': [{'C': c} for c in (0.01, 0.03, 0.1, 0.3, 1.0)],
    'alasso': [{'C': c} for c in (0.03, 0.1, 0.3, 1.0)],
    'sgam': [{'C': c} for c in (0.01, 0.03, 0.1, 0.3)],
}


# ---------------------------------------------------------------- logistic regression by maximum likelihood (IRLS)
def logit_fit(X, y, ridge=1e-8, max_iter=100):
    """Unpenalised logistic regression (a 1e-8 ridge only keeps the Hessian invertible).
    Returns dict(b, se, ll, ok); b[0] is the intercept. ok is False on non-convergence or (quasi-)separation."""
    n = len(y)
    Xd = np.column_stack([np.ones(n), X])
    b = np.zeros(Xd.shape[1])
    ok = False
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xd @ b, -30, 30)))
        W = p * (1 - p)
        H = Xd.T @ (Xd * W[:, None]) + ridge * np.eye(Xd.shape[1])
        g = Xd.T @ (y - p) - ridge * b
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            ok = True
            break
    p = np.clip(1.0 / (1.0 + np.exp(-np.clip(Xd @ b, -30, 30))), 1e-12, 1 - 1e-12)
    ll = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    try:
        se = np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None))
    except np.linalg.LinAlgError:
        se, ok = np.full(len(b), np.nan), False
    if not np.all(np.isfinite(b)) or np.max(np.abs(b[1:]), initial=0) > 15:
        ok = False
    return dict(b=b, se=se, ll=ll, ok=ok)


def logit_predict(fit, X):
    return 1.0 / (1.0 + np.exp(-np.clip(fit['b'][0] + X @ fit['b'][1:], -30, 30)))


def forward_stepwise(Z, y, cand, crit='aic', max_vars=25):
    n = len(y)
    pen = 2.0 if crit == 'aic' else np.log(n)
    chosen = []
    best = -2 * logit_fit(Z[:, []], y)['ll'] + pen
    while len(chosen) < max_vars:
        trial = []
        for j in cand:
            if j in chosen:
                continue
            f = logit_fit(Z[:, chosen + [j]], y)
            if f['ok']:
                trial.append((-2 * f['ll'] + pen * (len(chosen) + 2), j))
        if not trial:
            break
        val, j = min(trial)
        if val >= best - 1e-9:
            break
        best, chosen = val, chosen + [j]
    return chosen


# ---------------------------------------------------------------- univariate tests on the training rows
def bh_q(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.clip(q, 0, 1)
    return out


def univariate(Xraw, y, cols):
    from scipy.stats import fisher_exact, ttest_ind
    rows = []
    for j, c in enumerate(cols):
        v = Xraw[:, j]
        m = ~np.isnan(v)
        a, b = v[m & (y == 1)], v[m & (y == 0)]
        vals = np.unique(v[m])
        if m.sum() < 0.5 * len(v) or len(a) < 5 or len(b) < 5 or len(vals) < 2:  # mostly missing: not tested
            rows.append(dict(var=c, test='skip', n_obs=int(m.sum()), effect=np.nan, p=1.0))
            continue
        if len(vals) == 2:  # binary
            hi = vals.max()
            t = np.array([[np.sum(a == hi), np.sum(a != hi)], [np.sum(b == hi), np.sum(b != hi)]], float)
            p = fisher_exact(t)[1]
            eff = np.log(((t[0, 0] + .5) * (t[1, 1] + .5)) / ((t[0, 1] + .5) * (t[1, 0] + .5)))
            rows.append(dict(var=c, test='fisher', n_obs=int(m.sum()), effect=eff, p=p))
        else:
            p = ttest_ind(a, b, equal_var=False).pvalue
            sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
            rows.append(dict(var=c, test='welch_t', n_obs=int(m.sum()), effect=(a.mean() - b.mean()) / sd if sd > 0
                             else 0.0, p=p))
    u = pd.DataFrame(rows)
    u['q'] = bh_q(u['p'].fillna(1.0).to_numpy())
    return u


# ---------------------------------------------------------------- one model
def _lr(C, l1r, seed):
    from sklearn.linear_model import LogisticRegression
    if l1r == 0:
        return LogisticRegression(C=C, max_iter=5000, random_state=seed)
    return LogisticRegression(C=C, l1_ratio=l1r, solver='saga', max_iter=20000, random_state=seed)


def fit_model(model, hp, Zr, yr, Zv, seed, cols, uq, ok_glm, cont):
    """Returns (val_prob, names of the columns used or kept, coefficient table or None)."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.naive_bayes import GaussianNB
    from sklearn.preprocessing import SplineTransformer, StandardScaler

    def fdr_set(q):
        s = [j for j in np.argsort(uq) if uq[j] < q and ok_glm[j]]
        return s if s else [int(np.argmin(np.where(ok_glm, uq, np.inf)))]

    def glm_on(idx):
        f = logit_fit(Zr[:, idx], yr)
        coef = pd.DataFrame(dict(var=['(intercept)'] + [cols[j] for j in idx], coef=f['b'], se=f['se']))
        return logit_predict(f, Zv[:, idx]), [cols[j] for j in idx], coef, f['ok']

    if model.startswith('glm_'):
        if model == 'glm_pre':
            idx = [cols.index(c) for c in PRESPEC if c in cols and ok_glm[cols.index(c)]]
        elif model == 'glm_fdr':
            idx = fdr_set(hp['q'])
        else:
            idx = forward_stepwise(Zr, yr, [j for j in range(len(cols)) if ok_glm[j]], model[4:])
        p, used, coef, ok = glm_on(idx)
        return p, used, coef
    if model in ('lda_fdr', 'qda_fdr', 'gnb_fdr'):
        idx = fdr_set(hp['q'])
        m = {'lda_fdr': LinearDiscriminantAnalysis(), 'qda_fdr': QuadraticDiscriminantAnalysis(reg_param=1e-3),
             'gnb_fdr': GaussianNB()}[model].fit(Zr[:, idx], yr)
        return m.predict_proba(Zv[:, idx])[:, 1], [cols[j] for j in idx], None
    if model == 'gnb':
        return GaussianNB().fit(Zr, yr).predict_proba(Zv)[:, 1], cols, None
    if model in ('l2', 'lasso', 'enet'):
        m = _lr(hp['C'], {'l2': 0, 'lasso': 1.0, 'enet': 0.5}[model], seed).fit(Zr, yr)
        return m.predict_proba(Zv)[:, 1], [c for c, w in zip(cols, m.coef_[0]) if w != 0], None
    if model == 'alasso':
        w = np.abs(_lr(0.1, 0, seed).fit(Zr, yr).coef_[0]) + 1e-6
        m = _lr(hp['C'], 1.0, seed).fit(Zr * w, yr)
        return m.predict_proba(Zv * w)[:, 1], [c for c, k in zip(cols, m.coef_[0]) if k != 0], None
    if model == 'sgam':
        st = SplineTransformer(n_knots=5, degree=3, knots='quantile', extrapolation='linear').fit(Zr[:, cont])
        Br = np.hstack([st.transform(Zr[:, cont]), Zr[:, ~cont]])
        Bv = np.hstack([st.transform(Zv[:, cont]), Zv[:, ~cont]])
        s2 = StandardScaler().fit(Br)
        m = _lr(hp['C'], 0.5, seed).fit(s2.transform(Br), yr)
        return m.predict_proba(s2.transform(Bv))[:, 1], [], None
    raise ValueError(model)


def task(csv, feat, imp, seed):
    sys.path.insert(0, LIB)
    warnings.filterwarnings('ignore')
    import abide_lab as L
    import run_val_improve as R
    from sklearn.metrics import accuracy_score, roc_auc_score
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)  # test indices are never used
    X, y = R.features(L, df, feat, tr)
    cols0 = list(X.columns)
    Xraw = X.to_numpy(float)
    Xi = np.asarray(R.imputations(L, X, tr, imp, seed)[0], float)
    keep = np.ptp(Xi[tr], axis=0) > 0
    cols = [c for c, k in zip(cols0, keep) if k]
    Xr, Xv, Xraw_r = Xi[tr][:, keep], Xi[va][:, keep], Xraw[tr][:, keep]
    yr, yv = y[tr], y[va]
    mu, sd = Xr.mean(0), Xr.std(0)
    Zr, Zv = (Xr - mu) / sd, (Xv - mu) / sd
    uni = univariate(Xraw_r, yr, cols)
    uq = uni['q'].to_numpy()
    nuniq = np.array([len(np.unique(Xr[:, j])) for j in range(Xr.shape[1])])
    cont = nuniq > 10
    # binary columns with fewer than 10 subjects on either side are left out of the unpenalised GLMs (separation)
    minor = np.array([min(np.sum(Xr[:, j] == Xr[:, j].max()), np.sum(Xr[:, j] != Xr[:, j].max())) for j in
                      range(Xr.shape[1])])
    # columns observed in fewer than half of the training rows (WISC-IV, BMI, AGE_AT_MPRAGE) are mostly imputed
    # values; they are not tested and not offered to the GLM / LDA / QDA (their MISS_ flags still are, in F3)
    observed = (~np.isnan(Xraw_r)).mean(0) >= 0.5
    ok_glm = ((nuniq > 2) | (minor >= 10)) & observed
    uni = uni.assign(feat=feat, imp=imp, seed=seed)
    rows, preds, coefs = [], {}, []
    for model, hps in GRID.items():
        for hp in hps:
            t0 = time.time()
            p, used, coef = fit_model(model, hp, Zr, yr, Zv, seed, cols, uq, ok_glm, cont)
            hj = json.dumps(hp)
            rows.append(dict(feat=feat, imp=imp, model=model, hp=hj, seed=seed, n_used=len(used),
                             used='|'.join(used) if model.startswith(('glm', 'lda', 'qda', 'gnb_')) else '',
                             val_acc=accuracy_score(yv, p > 0.5), val_auc=roc_auc_score(yv, p), sec=time.time() - t0))
            preds[(feat, imp, model, hj, seed)] = (p, None)
            if coef is not None:
                coefs.append(coef.assign(feat=feat, imp=imp, model=model, hp=hj, seed=seed))
    return rows, preds, uni, (pd.concat(coefs) if coefs else None)


def main():
    csv, out = sys.argv[1], sys.argv[2]
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    os.makedirs(out, exist_ok=True)
    jobs = [(f, i, s) for f in FEATS for i in IMPS for s in range(5)]
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, f, i, s) for f, i, s in jobs)
    d = pd.DataFrame([r for rr, *_ in res for r in rr])
    d.to_csv(os.path.join(out, 'stats_val.csv'), index=False)
    with open(os.path.join(out, 'stats_preds.pkl'), 'wb') as fh:
        pickle.dump({k: v for _, pp, *_ in res for k, v in pp.items()}, fh)
    pd.concat([u for *_, u, _ in res]).to_csv(os.path.join(out, 'stats_univariate.csv'), index=False)
    pd.concat([c for *_, c in res if c is not None]).to_csv(os.path.join(out, 'stats_glm_coefs.csv'), index=False)
    g = d.groupby(['feat', 'imp', 'model', 'hp']).agg(auc=('val_auc', 'mean'), sd=('val_auc', 'std'),
                                                       acc=('val_acc', 'mean'), n_used=('n_used', 'mean'),
                                                       n=('seed', 'count')).reset_index()
    print(g.sort_values('auc', ascending=False).groupby('model').head(1).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
