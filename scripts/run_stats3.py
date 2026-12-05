"""Six further statistical approaches (validation only, inductive). Run with ABIDE_LEAKFREE=1 for the leak-free inputs.

Every choice inside a method (fractional-polynomial powers, shrinkage, weights) is made on the 222 training rows of
the seed (deviance or 5-fold out-of-fold AUROC); validation rows are only scored; test rows are never used.

  glmq        reference: the quadratic-IQ GLM of run_stats2 (VIQ, FIQ, PIQ, mean FD + VIQ^2, FIQ^2, VIQ*FIQ),
              F1 features, median or MICE-clip imputation
  mfp         multivariable fractional polynomials (Royston & Sauerbrei): per continuous variable linear, FP1 or FP2
              with powers {-2, -1, -.5, 0 (log), .5, 1, 2, 3}, closed test on the training deviance (FP2 vs linear
              chi2_3, FP2 vs FP1 chi2_2, FP1 vs linear chi2_1), two backfitting cycles. Sets: key4 = VIQ, FIQ, PIQ,
              mean FD; key6 = key4 + age + sex (sex linear)
  rda         regularised discriminant analysis (Friedman 1989): Sigma_k(l, g) = (1-g)[(1-l) S_k + l S_pooled]
              + g tr/p I; (l, g) from 5-fold OOF AUROC on the training rows. log FD, log age
  pattern     missing-data pattern submodels (Mercaldo & Blume 2020): for each validation subject, the quadratic GLM is
              refit on the training subjects who have the same IQ/FD variables observed, with only those terms; no
              imputation. Fallback to glmq (median) when fewer than 40 training subjects qualify
  glmq_avg    the 12 glm_quad variants of run_stats2 (F1/F3 x median/MICE-clip/mi5 x none/ComBat) averaged with
              (a) equal weights, (b) weights exp(-dev/2) from the training deviance (equal parameter counts, so this
              is the BIC weight), (c) the single variant with the best 5-fold OOF AUROC on the training rows
  gauss       generative Gaussian classifier: class-conditional multivariate normal fit by EM on the raw (unimputed)
              training values; missing variables are integrated out exactly (marginal of the normal); covariance
              shrunk towards the pooled one by l from 5-fold OOF AUROC. key4 (log FD) or key6 (+ log age, sex as a
              class-conditional Bernoulli factor)
  rank_glm_rf rank average (weight .5, fixed beforehand) of glmq_avg(a) and the final-RF recipe on the same inputs

Usage (from final/): [ABIDE_LEAKFREE=1] python -I scripts/run_stats3.py data_option3/abide.csv <out_dir> [n_jobs]
"""
import itertools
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

POWERS = (-2, -1, -0.5, 0, 0.5, 1, 2, 3)
KEY4 = ['VIQ', 'FIQ', 'PIQ', 'func_mean_fd']
KEY6 = KEY4 + ['AGE_AT_SCAN', 'SEX_1']


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p)


def folds(y, seed, k=5):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


# ------------------------------------------------------------------ quadratic GLM
def quad_design(Z, idx):
    v, f, p, d = (Z[:, idx[c]] for c in KEY4)
    return np.column_stack([v, f, p, d, v * v, f * f, v * f])


def standardise(Xr, Xv):
    mu, sd = Xr.mean(0), Xr.std(0)
    sd[sd == 0] = 1
    return (Xr - mu) / sd, (Xv - mu) / sd


def glmq(S, Xi, tr, va, y, cols):
    idx = {c: cols.index(c) for c in KEY4}
    Zr, Zv = standardise(Xi[tr], Xi[va])
    f = S.logit_fit(quad_design(Zr, idx), y[tr])
    return S.logit_predict(f, quad_design(Zv, idx)), f


# ------------------------------------------------------------------ fractional polynomials
def fp_terms(x, powers):
    out, prev = [], None
    for p in powers:
        t = np.log(x) if p == 0 else x ** p
        if p == prev:  # repeated power: x^p log x
            t = t * np.log(x)
        out.append(t)
        prev = p
    return out


def mfp(S, Xr, Xv, yr, cont):
    """Xr, Xv: columns already shifted to be positive (cont) or binary. Returns val probabilities."""
    from scipy.stats import chi2
    p_ = Xr.shape[1]
    choice = {j: (1,) for j in cont}

    def design(X, ch):
        cols = []
        for j in range(p_):
            cols += fp_terms(X[:, j], ch[j]) if j in ch else [X[:, j]]
        A = np.column_stack(cols)
        return A

    def dev(ch):
        A = design(Xr, ch)
        m, s = A.mean(0), A.std(0)
        s[s == 0] = 1
        return -2 * S.logit_fit((A - m) / s, yr)['ll']

    for _ in range(2):  # backfitting cycles
        for j in cont:
            res = {}
            for pw in [(1,)] + [(a,) for a in POWERS] + list(itertools.combinations_with_replacement(POWERS, 2)):
                res[pw] = dev({**choice, j: pw})
            lin = res[(1,)]
            fp1 = min(((k, v) for k, v in res.items() if len(k) == 1), key=lambda kv: kv[1])
            fp2 = min(((k, v) for k, v in res.items() if len(k) == 2), key=lambda kv: kv[1])
            if lin - fp2[1] > chi2.ppf(.95, 3):
                choice[j] = fp2[0] if fp1[1] - fp2[1] > chi2.ppf(.95, 2) else fp1[0]
            elif lin - fp1[1] > chi2.ppf(.95, 1):
                choice[j] = fp1[0]
            else:
                choice[j] = (1,)
    A_r, A_v = design(Xr, choice), design(Xv, choice)
    m, s = A_r.mean(0), A_r.std(0)
    s[s == 0] = 1
    f = S.logit_fit((A_r - m) / s, yr)
    return S.logit_predict(f, (A_v - m) / s), {int(j): list(choice[j]) for j in cont}


def positive(Xr, Xv, cont):
    Xr, Xv = Xr.copy(), Xv.copy()
    for j in cont:
        lo, sd = Xr[:, j].min(), Xr[:, j].std() or 1.0
        Xr[:, j] = (Xr[:, j] - lo) / sd + 1
        Xv[:, j] = np.clip((Xv[:, j] - lo) / sd + 1, 0.1, None)
    return Xr, Xv


# ------------------------------------------------------------------ RDA
def rda_fit(Xr, yr, lam, gam):
    p = Xr.shape[1]
    mus, covs, pri = [], [], []
    pooled = np.zeros((p, p))
    for k in (0, 1):
        Xk = Xr[yr == k]
        mus.append(Xk.mean(0))
        covs.append(np.cov(Xk, rowvar=False))
        pooled += (len(Xk) - 1) * covs[-1]
        pri.append(len(Xk) / len(yr))
    pooled /= len(yr) - 2
    out = []
    for k in (0, 1):
        Sk = (1 - lam) * covs[k] + lam * pooled
        Sk = (1 - gam) * Sk + gam * np.trace(Sk) / p * np.eye(p) + 1e-6 * np.eye(p)
        out.append((mus[k], Sk))
    return out, np.log(pri[1] / pri[0])


def gauss_logpdf(X, mu, Sig):
    d = X - mu
    sign, logdet = np.linalg.slogdet(Sig)
    return -0.5 * (np.einsum('ij,jk,ik->i', d, np.linalg.inv(Sig), d) + logdet + len(mu) * np.log(2 * np.pi))


def rda_predict(model, Xv):
    (m0, S0), (m1, S1) = model[0]
    return sig(gauss_logpdf(Xv, m1, S1) - gauss_logpdf(Xv, m0, S0) + model[1])


def cv_choice(fit_pred, grid, Xr, yr, seed):
    """Pick the grid point with the best mean 5-fold OOF AUROC on the training rows."""
    best, best_g = -1, None
    fl = folds(yr, seed)
    for g in grid:
        oof = np.zeros(len(yr))
        for a, b in fl:
            oof[b] = fit_pred(Xr[a], yr[a], Xr[b], g)
        s = auc(yr, oof)
        if s > best:
            best, best_g = s, g
    return best_g, best


# ------------------------------------------------------------------ Gaussian generative model with missing values
def em_mvn(X, n_iter=60):
    """Mean and covariance of a multivariate normal from rows with missing values (EM, MAR)."""
    X = X[~np.all(np.isnan(X), 1)]
    n, p = X.shape
    mu = np.nanmean(X, 0)
    Sig = np.diag(np.nanvar(X, 0) + 1e-6)
    for _ in range(n_iter):
        S1, S2 = np.zeros(p), np.zeros((p, p))
        for x in X:
            o = ~np.isnan(x)
            m = ~o
            xh = x.copy()
            C = np.zeros((p, p))
            if m.any():
                Soo_inv = np.linalg.inv(Sig[np.ix_(o, o)])
                K = Sig[np.ix_(m, o)] @ Soo_inv
                xh[m] = mu[m] + K @ (x[o] - mu[o])
                C[np.ix_(m, m)] = Sig[np.ix_(m, m)] - K @ Sig[np.ix_(o, m)]
            S1 += xh
            S2 += np.outer(xh, xh) + C
        mu_new = S1 / n
        Sig = S2 / n - np.outer(mu_new, mu_new) + 1e-6 * np.eye(p)
        if np.max(np.abs(mu_new - mu)) < 1e-6:
            mu = mu_new
            break
        mu = mu_new
    return mu, Sig, n


def gauss_fit(Xr, yr, lam, sex_r=None):
    par = [em_mvn(Xr[yr == k]) for k in (0, 1)]
    n0, n1 = par[0][2], par[1][2]
    pooled = ((n0 - 1) * par[0][1] + (n1 - 1) * par[1][1]) / (n0 + n1 - 2)
    comps = [(mu, (1 - lam) * S + lam * pooled) for mu, S, _ in par]
    sex = None
    if sex_r is not None:  # class-conditional Bernoulli with a +1 smoothing
        sex = [(np.nansum(sex_r[yr == k]) + 1) / (np.sum(~np.isnan(sex_r[yr == k])) + 2) for k in (0, 1)]
    return comps, np.log(np.mean(yr) / (1 - np.mean(yr))), sex


def gauss_predict(model, Xv, sex_v=None):
    comps, prior, sex = model
    lo = np.full(len(Xv), prior)
    for i, x in enumerate(Xv):
        o = ~np.isnan(x)
        if o.any():
            ll = [gauss_logpdf(x[o][None], mu[o], S[np.ix_(o, o)])[0] for mu, S in comps]
            lo[i] += ll[1] - ll[0]
    if sex is not None and sex_v is not None:
        s = sex_v
        ok = ~np.isnan(s)
        lo[ok] += np.where(s[ok] == 1, np.log(sex[1] / sex[0]), np.log((1 - sex[1]) / (1 - sex[0])))
    return sig(lo)


# ------------------------------------------------------------------ final-RF recipe (same inputs)
def final_rf(L, df, tr, va, y, seed):
    from sklearn.ensemble import RandomForestClassifier
    import leakfree as LF
    from run_rf_focus import FEAT, apply_iqdev, iqdev_stats
    from run_val_grid import FEATURES
    d = LF.leakfree_df(df, tr) if LF.enabled() else df
    X, _ = L.preprocess_v2(d, **FEATURES[FEAT])
    if LF.enabled():
        X = X[LF.leakfree_cols(X.columns)]
    cols = list(X.columns)
    Xa = X.to_numpy(float)
    Xi = L.apply_imputer(L.fit_imputer(Xa[tr], 'missforest'), Xa, 'missforest')
    Z, _ = apply_iqdev(Xi, cols, iqdev_stats(Xi, cols, tr, y))
    rf = RandomForestClassifier(1000, min_samples_leaf=5, max_features='sqrt', max_samples=0.5, criterion='entropy',
                                random_state=seed, n_jobs=1).fit(Z[tr], y[tr])
    return rf.predict_proba(Z[va])[:, 1]


def rank01(p):
    from scipy.stats import rankdata
    return rankdata(p) / len(p)


# ------------------------------------------------------------------ one seed
def task(csv, seed):
    sys.path.insert(0, LIB)
    warnings.filterwarnings('ignore')
    import abide_lab as L
    import leakfree as LF
    import run_stats as S
    import run_stats2 as S2
    import run_val_improve as R
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    yr = y[tr]
    out = {}  # (method, variant) -> val probabilities
    info = {}

    # imputed F1 copies
    X1, _ = R.features(L, df, 'F1 clean', tr)
    cols1 = list(X1.columns)
    imp = {i: np.asarray(R.imputations(L, X1, tr, i, seed)[0], float) for i in ('median', 'miceclip')}
    for i, Xi in imp.items():
        out[('glmq', i)], _ = glmq(S, Xi, tr, va, y, cols1)

        # MFP
        for vs, names in (('key4', KEY4), ('key6', KEY6)):
            jj = [cols1.index(c) for c in names]
            cont = [k for k, c in enumerate(names) if c != 'SEX_1']
            Xr, Xv = positive(Xi[tr][:, jj], Xi[va][:, jj], cont)
            out[('mfp', f'{i}|{vs}')], info[('mfp', f'{i}|{vs}')] = mfp(S, Xr, Xv, yr, cont)

        # RDA (log FD / log age after the min-max scaling of the notebook preprocessing)
        for vs, names in (('key4', KEY4), ('key6', KEY6)):
            jj = [cols1.index(c) for c in names]
            A = Xi[:, jj].copy()
            for k, c in enumerate(names):
                if c in ('func_mean_fd', 'AGE_AT_SCAN'):
                    A[:, k] = np.log(A[:, k] + 0.01)
            Zr, Zv = standardise(A[tr], A[va])
            grid = [(l, g) for l in (0, .25, .5, .75, 1) for g in (0, .1, .3)]
            fp = lambda a, b, c, g: rda_predict(rda_fit(a, b, *g), c)  # noqa: E731
            g, s = cv_choice(fp, grid, Zr, yr, seed)
            out[('rda', f'{i}|{vs}')] = rda_predict(rda_fit(Zr, yr, *g), Zv)
            info[('rda', f'{i}|{vs}')] = dict(lam=g[0], gam=g[1], oof=round(s, 3))

    # raw (unimputed) values, after the leak-free rule when enabled
    d = LF.leakfree_df(df, tr) if LF.enabled() else df
    raw = np.array(d[KEY4].astype(float).to_numpy(), copy=True)  # pandas may hand back a read-only view
    raw[:, 3] = np.log(raw[:, 3])
    age = np.log(np.array(d['AGE_AT_SCAN'].astype(float).to_numpy(), copy=True))
    sex = (d['SEX'].astype(float).to_numpy() == 1).astype(float)

    # pattern submodels for the quadratic GLM
    base = out[('glmq', 'median')]
    obs = ~np.isnan(raw)
    p_pat = np.array(base, float)
    n_fb = 0
    cache = {}
    for n_i, v in enumerate(va):
        o = tuple(obs[v])
        if o not in cache:
            rows = tr[np.all(obs[tr][:, list(o)], 1)] if any(o) else tr[:0]
            if len(rows) < 40 or not any(o):
                cache[o] = None
            else:
                oi = [k for k in range(4) if o[k]]
                mu, sd = raw[rows][:, oi].mean(0), raw[rows][:, oi].std(0) + 1e-9

                def des(Zo, oi=oi):
                    cols = [Zo[:, a] for a in range(len(oi))]
                    pos = {c: a for a, c in enumerate(oi)}
                    if 0 in pos:
                        cols.append(Zo[:, pos[0]] ** 2)
                    if 1 in pos:
                        cols.append(Zo[:, pos[1]] ** 2)
                    if 0 in pos and 1 in pos:
                        cols.append(Zo[:, pos[0]] * Zo[:, pos[1]])
                    return np.column_stack(cols)
                f = S.logit_fit(des((raw[rows][:, oi] - mu) / sd), y[rows])
                cache[o] = (oi, mu, sd, des, f)
        c = cache[o]
        if c is None:
            n_fb += 1
            continue
        oi, mu, sd, des, f = c
        p_pat[n_i] = S.logit_predict(f, des(((raw[v, oi] - mu) / sd)[None]))[0]
    out[('pattern', 'median_fallback')] = p_pat
    info[('pattern', 'median_fallback')] = dict(n_fallback=n_fb, n_patterns=len(cache))

    # Gaussian generative model, missing values integrated out
    for vs in ('key4', 'key6'):
        A = raw if vs == 'key4' else np.column_stack([raw, age])
        mu, sd = np.nanmean(A[tr], 0), np.nanstd(A[tr], 0)
        Z = (A - mu) / sd
        sx = sex if vs == 'key6' else None

        def fp(a, b, c, lam, idx_a=None):
            return gauss_predict(gauss_fit(a, b, lam), c)
        best, best_l = -1, None
        for lam in (0, .25, .5, .75, 1):
            oof = np.zeros(len(tr))
            for a, b in folds(yr, seed):
                m = gauss_fit(Z[tr][a], yr[a], lam, None if sx is None else sx[tr][a])
                oof[b] = gauss_predict(m, Z[tr][b], None if sx is None else sx[tr][b])
            s = auc(yr, oof)
            if s > best:
                best, best_l = s, lam
        m = gauss_fit(Z[tr], yr, best_l, None if sx is None else sx[tr])
        out[('gauss', vs)] = gauss_predict(m, Z[va], None if sx is None else sx[va])
        info[('gauss', vs)] = dict(lam=best_l, oof=round(best, 3))

    # the 12 glm_quad variants of run_stats2, with training-only weights
    site = df['SITE_ID'].astype(str).to_numpy()
    preds, devs, oofs = {}, {}, {}
    for feat in S2.FEATS:
        X, _ = R.features(L, df, feat, tr)
        copies = [np.asarray(c, float) for c in R.imputations(L, X, tr, 'mi5', seed)]
        single = {i: [np.asarray(R.imputations(L, X, tr, i, seed)[0], float)] for i in ('median', 'miceclip')}
        for i, cps in {**single, 'mi5': copies}.items():
            keep = np.all([np.ptp(c[tr], axis=0) > 0 for c in cps], axis=0)
            cols = [c for c, k in zip(X.columns, keep) if k]
            cps = [c[:, keep] for c in cps]
            for harm in S2.HARMS:
                pv, dv, oof = np.zeros(len(va)), 0.0, np.zeros(len(tr))
                for c in cps:
                    if harm == 'combat':
                        nuniq = np.array([len(np.unique(c[tr][:, j])) for j in range(c.shape[1])])
                        c = S2.combat(c, tr, site, y, nuniq > 10)
                    p, f = glmq(S, c, tr, va, y, cols)
                    pv += p / len(cps)
                    dv += -2 * f['ll'] / len(cps)
                    idx = {k: cols.index(k) for k in KEY4}
                    Zr, _ = standardise(c[tr], c[va])
                    A = quad_design(Zr, idx)
                    for a, b in folds(yr, seed):
                        oof[b] += S.logit_predict(S.logit_fit(A[a], yr[a]), A[b]) / len(cps)
                key = f'{feat.split()[0]}|{i}|{harm}'
                preds[key], devs[key], oofs[key] = pv, dv, auc(yr, oof)
    keys = sorted(preds)
    P = np.column_stack([preds[k] for k in keys])
    dv = np.array([devs[k] for k in keys])
    w = np.exp(-(dv - dv.min()) / 2)
    w /= w.sum()
    out[('glmq_avg', 'equal')] = P.mean(1)
    out[('glmq_avg', 'bic_weight')] = P @ w
    best = max(keys, key=lambda k: oofs[k])
    out[('glmq_avg', 'oof_best')] = preds[best]
    info[('glmq_avg', 'bic_weight')] = dict(top=keys[int(np.argmax(w))], w_max=round(float(w.max()), 3))
    info[('glmq_avg', 'oof_best')] = dict(variant=best, oof=round(oofs[best], 3))
    for k in keys:
        out[('glmq_variant', k)] = preds[k]

    # rank average with the final-RF recipe on the same inputs
    p_rf = final_rf(L, df, tr, va, y, seed)
    out[('final_rf', 'same_inputs')] = p_rf
    out[('rank_glm_rf', 'w.5')] = 0.5 * rank01(out[('glmq_avg', 'equal')]) + 0.5 * rank01(p_rf)

    from sklearn.metrics import accuracy_score
    rows = []
    for (m, v), p in out.items():
        rows.append(dict(method=m, variant=v, seed=seed, val_auc=auc(y[va], p),
                         val_acc=accuracy_score(y[va], p > 0.5) if m != 'rank_glm_rf' else np.nan,
                         info=json.dumps(info.get((m, v), {}))))
    return rows, {(m, v, seed): p for (m, v), p in out.items()}


def main():
    csv, out = sys.argv[1], sys.argv[2]
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    os.makedirs(out, exist_ok=True)
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, s) for s in range(5))
    d = pd.DataFrame([r for rr, _ in res for r in rr])
    d.to_csv(os.path.join(out, 'stats3_val.csv'), index=False)
    with open(os.path.join(out, 'stats3_preds.pkl'), 'wb') as fh:
        pickle.dump({k: v for _, pp in res for k, v in pp.items()}, fh)
    g = d.groupby(['method', 'variant']).agg(auc=('val_auc', 'mean'), sd=('val_auc', 'std'),
                                             acc=('val_acc', 'mean')).reset_index()
    pd.set_option('display.width', 200)
    print(g.sort_values('auc', ascending=False).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
