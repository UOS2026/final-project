# ===================================================================================================
# 소연 방식 (팀 test 후보 (c), leak-free S + T + H) — soyeon 브랜치 scripts/에서 그대로 옮긴 코드
#   abide_lab.py (preprocess_v2, imputers) · leakfree.py · run_stats.py (logit_fit) · run_stats2.py (combat)
#   run_stats3.py (glmq, glmq_avg, pattern, final_rf) · run_rf_focus.py (IQ deviation) · run_hier_gen.py (H)
# 한 seed의 학습 행(fit_rows)으로만 학습하고 pred_rows를 예측한다. 검증·테스트 라벨은 쓰지 않는다.
# 바꾼 점은 하나: 각 멤버를 (fit_rows, pred_rows) 함수로 묶어, 학습 행 안 5-fold OOF 예측도 같은 코드로 만든다.
# ===================================================================================================
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

STH_KEY4 = ['VIQ', 'FIQ', 'PIQ', 'func_mean_fd']
STH_TT = ('FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE')


# ---------------------------------------------------------------- abide_lab.py
def sth_column_lists(df_raw):
    num = (['AGE_AT_SCAN', 'HANDEDNESS_SCORES', 'FIQ', 'VIQ', 'PIQ', 'AGE_AT_MPRAGE', 'BMI']
           + [c for c in df_raw.columns if c.startswith('WISC_IV_')]
           + [c for c in df_raw.columns if c.startswith(('anat_', 'func_'))])
    cat = ['SITE_ID', 'SEX', 'HANDEDNESS_CATEGORY', 'FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE',
           'EYE_STATUS_AT_SCAN', 'qc_rater_1', 'qc_anat_rater_2', 'qc_func_rater_2', 'qc_anat_rater_3',
           'qc_func_rater_3']
    return num, cat


def sth_clean_cat(s):
    s = s.astype('string').str.strip()
    return s.mask(s.isin(['-9999', '-9999.0', 'nan', '']))


def sth_preprocess_v2(df, clean_cats=True, derived=True, indicators=True):
    num_cols, cat_cols = sth_column_lists(df)
    num = df[num_cols].astype(float).copy()
    if derived:
        num['VIQ_minus_PIQ'] = num['VIQ'] - num['PIQ']
        num['FIQ_minus_meanVP'] = num['FIQ'] - num[['VIQ', 'PIQ']].mean(axis=1, skipna=False)
    miss_src = pd.concat([num, df[cat_cols]], axis=1)
    num = (num - num.min()) / (num.max() - num.min())
    blocks = []
    for col in cat_cols:
        values = sth_clean_cat(df[col]) if clean_cats else df[col].astype('string')
        if clean_cats and col.endswith('_TEST_TYPE'):
            values = values.str.lower()
        onehot = pd.get_dummies(values, prefix=col, dtype=float)
        onehot[values.isna().to_numpy()] = np.nan
        blocks.append(onehot)
    parts = [num] + blocks
    if indicators:
        cat_miss = pd.DataFrame({c: (sth_clean_cat(df[c]) if clean_cats else df[c]).isna() for c in cat_cols})
        ind = pd.concat([miss_src.drop(columns=cat_cols).isna(), cat_miss], axis=1)
        ind = ind.loc[:, ind.any()].astype(float).add_prefix('MISS_')
        parts.append(ind)
    return pd.concat(parts, axis=1)


STH_FEATURES = {'F1': dict(clean_cats=True, derived=False, indicators=False),
                'F3': dict(clean_cats=True, derived=True, indicators=True)}


def sth_fit_imputer(X_fit, how):
    if how == 'median':
        imp = SimpleImputer(strategy='median', keep_empty_features=True)
    elif how == 'miceclip':
        imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=0,
                               keep_empty_features=True, skip_complete=True)
    elif how.startswith('micepost'):
        imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, sample_posterior=True,
                               random_state=int(how[len('micepost'):]), keep_empty_features=True, skip_complete=True)
    elif how == 'missforest':
        imp = IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=50, min_samples_leaf=2, max_features=0.5,
                                                             random_state=0, n_jobs=1),
                               max_iter=5, initial_strategy='median', random_state=0,
                               keep_empty_features=True, skip_complete=True)
    else:
        raise ValueError(how)
    return imp.fit(np.array(X_fit, dtype=float, copy=True))


def sth_apply_imputer(imp, X, how):
    out = np.nan_to_num(imp.transform(np.array(X, dtype=float, copy=True)), nan=0.0)
    if how == 'miceclip' or how.startswith('micepost'):
        out = np.clip(out, 0.0, 1.0)
    return out


def sth_impute(X, rows, how):
    return sth_apply_imputer(sth_fit_imputer(np.asarray(X, float)[rows], how), X, how)


# ---------------------------------------------------------------- leakfree.py (rule fit on the training rows)
def sth_process_state(df, col):
    if col in STH_TT:
        return sth_clean_cat(df[col]).str.lower().fillna('MISSING').astype(str).to_numpy()
    miss = sth_clean_cat(df[col]).isna() if df[col].dtype == object else df[col].isna()
    return np.where(miss.to_numpy(), 'MISSING', 'OBSERVED')


def sth_detect_cells(df, y, rows, k=2):
    num, cat = sth_column_lists(df)
    site = sth_clean_cat(df['SITE_ID']).astype(str).to_numpy()
    cells = []
    for col in num + cat:
        if col == 'SITE_ID':
            continue
        d = pd.DataFrame({'st': sth_process_state(df, col)[rows], 'site': site[rows], 'y': y[rows]})
        for s, g in d.groupby('site'):
            n_by = g.y.value_counts()
            for state, gg in g.groupby('st'):
                c = gg.y.value_counts()
                if any(c.get(a, 0) >= k and c.get(b, 0) == 0 and n_by.get(b, 0) >= k for a, b in ((1, 0), (0, 1))):
                    cells.append((s, col, state))
    return cells


def sth_leakfree_df(df, y, tr):
    out = df.copy()
    site = sth_clean_cat(df['SITE_ID']).astype(str)
    for s, col, _ in sth_detect_cells(df, y, tr):
        out.loc[site == s, col] = np.nan
    return out


def sth_leakfree_cols(cols):
    def bad(c):
        base = c[5:] if c.startswith('MISS_') else c
        return base.startswith(STH_TT)
    return [c for c in cols if not bad(c)]


# ---------------------------------------------------------------- run_stats.py / run_stats2.py
def sth_logit_fit(X, y, ridge=1e-8, max_iter=100):
    n = len(y)
    Xd = np.column_stack([np.ones(n), X])
    b = np.zeros(Xd.shape[1])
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
            break
    p = np.clip(1.0 / (1.0 + np.exp(-np.clip(Xd @ b, -30, 30))), 1e-12, 1 - 1e-12)
    return dict(b=b, ll=float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))))


def sth_logit_predict(fit, X):
    return 1.0 / (1.0 + np.exp(-np.clip(fit['b'][0] + X @ fit['b'][1:], -30, 30)))


def sth_combat(X, tr, site, y, cont):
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
        X[:, j] = coef[0] + (X[:, j] - coef[0] - sd * g_star[idx]) / np.sqrt(d_star[idx])
    return X


# ---------------------------------------------------------------- run_stats3.py: quadratic-IQ GLM
def sth_quad_design(Z, idx):
    v, f, p, d = (Z[:, idx[c]] for c in STH_KEY4)
    return np.column_stack([v, f, p, d, v * v, f * f, v * f])


def sth_standardise(Xr, Xv):
    mu, sd = Xr.mean(0), Xr.std(0)
    sd[sd == 0] = 1
    return (Xr - mu) / sd, (Xv - mu) / sd


def sth_glmq(Xi, fit_rows, pred_rows, y, cols):
    idx = {c: cols.index(c) for c in STH_KEY4}
    Zr, Zv = sth_standardise(Xi[fit_rows], Xi[pred_rows])
    f = sth_logit_fit(sth_quad_design(Zr, idx), y[fit_rows])
    return sth_logit_predict(f, sth_quad_design(Zv, idx))


# ---------------------------------------------------------------- run_rf_focus.py: IQ deviation features
def sth_iqdev(Z, cols, fit_rows, y):
    tc = fit_rows[y[fit_rows] == 0]
    extra = []
    for c in ('FIQ', 'VIQ', 'PIQ'):
        j = cols.index(c)
        mu, sd = float(np.nanmean(Z[tc, j])), float(np.nanstd(Z[tc, j]) + 1e-9)
        z = (Z[:, j] - mu) / sd
        extra += [np.abs(z), z * z]
    extra.append(Z[:, cols.index('VIQ')] * Z[:, cols.index('FIQ')])
    return np.column_stack([Z] + extra)


# ---------------------------------------------------------------- run_hier_gen.py: site-hierarchical Gaussian model
def _h_em_step(R, mu, Sig):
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


def _h_shrink(par, n, lam):
    pooled = ((n[0] - 1) * par[0][1] + (n[1] - 1) * par[1][1]) / (n[0] + n[1] - 2)
    return [(1 - lam) * S + lam * pooled for _, S in par]


def _h_site_posterior(X, y, si, n_sites, mus, Sigs, T):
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


def sth_hier_fit(X, y, si, n_sites, lam, n_iter=40):
    keep = ~np.all(np.isnan(X), 1)
    X, y, si = X[keep], y[keep], si[keep]
    p = X.shape[1]
    b, V = np.zeros((n_sites, p)), np.zeros((n_sites, p, p))
    T = .1 * np.eye(p)
    par = [[np.nanmean(X[y == k], 0), np.diag(np.nanvar(X[y == k], 0) + 1e-3)] for k in (0, 1)]
    n = [int(np.sum(y == 0)), int(np.sum(y == 1))]
    for _ in range(n_iter):
        for k in (0, 1):
            r = y == k
            mu, S = _h_em_step(X[r] - b[si[r]], *par[k])
            par[k] = [mu, S + V[si[r]].mean(0)]
        Sigs = _h_shrink(par, n, lam)
        b, V = _h_site_posterior(X, y, si, n_sites, [par[0][0], par[1][0]], Sigs, T)
        seen = np.unique(si)
        T = np.mean(np.einsum('si,sj->sij', b[seen], b[seen]) + V[seen], 0) + 1e-4 * np.eye(p)
    return dict(mus=[par[0][0], par[1][0]], Sigs=_h_shrink(par, n, lam), b=b, V=V, prior=np.log(n[1] / n[0]))


def _h_logpdf(x, mu, S):
    d = x - mu
    _, logdet = np.linalg.slogdet(S)
    return -0.5 * (d @ np.linalg.solve(S, d) + logdet + len(mu) * np.log(2 * np.pi))


def sth_hier_predict(model, X, si):
    out = np.full(len(X), model['prior'])
    for i, x in enumerate(X):
        o = ~np.isnan(x)
        if not o.any():
            continue
        oi = np.where(o)[0]
        xo = x[oi] - model['b'][si[i]][oi]
        Vs = model['V'][si[i]][np.ix_(oi, oi)]
        ll = [_h_logpdf(xo, mu[oi], S[np.ix_(oi, oi)] + Vs) for mu, S in zip(model['mus'], model['Sigs'])]
        out[i] += ll[1] - ll[0]
    return out


# ---------------------------------------------------------------- one seed: context + the four members
def sth_folds(yv, seed, k=5):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(yv)), yv))


def sth_context(df_raw, y, tr):
    # leak-free rule from the seed's training rows (as soyeon's scripts do with ABIDE_LEAKFREE=1)
    d = sth_leakfree_df(df_raw, y, tr)
    ctx = dict(df=df_raw, d=d, y=y, tr=tr)
    for k, kw in STH_FEATURES.items():
        X = sth_preprocess_v2(d, **kw)
        X = X[sth_leakfree_cols(X.columns)]
        ctx[k] = (X.to_numpy(float), list(X.columns))
    raw = np.array(d[STH_KEY4].astype(float).to_numpy(), copy=True)
    raw[:, 3] = np.log(raw[:, 3])
    ctx['raw'] = raw
    ctx['site'] = df_raw['SITE_ID'].astype(str).to_numpy()
    codes, si = np.unique(ctx['site'], return_inverse=True)
    ctx['si'], ctx['n_sites'] = np.asarray(si).ravel(), len(codes)
    ctx['Zh'] = (raw - np.nanmean(raw[tr], 0)) / np.nanstd(raw[tr], 0)
    return ctx


def sth_glm_avg(ctx, fit_rows, pred_rows, n_mi=5):
    # run_stats3 'glmq_avg equal': 12 quadratic-GLM variants F1/F3 x median/MICE-clip/mi5 x none/ComBat, averaged
    y, site, preds = ctx['y'], ctx['site'], []
    for feat in ('F1', 'F3'):
        X, cols0 = ctx[feat]
        imps = {'median': [sth_impute(X, fit_rows, 'median')], 'miceclip': [sth_impute(X, fit_rows, 'miceclip')],
                'mi5': [sth_impute(X, fit_rows, f'micepost{k}') for k in range(n_mi)]}
        for cps in imps.values():
            keep = np.all([np.ptp(c[fit_rows], axis=0) > 0 for c in cps], axis=0)
            cols = [c for c, k in zip(cols0, keep) if k]
            cps = [c[:, keep] for c in cps]
            for harm in ('none', 'combat'):
                pv = np.zeros(len(pred_rows))
                for c in cps:
                    if harm == 'combat':
                        nuniq = np.array([len(np.unique(c[fit_rows][:, j])) for j in range(c.shape[1])])
                        c = sth_combat(c, fit_rows, site, y, nuniq > 10)
                    pv += sth_glmq(c, fit_rows, pred_rows, y, cols) / len(cps)
                preds.append(pv)
    return np.mean(preds, 0)


def sth_pattern(ctx, fit_rows, pred_rows):
    # run_stats3 'pattern median_fallback': GLM refit on training subjects with the same IQ/FD variables observed
    y, raw = ctx['y'], ctx['raw']
    X1, cols1 = ctx['F1']
    p = np.array(sth_glmq(sth_impute(X1, fit_rows, 'median'), fit_rows, pred_rows, y, cols1), float)
    obs = ~np.isnan(raw)
    cache = {}
    for n_i, v in enumerate(pred_rows):
        o = tuple(obs[v])
        if o not in cache:
            rows = fit_rows[np.all(obs[fit_rows][:, list(o)], 1)] if any(o) else fit_rows[:0]
            if len(rows) < 40 or not any(o):
                cache[o] = None
            else:
                oi = [k for k in range(4) if o[k]]
                mu, sd = raw[rows][:, oi].mean(0), raw[rows][:, oi].std(0) + 1e-9

                def des(Zo, oi=oi):
                    pos = {c: a for a, c in enumerate(oi)}
                    c = [Zo[:, a] for a in range(len(oi))]
                    if 0 in pos:
                        c.append(Zo[:, pos[0]] ** 2)
                    if 1 in pos:
                        c.append(Zo[:, pos[1]] ** 2)
                    if 0 in pos and 1 in pos:
                        c.append(Zo[:, pos[0]] * Zo[:, pos[1]])
                    return np.column_stack(c)
                cache[o] = (oi, mu, sd, des, sth_logit_fit(des((raw[rows][:, oi] - mu) / sd), y[rows]))
        c = cache[o]
        if c is not None:
            oi, mu, sd, des, f = c
            p[n_i] = sth_logit_predict(f, des(((raw[v, oi] - mu) / sd)[None]))[0]
    return p


def sth_rf(ctx, fit_rows, pred_rows, seed, n_trees=1000):
    # final-RF recipe: F3 + MissForest + IQ-deviation features, RF(leaf 5, sqrt, max_samples .5, entropy)
    y = ctx['y']
    X3, cols3 = ctx['F3']
    Xi = sth_apply_imputer(sth_fit_imputer(X3[fit_rows], 'missforest'), X3, 'missforest')
    Z = sth_iqdev(Xi, cols3, fit_rows, y)
    rf = RandomForestClassifier(n_trees, min_samples_leaf=5, max_features='sqrt', max_samples=0.5,
                                criterion='entropy', random_state=seed, n_jobs=1).fit(Z[fit_rows], y[fit_rows])
    return rf.predict_proba(Z[pred_rows])[:, 1]


def sth_hier(ctx, fit_rows, pred_rows, seed, lams=(0, .25, .5, .75, 1)):
    # 'hier key4': λ from 5-fold OOF AUROC on fit_rows
    y, Z, si, ns = ctx['y'], ctx['Zh'], ctx['si'], ctx['n_sites']
    yr = y[fit_rows]
    best, best_l = -1, None
    for lam in lams:
        oof = np.zeros(len(fit_rows))
        for a, b in sth_folds(yr, seed):
            m = sth_hier_fit(Z[fit_rows[a]], y[fit_rows[a]], si[fit_rows[a]], ns, lam)
            oof[b] = sth_hier_predict(m, Z[fit_rows[b]], si[fit_rows[b]])
        s = roc_auc_score(yr, oof)
        if s > best:
            best, best_l = s, lam
    m = sth_hier_fit(Z[fit_rows], yr, si[fit_rows], ns, best_l)
    return sth_hier_predict(m, Z[pred_rows], si[pred_rows])


STH_MEMBERS = ('glm', 'pat', 'rf', 'H')


def sth_members(ctx, fit_rows, pred_rows, seed, n_trees=1000, n_mi=5):
    return {'glm': sth_glm_avg(ctx, fit_rows, pred_rows, n_mi), 'pat': sth_pattern(ctx, fit_rows, pred_rows),
            'rf': sth_rf(ctx, fit_rows, pred_rows, seed, n_trees), 'H': sth_hier(ctx, fit_rows, pred_rows, seed)}


def sth_rank(p):
    return rankdata(p) / len(p)


def sth_run_seed(df_raw, y, seed, random_split, oof=True, n_trees=1000):
    """Validation predictions of the 4 members (fit on train rows) and, if oof, 5-fold OOF predictions on train rows."""
    import warnings
    warnings.filterwarnings('ignore')
    tr, va, _ = random_split(len(y), seed)
    ctx = sth_context(df_raw, y, tr)
    val = sth_members(ctx, tr, va, seed, n_trees)
    out = dict(seed=seed, tr=tr, va=va, val=val)
    if oof:
        O = {m: np.zeros(len(tr)) for m in STH_MEMBERS}
        for a, b in sth_folds(y[tr], seed):
            o = sth_members(ctx, tr[a], tr[b], seed, n_trees)
            for m in STH_MEMBERS:
                O[m][b] = o[m]
        out['oof'] = O
    return out
