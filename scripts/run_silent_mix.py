"""Silent-ASD mixture model (validation only, inductive, ABIDE I only; leak-free inputs by default).

Idea. ASD is diagnosed from behaviour, which is the label here. On the non-behavioural table many ASD subjects look
like controls (sites matched the groups on IQ, age and sex). The model writes that into its structure:

  axes (per subject)   level      = FIQ
                       imbalance  = VIQ - PIQ        (within-person: PIQ is the person's own baseline)
                       motion     = log mean FD
  norm layer           each axis is read against the controls: regression on log age, (log age)^2 and sex, plus a
                       partially pooled site offset, all fit on the TRAINING CONTROLS only; z = residual / control SD
  controls             z ~ N(m_T, S_T)
  ASD                  z ~ pi * N(m_T, S_T) + (1 - pi) * N(m_D, S_D)
                         pi   = share of ASD that is indistinguishable from controls on these axes ("silent")
                         m_D, S_D = the deviant component, shared by all sites
  missing axes         integrated out exactly (marginal normal); nothing is imputed

Fit on the training rows of one seed: the control normal by EM (missing values), then EM on the ASD rows for
pi, m_D, S_D with the control normal held fixed (a two-component mixture with one known component).

Outputs for a subject:
  P(ASD | z)      = rho * [pi p_T + (1 - pi) q] / (rho * [pi p_T + (1 - pi) q] + (1 - rho) p_T)
  P(deviant | z)  = rho * (1 - pi) q / (same denominator)
  floor           = rho * pi / (rho * pi + 1 - rho): P(ASD) can never go below it, so a typical profile is
                    "undetermined", never "control"
  zone            "ASD suspected" if P(deviant | z) >= .5, else "undetermined" (rule fixed before running)

Reference inside the same frame: M0 = two normals (ASD ~ N(m_A, S_A)), i.e. the same model without a silent part.
The silent-part assumption is checked by the validation log-likelihood of the ASD rows under M0 vs the mixture.

Also reported: axis ablations, the norm layer without site offsets, a site-held-out validation score (for each
site, refit on the training rows of the other sites and score that site's validation rows with offset 0), and a
bootstrap interval for pi (training rows resampled within group).

Usage (from final/):
  python -I scripts/run_silent_mix.py selftest
  python -I scripts/run_silent_mix.py data_option3/abide.csv results/silent_mix [orig]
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
from scipy.stats import ttest_rel  # noqa: E402


def expit(x):  # defined here (not the scipy ufunc) so that joblib workers can unpickle the task
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))

AXES = ('level', 'imbalance', 'motion')
SETS = {'L+D+M': [0, 1, 2], 'L+M': [0, 2], 'D+M': [1, 2], 'L+D': [0, 1], 'L': [0], 'D': [1], 'M': [2]}
MAIN = 'L+D+M'
N_BOOT = 200
EIG_FLOOR = 0.05   # smallest eigenvalue allowed for S_D (z units, control SD = 1)
ZONE_CUT = 0.5     # "ASD suspected" if P(deviant | z) >= ZONE_CUT


# ----------------------------------------------------------------------------- normals with missing values
def patterns(Z):
    obs = ~np.isnan(Z)
    pats, inv = np.unique(obs, axis=0, return_inverse=True)
    return obs, pats, np.asarray(inv).ravel()


def logpdf_rows(Z, mu, Sig):
    """Marginal log density of every row over its observed coordinates (0 for a row with nothing observed)."""
    out = np.zeros(len(Z))
    _, pats, inv = patterns(Z)
    for g, o in enumerate(pats):
        oi = np.where(o)[0]
        if len(oi) == 0:
            continue
        rows = np.where(inv == g)[0]
        S = Sig[np.ix_(oi, oi)]
        d = Z[np.ix_(rows, oi)] - mu[oi]
        sol = np.linalg.solve(S, d.T).T
        out[rows] = -0.5 * (np.einsum('ij,ij->i', d, sol) + np.linalg.slogdet(S)[1] + len(oi) * np.log(2 * np.pi))
    return out


def wem_step(Z, w, mu, Sig):
    """One weighted EM step for N(mu, Sig) on rows with missing values."""
    p = Z.shape[1]
    obs, pats, inv = patterns(Z)
    Xh = np.where(obs, Z, 0.0)
    C = np.zeros((p, p))
    for g, o in enumerate(pats):
        m = ~o
        if not m.any():
            continue
        rows = np.where(inv == g)[0]
        mi, oi = np.where(m)[0], np.where(o)[0]
        wr = w[rows].sum()
        if len(oi) == 0:
            Xh[np.ix_(rows, mi)] = mu[mi]
            C[np.ix_(mi, mi)] += wr * Sig[np.ix_(mi, mi)]
            continue
        K = Sig[np.ix_(mi, oi)] @ np.linalg.inv(Sig[np.ix_(oi, oi)])
        Xh[np.ix_(rows, mi)] = mu[mi] + (Z[np.ix_(rows, oi)] - mu[oi]) @ K.T
        C[np.ix_(mi, mi)] += wr * (Sig[np.ix_(mi, mi)] - K @ Sig[np.ix_(oi, mi)])
    W = w.sum()
    mu_new = (w[:, None] * Xh).sum(0) / W
    D = Xh - mu_new
    return mu_new, ((w[:, None] * D).T @ D + C) / W + 1e-6 * np.eye(p)


def fit_gauss(Z, n_iter=300, tol=1e-9):
    Z = Z[~np.all(np.isnan(Z), 1)]
    w = np.ones(len(Z))
    mu, Sig = np.nanmean(Z, 0), np.diag(np.nanvar(Z, 0) + 1e-3)
    for _ in range(n_iter):
        mu2, S2 = wem_step(Z, w, mu, Sig)
        done = max(np.abs(mu2 - mu).max(), np.abs(S2 - Sig).max()) < tol
        mu, Sig = mu2, S2
        if done:
            break
    return mu, Sig


def floor_eig(S, lo):
    val, vec = np.linalg.eigh(S)
    return (vec * np.clip(val, lo, None)) @ vec.T


def fit_mix(Za, mT, ST, starts=None, n_iter=1000, tol=1e-8):
    """ASD rows ~ pi * N(mT, ST) + (1 - pi) * N(mD, SD), control normal fixed. Best of several starts."""
    Za = Za[~np.all(np.isnan(Za), 1)]
    lt = logpdf_rows(Za, mT, ST)
    if starts is None:
        mA, SA = fit_gauss(Za)
        starts = [(p0, mA, c * SA) for p0 in (.3, .5, .7) for c in (1.0, 2.0)]
    best = None
    for pi, mD, SD in starts:
        mD, SD, prev = mD.copy(), floor_eig(SD, EIG_FLOOR), -np.inf
        for it in range(n_iter):
            a = np.log(pi) + lt
            b = np.log1p(-pi) + logpdf_rows(Za, mD, SD)
            tot = np.logaddexp(a, b)
            ll = tot.sum()
            r = np.exp(b - tot)
            pi = float(np.clip(1 - r.mean(), 1e-3, 1 - 1e-3))
            if r.sum() > 1e-6:
                mD, SD = wem_step(Za, r, mD, SD)
                SD = floor_eig(SD, EIG_FLOOR)
            if ll - prev < tol * max(1.0, abs(ll)):
                break
            prev = ll
        if best is None or ll > best['ll']:
            best = dict(pi=pi, mD=mD, SD=SD, ll=float(ll), n=len(Za), it=it)
    return best


# ----------------------------------------------------------------------------- norm layer (controls only)
def design(la, male):
    return np.column_stack([np.ones(len(la)), la, la ** 2, male])


def fit_norm(U, la, male, site, tc, use_site=True):
    nm = dict(la0=float(la[tc].mean()), beta=[], off=[], sd=[], tau=[], sw=[])
    for j in range(U.shape[1]):
        r = tc[~np.isnan(U[tc, j])]
        A = design(la[r] - nm['la0'], male[r])
        beta = np.linalg.lstsq(A, U[r, j], rcond=None)[0]
        res = U[r, j] - A @ beta
        off, tau2, sw2 = {}, 0.0, float(res.var())
        if use_site:
            s_ids = site[r]
            uniq = np.unique(s_ids)
            n_s = np.array([np.sum(s_ids == s) for s in uniq], float)
            m_s = np.array([res[s_ids == s].mean() for s in uniq])
            N, k = len(r), len(uniq)
            sw2 = sum(((res[s_ids == s] - m) ** 2).sum() for s, m in zip(uniq, m_s)) / max(N - k, 1)
            msb = (n_s * (m_s - res.mean()) ** 2).sum() / max(k - 1, 1)
            n0 = (N - (n_s ** 2).sum() / N) / max(k - 1, 1)
            tau2 = max(0.0, (msb - sw2) / n0)       # one-way random-effects ANOVA estimate of the site variance
            off = {int(s): float(tau2 / (tau2 + sw2 / n) * m) if tau2 > 0 else 0.0 for s, n, m in zip(uniq, n_s, m_s)}
            res = res - np.array([off[int(s)] for s in s_ids])
        nm['beta'].append(beta)
        nm['off'].append(off)
        nm['sd'].append(float(res.std(ddof=A.shape[1])))
        nm['tau'].append(float(np.sqrt(tau2)))
        nm['sw'].append(float(np.sqrt(sw2)))
    return nm


def apply_norm(nm, U, la, male, site):
    A = design(la - nm['la0'], male)
    Z = np.full(U.shape, np.nan)
    for j in range(U.shape[1]):
        off = np.array([nm['off'][j].get(int(s), 0.0) for s in site])
        Z[:, j] = (U[:, j] - A @ nm['beta'][j] - off) / nm['sd'][j]
    return Z


# ----------------------------------------------------------------------------- model
def fit_model(U, la, male, site, y, rows, use_site=True, starts=None):
    tc, asd = rows[y[rows] == 0], rows[y[rows] == 1]
    nm = fit_norm(U, la, male, site, tc, use_site)
    Z = apply_norm(nm, U, la, male, site)
    mT, ST = fit_gauss(Z[tc])
    mA, SA = fit_gauss(Z[asd])
    mix = fit_mix(Z[asd], mT, ST, starts)
    return dict(nm=nm, mT=mT, ST=ST, mA=mA, SA=SA, mix=mix, rho=len(asd) / len(rows))


def score(m, U, la, male, site, rows):
    Z = apply_norm(m['nm'], U[rows], la[rows], male[rows], site[rows])
    lt = logpdf_rows(Z, m['mT'], m['ST'])
    l0 = logpdf_rows(Z, m['mA'], m['SA'])                       # ASD density, M0
    ld = logpdf_rows(Z, m['mix']['mD'], m['mix']['SD'])
    pi, rho = m['mix']['pi'], m['rho']
    l1 = np.logaddexp(np.log(pi) + lt, np.log1p(-pi) + ld)       # ASD density, mixture
    lo = np.log(rho / (1 - rho))
    den = np.logaddexp(np.log(rho) + l1, np.log1p(-rho) + lt)
    return dict(p0=expit(lo + l0 - lt), p1=expit(lo + l1 - lt), pdev=np.exp(np.log(rho) + np.log1p(-pi) + ld - den),
                lt=lt, l0=l0, l1=l1, nobs=(~np.isnan(Z)).sum(1), Z=Z)


def metrics(yv, p):
    from sklearn.metrics import roc_auc_score
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(auc=float(roc_auc_score(yv, p)), acc=float(((p >= .5) == yv).mean()),
                logloss=float(-(yv * np.log(q) + (1 - yv) * np.log(1 - q)).mean()), brier=float(((p - yv) ** 2).mean()))


def load(csv, seed, leakfree=True):
    import abide_lab as L
    import leakfree as LF
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    d = LF.leakfree_df(df, tr) if leakfree else df
    iq = np.array(d[['FIQ', 'VIQ', 'PIQ']].astype(float).to_numpy(), copy=True)
    fd = np.array(d['func_mean_fd'].astype(float).to_numpy(), copy=True)
    U = np.column_stack([iq[:, 0], iq[:, 1] - iq[:, 2], np.log(np.clip(fd, 1e-4, None))])
    age = np.array(df['AGE_AT_SCAN'].astype(float).to_numpy(), copy=True)
    la = np.log(np.where(np.isnan(age), np.nanmedian(age[tr]), age))
    male = (df['SEX'].astype(float).to_numpy() == 1).astype(float)
    codes, si = np.unique(df['SITE_ID'].astype(str).to_numpy(), return_inverse=True)
    return U, la, male, np.asarray(si).ravel(), y, tr, va, codes


def task(csv, seed, leakfree):
    warnings.filterwarnings('ignore')
    U, la, male, si, y, tr, va, codes = load(csv, seed, leakfree)
    yv = y[va]
    rows, preds, par = [], {}, {}
    for name, ax in SETS.items():
        for use_site in (True, False):
            if not use_site and name != MAIN:
                continue
            Ua = U[:, ax]
            m = fit_model(Ua, la, male, si, y, tr, use_site)
            s = score(m, Ua, la, male, si, va)
            tag = name + ('' if use_site else ' (no site offset)')
            asd_v = yv == 1
            for mod, key, lk in (('M0 two normals', 'p0', 'l0'), ('M1 silent mixture', 'p1', 'l1')):
                rows.append(dict(seed=seed, axes=tag, model=mod, **metrics(yv, s[key]),
                                 ll_asd=float(s[lk][asd_v].mean()), ll_tc=float(s['lt'][~asd_v].mean())))
                preds[(tag, mod, seed)] = s[key]
            if name == MAIN:
                mx = m['mix']
                rho = m['rho']
                floor = rho * mx['pi'] / (rho * mx['pi'] + 1 - rho)
                flag = s['pdev'] >= ZONE_CUT
                und = ~flag
                tr_s = score(m, Ua, la, male, si, tr)
                par[tag] = dict(
                    seed=seed, axes=tag, pi=mx['pi'], floor=floor, rho=rho, n_asd=mx['n'], em_iter=mx['it'],
                    mD=np.round(mx['mD'], 3).tolist(), sdD=np.round(np.sqrt(np.diag(mx['SD'])), 3).tolist(),
                    mA=np.round(m['mA'], 3).tolist(), sdA=np.round(np.sqrt(np.diag(m['SA'])), 3).tolist(),
                    sdT=np.round(np.sqrt(np.diag(m['ST'])), 3).tolist(),
                    site_sd=np.round(m['nm']['tau'], 3).tolist(), within_sd=np.round(m['nm']['sw'], 3).tolist(),
                    flag_share=float(flag.mean()), flag_ppv=float(yv[flag].mean()) if flag.any() else np.nan,
                    flag_n=int(flag.sum()), sens_flag=float(flag[asd_v].mean()), fpr_flag=float(flag[~asd_v].mean()),
                    und_asd_rate=float(yv[und].mean()), und_pred=float(s['p1'][und].mean()),
                    flag_pred=float(s['p1'][flag].mean()) if flag.any() else np.nan,
                    train_flag_share=float((tr_s['pdev'] >= ZONE_CUT).mean()))
                preds[(tag, 'pdev', seed)] = s['pdev']
                if use_site:
                    # site-held-out validation: refit without the site's training rows, offset 0 for that site
                    ho = {k: np.full(len(va), np.nan) for k in ('p0', 'p1')}
                    for st in np.unique(si[va]):
                        keep = tr[si[tr] != st]
                        pick = np.where(si[va] == st)[0]
                        sh = score(fit_model(Ua, la, male, si, y, keep, True), Ua, la, male, si, va[pick])
                        for k in ho:
                            ho[k][pick] = sh[k]
                    for mod, key in (('M0 two normals', 'p0'), ('M1 silent mixture', 'p1')):
                        rows.append(dict(seed=seed, axes=name + ' [site held out]', model=mod, **metrics(yv, ho[key]),
                                         ll_asd=np.nan, ll_tc=np.nan))
                        preds[(name + ' [site held out]', mod, seed)] = ho[key]
                    # bootstrap of pi: resample the training rows within group
                    rng = np.random.RandomState(1000 + seed)
                    tc, asd = tr[y[tr] == 0], tr[y[tr] == 1]
                    boot = []
                    for _ in range(N_BOOT):
                        rb = np.concatenate([rng.choice(tc, len(tc)), rng.choice(asd, len(asd))])
                        mb = fit_model(Ua, la, male, si, y, rb, True,
                                       starts=[(mx['pi'], mx['mD'], mx['SD']), (.5, m['mA'], 2 * m['SA'])])
                        boot.append(mb['mix']['pi'])
                    par[tag].update(pi_lo=float(np.percentile(boot, 2.5)), pi_hi=float(np.percentile(boot, 97.5)),
                                    pi_boot_sd=float(np.std(boot)))
    return rows, preds, list(par.values())


# ----------------------------------------------------------------------------- self-test on simulated data
def selftest():
    """Does the EM recover pi at this sample size (115 controls, 107 ASD, 3 axes, 20 % missing cells)?"""
    out = []
    for pi_true in (0.0, 0.3, 0.6, 0.8):
        est = []
        for rep in range(40):
            rng = np.random.RandomState(rep)
            Zt = rng.randn(115, 3)
            silent = rng.rand(107) < pi_true
            Zd = rng.randn(107, 3) * np.array([1.8, 1.8, 1.4]) + np.array([-.4, -.3, .5])
            Za = np.where(silent[:, None], rng.randn(107, 3), Zd)
            for Z in (Zt, Za):
                Z[rng.rand(*Z.shape) < .2] = np.nan
            mT, ST = fit_gauss(Zt)
            est.append(fit_mix(Za, mT, ST)['pi'])
        out.append(dict(pi_true=pi_true, mean=np.mean(est), sd=np.std(est), q10=np.percentile(est, 10),
                        q90=np.percentile(est, 90)))
    print(pd.DataFrame(out).round(3).to_string(index=False))


def main():
    if sys.argv[1] == 'selftest':
        return selftest()
    csv, out = sys.argv[1], sys.argv[2]
    leakfree = not (len(sys.argv) > 3 and sys.argv[3] == 'orig')
    os.makedirs(out, exist_ok=True)
    res = Parallel(n_jobs=5)(delayed(task)(csv, s, leakfree) for s in range(5))
    d = pd.DataFrame([r for rr, _, _ in res for r in rr])
    P = {k: v for _, pp, _ in res for k, v in pp.items()}
    par = pd.DataFrame([r for _, _, pl in res for r in pl])
    d.to_csv(os.path.join(out, 'silent_mix_val.csv'), index=False)
    par.to_csv(os.path.join(out, 'silent_mix_params.csv'), index=False)
    with open(os.path.join(out, 'silent_mix_preds.pkl'), 'wb') as fh:
        pickle.dump(P, fh)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 80)
    print('inputs:', 'leak-free' if leakfree else 'original')
    g = d.groupby(['axes', 'model'], sort=False)[['auc', 'acc', 'logloss', 'brier', 'll_asd']].agg(['mean', 'std'])
    print(g.round(3).to_string())
    # paired comparison M1 vs M0 on the main axes
    a = d[(d['axes'] == MAIN) & (d['model'] == 'M1 silent mixture')].sort_values('seed')
    b = d[(d['axes'] == MAIN) & (d['model'] == 'M0 two normals')].sort_values('seed')
    cmp_rows = []
    for col in ('auc', 'logloss', 'brier', 'll_asd'):
        diff = a[col].to_numpy() - b[col].to_numpy()
        cmp_rows.append(dict(metric=col, M1_minus_M0=diff.mean(), seeds_M1_higher=int((diff > 0).sum()),
                             p=ttest_rel(a[col], b[col]).pvalue, per_seed=' / '.join(f'{x:+.3f}' for x in diff)))
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(os.path.join(out, 'silent_mix_m1_vs_m0.csv'), index=False)
    print(cmp.round(4).to_string(index=False))
    print(par.round(3).to_string(index=False))
    print(json.dumps(dict(axes=AXES, zone_cut=ZONE_CUT, eig_floor=EIG_FLOOR, n_boot=N_BOOT)))


if __name__ == '__main__':
    main()
