"""Clinically informed features and literature priors (validation only, inductive, leak-free when ABIDE_LEAKFREE=1).

Clinicians diagnose ASD from behaviour (DSM-5 criteria, ADOS-2, ADI-R, developmental history). Those columns are
the label itself and are excluded (leakage_note.md). What can be reflected from the clinical literature are the
non-behavioural correlates that are in the notebook inputs, scored on clinical (population-norm) scales:

  male          SEX == 1
  nonright      non-right-handed (category L / Ambi / Mixed; or Edinburgh score < 40 when the category is missing)
  iq_abs, iq_sq |z| and z^2 of FIQ on the population norm (mean 100, SD 15): the wider ASD IQ spread
  id            FIQ < 70 (intellectual disability range)
  vp            (VIQ - PIQ) / 15, and vp_split = 1 if |VIQ - PIQ| >= 15 (a clinically significant split)
  pri_psi       WISC-IV PRI - PSI, / 15 (the ASD profile: processing speed below perceptual reasoning)
  pri_wmi       WISC-IV PRI - WMI, / 15
  bd_cd         WISC-IV Block Design - Coding scaled scores, / 3
  bmi           BMI (mostly missing)
Missing values are set to 0 (neutral) with one missing indicator per source (IQ, VIQ/PIQ, handedness, WISC-IV, BMI).

Models (all fit on the 222 training rows of each seed):
  clin_glm        ridge-logistic on the clinical features (penalty 1 on standardised slopes)
  clin_bayes_pop     MAP logistic with Gaussian priors on the log-odds ratios from the literature (PRIORS_POP);
                     features without a published estimate get N(0, 1)
  clin_bayes_design  the same with design-aware priors (PRIORS_DESIGN): sex / IQ / ID centred at 0 because ABIDE
                     matched controls on them at many sites
  quad_clin       the quadratic-IQ GLM (run_stats2 / stats3) plus male, nonright, vp, pri_psi
  rf_clin         the final-RF recipe with the clinical features appended
  combos          rank averages with the statistics + RF set of combine_stats_rf.py (weights fixed)

Usage (from final/): [ABIDE_LEAKFREE=1] python -I scripts/run_clinical.py data_option3/abide.csv <out_dir>
"""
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
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

FEATS = ['male', 'nonright', 'iq_abs', 'iq_sq', 'id', 'vp', 'vp_split', 'pri_psi', 'pri_wmi', 'bd_cd', 'bmi',
         'miss_iq', 'miss_vp', 'miss_hand', 'miss_wisc', 'miss_bmi']
# Prior mean and SD of each log-odds ratio, per unit of the feature as defined above (filled from the literature
# review in results/clinical_priors_note.md). Population estimates; ABIDE matched sex / IQ at many sites, so the
# prior SDs are wide and the data can pull a coefficient back to 0.
PRIORS_POP = {  # population estimates taken at face value (results/clinical_priors_note.md)
    'male': (1.19, 0.3),       # M:F about 3.3 (Loomes 2017 high-quality studies; ADDM 2022 3.4)
    'nonright': (1.25, 0.5),   # about 3.5x more often non-right-handed (Markou 2017)
    'id': (3.3, 1.0),          # FIQ <= 70: 39.6 % of ASD (ADDM 2022) vs about 2.3 % under the norm curve
    'iq_sq': (0.3, 0.5),       # wider IQ spread (Charman 2011; no meta-analysis of the variance)
    'vp_split': (1.1, 0.5),    # significant VIQ-PIQ gap about 3x the norm rate (Joseph 2002; Ankenman 2014)
    'vp': (0.0, 0.5),          # direction inconsistent across studies (Chiang 2014)
    'pri_psi': (0.76, 0.4),    # PSI g = -.75, PRI g = +.01 vs norms (meta-analysis, Ferreira 2026)
    'pri_wmi': (0.49, 0.4),    # WMI g = -.48
    'bd_cd': (0.5, 0.5),       # Block Design 10.5 vs Coding 7.3 (Oliveras-Rentas 2012); not seen in SNAP
    'bmi': (0.3, 0.3),         # obesity OR about 1.9 (lifespan meta-analysis), per 5 BMI units
}
# Design-aware: ABIDE controls were matched on sex and IQ at many sites and ID is mostly excluded, so the priors of
# the matched variables are centred at 0; handedness is shrunk for IQ > 70 samples.
PRIORS_DESIGN = {**PRIORS_POP, 'male': (0.0, 0.5), 'id': (0.0, 0.5), 'iq_sq': (0.0, 0.5),
                 'nonright': (0.6, 0.5)}


def clinical_features(d):
    """d: the raw table (after the leak-free rule when enabled). Returns a DataFrame of FEATS."""
    import abide_lab as L
    f = pd.DataFrame(index=d.index)
    f['male'] = (d['SEX'].astype(float) == 1).astype(float)
    hc = L._clean_cat(d['HANDEDNESS_CATEGORY'])
    hs = d['HANDEDNESS_SCORES'].astype(float)
    nonright = hc.isin(['L', 'Ambi', 'Mixed', 'L->R']).astype(float).where(hc.notna())
    nonright = nonright.fillna((hs < 40).astype(float).where(hs.notna()))
    f['miss_hand'] = nonright.isna().astype(float)
    f['nonright'] = nonright.fillna(0)
    fiq, viq, piq = (d[c].astype(float) for c in ('FIQ', 'VIQ', 'PIQ'))
    z = (fiq - 100) / 15
    f['miss_iq'] = z.isna().astype(float)
    f['iq_abs'] = z.abs().fillna(0)
    f['iq_sq'] = (z ** 2).fillna(0)
    f['id'] = (fiq < 70).astype(float).where(fiq.notna()).fillna(0)
    vp = (viq - piq) / 15
    f['miss_vp'] = vp.isna().astype(float)
    f['vp'] = vp.fillna(0)
    f['vp_split'] = (vp.abs() >= 1).astype(float).where(vp.notna()).fillna(0)
    pri, psi, wmi = (d[f'WISC_IV_{c}'].astype(float) for c in ('PRI', 'PSI', 'WMI'))
    bd, cd = d['WISC_IV_BLK_DSN_SCALED'].astype(float), d['WISC_IV_CODING_SCALED'].astype(float)
    f['miss_wisc'] = pri.isna().astype(float)
    f['pri_psi'] = ((pri - psi) / 15).fillna(0)
    f['pri_wmi'] = ((pri - wmi) / 15).fillna(0)
    f['bd_cd'] = ((bd - cd) / 3).fillna(0)
    bmi = d['BMI'].astype(float)
    f['miss_bmi'] = bmi.isna().astype(float)
    f['bmi'] = ((bmi - 20) / 5).fillna(0)
    return f[FEATS]


def map_logit(X, y, mu, sd):
    """Posterior mode of a logistic regression with independent Gaussian priors N(mu_j, sd_j^2) on the slopes."""
    Xd = np.column_stack([np.ones(len(y)), X])
    mu = np.concatenate([[0.0], mu])
    prec = np.concatenate([[1e-6], 1 / np.asarray(sd) ** 2])

    def f(b):
        eta = Xd @ b
        p = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
        val = -np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * np.sum(prec * (b - mu) ** 2)
        return val, -Xd.T @ (y - p) + prec * (b - mu)
    return minimize(f, np.zeros(Xd.shape[1]), jac=True, method='L-BFGS-B').x


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def R(p):
    return rankdata(p) / len(p)


def task(csv, seed):
    sys.path.insert(0, LIB)
    warnings.filterwarnings('ignore')
    import abide_lab as L
    import leakfree as LF
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score
    from run_rf_focus import FEAT, apply_iqdev, iqdev_stats
    from run_val_grid import FEATURES
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    d = LF.leakfree_df(df, tr) if LF.enabled() else df
    C = clinical_features(d).to_numpy(float)
    keep = np.ptp(C[tr], 0) > 0
    names = [n for n, k in zip(FEATS, keep) if k]
    C = C[:, keep]
    out, info = {}, {}

    # clinical GLM (ridge on standardised slopes) and the literature-prior MAP fit (raw clinical units)
    mu_s, sd_s = C[tr].mean(0), C[tr].std(0) + 1e-9
    Zs = (C - mu_s) / sd_s
    b = map_logit(Zs[tr], y[tr], np.zeros(len(names)), np.ones(len(names)))
    out['clin_glm'] = sig(b[0] + Zs[va] @ b[1:])
    info['clin_glm'] = dict(zip(names, np.round(b[1:], 3)))
    for tag, PR in (('clin_bayes_pop', PRIORS_POP), ('clin_bayes_design', PRIORS_DESIGN)):
        pm = np.array([PR.get(n, (0.0, 1.0))[0] for n in names])
        ps = np.array([PR.get(n, (0.0, 1.0))[1] for n in names])
        b = map_logit(C[tr], y[tr], pm, ps)
        out[tag] = sig(b[0] + C[va] @ b[1:])
        info[tag] = dict(zip(names, np.round(b[1:], 3)))

    # quadratic-IQ GLM + clinical terms (F1 + median imputation, as the best stats3 variant)
    import run_stats as S
    import run_val_improve as RV
    X1, _ = RV.features(L, df, 'F1 clean', tr)
    cols1 = list(X1.columns)
    Xi = np.asarray(RV.imputations(L, X1, tr, 'median', seed)[0], float)
    k4 = [cols1.index(c) for c in ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd')]
    Q = Xi[:, k4]
    Q = (Q - Q[tr].mean(0)) / (Q[tr].std(0) + 1e-9)
    quad = np.column_stack([Q, Q[:, 0] ** 2, Q[:, 1] ** 2, Q[:, 0] * Q[:, 1]])
    add = [names.index(n) for n in ('male', 'nonright', 'vp', 'pri_psi') if n in names]
    A = np.column_stack([quad, Zs[:, add]])
    out['glm_quad'] = S.logit_predict(S.logit_fit(quad[tr], y[tr]), quad[va])
    out['quad_clin'] = S.logit_predict(S.logit_fit(A[tr], y[tr]), A[va])

    # final-RF recipe, with and without the clinical features appended
    X, _ = L.preprocess_v2(d, **FEATURES[FEAT])
    if LF.enabled():
        X = X[LF.leakfree_cols(X.columns)]
    cols = list(X.columns)
    Xa = X.to_numpy(float)
    Xm = L.apply_imputer(L.fit_imputer(Xa[tr], 'missforest'), Xa, 'missforest')
    Z, _ = apply_iqdev(Xm, cols, iqdev_stats(Xm, cols, tr, y))
    for tag, M in (('rf', Z), ('rf_clin', np.column_stack([Z, C]))):
        rf = RandomForestClassifier(1000, min_samples_leaf=5, max_features='sqrt', max_samples=0.5,
                                    criterion='entropy', random_state=seed, n_jobs=1).fit(M[tr], y[tr])
        out[tag] = rf.predict_proba(M[va])[:, 1]

    # rank averages with the statistics + RF set (stats3 predictions on the same inputs)
    st = pickle.load(open(os.path.join(os.environ['STATS3_DIR'], 'stats3_preds.pkl'), 'rb'))
    glm_avg, pat = st[('glmq_avg', 'equal', seed)], st[('pattern', 'median_fallback', seed)]
    out['S+T (reference)'] = (R(glm_avg) + R(pat) + R(out['rf'])) / 3
    out['S+T + clin_bayes_design'] = (R(glm_avg) + R(pat) + R(out['rf']) + R(out['clin_bayes_design'])) / 4
    out['S+T with rf_clin'] = (R(glm_avg) + R(pat) + R(out['rf_clin'])) / 3

    rows = [dict(model=m, seed=seed, val_auc=roc_auc_score(y[va], p),
                 val_acc=accuracy_score(y[va], p > 0.5) if not m.startswith('S+T') else np.nan)
            for m, p in out.items()]
    return rows, {(m, seed): p for m, p in out.items()}, {seed: info}


def main():
    csv, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    res = Parallel(n_jobs=5)(delayed(task)(csv, s) for s in range(5))
    d = pd.DataFrame([r for rr, _, _ in res for r in rr])
    d.to_csv(os.path.join(out, 'clinical_val.csv'), index=False)
    pickle.dump({k: v for _, pp, _ in res for k, v in pp.items()}, open(os.path.join(out, 'clinical_preds.pkl'), 'wb'))
    coefs = pd.DataFrame([dict(seed=s, model=m, **c) for _, _, inf in res for s, i in inf.items()
                          for m, c in i.items()])
    coefs.to_csv(os.path.join(out, 'clinical_coefs.csv'), index=False)
    g = d.groupby('model').agg(auc=('val_auc', 'mean'), sd=('val_auc', 'std'), acc=('val_acc', 'mean'))
    pd.set_option('display.width', 200)
    print(g.sort_values('auc', ascending=False).round(3).to_string())
    print(coefs.groupby('model').mean(numeric_only=True).drop(columns='seed').round(2).T.to_string())


if __name__ == '__main__':
    main()
