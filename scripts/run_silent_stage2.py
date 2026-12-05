"""Three zones + a second-stage model for the undetermined zone (validation only, inductive, ABIDE I, leak-free).

Stage 1 is the silent-ASD mixture of run_silent_mix.py on the axes level / imbalance / motion.
  zones   two cut-offs on P(ASD), fixed from 5-fold out-of-fold predictions on the TRAINING rows:
            t_hi = 90th percentile of the training controls  (at most 10 % of controls called "ASD")
            t_lo = 10th percentile of the training ASD rows   (at most 10 % of ASD called "control")
          zone 0 "control" (P <= t_lo), zone 2 "ASD" (P >= t_hi), zone 1 "undetermined" (between).
Stage 2 looks only at the undetermined zone and uses a different block of columns ("second modality"):
  block 'other'  what stage 1 never saw: age, sex, handedness, eye status, BMI, anatomical and functional
                 image-quality metrics without the three head-motion columns
  block 'all'    the same plus FIQ / VIQ / PIQ, WISC-IV and the motion columns (reference)
  specialist     fit on the training rows of the undetermined zone only (zone from the out-of-fold stage-1 score)
  generalist     the same learner fit on all training rows (does specialising help?)
  learners       random forest (500 trees, leaf 5) and ridge logistic regression (C = .1); fixed, not tuned
No site column, no IQ test type, no rater columns enter stage 2. Median imputation from the fit rows.

Reported on the validation rows: zone sizes and ASD rates; AUROC inside the undetermined zone for stage 1, the
specialist and the generalist; accuracy and AUROC of the cascade (zone 0 -> control, zone 2 -> ASD, zone 1 ->
specialist) against stage 1 alone; and which block-2 columns differ between the undetermined ASD and control
training rows (standardised mean difference per seed).

Usage (from final/): python -I scripts/run_silent_stage2.py data_option3/abide.csv results/silent_mix
"""
import os
import sys
import warnings

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata, ttest_rel  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import abide_lab as L  # noqa: E402
import leakfree as LF  # noqa: E402
import run_silent_mix as SM  # noqa: E402

MOTION = ('func_mean_fd', 'func_num_fd', 'func_perc_fd')
CATS = ('SEX', 'HANDEDNESS_CATEGORY', 'EYE_STATUS_AT_SCAN')
Q_HI, Q_LO = 0.90, 0.10


def block(d, kind):
    num, _ = L.column_lists(d)
    qc = [c for c in num if c.startswith(('anat_', 'func_')) and c not in MOTION]
    cols = ['AGE_AT_SCAN', 'HANDEDNESS_SCORES', 'BMI'] + qc
    if kind == 'all':
        cols = [c for c in num if c != 'AGE_AT_MPRAGE']
    X = d[cols].astype(float).copy()
    for c in CATS:
        s = L._clean_cat(d[c]).str.lower()
        oh = pd.get_dummies(s, prefix=c, dtype=float)
        oh[s.isna().to_numpy()] = np.nan
        X = pd.concat([X, oh], axis=1)
    return X


def fit_predict(X, y, fit_rows, pred_rows, learner, seed):
    A = X[fit_rows]
    med = np.nanmedian(A, 0)
    med = np.where(np.isnan(med), 0.0, med)
    A = np.where(np.isnan(A), med, A)
    B = np.where(np.isnan(X[pred_rows]), med, X[pred_rows])
    if learner == 'rf':
        m = RandomForestClassifier(500, min_samples_leaf=5, max_features='sqrt', n_jobs=4, random_state=seed)
    else:
        mu, sd = A.mean(0), A.std(0) + 1e-9
        A, B = (A - mu) / sd, (B - mu) / sd
        m = LogisticRegression(C=0.1, max_iter=2000)
    return m.fit(A, y[fit_rows]).predict_proba(B)[:, 1]


def safe_auc(yv, p):
    return float(roc_auc_score(yv, p)) if 0 < yv.sum() < len(yv) else np.nan


def run_seed(csv, seed):
    warnings.filterwarnings('ignore')
    U, la, male, si, y, tr, va, _ = SM.load(csv, seed, True)
    m = SM.fit_model(U, la, male, si, y, tr, True)
    p_va = SM.score(m, U, la, male, si, va)['p1']
    p_oof = np.zeros(len(tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y[tr]):
        mf = SM.fit_model(U, la, male, si, y, tr[a], True)
        p_oof[b] = SM.score(mf, U, la, male, si, tr[b])['p1']
    ytr, yv = y[tr], y[va]
    t_hi, t_lo = np.quantile(p_oof[ytr == 0], Q_HI), np.quantile(p_oof[ytr == 1], Q_LO)
    zone = lambda p: np.where(p >= t_hi, 2, np.where(p <= t_lo, 0, 1))  # noqa: E731
    z_tr, z_va = zone(p_oof), zone(p_va)
    zrow = dict(seed=seed, t_lo=t_lo, t_hi=t_hi, floor=m['rho'] * m['mix']['pi'] / (m['rho'] * m['mix']['pi'] + 1 - m['rho']))
    for k, name in ((0, 'ctrl'), (1, 'und'), (2, 'asd')):
        zrow[f'{name}_share'] = float((z_va == k).mean())
        zrow[f'{name}_asd_rate'] = float(yv[z_va == k].mean()) if (z_va == k).any() else np.nan
        zrow[f'{name}_train_n'] = int((z_tr == k).sum())
    zrow['und_train_asd'] = int(ytr[z_tr == 1].sum())
    mid_tr, mid_va = tr[z_tr == 1], va[z_va == 1]
    ym = yv[z_va == 1]
    d = LF.leakfree_df(L.load_raw(csv), tr)
    rows, smd = [], []
    for kind in ('other', 'all'):
        Xdf = block(d, kind)
        X = Xdf.to_numpy(float)
        for learner in ('rf', 'logit'):
            spec = fit_predict(X, y, mid_tr, va, learner, seed)
            gen = fit_predict(X, y, tr, va, learner, seed)
            casc_dec = np.where(z_va == 2, 1, np.where(z_va == 0, 0, (spec >= .5).astype(int)))
            comb = z_va.astype(float)
            for k, sc in ((0, p_va), (1, spec), (2, p_va)):
                if (z_va == k).any():
                    comb[z_va == k] += rankdata(sc[z_va == k]) / ((z_va == k).sum() + 1)
            rows.append(dict(
                seed=seed, block=kind, learner=learner, und_n=len(mid_va),
                und_auc_stage1=safe_auc(ym, p_va[z_va == 1]), und_auc_specialist=safe_auc(ym, spec[z_va == 1]),
                und_auc_generalist=safe_auc(ym, gen[z_va == 1]),
                und_acc_stage1=float(((p_va[z_va == 1] >= .5) == ym).mean()),
                und_acc_specialist=float(((spec[z_va == 1] >= .5) == ym).mean()),
                all_auc_stage1=safe_auc(yv, p_va), all_auc_generalist=safe_auc(yv, gen), all_auc_cascade=safe_auc(yv, comb),
                all_acc_stage1=float(((p_va >= .5) == yv).mean()), all_acc_cascade=float((casc_dec == yv).mean()),
                all_acc_generalist=float(((gen >= .5) == yv).mean())))
        if kind == 'other':
            A = X[mid_tr]
            ya = y[mid_tr]
            for j, c in enumerate(Xdf.columns):
                a1, a0 = A[ya == 1, j], A[ya == 0, j]
                a1, a0 = a1[~np.isnan(a1)], a0[~np.isnan(a0)]
                if len(a1) > 5 and len(a0) > 5:
                    sp = np.sqrt((a1.var(ddof=1) + a0.var(ddof=1)) / 2)
                    smd.append(dict(seed=seed, column=c, smd=float((a1.mean() - a0.mean()) / sp) if sp > 0 else 0.0,
                                    n_asd=len(a1), n_tc=len(a0)))
    return zrow, rows, smd


def main():
    csv, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    res = [run_seed(csv, s) for s in range(5)]
    Z = pd.DataFrame([r[0] for r in res])
    R = pd.DataFrame([x for r in res for x in r[1]])
    S = pd.DataFrame([x for r in res for x in r[2]])
    Z.to_csv(os.path.join(out, 'stage2_zones.csv'), index=False)
    R.to_csv(os.path.join(out, 'stage2_val.csv'), index=False)
    S.to_csv(os.path.join(out, 'stage2_silent_smd.csv'), index=False)
    pd.set_option('display.width', 250)
    print(Z.round(3).to_string(index=False))
    print(Z.drop(columns='seed').agg(['mean', 'std']).round(3).to_string())
    g = R.groupby(['block', 'learner'], sort=False).agg(['mean', 'std']).drop(columns='seed', level=0)
    print(g.round(3).T.to_string())
    for (kind, learner), q in R.groupby(['block', 'learner'], sort=False):
        q = q.sort_values('seed')
        for a, b in (('und_auc_specialist', 'und_auc_generalist'), ('und_auc_specialist', 'und_auc_stage1'),
                     ('all_auc_cascade', 'all_auc_stage1'), ('all_acc_cascade', 'all_acc_stage1')):
            dif = q[a].to_numpy() - q[b].to_numpy()
            print(f'{kind:5s} {learner:5s} {a} - {b}: {dif.mean():+.3f}  seeds up {int((dif > 0).sum())}/5  '
                  f'p={ttest_rel(q[a], q[b]).pvalue:.3f}  [{" / ".join(f"{x:+.3f}" for x in dif)}]')
    t = S.groupby('column').smd.agg(['mean', 'std', lambda v: int((np.sign(v) == np.sign(v.mean())).sum())])
    t.columns = ['smd_mean', 'smd_sd', 'seeds_same_sign']
    print(t.reindex(t.smd_mean.abs().sort_values(ascending=False).index).head(12).round(3).to_string())


if __name__ == '__main__':
    main()
