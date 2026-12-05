"""Do the children (c) cannot place have any other signal? A gated specialist model. Validation only.

The multiplicity analysis showed that near-equivalent models disagree on children whose (c) probability sits near the
decision cut; they have an IQ at or above their site's TC and little head motion, i.e. none of the signal (c) relies
on. Here a second model is trained only on such children, mostly from the columns (c) barely uses.

Gate (fixed from training rows only): a child is 'uncertain' if its calibrated (c) probability lies inside the band
that holds the GATE share of the training OOF probabilities closest to the sensitivity-.80 cut (the cut of the
multiplicity analysis). Training children are gated by their OOF probability, validation children by their
validation probability.

Specialists, fit on the gated training children only (about 40 % of 222):
  other columns   F3 without IQ (FIQ, VIQ, PIQ, WISC-IV, derived IQ columns, their flags) and without motion
                  (FD, func_quality, func_outlier, func_gsr): age, sex, handedness, BMI, eye status, the remaining
                  MRI QC, QC ratings, site
  all columns     the full F3 table (a 'local' model for the uncertain region)
each as RF (500 trees, leaf 5, sqrt, median imputation) and L2 logistic regression (C = .1, standardised).
Reported on the gated validation children: AUROC of (c), of each specialist and of the average of their ranks; and over
all validation children: AUROC when the gated children's (c) probability is averaged with the specialist's
calibrated probability (calibrated by 5-fold OOF inside the gated training children).

Usage: python -I dongyun_specialist.py <abide.csv> <sth_cache.pkl> <out_dir> [gate=0.4] [n_jobs=4]
Test rows are never predicted and test labels are never read.
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import dongyun_common as D
import dongyun_pairboost as P
import dongyun_sth_cache as K
import sth_lib as S

IQ = ('FIQ', 'VIQ', 'PIQ', 'WISC_IV_', 'VIQ_minus_PIQ', 'FIQ_minus_meanVP')
MOTION = tuple(P.MOTION_COLS)


def is_other(c):
    b = c[5:] if c.startswith('MISS_') else c
    return not b.startswith(IQ) and b not in MOTION


def fit_pred(kind, X, y, fit_rows, pred_rows, seed):
    med = np.nanmedian(X[fit_rows], 0)
    Z = np.where(np.isnan(X), np.where(np.isnan(med), 0, med), X)
    if kind == 'RF':
        m = RandomForestClassifier(500, min_samples_leaf=5, max_features='sqrt', random_state=seed, n_jobs=1)
        return m.fit(Z[fit_rows], y[fit_rows]).predict_proba(Z[pred_rows])[:, 1]
    mu, sd = Z[fit_rows].mean(0), Z[fit_rows].std(0)
    sd[sd == 0] = 1
    Z = (Z - mu) / sd
    return LogisticRegression(C=0.1, max_iter=5000).fit(Z[fit_rows], y[fit_rows]).predict_proba(Z[pred_rows])[:, 1]


def seed_job(csv, cache, seed, gate):
    warnings.filterwarnings('ignore')
    df, y, C, _, _ = D.load(csv, cache)
    R = C[seed]
    tr, va = R['tr'], R['va']
    ytr, yv = y[tr], y[va]
    p_val, p_oof = D.ensemble_prob(S.STH_MEMBERS, R['oof'], R['val'], ytr)
    cut = np.quantile(p_oof[ytr == 1], 0.20)
    dist = np.abs(p_oof - cut)
    width = np.quantile(dist, gate)
    g_tr, g_va = dist <= width, np.abs(p_val - cut) <= width
    ctx = S.sth_context(df, y, tr)
    X, cols = ctx['F3']
    other = [j for j, c in enumerate(cols) if is_other(c)]
    feats = {'other columns': X[:, other], 'all columns': X}
    fr, pr = tr[g_tr], va[g_va]
    folds = S.sth_folds(y[fr], seed)
    out = dict(seed=seed, n_gate_tr=int(g_tr.sum()), n_gate_va=int(g_va.sum()), asd_gate_tr=float(ytr[g_tr].mean()),
               asd_gate_va=float(yv[g_va].mean()), cut=float(cut), band=(float(cut - width), float(cut + width)),
               n_other=len(other))
    sc = {}
    pc = p_val[g_va]
    out['auc_gate_c'] = roc_auc_score(yv[g_va], pc)
    out['auc_all_c'] = roc_auc_score(yv, p_val)
    for fname, Xf in feats.items():
        for kind in ('RF', 'logistic'):
            name = f'{kind}, {fname}'
            s = fit_pred(kind, Xf, y, fr, pr, seed)
            oof = np.zeros(len(fr))
            for a, b in folds:
                oof[b] = fit_pred(kind, Xf, y, fr[a], fr[b], seed)
            cal = LogisticRegression(C=1e6).fit(oof[:, None], y[fr])
            ps = cal.predict_proba(s[:, None])[:, 1]
            out[f'auc_gate|{name}'] = roc_auc_score(yv[g_va], s)
            out[f'auc_gate|(c) + {name}'] = roc_auc_score(yv[g_va], rankdata(pc) + rankdata(s))
            pall = p_val.copy()
            pall[g_va] = (pc + ps) / 2
            out[f'auc_all|(c), gate averaged with {name}'] = roc_auc_score(yv, pall)
            out[f'oof_auc_gate|{name}'] = roc_auc_score(y[fr], oof)
            sc[name] = s
    return out


def main():
    csv, cache, out_dir = sys.argv[1:4]
    gate = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4
    n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    rows = Parallel(n_jobs=n_jobs)(delayed(seed_job)(csv, cache, s, g) for g in (0.3, 0.4, 0.5) for s in range(5))
    for r, g in zip(rows, [g for g in (0.3, 0.4, 0.5) for _ in range(5)]):
        r['gate'] = g
    rows = pd.DataFrame(rows)
    rows.to_csv(os.path.join(out_dir, 'specialist_per_seed.csv'), index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    pd.set_option('display.max_rows', 100)
    for g, gg in rows.groupby('gate'):
        print(f'== gate {g} (main {gate}): train gated {gg.n_gate_tr.mean():.0f}, val gated {gg.n_gate_va.mean():.0f}, '
              f'ASD share {gg.asd_gate_va.mean():.2f}, band {np.mean([b[0] for b in gg.band]):.2f}-'
              f'{np.mean([b[1] for b in gg.band]):.2f}, other columns {gg.n_other.mean():.0f}')
        cs = [c for c in gg.columns if c.startswith(('auc_', 'oof_'))]
        t = pd.DataFrame({'mean': gg[cs].mean(), 'sd': gg[cs].std()})
        base_g, base_a = gg['auc_gate_c'], gg['auc_all_c']
        t['minus_c'] = [np.mean(gg[c] - (base_a if c.startswith('auc_all') else base_g)) if c.startswith('auc_') else np.nan
                        for c in cs]
        t['p'] = [D.paired_t(gg[c] - (base_a if c.startswith('auc_all') else base_g)) if c.startswith('auc_') else np.nan
                  for c in cs]
        t['seeds_above'] = [int(((gg[c] - (base_a if c.startswith('auc_all') else base_g)) > 0).sum())
                            if c.startswith('auc_') else np.nan for c in cs]
        print(t.round(3).to_string())
    summ = rows.drop(columns=['band']).groupby('gate').mean(numeric_only=True).T
    summ.round(4).to_csv(os.path.join(out_dir, 'specialist_summary.csv'))


if __name__ == '__main__':
    main()
