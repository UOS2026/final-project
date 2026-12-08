"""Independent check of the chance-corrected site discount of run_cc_trees.py (validation only).

Three questions:
  1. placebo   does the penalty still help when the site labels of the training rows are shuffled?  If it does, the
               gain is a generic regulariser (small nodes), not a site effect.
  2. head-to-head   corrected penalty vs the simple known alternative (subtract the site mean of the training label,
               then grow an ordinary forest), and both together.
  3. new sites  three ways of averaging the held-out-site AUROC, and the between-site share of the scores there.

Same data, inputs (gap + dev_iq), forest settings and seeds as run_cc_trees / run_kp_trees.  Test rows are never read.
Code by Claude (on request).

    python scripts/run_cc_check.py --workers 14
    python scripts/run_cc_check.py --summary
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_cc_trees as cc      # noqa: E402
import run_hg_boost as hg      # noqa: E402
import run_kp_trees as kp      # noqa: E402
import run_pn_boost as pn      # noqa: E402

OUT = os.path.join(pn.ROOT, 'results', 'cc_check')
VARIANTS = {                      # name -> (mu, corrected, centre labels by site, shuffle site labels)
    'plain forest': (0.0, False, False, False),
    'penalty 4': (4.0, False, False, False),
    'corrected 4': (4.0, True, False, False),
    'corrected 16': (16.0, True, False, False),
    'centred labels': (0.0, False, True, False),
    'corrected 16 + centred labels': (16.0, True, True, False),
    'penalty 4, shuffled sites': (4.0, False, False, True),
    'corrected 16, shuffled sites': (16.0, True, False, True),
    'centred labels, shuffled sites': (0.0, False, True, True),
}
PAIRS = [
    ('corrected 4', 'penalty 4'), ('corrected 16', 'penalty 4'), ('corrected 4', 'plain forest'),
    ('corrected 16', 'plain forest'), ('corrected 4', 'centred labels'), ('corrected 16', 'centred labels'),
    ('corrected 16 + centred labels', 'corrected 16'), ('corrected 16 + centred labels', 'centred labels'),
    ('penalty 4, shuffled sites', 'plain forest'), ('corrected 16, shuffled sites', 'plain forest'),
    ('centred labels, shuffled sites', 'plain forest'), ('penalty 4', 'penalty 4, shuffled sites'),
]


def run_job(job):
    protocol, seed, fold, name = job
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    tr, va, _ = pn.random_split(len(y), seed)
    if protocol == 'newsite':
        held = hg.site_folds(site, seed)[fold]
        tr, va = tr[~np.isin(site[tr], list(held))], va[np.isin(site[va], list(held))]
    cells = pn.detect_cells(df, y, tr)
    X, names = pn.features(pn.harmonise(df, cells), 'leakfree')
    X, names = kp.augment(X, names, tr, y, site, d['n_num'], ('gap', 'dev_iq'))      # uses the true sites
    mu, corrected, centre, shuffle = VARIANTS[name]
    ytr = y[tr].astype(float)
    s_tr = site[tr]
    if shuffle:                                                                       # placebo grouping, same sizes
        s_tr = np.random.RandomState(777 + seed).permutation(s_tr)
    B = kp.site_onehot(s_tr)
    yfit = None
    if centre:
        yfit = ytr - (pd.Series(ytr).groupby(s_tr).transform('mean').to_numpy() - ytr.mean())
    t0 = time.time()
    m = cc.CCEnsemble([('hyper', B, 0.0, mu)] if mu else [], cc=corrected, site_oh=B, seed=seed,
                      **cc.MODE).fit(X[tr], ytr, X[va], y[va], y_fit=yfit)
    s = m.Fv
    two = len(np.unique(y[va])) == 2
    row = dict(protocol=protocol, seed=seed, fold=fold, variant=name, n_tr=len(tr), n_va=len(va),
               val_auc=pn.auroc(y[va], s) if two else np.nan,
               within_site_auc=pn.within_site_auroc(y[va], s, site[va]), oob_auc=m.oob_auc,
               val_site_share=hg.site_share(s, site[va]), sec=time.time() - t0)
    return row, (job, va, s)


def summary():
    pd.set_option('display.width', 250)
    r = pd.read_csv(os.path.join(OUT, 'check_val.csv'))
    P = {j: (va, s) for j, va, s in pd.read_pickle(os.path.join(OUT, 'check_val_preds.pkl'))}
    y, site = hg.data()['y'], hg.data()['site']
    std = r[r.protocol == 'std']
    w = std.pivot(index='variant', columns='seed', values='val_auc')
    t = pd.DataFrame(dict(val=w.mean(1), oob=std.groupby('variant').oob_auc.mean(),
                          within_site=std.groupby('variant').within_site_auc.mean(),
                          site_share=std.groupby('variant').val_site_share.mean(),
                          per_seed=[' '.join(f'{a:.3f}' for a in w.loc[v]) for v in w.index]))
    print('[std] official split, val AUROC, mean over seeds 0-4')
    print(t.reindex(list(VARIANTS)).round(3).to_string())
    new = r[r.protocol == 'newsite']
    if len(new):
        rec = []
        for (seed, name), g in new.groupby(['seed', 'variant']):
            ok = g.dropna(subset=['val_auc'])
            va = np.concatenate([P[('newsite', seed, f, name)][0] for f in g.fold])
            sc = np.concatenate([P[('newsite', seed, f, name)][1] for f in g.fold])
            rec.append(dict(variant=name, fold_mean=ok.val_auc.mean(),
                            fold_mean_weighted=np.average(ok.val_auc, weights=ok.n_va),
                            pooled=pn.auroc(y[va], sc), pooled_site_share=hg.site_share(sc, site[va]),
                            within_site=g.within_site_auc.mean()))
        print('\n[newsite] held-out site groups: plain mean over the 5 groups, size-weighted mean, all held-out rows '
              'of a seed pooled, and the between-site share of the pooled scores (mean over seeds)')
        print(pd.DataFrame(rec).groupby('variant').mean().reindex(list(VARIANTS)).round(3).to_string())
    rng = np.random.RandomState(0)
    W = [np.bincount(rng.randint(0, len(y), len(y)), minlength=len(y)) for _ in range(2000)]

    def diff(a, b, wt=None):
        out = []
        for seed in range(5):
            va, sa = P[('std', seed, 0, a)]
            sb = P[('std', seed, 0, b)][1]
            rep = np.arange(len(va)) if wt is None else np.repeat(np.arange(len(va)), wt[va])
            out.append(pn.auroc(y[va][rep], sa[rep]) - pn.auroc(y[va][rep], sb[rep]))
        return np.mean(out)

    print('\n[std] mean val AUROC difference, subject-level bootstrap 95% interval (2,000 draws), share above 0')
    for a, b in PAIRS:
        dr = np.array([diff(a, b, wt) for wt in W])
        lo, hi = np.percentile(dr, [2.5, 97.5])
        print(f'{a:32s} - {b:28s}: {diff(a, b):+.3f} [{lo:+.3f}, {hi:+.3f}]  P(>0) {np.mean(dr > 0):.3f}')


    def diff_new(a, b, wt=None):                       # pooled over the held-out rows of a seed
        out = []
        for seed in range(5):
            va = np.concatenate([P[('newsite', seed, f, a)][0] for f in range(hg.N_FOLDS)])
            sa = np.concatenate([P[('newsite', seed, f, a)][1] for f in range(hg.N_FOLDS)])
            sb = np.concatenate([P[('newsite', seed, f, b)][1] for f in range(hg.N_FOLDS)])
            rep = np.arange(len(va)) if wt is None else np.repeat(np.arange(len(va)), wt[va])
            out.append(pn.auroc(y[va][rep], sa[rep]) - pn.auroc(y[va][rep], sb[rep]))
        return np.mean(out)

    if len(new):
        print('\n[newsite] pooled val AUROC difference, same bootstrap')
        for a, b in NEW_PAIRS:
            dr = np.array([diff_new(a, b, wt) for wt in W])
            lo, hi = np.percentile(dr, [2.5, 97.5])
            print(f'{a:32s} - {b:28s}: {diff_new(a, b):+.3f} [{lo:+.3f}, {hi:+.3f}]  P(>0) {np.mean(dr > 0):.3f}')


NEW_PAIRS = [
    ('penalty 4', 'plain forest'), ('corrected 16', 'plain forest'), ('corrected 16', 'penalty 4'),
    ('centred labels', 'plain forest'), ('corrected 16', 'centred labels'),
    ('corrected 16 + centred labels', 'plain forest'), ('corrected 16 + centred labels', 'corrected 16'),
    ('corrected 16, shuffled sites', 'plain forest'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.summary:
        return summary()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(p, s, f, n) for p in ('std', 'newsite') for s in range(5)
            for f in (range(hg.N_FOLDS) if p == 'newsite' else [0]) for n in VARIANTS]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run_job, jobs))
    pd.DataFrame([x[0] for x in res]).to_csv(os.path.join(OUT, 'check_val.csv'), index=False)
    pd.to_pickle([x[1] for x in res], os.path.join(OUT, 'check_val_preds.pkl'))
    print(f'{len(jobs)} fits in {time.time() - t0:.0f} s')
    summary()


if __name__ == '__main__':
    main()
