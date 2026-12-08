"""Site penalty whose strength is set by the data (validation only).

Observation behind it: in ABIDE I the between-site share of the label is at chance, (S - 1)/(n - 1), so every site
difference a tree learns is noise and a strong penalty is right.  In a table where sites truly differ in prevalence
the same penalty removes real information.  The strength should therefore follow how far the label's site share is
above chance.

Rule (random-intercept reading of the between-site penalty).  The penalty mu * sum_s n_s (Fbar_s - Fbar)^2 acts on
the site means of the score like a Gaussian prior with variance 1 / (mu * n_s).  A random site intercept with
variance tau^2 on the score scale gives prior variance tau^2.  Matching at the mean in-bag site size nbar:

    mu = 1 / (nbar * tau^2),      capped at MU_MAX

tau^2 by the method of moments from the training labels (one-way ANOVA, delta method to the score scale):

    sigma_a^2 = max(0, (MSB - MSW) / n0),   n0 = (n - sum_s n_s^2 / n) / (S - 1),   tau^2 = sigma_a^2 / (p (1 - p))^2

MSB <= MSW (label share at or below chance) gives tau^2 = 0 and mu = MU_MAX.  The penalty itself is the
chance-corrected one of run_cc_trees.py.  For prediction at new sites the site intercept is unknown, so the rule there
is simply mu = MU_MAX.

Runs: ABIDE I (official split and held-out site groups) and the synthetic multi-site study of run_kp_trees.py
(20 sites, logit = a_s + 0.9 z, a_s ~ N(0, tau^2)).  Derivation and code by Claude (on request).  No test rows.

    python scripts/run_auto_site.py --workers 14
    python scripts/run_auto_site.py --summary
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

OUT = os.path.join(pn.ROOT, 'results', 'auto_site')
MU_MAX = 64.0
SIM_VARIANTS = ('plain', 'penalty 4', 'corrected 64', 'auto')


def tau2_hat(y, site):
    """Method-of-moments variance of the site intercept on the score scale; 0 when the label's site share is at chance."""
    g = pd.Series(y).groupby(np.asarray(site))
    ns, mean = g.size().to_numpy(float), g.mean().to_numpy()
    n, S, p = ns.sum(), len(ns), float(np.mean(y))
    if S < 2 or n <= S:
        return 0.0
    msb = (ns * (mean - p) ** 2).sum() / (S - 1)
    msw = (g.apply(lambda v: ((v - v.mean()) ** 2).sum())).sum() / (n - S)
    n0 = (n - (ns ** 2).sum() / n) / (S - 1)
    return max(0.0, (msb - msw) / n0) / max(p * (1 - p), 1e-6) ** 2


def mu_auto(y, site, subsample):
    t2 = tau2_hat(y, site)
    nbar = subsample * len(y) / len(np.unique(site))
    return (MU_MAX if t2 <= 0 else min(MU_MAX, 1.0 / (nbar * t2))), t2


def fit(X, y, site, mu, corrected, seed, Xv, yv, hp):
    B = kp.site_onehot(site)
    return cc.CCEnsemble([('hyper', B, 0.0, mu)] if mu > 0 else [], cc=corrected, site_oh=B, seed=seed,
                         **hp).fit(X, y, Xv, yv)


# ----------------------------------------------------------------------------- ABIDE I
def abide_job(job):
    protocol, seed, fold = job
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    tr, va, _ = pn.random_split(len(y), seed)
    if protocol == 'newsite':
        held = hg.site_folds(site, seed)[fold]
        tr, va = tr[~np.isin(site[tr], list(held))], va[np.isin(site[va], list(held))]
    cells = pn.detect_cells(df, y, tr)
    X, names = pn.features(pn.harmonise(df, cells), 'leakfree')
    X, names = kp.augment(X, names, tr, y, site, d['n_num'], ('gap', 'dev_iq'))
    ytr = y[tr].astype(float)
    mu, t2 = mu_auto(ytr, site[tr], cc.MODE['subsample'])
    S = len(np.unique(site[tr]))
    m = fit(X[tr], ytr, site[tr], mu, True, seed, X[va], y[va], cc.MODE)
    two = len(np.unique(y[va])) == 2
    row = dict(protocol=protocol, seed=seed, fold=fold, n_tr=len(tr), n_va=len(va), tau2=t2, mu=mu,
               label_share=hg.site_share(ytr, site[tr]), chance=(S - 1) / (len(tr) - 1),
               val_auc=pn.auroc(y[va], m.Fv) if two else np.nan, oob_auc=m.oob_auc,
               val_site_share=hg.site_share(m.Fv, site[va]))
    return row, (job, va, m.Fv)


# ----------------------------------------------------------------------------- synthetic study
def sim_job(job):
    n_s, tau, variant, rep = job
    rng = np.random.RandomState(10_000 * rep + int(100 * tau) + n_s)          # same tables as run_kp_trees.sim_job
    S = 20

    def draw(site_ids, a, off, proxy, n_per):
        s = np.repeat(site_ids, n_per)
        z = rng.randn(len(s))
        yv = (rng.rand(len(s)) < pn.sigmoid(a[s] + 0.9 * z)).astype(float)
        X = np.column_stack([z[:, None] + off[s] + 1.5 * rng.randn(len(s), 3), proxy[s] + 0.3 * rng.randn(len(s), 5),
                             rng.randn(len(s), 4)])
        return X, yv, s

    a, off, proxy = tau * rng.randn(2 * S), 0.7 * rng.randn(2 * S, 3), rng.randn(2 * S, 5)
    Xtr, ytr, str_ = draw(np.arange(S), a, off, proxy, n_s)
    Xin, yin, sin = draw(np.arange(S), a, off, proxy, 200)
    Xnew, ynew, snew = draw(np.arange(S, 2 * S), a, off, proxy, 200)
    hp = dict(cc.MODE, per_round=200)
    mu_a, t2 = mu_auto(ytr, str_, hp['subsample'])
    mu, corrected = {'plain': (0.0, False), 'penalty 4': (4.0, False), 'corrected 64': (MU_MAX, True),
                     'auto': (mu_a, True)}[variant]
    m = fit(Xtr, ytr, str_, mu, corrected, rep, Xin, yin, hp)
    s_new = np.full(len(Xnew), m.f0) + sum(m.tree_output(t, Xnew) for t in m.trees) / len(m.trees)
    return dict(n_s=n_s, tau=tau, variant=variant, rep=rep, mu=mu, tau2_hat=t2, auc_in=pn.auroc(yin, m.Fv),
                auc_new=pn.auroc(ynew, s_new), share_in=hg.site_share(m.Fv, sin), share_new=hg.site_share(s_new, snew),
                label_share_train=hg.site_share(ytr, str_), chance=(S - 1) / (len(ytr) - 1))


def summary():
    pd.set_option('display.width', 250)
    a = pd.read_csv(os.path.join(OUT, 'auto_abide.csv'))
    std = a[a.protocol == 'std']
    print('[ABIDE I, official split] the rule on the 222 training rows of each seed, and the val AUROC of the forest')
    print(std[['seed', 'label_share', 'chance', 'tau2', 'mu', 'val_auc', 'oob_auc', 'val_site_share']].round(3)
          .to_string(index=False))
    print(f'mean val AUROC {std.val_auc.mean():.3f}')
    new = a[a.protocol == 'newsite'].dropna(subset=['val_auc'])
    if len(new):
        print(f'[ABIDE I, held-out site groups] size-weighted mean over groups, then seeds: '
              f'{new.groupby("seed").apply(lambda g: np.average(g.val_auc, weights=g.n_va)).mean():.3f}; '
              f'mu = {MU_MAX:g} in {int((new.mu == MU_MAX).sum())} of {len(new)} fits')
    s = pd.read_csv(os.path.join(OUT, 'auto_sim.csv'))
    for col, title in (('auc_in', 'AUROC on fresh rows of the training sites'), ('auc_new', 'AUROC on 20 new sites'),
                       ('share_in', 'between-site share of the score, training sites'),
                       ('share_new', 'between-site share of the score, new sites')):
        print(f'\n[synthetic] {title}, mean over 10 replicates')
        print(s.pivot_table(index=['n_s', 'tau'], columns='variant', values=col)[list(SIM_VARIANTS)].round(3).to_string())
    au = s[s.variant == 'auto']
    print('\n[synthetic] what the rule chose: label share of the training rows, chance, tau2 estimate (true tau^2 in '
          'the first column squared), median mu, share of replicates at the cap')
    print(au.groupby(['n_s', 'tau']).agg(label_share=('label_share_train', 'mean'), chance=('chance', 'mean'),
                                         tau2_hat=('tau2_hat', 'mean'), mu_median=('mu', 'median'),
                                         at_cap=('mu', lambda v: float((v == MU_MAX).mean()))).round(3).to_string())
    base = s[s.variant == 'plain'].set_index(['n_s', 'tau', 'rep'])
    for v in SIM_VARIANTS[1:]:
        cur = s[s.variant == v].set_index(['n_s', 'tau', 'rep'])
        dd = pd.DataFrame({'d_in': cur.auc_in - base.auc_in, 'd_new': cur.auc_new - base.auc_new}).reset_index()
        print(f'\n[synthetic] {v} minus plain: mean difference (replicates above 0 out of 10)')
        print(dd.groupby(['n_s', 'tau']).agg(d_in=('d_in', 'mean'), up_in=('d_in', lambda x: int((x > 0).sum())),
                                             d_new=('d_new', 'mean'), up_new=('d_new', lambda x: int((x > 0).sum())))
              .round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.summary:
        return summary()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    aj = [(p, s, f) for p in ('std', 'newsite') for s in range(5) for f in (range(hg.N_FOLDS) if p == 'newsite' else [0])]
    sj = [(n_s, tau, v, rep) for n_s in (6, 11, 40) for tau in (0.0, 0.5, 1.0) for v in SIM_VARIANTS for rep in range(10)]
    sj.sort(key=lambda j: -j[0])
    with ProcessPoolExecutor(a.workers) as ex:
        ra = list(ex.map(abide_job, aj))
        rs = list(ex.map(sim_job, sj))
    pd.DataFrame([r[0] for r in ra]).to_csv(os.path.join(OUT, 'auto_abide.csv'), index=False)
    pd.to_pickle([r[1] for r in ra], os.path.join(OUT, 'auto_abide_preds.pkl'))
    pd.DataFrame(rs).to_csv(os.path.join(OUT, 'auto_sim.csv'), index=False)
    print(f'{len(aj)} ABIDE fits and {len(sj)} synthetic fits in {time.time() - t0:.0f} s')
    summary()


if __name__ == '__main__':
    main()
