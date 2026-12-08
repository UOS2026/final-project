"""Within-site pairwise learning and counterfactual head-motion augmentation. Validation only.

Idea 1, within-site pairs. ABIDE sites recruited ASD and TC children under different rules (IQ matching or not, motion
limits). A model fit with the usual pointwise loss is rewarded both for ordering children within a site and for
telling apart sites that recruited differently. A pairwise loss whose pairs are restricted to one ASD and one TC child
of the same site (conditional logistic regression for matched case-control data; query groups in learning to rank)
rewards only the first. The validation AUROC is split the same way: within-site pairs vs between-site pairs.

Idea 2, counterfactual augmentation (Kaushik et al., ICLR 2020, for text). Every training child with head-motion data
is copied once with its three FD columns replaced by the value it would have at the same rank in the other group
(ASD -> TC-like FD, TC -> ASD-like FD), using the rank-preserving quantile mapping of dongyun_mediation.py fitted on
the fit rows only. In the augmented data FD no longer separates the labels, so a model cannot use it as a shortcut,
while every other column (and FD's relation to them) is kept. This is softer than deleting the FD columns.
A second version swaps the whole motion block: the three FD columns plus the functional QC columns that track FD
(func_quality rho .49, func_outlier .40, func_gsr .21 with mean FD); with FD alone swapped, these columns keep the
original motion and a model can learn the mismatch.

Models (all on the leak-free F3 table of sth_lib, which keeps NaN; site is a column there as one-hot):
  linear logistic        L2 logistic regression (median imputation, standardised)
  linear conditional     L2 logistic on within-site ASD - TC differences (conditional logistic regression)
  boost logistic         gradient boosting written here: sklearn regression trees on Newton targets (-g/h, weight h),
                         depth 2-3, eta .05, 80 % rows per round, 60 % columns per split, leaves >= 5
  boost pairs (global)   the same booster with a pairwise logistic loss over all ASD-TC pairs (like stage 12 rank)
  boost pairs (site)     the same booster, pairs restricted to the same site
each without augmentation, with the FD swap and with the motion-block swap. Depth / rounds (boosters) and C (linear) are chosen once per seed by 5-fold
CV AUROC inside the training rows (copies follow their originals); OOF scores use the same folds as the team code.

Validation measures: AUROC; within-site and between-site AUROC; FD pathway share = (AUROC - AUROC with validation ASD
rows given TC-like FD, same fitted model) / (AUROC - .5); mean within-group Spearman correlation of score and log FD.
Test rows are never predicted and test labels are never read.

Usage: python -I dongyun_pairboost.py <abide.csv> <sth_cache.pkl> <out_dir> <fig_dir> [n_jobs=4]
"""
import os
import pickle
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor

import dongyun_common as D
import dongyun_mediation as M
import dongyun_sth_cache as K
import sth_lib as S

ETA, MIN_LEAF, SUBSAMPLE, COLS = 0.05, 5, 0.8, 0.6
ROUNDS = (50, 100, 200, 300, 450, 600)
DEPTHS = (2, 3)
CS = (0.003, 0.01, 0.03, 0.1)
MOTION_COLS = list(K.FD_COLS) + ['func_outlier', 'func_quality', 'func_gsr']
M.BLOCKS['motion'] = (MOTION_COLS, True)  # log1p scale, as for FD
AUGS = {'none': None, 'FD swap': 'FD', 'motion swap': 'motion'}
MODELS = ('linear logistic', 'linear conditional', 'boost logistic', 'boost pairs (global)', 'boost pairs (site)')


# ------------------------------------------------------------------ booster
def grad(loss, F, y, grp):
    if loss == 'logistic':
        p = 1 / (1 + np.exp(-np.clip(F, -30, 30)))
        return p - y, np.maximum(p * (1 - p), 1e-6)
    a, t = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    W = np.ones((len(a), len(t))) if loss == 'pairs-global' else (grp[a][:, None] == grp[t][None, :]).astype(float)
    W *= len(y) / max(W.sum(), 1.0)
    s = 1 / (1 + np.exp(np.clip(F[a][:, None] - F[t][None, :], -30, 30)))  # P(pair in the wrong order)
    g, h = np.zeros(len(y)), np.zeros(len(y))
    g[a], g[t] = -(W * s).sum(1), (W * s).sum(0)
    hh = W * s * (1 - s)
    h[a], h[t] = hh.sum(1), hh.sum(0)
    return g, np.maximum(h, 1e-6)


class Boost:
    def __init__(self, loss, depth, rounds, seed):
        self.loss, self.depth, self.rounds, self.seed = loss, depth, rounds, seed

    def fit(self, X, y, grp):
        rng = np.random.RandomState(self.seed)
        F, self.trees = np.zeros(len(y)), []
        for _ in range(self.rounds):
            g, h = grad(self.loss, F, y, grp)
            idx = rng.rand(len(y)) < SUBSAMPLE
            t = DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=MIN_LEAF, max_features=COLS,
                                      random_state=rng.randint(1 << 30)).fit(X[idx], -g[idx] / h[idx],
                                                                              sample_weight=h[idx])
            F += ETA * t.predict(X)
            self.trees.append(t)
        return self

    def staged(self, X, checkpoints):
        out, F = {}, np.zeros(len(X))
        for r, t in enumerate(self.trees, 1):
            F = F + ETA * t.predict(X)
            if r in checkpoints:
                out[r] = F.copy()
        return out

    def predict(self, X):
        return ETA * np.sum([t.predict(X) for t in self.trees], 0)


# ------------------------------------------------------------------ linear models
def lin_prep(X, rows):
    med = np.nanmedian(X[rows], 0)
    Z = np.where(np.isnan(X), np.where(np.isnan(med), 0, med), X)
    mu, sd = Z[rows].mean(0), Z[rows].std(0)
    sd[sd == 0] = 1
    return (Z - mu) / sd


def fit_linear(Z, y, grp, rows, kind, C):
    if kind == 'linear logistic':
        return LogisticRegression(C=C, max_iter=5000).fit(Z[rows], y[rows]).coef_[0]
    a, t = rows[y[rows] == 1], rows[y[rows] == 0]
    ia, it = np.nonzero(grp[a][:, None] == grp[t][None, :])
    Dd = Z[a[ia]] - Z[t[it]]
    Xd, yd = np.vstack([Dd, -Dd]), np.r_[np.ones(len(Dd)), np.zeros(len(Dd))]
    return LogisticRegression(C=C, fit_intercept=False, max_iter=5000).fit(Xd, yd).coef_[0]


# ------------------------------------------------------------------ data frames with counterfactual rows
def frame(df, y, tr, va, fit_rows, aug):
    """Rows: originals | validation ASD with TC-like FD | (aug) copies of fit rows with FD swapped to the other group.
    Training rows and the mapping for the copies use fit_rows only; the validation mapping uses tr (as in mediation)."""
    M.BLOCKS.setdefault('motion', (MOTION_COLS, True))  # module-level line does not run in joblib workers
    fd_ok = df['func_mean_fd'].notna().to_numpy()
    cfv = M.counterfactual(df, y, tr, va, ['FD'], 1, 0)
    vrows = va[(y[va] == 1) & fd_ok[va]]
    parts, ys, orig = [df, cfv.loc[vrows]], [y, y[vrows]], [np.arange(len(df)), vrows]
    if aug:
        for src, dst in ((1, 0), (0, 1)):
            d2 = M.counterfactual(df, y, fit_rows, fit_rows, [aug], src, dst)
            rows = fit_rows[(y[fit_rows] == src) & fd_ok[fit_rows]]
            parts.append(d2.loc[rows])
            ys.append(y[rows])
            orig.append(rows)
    d = pd.concat(parts, ignore_index=True)
    n = len(df)
    cf_idx = np.arange(n, n + len(vrows))
    copy_idx = np.arange(n + len(vrows), len(d))
    orig = np.concatenate(orig)
    ctx = S.sth_context(d, np.concatenate(ys), np.concatenate([tr, copy_idx]))
    grp = S.sth_clean_cat(d['SITE_ID']).astype(str).to_numpy()
    return dict(X=ctx['F3'][0], y=np.concatenate(ys), grp=grp, orig=orig, cf_idx=cf_idx, vrows=vrows,
                copy_idx=copy_idx, ctx=ctx)


def with_copies(Fr, rows):
    return np.concatenate([rows, Fr['copy_idx'][np.isin(Fr['orig'][Fr['copy_idx']], rows)]])


def auc(yv, s):
    return roc_auc_score(yv, s) if len(np.unique(yv)) > 1 else np.nan


def choose(Fr, model, tr, folds, seed):
    X, y, grp = Fr['X'], Fr['y'], Fr['grp']
    if model.startswith('linear'):
        Z = lin_prep(X, with_copies(Fr, tr))
        sc = {C: np.mean([auc(y[tr[b]], Z[tr[b]] @ fit_linear(Z, y, grp, with_copies(Fr, tr[a]), model, C))
                          for a, b in folds]) for C in CS}
        return dict(C=max(sc, key=sc.get)), sc
    loss = {'boost logistic': 'logistic', 'boost pairs (global)': 'pairs-global', 'boost pairs (site)': 'pairs-site'}[model]
    sc = {}
    for dpt in DEPTHS:
        per = {r: [] for r in ROUNDS}
        for a, b in folds:
            fr = with_copies(Fr, tr[a])
            st = Boost(loss, dpt, max(ROUNDS), seed).fit(X[fr], y[fr], grp[fr]).staged(X[tr[b]], set(ROUNDS))
            for r in ROUNDS:
                per[r].append(auc(y[tr[b]], st[r]))
        sc.update({(dpt, r): float(np.mean(v)) for r, v in per.items()})
    dpt, r = max(sc, key=sc.get)
    return dict(loss=loss, depth=dpt, rounds=r), sc


def fit_predict(Fr, model, hp, fit_rows, pred_rows, seed):
    X, y, grp = Fr['X'], Fr['y'], Fr['grp']
    if model.startswith('linear'):
        Z = lin_prep(X, fit_rows)
        return Z[pred_rows] @ fit_linear(Z, y, grp, fit_rows, model, hp['C'])
    return Boost(hp['loss'], hp['depth'], hp['rounds'], seed).fit(X[fit_rows], y[fit_rows], grp[fit_rows]).predict(X[pred_rows])


def job(csv, seed, aug, out_dir):
    key = {None: '0', 'FD': '1', 'motion': 'motion'}[aug]
    path = os.path.join(out_dir, 'parts', f'pairboost_{seed}_{key}.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    warnings.filterwarnings('ignore')
    t0 = time.time()
    df = pd.read_csv(csv).replace(-9999, np.nan)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    tr, va, _ = K.random_split(len(y), seed)  # test indices are never used
    folds = S.sth_folds(y[tr], seed)
    Fr = frame(df, y, tr, va, tr, aug)
    fold_frames = [frame(df, y, tr, va, tr[a], aug) if aug else Fr for a, _ in folds]
    res = dict(seed=seed, aug=aug, vrows=Fr['vrows'], n_copies=len(Fr['copy_idx']), models={})
    for model in MODELS:
        hp, cv = choose(Fr, model, tr, folds, seed)
        pred = fit_predict(Fr, model, hp, with_copies(Fr, tr), np.concatenate([va, Fr['cf_idx']]), seed)
        oof = np.zeros(len(tr))
        for (a, b), Fk in zip(folds, fold_frames):
            oof[b] = fit_predict(Fk, model, hp, with_copies(Fk, tr[a]), tr[b], seed)
        res['models'][model] = dict(hp=hp, cv=cv, val=pred[:len(va)], val_cf=pred[len(va):], oof=oof)
    res['sec'] = time.time() - t0
    with open(path + '.tmp', 'wb') as fh:
        pickle.dump(res, fh)
    os.replace(path + '.tmp', path)
    print(f'done seed {seed} aug {aug} {res["sec"]:.0f}s', flush=True)
    return res


# ------------------------------------------------------------------ evaluation
def pair_aucs(score, y, grp):
    a, t = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = score[a][:, None] - score[t][None, :]
    win = (d > 0) + 0.5 * (d == 0)
    same = grp[a][:, None] == grp[t][None, :]
    return float(win[same].mean()), float(win[~same].mean())


def site_aucs(score, y, grp, min_n=4):
    out = {}
    for g in np.unique(grp):
        m = grp == g
        if (y[m] == 1).sum() >= min_n and (y[m] == 0).sum() >= min_n:
            out[g] = roc_auc_score(y[m], score[m])
    return out


def measures(name, s, s_cf, yv, grp, va, vrows, lfd):
    a = roc_auc_score(yv, s)
    w, b = pair_aucs(s, yv, grp)
    s2 = s.copy()
    if s_cf is not None:
        s2[np.isin(va, vrows)] = s_cf
    a_cf = roc_auc_score(yv, s2) if s_cf is not None else np.nan
    rho = np.nanmean([spearmanr(s[(yv == c) & ~np.isnan(lfd)], lfd[(yv == c) & ~np.isnan(lfd)]).statistic for c in (0, 1)])
    sa = site_aucs(s, yv, grp)
    return dict(model=name, auc=a, within_site=w, between_site=b, auc_fd_cf=a_cf, fd_share=(a - a_cf) / (a - 0.5),
                rho_fd=rho, site_auc_sd=float(np.std(list(sa.values()))), n_sites=len(sa))


def main():
    csv, cache, out_dir, fig_dir = sys.argv[1:5]
    n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    os.makedirs(os.path.join(out_dir, 'parts'), exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    df, y, C, _, _ = D.load(csv, cache)
    t = time.time()
    jobs = [(s, aug) for aug in AUGS.values() for s in C]
    res = Parallel(n_jobs=n_jobs)(delayed(job)(csv, s, aug, out_dir) for s, aug in jobs)
    print(f'{len(res)} jobs, {time.time() - t:.0f} s')
    J = {key: r for key, r in zip(jobs, res)}
    rows, hps = [], []
    site_all = S.sth_clean_cat(df['SITE_ID']).astype(str).to_numpy()
    lfd_all = np.log(df['func_mean_fd'].to_numpy(float))
    for s, R in C.items():
        tr, va = R['tr'], R['va']
        yv, grp, lfd = y[va], site_all[va], lfd_all[va]
        vrows = J[(s, None)]['vrows']
        ref = {}
        p_c = D.ensemble_prob(S.STH_MEMBERS, R['oof'], R['val'], y[tr])[0]
        med = os.path.join(out_dir, 'parts', f'med_{s}_FD_ASD-TC.pkl')
        p_c_cf = None
        if os.path.exists(med):
            o = pickle.load(open(med, 'rb'))['out']
            p_c_cf = D.ensemble_prob(S.STH_MEMBERS, R['oof'], o, y[tr])[0][np.isin(va, vrows)]
        rows.append(dict(seed=s, aug='—', **measures('(c) S+T+H', p_c, p_c_cf, yv, grp, va, vrows, lfd)))
        rows.append(dict(seed=s, aug='—', **measures('(c) without FD', D.val_rank(S.STH_MEMBERS, R['nofd']), None,
                                                     yv, grp, va, vrows, lfd)))
        for lab, aug in AUGS.items():
            r = J[(s, aug)]
            for m, o in r['models'].items():
                rows.append(dict(seed=s, aug=lab, **measures(m, o['val'], o['val_cf'], yv, grp,
                                                                                      va, vrows, lfd)))
                hps.append(dict(seed=s, aug=aug, model=m, **o['hp'], n_copies=r['n_copies']))
            # exploratory: rank-average with (c)
            for m in ('boost pairs (site)', 'linear conditional'):
                sc = (D.val_rank(S.STH_MEMBERS, R['val']) * 4 + S.sth_rank(r['models'][m]['val'])) / 5
                rows.append(dict(seed=s, aug=lab,
                                 **measures(f'(c) + {m} (5th member)', sc, None, yv, grp, va, vrows, lfd)))
    rows, hps = pd.DataFrame(rows), pd.DataFrame(hps)
    rows.to_csv(os.path.join(out_dir, 'pairboost_per_seed.csv'), index=False)
    hps.to_csv(os.path.join(out_dir, 'pairboost_hyperparams.csv'), index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    g = rows.groupby(['model', 'aug'], sort=False)
    summ = g.mean(numeric_only=True).drop(columns='seed').join(g.auc.std().rename('auc_sd'))
    base = rows[rows.model == '(c) S+T+H'].set_index('seed').auc
    for (m, a), gg in g:
        d = gg.set_index('seed').auc - base
        summ.loc[(m, a), 'minus_c'] = d.mean()
        summ.loc[(m, a), 'seeds_above_c'] = int((d > 0).sum())
        summ.loc[(m, a), 'p_vs_c'] = D.paired_t(d)
    for m in MODELS:  # augmentation effect, paired over seeds
        a0 = rows[(rows.model == m) & (rows.aug == 'none')].set_index('seed')
        for lab in ('FD swap', 'motion swap'):
            a1 = rows[(rows.model == m) & (rows.aug == lab)].set_index('seed')
            summ.loc[(m, lab), 'aug_minus_none'] = (a1.auc - a0.auc).mean()
            summ.loc[(m, lab), 'p_aug'] = D.paired_t(a1.auc - a0.auc)
            summ.loc[(m, lab), 'rho_fd_minus_none'] = (a1.rho_fd - a0.rho_fd).mean()
    for aug in AUGS:  # within-site vs global pairs, paired over seeds
        a0 = rows[(rows.model == 'boost pairs (global)') & (rows.aug == aug)].set_index('seed')
        a1 = rows[(rows.model == 'boost pairs (site)') & (rows.aug == aug)].set_index('seed')
        b0 = rows[(rows.model == 'boost logistic') & (rows.aug == aug)].set_index('seed')
        print(f'[{aug}] site - global pairs: AUROC {np.mean(a1.auc - a0.auc):+.3f} (p {D.paired_t(a1.auc - a0.auc):.3f}), '
              f'within {np.mean(a1.within_site - a0.within_site):+.3f}, between {np.mean(a1.between_site - a0.between_site):+.3f}; '
              f'site pairs - logistic: AUROC {np.mean(a1.auc - b0.auc):+.3f} (p {D.paired_t(a1.auc - b0.auc):.3f})')
    summ.round(4).to_csv(os.path.join(out_dir, 'pairboost_summary.csv'))
    print(summ.round(3).to_string())
    print(hps.groupby(['model', 'aug']).agg(lambda x: list(x)).drop(columns='seed').to_string())

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e4e3df', 'axes.axisbelow': True})
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.0), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    order = list(MODELS)
    x = np.arange(len(order))
    cols = {'none': '#9ec5f4', 'FD swap': '#1757ac', 'motion swap': '#6250d6'}
    for i, aug in enumerate(AUGS):
        m_ = summ.xs(aug, level='aug').loc[order]
        ax[0].bar(x + (i - 1) * 0.27, m_.auc - 0.5, bottom=0.5, width=0.26, color=cols[aug],
                  yerr=m_.auc_sd, capsize=2, label=f'augmentation: {aug}')
    cval = summ.loc[('(c) S+T+H', '—'), 'auc']
    ax[0].axhline(cval, color='#1baf7a', lw=1.2)
    ax[0].text(-0.4, cval + 0.004, f'(c) S+T+H {cval:.3f}', fontsize=7.5, color='#1b7a55')
    ax[0].set_xticks(x, [o.replace(' (', '\n(').replace('linear ', 'linear\n').replace('boost ', 'boost\n') for o in order],
                     fontsize=7.5)
    ax[0].set_ylim(0.5, 0.74)
    ax[0].set_ylabel('Validation AUROC')
    ax[0].legend(frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3)
    ax[0].set_title('a  Same booster, three losses', loc='left')
    for i, aug in enumerate(AUGS):
        m_ = summ.xs(aug, level='aug').loc[order]
        ax[1].scatter(m_.between_site, m_.within_site, color=cols[aug], s=30, zorder=3)
        for o, xx, yy in zip(order, m_.between_site, m_.within_site):
            if aug == 'none':
                ax[1].annotate(o.replace('boost ', '').replace('linear ', 'lin. '), (xx, yy), fontsize=6.5,
                               xytext=(4, 3), textcoords='offset points', color='#52514e')
    cc = summ.loc[('(c) S+T+H', '—')]
    ax[1].scatter(cc.between_site, cc.within_site, color='#1baf7a', marker='D', s=36, zorder=3)
    ax[1].annotate('(c)', (cc.between_site, cc.within_site), fontsize=7, xytext=(4, -9), textcoords='offset points',
                   color='#1b7a55')
    lo = min(ax[1].get_xlim()[0], ax[1].get_ylim()[0])
    hi = max(ax[1].get_xlim()[1], ax[1].get_ylim()[1])
    ax[1].plot([lo, hi], [lo, hi], ls=':', color='#52514e', lw=0.8)
    ax[1].set_xlabel('Between-site AUROC (ASD and TC from different sites)')
    ax[1].set_ylabel('Within-site AUROC (same site)')
    ax[1].set_title('b  Where does the ordering come from?', loc='left')
    for i, aug in enumerate(AUGS):
        m_ = summ.xs(aug, level='aug').loc[order]
        ax[2].bar(x + (i - 1) * 0.27, m_.rho_fd, width=0.26, color=cols[aug])
    ax[2].axhline(summ.loc[('(c) S+T+H', '—'), 'rho_fd'], color='#1baf7a', lw=1.2)
    ax[2].text(-0.4, summ.loc[('(c) S+T+H', '—'), 'rho_fd'] + 0.01, '(c)', fontsize=7.5, color='#1b7a55')
    ax[2].axhline(0, color='#52514e', lw=0.8)
    ax[2].set_xticks(x, [o.replace(' (', '\n(').replace('linear ', 'linear\n').replace('boost ', 'boost\n') for o in order],
                     fontsize=7.5)
    ax[2].set_ylabel('Spearman ρ, score vs log mean FD\n(within ASD and TC, averaged)')
    ax[2].set_title('c  Does the score still follow head motion?', loc='left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(fig_dir, f'fig_dy_pairboost.{ext}'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
