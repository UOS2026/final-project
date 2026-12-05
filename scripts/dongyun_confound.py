"""E4: does candidate (c) S+T+H rely on head motion or on IQ recruitment? Validation only, leak-free.

Reads the cache of dongyun_sth_cache.py. Three analyses:

1. Confound-isolated evaluation (after Chyzhyk et al., GigaScience 2022). The fitted model is unchanged; only the
   validation rows that are scored change. In each bin of a confound, the same number of ASD and TC subjects is
   drawn (the smaller class count), so in the subsample the confound has the same distribution in both groups and
   carries no label information. Designs: mean FD (quintiles), FIQ (quintiles), FD x FIQ (tertiles x tertiles),
   site. A missing confound value is its own bin. Bins come from the seed's validation rows; B draws per seed.
   'random' draws the same number of subjects per class without matching (subsampling noise only).
2. Model without head motion: the members refit without the three FD columns (cache 'nofd'), compared with (c)
   by the team score (members ranked among validation rows).
3. Grouped permutation importance of (c): validation rows of one column group permuted jointly (cache 'perm').

Usage: python -I dongyun_confound.py <abide.csv> <sth_cache.pkl> <out_dir> <fig_dir> [B=500]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import dongyun_common as D
import sth_lib as S


def bins_of(v, q):
    out = np.full(len(v), -1)
    ok = ~np.isnan(v)
    if ok.sum() >= q:
        edges = np.unique(np.quantile(v[ok], np.linspace(0, 1, q + 1)[1:-1]))
        out[ok] = np.searchsorted(edges, v[ok], 'right')
    return out


def design_bins(df, va):
    fd = df['func_mean_fd'].to_numpy(float)[va]
    fiq = df['FIQ'].to_numpy(float)[va]
    site = df['SITE_ID'].astype(str).to_numpy()[va]
    b_fd3, b_iq3 = bins_of(fd, 3), bins_of(fiq, 3)
    return {'random': np.zeros(len(va), int), 'FD': bins_of(fd, 5), 'FIQ': bins_of(fiq, 5),
            'FD x FIQ': (b_fd3 + 1) * 10 + (b_iq3 + 1), 'site': pd.factorize(site)[0]}, fd, fiq


def draw(yv, b, rng, n_per=None):
    """Indices of a class-balanced draw within each bin; for 'random', n_per subjects per class overall."""
    if n_per is not None:
        i1, i0 = np.flatnonzero(yv == 1), np.flatnonzero(yv == 0)
        return np.concatenate([rng.choice(i1, n_per, False), rng.choice(i0, n_per, False)])
    keep = []
    for g in np.unique(b):
        i1, i0 = np.flatnonzero((b == g) & (yv == 1)), np.flatnonzero((b == g) & (yv == 0))
        m = min(len(i1), len(i0))
        if m:
            keep += [rng.choice(i1, m, False), rng.choice(i0, m, False)]
    return np.concatenate(keep)


def auc_nan(y, v):
    v = np.where(np.isnan(v), np.nanmedian(v), v)
    return roc_auc_score(y, v)


def main():
    csv, cache, out_dir, fig_dir = sys.argv[1:5]
    B = int(sys.argv[5]) if len(sys.argv) > 5 else 500
    os.makedirs(out_dir, exist_ok=True)
    df, y, C, groups, reps = D.load(csv, cache)

    iso, nofd, perm, rel = [], [], [], []
    for s, R in C.items():
        tr, va = R['tr'], R['va']
        yv = y[va]
        scores = {fam: D.ensemble_prob(mem, R['oof'], R['val'], y[tr])[0] for fam, mem in D.FAMILIES.items()}
        scores['S+T+H (c), team val-rank'] = D.val_rank(S.STH_MEMBERS, R['val'])
        scores['S+T+H (c) without FD'] = D.val_rank(S.STH_MEMBERS, R['nofd'])
        scores['baseline (leak-free)'] = R['baseline']
        bins, fd, fiq = design_bins(df, va)
        # 1. confound-isolated evaluation
        n_fd = len(draw(yv, bins['FD'], np.random.RandomState(0))) // 2
        for dname, b in bins.items():
            rng = np.random.RandomState(100 + s)
            acc = {k: [] for k in list(scores) + ['conf_FD', 'conf_FIQ', 'n']}
            for _ in range(B):
                idx = draw(yv, b, rng, n_fd if dname == 'random' else None)
                for k, v in scores.items():
                    acc[k].append(roc_auc_score(yv[idx], v[idx]))
                acc['conf_FD'].append(auc_nan(yv[idx], fd[idx]))
                acc['conf_FIQ'].append(auc_nan(yv[idx], -fiq[idx]))
                acc['n'].append(len(idx))
            for k, v in acc.items():
                iso.append(dict(seed=s, design=dname, score=k, value=float(np.mean(v))))
        for k, v in scores.items():
            iso.append(dict(seed=s, design='full validation', score=k, value=roc_auc_score(yv, v)))
        iso.append(dict(seed=s, design='full validation', score='conf_FD', value=auc_nan(yv, fd)))
        iso.append(dict(seed=s, design='full validation', score='conf_FIQ', value=auc_nan(yv, -fiq)))
        iso.append(dict(seed=s, design='full validation', score='n', value=len(va)))
        # 2. without FD: AUROC and how strongly the score still follows FD within each class
        for k in ('S+T+H (c), team val-rank', 'S+T+H (c) without FD'):
            v = scores[k]
            rho = [spearmanr(v[(yv == c) & ~np.isnan(fd)], fd[(yv == c) & ~np.isnan(fd)]).statistic for c in (0, 1)]
            rho_iq = [spearmanr(v[(yv == c) & ~np.isnan(fiq)], fiq[(yv == c) & ~np.isnan(fiq)]).statistic for c in (0, 1)]
            nofd.append(dict(seed=s, model=k, auc=roc_auc_score(yv, v), rho_FD_TC=rho[0], rho_FD_ASD=rho[1],
                             rho_FIQ_TC=rho_iq[0], rho_FIQ_ASD=rho_iq[1]))
        for m in S.STH_MEMBERS:
            nofd.append(dict(seed=s, model=f'member {m}', auc=roc_auc_score(yv, R['val'][m]),
                             auc_nofd=roc_auc_score(yv, R['nofd'][m])))
        # 3. grouped permutation importance (team val-rank score of (c), and per member)
        base = roc_auc_score(yv, D.val_rank(S.STH_MEMBERS, R['val']))
        base_m = {m: roc_auc_score(yv, R['val'][m]) for m in S.STH_MEMBERS}
        for (g, r), o in R['perm'].items():
            row = dict(seed=s, group=g, rep=r, drop=base - roc_auc_score(yv, D.val_rank(S.STH_MEMBERS, o)))
            row.update({f'drop_{m}': base_m[m] - roc_auc_score(yv, o[m]) for m in S.STH_MEMBERS})
            perm.append(row)

    iso, nofd, perm = map(pd.DataFrame, (iso, nofd, perm))
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    iso.to_csv(os.path.join(out_dir, 'confound_isolation_per_seed.csv'), index=False)
    t = iso.groupby(['design', 'score'], sort=False).value.agg(['mean', 'std']).round(4)
    t.to_csv(os.path.join(out_dir, 'confound_isolation_summary.csv'))
    print(iso.pivot_table(index='score', columns='design', values='value', aggfunc='mean', sort=False).round(3).to_string())
    # paired change vs full validation, per design, for (c)
    for k in ('S+T+H (c)', 'S+T+H (c) without FD', 'RF (b)', 'baseline (leak-free)'):
        w = iso[iso.score == k].pivot(index='seed', columns='design', values='value')
        out = []
        for dname in ('random', 'FD', 'FIQ', 'FD x FIQ', 'site'):
            d = (w[dname] - w['full validation']).to_numpy()
            out.append(f'{dname} {d.mean():+.3f} (p={D.paired_t(d):.2f})')
        print(k, '| change vs full:', '; '.join(out))
    nofd.to_csv(os.path.join(out_dir, 'nofd_per_seed.csv'), index=False)
    print(nofd.groupby('model', sort=False).mean(numeric_only=True).drop(columns='seed').round(3).to_string())
    a = nofd[nofd.model == 'S+T+H (c), team val-rank'].set_index('seed').auc
    b = nofd[nofd.model == 'S+T+H (c) without FD'].set_index('seed').auc
    print(f'without FD - with FD: {(b - a).mean():+.3f}, {int(((b - a) > 0).sum())}/5 seeds higher, '
          f'p = {D.paired_t((b - a).to_numpy()):.3f}')
    perm.to_csv(os.path.join(out_dir, 'permutation_importance_per_rep.csv'), index=False)
    ps = perm.groupby(['seed', 'group']).mean(numeric_only=True).drop(columns='rep').reset_index()
    pt = ps.drop(columns='seed').groupby('group', sort=False).agg(['mean', 'std']).round(4)
    pt.to_csv(os.path.join(out_dir, 'permutation_importance_summary.csv'))
    print(ps.groupby('group', sort=False).mean(numeric_only=True).drop(columns='seed').round(3).to_string())

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e4e3df', 'axes.axisbelow': True})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    designs = ['full validation', 'random', 'FD', 'FIQ', 'FD x FIQ', 'site']
    models = ['baseline (leak-free)', 'RF (b)', 'S+T (a)', 'S+T+H (c)', 'S+T+H (c) without FD']
    for i, k in enumerate(models):
        w = iso[iso.score == k].pivot(index='seed', columns='design', values='value')[designs]
        x = np.arange(len(designs)) + (i - 2) * 0.13
        ax[0].errorbar(x, w.mean(), yerr=w.std(), fmt='o', ms=4, lw=1, capsize=0, color=D.COLORS[k], label=k)
    ax[0].axhline(0.5, color='#52514e', lw=0.8, ls=':')
    ax[0].set_xticks(range(len(designs)), ['full val', 'random\nsubsample', 'FD\nbalanced', 'FIQ\nbalanced',
                                           'FD × FIQ\nbalanced', 'site\nbalanced'])
    ax[0].set_ylabel('Validation AUROC (mean ± sd, 5 seeds)')
    ax[0].legend(frameon=False, fontsize=7.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.2))
    ax[0].set_title('a  Confound-isolated evaluation', loc='left')
    order = ps.groupby('group').drop.mean().sort_values().index
    m = ps.groupby('group').drop.agg(['mean', 'std']).loc[order]
    ax[1].barh(range(len(order)), m['mean'], xerr=m['std'], color='#1baf7a', error_kw=dict(lw=0.8))
    ax[1].set_yticks(range(len(order)), order)
    ax[1].axvline(0, color='#52514e', lw=0.8)
    ax[1].set_xlabel('AUROC drop when the group is permuted')
    ax[1].set_title('b  Grouped permutation importance, (c)', loc='left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(fig_dir, f'fig_dy_confound.{ext}'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
