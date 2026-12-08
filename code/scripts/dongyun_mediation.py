"""Is head motion a confound or part of autism? Counterfactual mediation analysis of candidate (c). Validation only.

Question. The confound analysis (dongyun_confound.py) treats framewise displacement (FD) as a nuisance to remove.
If autism itself makes people move more in the scanner, FD is a mediator (diagnosis -> FD -> score), and part of the
FD signal is real. This script measures how much of (c)'s discrimination flows through FD (and through IQ), and
checks whether FD tracks symptom severity within the diagnostic groups.

1. Counterfactual inputs (rank-preserving quantile mapping, in the spirit of counterfactual fairness / fair data
   adaptation, Kusner et al. 2017; Plecko & Meinshausen 2020). For each column of a block:
     - a norm fitted on the training TC rows: ridge on age, age^2, sex and site (variables not caused by diagnosis);
       FD columns on the log1p scale
     - residuals of the training ASD rows and the training TC rows give two empirical distributions
     - a validation ASD subject keeps its rank: its residual's quantile among training ASD residuals is mapped to the
       same quantile of the training TC residuals ("the motion this person would have at the same rank if TC")
   Blocks: FD = func_mean_fd, func_num_fd, func_perc_fd; IQ = FIQ, VIQ, PIQ (WISC-IV subtests, 55 subjects, are left).
   Directions: ASD -> TC (main) and TC -> ASD (reverse check). Placebo: ASD -> ASD maps the ASD residuals onto the
   training ASD residuals, which changes the values a little but not their group; the AUROC should not move.
   Missing values stay missing. Training rows are not
   changed, so the fitted members are the same as in the cache; only the validation rows are predicted again.
   Share of discrimination through a block = (AUROC_total - AUROC_counterfactual) / (AUROC_total - 0.5).
2. Does FD track symptoms? Partial Spearman correlation of log mean FD with ADOS / SRS within ASD and SRS within TC,
   controlling for age, age^2, sex and site (and also FIQ), on each seed's training + validation rows (never test
   rows). The diagnostic instruments are never model inputs; they are used here only as a post-hoc check.

Usage: python -I dongyun_mediation.py <abide.csv> <sth_cache.pkl> <out_dir> <fig_dir> [n_jobs=4]
Per-job parts go to <out_dir>/parts/med_*.pkl (resumable, not committed).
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
from scipy.stats import pearsonr, rankdata
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

import dongyun_common as D
import dongyun_sth_cache as K
import sth_lib as S

BLOCKS = {'FD': (list(K.FD_COLS), True), 'IQ': (['FIQ', 'VIQ', 'PIQ'], False)}
KINDS = {'FD: ASD -> TC': (['FD'], 1, 0), 'FD: TC -> ASD': (['FD'], 0, 1),
         'IQ: ASD -> TC': (['IQ'], 1, 0), 'IQ: TC -> ASD': (['IQ'], 0, 1),
         'FD + IQ: ASD -> TC': (['FD', 'IQ'], 1, 0),
         'FD: ASD -> ASD (placebo)': (['FD'], 1, 1), 'IQ: ASD -> ASD (placebo)': (['IQ'], 1, 1)}
SYMPTOMS = [('ASD', 'ADOS_TOTAL'), ('ASD', 'ADOS_GOTHAM_SEVERITY'), ('ASD', 'ADOS_SOCIAL'),
            ('ASD', 'ADOS_STEREO_BEHAV'), ('ASD', 'SRS_RAW_TOTAL'), ('TC', 'SRS_RAW_TOTAL')]


def covariates(df):
    age = df['AGE_AT_SCAN'].to_numpy(float)
    a = (age - np.nanmean(age)) / np.nanstd(age)
    sex = (df['SEX'].to_numpy() == 2).astype(float)
    site = pd.get_dummies(df['SITE_ID'].astype(str)).to_numpy(float)
    return np.column_stack([a, a ** 2, sex, site])


def qmap(r, src, dst):
    s = np.sort(src)
    q = (np.searchsorted(s, r, 'left') + np.searchsorted(s, r, 'right')) / (2 * len(s))
    return np.quantile(dst, np.clip(q, 0, 1))


def counterfactual(df, y, tr, va, blocks, src_cls, dst_cls):
    d = df.copy()
    Z = covariates(df)
    for b in blocks:
        cols, log = BLOCKS[b]
        for c in cols:
            raw = df[c].to_numpy(float)
            v = np.log1p(raw) if log else raw
            ok = tr[~np.isnan(v[tr])]
            norm = Ridge(alpha=1.0).fit(Z[ok[y[ok] == 0]], v[ok[y[ok] == 0]])
            res = v - norm.predict(Z)
            src, dst = res[ok[y[ok] == src_cls]], res[ok[y[ok] == dst_cls]]
            rows = va[(y[va] == src_cls) & ~np.isnan(v[va])]
            new = norm.predict(Z[rows]) + qmap(res[rows], src, dst)
            new = np.expm1(new) if log else new
            d.loc[rows, c] = np.clip(new, np.nanmin(raw), np.nanmax(raw))
    return d


def job(csv, seed, kind, out_dir):
    path = os.path.join(out_dir, 'parts', f'med_{seed}_{kind.replace(" ", "").replace(">", "").replace(":", "_")}.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    warnings.filterwarnings('ignore')
    t0 = time.time()
    df = pd.read_csv(csv).replace(-9999, np.nan)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    tr, va, _ = K.random_split(len(y), seed)  # test indices are never used
    blocks, a, b = KINDS[kind]
    d = counterfactual(df, y, tr, va, blocks, a, b)
    moved = {c: float(np.nanmean(np.abs(d[c].to_numpy(float)[va] - df[c].to_numpy(float)[va])))
             for bl in blocks for c in BLOCKS[bl][0]}
    out = S.sth_members(S.sth_context(d, y, tr), tr, va, seed, K.N_TREES, K.N_MI)
    res = dict(seed=seed, kind=kind, out=out, moved=moved, sec=time.time() - t0)
    with open(path + '.tmp', 'wb') as fh:
        pickle.dump(res, fh)
    os.replace(path + '.tmp', path)
    print(f'done seed {seed} {kind} {res["sec"]:.0f}s', flush=True)
    return res


def partial_spearman(a, b, Z):
    ok = ~np.isnan(a) & ~np.isnan(b) & ~np.isnan(Z).any(1)
    if ok.sum() < 20:
        return np.nan, np.nan, int(ok.sum())
    Zo = np.column_stack([np.ones(ok.sum()), Z[ok]])
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    ea = ra - Zo @ np.linalg.lstsq(Zo, ra, rcond=None)[0]
    eb = rb - Zo @ np.linalg.lstsq(Zo, rb, rcond=None)[0]
    r = pearsonr(ea, eb)
    return float(r.statistic), float(r.pvalue), int(ok.sum())


def main():
    csv, cache, out_dir, fig_dir = sys.argv[1:5]
    n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    os.makedirs(os.path.join(out_dir, 'parts'), exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    df, y, C, _, _ = D.load(csv, cache)
    t = time.time()
    res = Parallel(n_jobs=n_jobs)(delayed(job)(csv, s, k, out_dir) for s in C for k in KINDS)
    print(f'counterfactual predictions: {len(res)} jobs, {time.time() - t:.0f} s')
    CF = {(r['seed'], r['kind']): r for r in res}

    # 1. AUROC under counterfactual inputs
    rows, moved = [], []
    for s, R in C.items():
        tr, va = R['tr'], R['va']
        yv = y[va]
        p_tot = D.ensemble_prob(S.STH_MEMBERS, R['oof'], R['val'], y[tr])[0]
        base = {'S+T+H (c)': p_tot, 'S+T+H (c), team val-rank': D.val_rank(S.STH_MEMBERS, R['val'])}
        base.update({f'member {m}': R['val'][m] for m in S.STH_MEMBERS})
        for name, v in base.items():
            rows.append(dict(seed=s, model=name, input='actual', auc=roc_auc_score(yv, v)))
        rows.append(dict(seed=s, model='S+T+H (c) without FD', input='actual',
                         auc=roc_auc_score(yv, D.val_rank(S.STH_MEMBERS, R['nofd']))))
        for kind in KINDS:
            o = CF[(s, kind)]['out']
            p_cf = D.ensemble_prob(S.STH_MEMBERS, R['oof'], o, y[tr])[0]
            cf = {'S+T+H (c)': p_cf, 'S+T+H (c), team val-rank': D.val_rank(S.STH_MEMBERS, o)}
            cf.update({f'member {m}': o[m] for m in S.STH_MEMBERS})
            for name, v in cf.items():
                rows.append(dict(seed=s, model=name, input=kind, auc=roc_auc_score(yv, v)))
            grp = KINDS[kind][1]
            g = yv == grp
            moved.append(dict(seed=s, kind=kind, group='ASD' if grp else 'TC',
                              mean_prob_change=float(np.mean(p_cf[g] - p_tot[g])),
                              label_flip=float(np.mean((p_cf[g] > 0.5) != (p_tot[g] > 0.5))),
                              **{f'abs_change_{c}': v for c, v in CF[(s, kind)]['moved'].items()}))
    rows, moved = pd.DataFrame(rows), pd.DataFrame(moved)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    rows.to_csv(os.path.join(out_dir, 'mediation_auc_per_seed.csv'), index=False)
    moved.to_csv(os.path.join(out_dir, 'mediation_shift_per_seed.csv'), index=False)
    w = rows.pivot_table(index='model', columns='input', values='auc', aggfunc='mean', sort=False)
    print('validation AUROC, mean over seeds')
    print(w.round(3).to_string())
    print(rows.pivot_table(index='model', columns='input', values='auc', aggfunc='std', sort=False).round(3).to_string())
    summ = []
    for name in ('S+T+H (c)', 'S+T+H (c), team val-rank'):
        p = rows[rows.model == name].pivot(index='seed', columns='input', values='auc')
        for kind in KINDS:
            d = (p['actual'] - p[kind]).to_numpy()
            share = d / (p['actual'].to_numpy() - 0.5)
            summ.append(dict(model=name, input=kind, auc=p[kind].mean(), auc_sd=p[kind].std(), drop=d.mean(),
                             drop_sd=d.std(ddof=1), seeds_lower=int((d > 0).sum()), p=D.paired_t(d),
                             share=share.mean(), share_sd=share.std(ddof=1)))
    summ = pd.DataFrame(summ)
    summ.round(4).to_csv(os.path.join(out_dir, 'mediation_summary.csv'), index=False)
    print(summ.round(3).to_string())
    print(moved.groupby(['kind', 'group'], sort=False).mean(numeric_only=True).drop(columns='seed').round(4).to_string())

    # 2. does FD track symptom severity?
    lfd = np.log(df['func_mean_fd'].to_numpy(float))
    Z0 = covariates(df)
    Z1 = np.column_stack([Z0, df['FIQ'].to_numpy(float)])
    sym = []
    for s, R in C.items():
        rows_s = np.concatenate([R['tr'], R['va']])
        for grp, col in SYMPTOMS:
            g = rows_s[y[rows_s] == (1 if grp == 'ASD' else 0)]
            v = df[col].to_numpy(float)
            for ctrl, Z in (('age, sex, site', Z0), ('age, sex, site, FIQ', Z1)):
                r, pv, n = partial_spearman(lfd[g], v[g], Z[g])
                sym.append(dict(seed=s, group=grp, scale=col, control=ctrl, rho=r, p=pv, n=n))
    sym = pd.DataFrame(sym)
    sym.to_csv(os.path.join(out_dir, 'mediation_fd_symptoms_per_seed.csv'), index=False)
    st = sym.groupby(['group', 'scale', 'control'], sort=False).agg(
        rho=('rho', 'mean'), rho_min=('rho', 'min'), rho_max=('rho', 'max'), n=('n', 'mean'),
        seeds_p05=('p', lambda x: int((x < 0.05).sum())), p_median=('p', 'median'))
    print(st.round(3).to_string())

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e4e3df', 'axes.axisbelow': True})
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
    order = ['actual'] + list(KINDS)
    p = rows[rows.model == 'S+T+H (c)'].pivot(index='seed', columns='input', values='auc')[order]
    x = np.arange(len(order))
    ax[0].bar(x, p.mean() - 0.4, bottom=0.4,
              color=['#1baf7a', '#9ec5f4', '#d9e8fb', '#6250d6', '#c9c1f2', '#52514e', '#e4e3df', '#e4e3df'],
              edgecolor='white', lw=2, width=0.7)
    ax[0].errorbar(x, p.mean(), yerr=p.std(), fmt='none', ecolor='#191919', lw=0.8)
    for xi, s, v in zip(x, p.columns, p.mean()):
        ax[0].text(xi, v + p.std()[s] + 0.006, f'{v:.3f}', ha='center', fontsize=7.5)
    nofd = rows[(rows.model == 'S+T+H (c) without FD')].auc.mean()
    ax[0].axhline(nofd, color='#e87ba4', lw=1.2, ls='--')
    ax[0].text(3.5, nofd + 0.005, f'(c) refit without FD: {nofd:.3f}', ha='center', fontsize=7.5,
               color='#666666')
    ax[0].set_xticks(x, ['actual\ninputs', 'FD\nASD→TC', 'FD\nTC→ASD', 'IQ\nASD→TC', 'IQ\nTC→ASD', 'FD + IQ\nASD→TC',
                         'FD\nplacebo', 'IQ\nplacebo'], fontsize=7.5)
    ax[0].axhline(0.5, color='#52514e', lw=0.8, ls=':')
    ax[0].set_ylim(0.4, 0.75)
    ax[0].set_ylabel('Validation AUROC of (c)')
    ax[0].set_title('a  (c) with counterfactual inputs (same fitted model)', loc='left')
    t = sym[sym.control == 'age, sex, site']
    labels = []
    for i, ((grp, col), g) in enumerate(t.groupby(['group', 'scale'], sort=False)):
        g2 = sym[(sym.control == 'age, sex, site, FIQ') & (sym.group == grp) & (sym.scale == col)]
        ax[1].plot([g.rho.min(), g.rho.max()], [i - 0.12] * 2, color='#1757ac', lw=1)
        ax[1].plot(g.rho.mean(), i - 0.12, 'o', color='#1757ac', ms=6, label='age, sex, site' if i == 0 else None)
        ax[1].plot([g2.rho.min(), g2.rho.max()], [i + 0.12] * 2, color='#eda100', lw=1)
        ax[1].plot(g2.rho.mean(), i + 0.12, 's', color='#eda100', ms=5, label='+ FIQ' if i == 0 else None)
        labels.append(f'{col.replace("_", " ").title().replace("Ados", "ADOS").replace("Srs", "SRS")}\nin {grp} (n≈{g.n.mean():.0f})')
    ax[1].axvline(0, color='#52514e', lw=0.8)
    ax[1].set_yticks(range(len(labels)), labels, fontsize=7)
    ax[1].invert_yaxis()
    ax[1].set_xlabel('Partial Spearman ρ, log mean FD vs scale')
    ax[1].legend(frameon=False, fontsize=7.5, title='controlling for', title_fontsize=7.5, ncol=2,
                 loc='upper center', bbox_to_anchor=(0.5, -0.2))
    ax[1].set_title('b  Does motion track symptoms? (range: 5 seeds)', loc='left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(fig_dir, f'fig_dy_mediation.{ext}'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
