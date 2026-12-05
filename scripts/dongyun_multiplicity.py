"""Predictive multiplicity: do near-equally good models give the same child the same answer? Validation only.

Marx, Calmon & Ustun (ICML 2020): many models fit a dataset about equally well (the Rashomon set), yet can disagree on
individual people. Selection on the validation AUROC hides this, because the chosen model is one draw among them.

Model pool (every model fit on a seed's 222 training rows; validation rows predicted; test rows never predicted):
  layer 1  randomness only: (c) S+T+H refit REPS times with a different model seed (RF trees and the fold split of
           H's lambda search); glm and pat have no random step. Run 0 is the cached (c).
  layer 2  team candidates and members: (a) S+T, (b) RF, (c) without head motion (dongyun_sth_cache 'nofd'),
           and the members glm, pat and H alone
  layer 3  simple models: FIQ + site logistic regression (standardised FIQ, FIQ-missing flag, site dummies, C = 1);
           the integer point card from dongyun_pointscore.py (pool CARD_POOL, greedy, selected inside training rows)
Every model gets the same treatment as the team score: per-subject calibrated P(ASD) from the training 5-fold OOF
(dongyun_common.ensemble_prob). Two decision rules, both fixed from training rows only:
  sens80  flag ASD if P >= the cut that gives sensitivity .80 on the model's own training OOF (main)
  p50     flag ASD if P >= .5
Sets (the reference (c) is always included):
  reruns of (c)             layer 1 only
  candidates + members      layer 2 plus (c)
  Rashomon eps              every pool model with validation AUROC >= best - eps (eps = .01, .02, .03, .05)
Measures over the validation subjects of a seed:
  ambiguity    share of subjects whose flag is not unanimous across the set
  discrepancy  largest share of subjects on which one set member disagrees with (c)
  P range      mean over subjects of max P - min P across the set

Usage: python -I dongyun_multiplicity.py <abide.csv> <sth_cache.pkl> <out_dir> <fig_dir> [n_jobs=4] [reps=20]
Per-job parts go to <out_dir>/parts/mult_*.pkl (resumable, not committed).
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import dongyun_common as D
import dongyun_pointscore as P
import dongyun_sth_cache as K
import sth_lib as S

CARD_POOL = 'clinical'
EPS = (0.01, 0.02, 0.03, 0.05)
REF = '(c) S+T+H'


def _save(path, res):
    with open(path + '.tmp', 'wb') as fh:
        pickle.dump(res, fh)
    os.replace(path + '.tmp', path)


def job(csv, seed, kind, k, out_dir):
    path = os.path.join(out_dir, 'parts', f'mult_{seed}_{kind}_{k}.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    warnings.filterwarnings('ignore')
    t0 = time.time()
    df = pd.read_csv(csv).replace(-9999, np.nan)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    tr, va, _ = K.random_split(len(y), seed)  # test indices are never used
    folds = S.sth_folds(y[tr], seed)
    if kind == 'rep':  # RF and H with another model seed; same split, same OOF folds
        ms = 1000 + 100 * seed + k
        ctx = S.sth_context(df, y, tr)
        val = {'rf': S.sth_rf(ctx, tr, va, ms, K.N_TREES), 'H': S.sth_hier(ctx, tr, va, ms)}
        oof = {m: np.zeros(len(tr)) for m in val}
        for a, b in folds:
            oof['rf'][b] = S.sth_rf(ctx, tr[a], tr[b], ms, K.N_TREES)
            oof['H'][b] = S.sth_hier(ctx, tr[a], tr[b], ms)
        out = dict(val=val, oof=oof)
    elif kind == 'nofd':  # OOF of (c) without head motion (validation part is in the cache)
        a, b = folds[k]
        out = K.nofd_members(S.sth_context(df, y, tr), tr[a], tr[b], seed)
    elif kind == 'card':
        c = P.fit_card(df, y, tr, tr, seed, CARD_POOL)
        oof = np.zeros(len(tr))
        for a, b in folds:
            cf = P.fit_card(df, y, tr, tr[a], seed, CARD_POOL)
            oof[b] = P.card_score(cf, cf['k_auto'], tr[b])
        out = dict(val=P.card_score(c, c['k_auto'], va), oof=oof)
    else:
        raise ValueError(kind)
    res = dict(seed=seed, kind=kind, k=k, out=out, sec=time.time() - t0)
    _save(path, res)
    print(f'done seed {seed} {kind} {k} {res["sec"]:.0f}s', flush=True)
    return res


def fiq_site(df, y, tr, fit_rows, pred_rows):
    d = S.sth_leakfree_df(df, y, tr)
    fiq = d['FIQ'].to_numpy(float)
    miss = np.isnan(fiq)
    f = np.where(miss, np.nanmedian(fiq[fit_rows]), fiq)
    f = (f - f[fit_rows].mean()) / f[fit_rows].std()
    site = pd.get_dummies(S.sth_clean_cat(d['SITE_ID']).astype(str)).to_numpy(float)
    X = np.column_stack([f, miss, site])
    return LogisticRegression(C=1.0, max_iter=2000).fit(X[fit_rows], y[fit_rows]).predict_proba(X[pred_rows])[:, 1]


def set_measures(F, Pm, names, ref):
    Fm = np.array([F[n] for n in names])
    Pr = np.array([Pm[n] for n in names])
    unan = Fm.all(0) | (~Fm).all(0)
    dis = [np.mean(F[n] != F[ref]) for n in names]
    pair = [np.mean(Fm[i] != Fm[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    return ~unan, dict(size=len(names), ambiguity=float(np.mean(~unan)), discrepancy=float(np.max(dis)),
                       pairwise=float(np.mean(pair)) if pair else 0.0, p_range=float(np.mean(Pr.max(0) - Pr.min(0))))


def main():
    csv, cache, out_dir, fig_dir = sys.argv[1:5]
    n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    reps = int(sys.argv[6]) if len(sys.argv) > 6 else 20
    os.makedirs(os.path.join(out_dir, 'parts'), exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    df, y, C, _, _ = D.load(csv, cache)
    jobs = ([(s, 'card', 0) for s in C] + [(s, 'nofd', k) for s in C for k in range(5)]
            + [(s, 'rep', r) for s in C for r in range(1, reps)])
    t = time.time()
    res = Parallel(n_jobs=n_jobs)(delayed(job)(csv, s, kd, k, out_dir) for s, kd, k in jobs)
    print(f'{len(res)} jobs, {time.time() - t:.0f} s')
    J = {(r['seed'], r['kind'], r['k']): r['out'] for r in res}

    models, sets, prof = [], [], []
    keep = {}
    for s, R in C.items():
        tr, va = R['tr'], R['va']
        ytr, yv = y[tr], y[va]
        folds = S.sth_folds(ytr, s)
        O, V = dict(R['oof']), dict(R['val'])
        for r in range(1, reps):
            for m in ('rf', 'H'):
                O[f'{m}#{r}'], V[f'{m}#{r}'] = J[(s, 'rep', r)]['oof'][m], J[(s, 'rep', r)]['val'][m]
        for m in S.STH_MEMBERS:
            V[f'nofd_{m}'] = R['nofd'][m]
            O[f'nofd_{m}'] = np.zeros(len(tr))
            for k, (a, b) in enumerate(folds):
                O[f'nofd_{m}'][b] = J[(s, 'nofd', k)][m]
        V['fiqsite'] = fiq_site(df, y, tr, tr, va)
        O['fiqsite'] = np.zeros(len(tr))
        for a, b in folds:
            O['fiqsite'][b] = fiq_site(df, y, tr, tr[a], tr[b])
        V['card'], O['card'] = J[(s, 'card', 0)]['val'], J[(s, 'card', 0)]['oof']
        pool = {REF: (1, list(S.STH_MEMBERS))}
        pool.update({f'(c) rerun {r}': (1, ['glm', 'pat', f'rf#{r}', f'H#{r}']) for r in range(1, reps)})
        pool.update({'(a) S+T': (2, ['glm', 'pat', 'rf']), '(b) RF': (2, ['rf']),
                     '(c) without FD': (2, [f'nofd_{m}' for m in S.STH_MEMBERS]),
                     'member glm': (2, ['glm']), 'member pat': (2, ['pat']), 'member H': (2, ['H']),
                     'FIQ + site logistic': (3, ['fiqsite']), f'point card ({CARD_POOL})': (3, ['card'])})
        Pm, F = {}, {'sens80': {}, 'p50': {}}
        for name, (layer, mem) in pool.items():
            pv, po = D.ensemble_prob(mem, O, V, ytr)
            Pm[name] = pv
            cut = np.quantile(po[ytr == 1], 0.20)
            F['sens80'][name], F['p50'][name] = pv >= cut, pv >= 0.5
            models.append(dict(seed=s, model=name, layer=layer, auc=roc_auc_score(yv, pv),
                               sens80_val_sens=float(np.mean(pv[yv == 1] >= cut)),
                               sens80_val_spec=float(np.mean(pv[yv == 0] < cut)),
                               p50_acc=float(np.mean((pv >= 0.5) == yv))))
        auc = {n: models[-len(pool) + i]['auc'] for i, n in enumerate(pool)}
        best = max(auc.values())
        # not in the pool: (c) with RF and H averaged over the REPS model seeds (seed bagging of the same recipe)
        O2 = {'glm': O['glm'], 'pat': O['pat']}
        V2 = {'glm': V['glm'], 'pat': V['pat']}
        for m in ('rf', 'H'):
            O2[m] = np.mean([O[m]] + [O[f'{m}#{r}'] for r in range(1, reps)], 0)
            V2[m] = np.mean([V[m]] + [V[f'{m}#{r}'] for r in range(1, reps)], 0)
        pv, po = D.ensemble_prob(S.STH_MEMBERS, O2, V2, ytr)
        cut = np.quantile(po[ytr == 1], 0.20)
        models.append(dict(seed=s, model=f'(c) average of {reps} runs (not in pool)', layer=4, auc=roc_auc_score(yv, pv),
                           sens80_val_sens=float(np.mean(pv[yv == 1] >= cut)),
                           sens80_val_spec=float(np.mean(pv[yv == 0] < cut)),
                           p50_acc=float(np.mean((pv >= 0.5) == yv)),
                           flip_vs_c=float(np.mean((pv >= cut) != F['sens80'][REF])),
                           flip_vs_reruns=float(np.mean([np.mean((pv >= cut) != F['sens80'][n])
                                                         for n in pool if pool[n][0] == 1]))))
        named = {'reruns of (c)': [n for n in pool if pool[n][0] == 1],
                 'candidates + members': [REF] + [n for n in pool if pool[n][0] == 2]}
        for e in EPS:
            named[f'Rashomon eps={e:.2f}'] = sorted({REF} | {n for n in pool if auc[n] >= best - e})
        named['all models'] = list(pool)
        for cut_name, Fc in F.items():
            for set_name, names in named.items():
                amb, m = set_measures(Fc, Pm, names, REF)
                sets.append(dict(seed=s, cut=cut_name, set=set_name, **m, amb_ASD=float(np.mean(amb[yv == 1])),
                                 amb_TC=float(np.mean(amb[yv == 0])), members=';'.join(names)))
                if cut_name == 'sens80' and set_name in ('reruns of (c)', 'Rashomon eps=0.02'):
                    keep[(s, set_name)] = (amb, np.mean([Fc[n] for n in names], 0))
        # who is ambiguous? (Rashomon eps = .02, sens80)
        amb, share = keep[(s, 'Rashomon eps=0.02')]
        d = S.sth_leakfree_df(df, y, tr)
        fiq = d['FIQ'].to_numpy(float)
        site = S.sth_clean_cat(d['SITE_ID']).astype(str).to_numpy()
        tcr = tr[(ytr == 0) & ~np.isnan(fiq[tr])]
        med = {q: np.median(fiq[tcr[site[tcr] == q]]) if np.sum(site[tcr] == q) >= 3 else np.median(fiq[tcr])
               for q in np.unique(site)}
        gap = fiq - np.array([med[q] for q in site])
        for i, v in enumerate(va):
            prof.append(dict(seed=s, ambiguous=bool(amb[i]), share_flagged=float(share[i]), ASD=int(yv[i]),
                             p_c=float(Pm[REF][i]), FIQ=fiq[v], FIQ_missing=bool(np.isnan(fiq[v])), FIQ_site_gap=gap[v],
                             log_mean_fd=float(np.log(df['func_mean_fd'].iloc[v])), age=float(df['AGE_AT_SCAN'].iloc[v]),
                             male=int(df['SEX'].iloc[v] == 1), site=site[v],
                             rerun_ambiguous=bool(keep[(s, 'reruns of (c)')][0][i])))
    models, sets, prof = pd.DataFrame(models), pd.DataFrame(sets), pd.DataFrame(prof)
    models.to_csv(os.path.join(out_dir, 'multiplicity_models_per_seed.csv'), index=False)
    sets.to_csv(os.path.join(out_dir, 'multiplicity_sets_per_seed.csv'), index=False)
    prof.to_csv(os.path.join(out_dir, 'multiplicity_subjects.csv'), index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    mm = models.groupby('model', sort=False).agg(layer=('layer', 'first'), auc=('auc', 'mean'), auc_sd=('auc', 'std'),
                                                 sens=('sens80_val_sens', 'mean'), spec=('sens80_val_spec', 'mean'),
                                                 p50_acc=('p50_acc', 'mean'), flip_vs_c=('flip_vs_c', 'mean'),
                                                 flip_vs_reruns=('flip_vs_reruns', 'mean'))
    print(mm.round(3).to_string())
    reruns = models[models.layer == 1].groupby('seed').auc
    print('AUROC spread over reruns of (c), per seed (max - min):', (reruns.max() - reruns.min()).round(3).tolist())
    summ = sets.drop(columns='members').groupby(['cut', 'set'], sort=False).agg(['mean', 'std']).drop(columns='seed')
    summ.columns = ['_'.join(c) for c in summ.columns]
    summ.round(4).to_csv(os.path.join(out_dir, 'multiplicity_summary.csv'))
    print(summ.round(3).to_string())
    print('members of Rashomon eps=0.02 per seed:')
    for _, r in sets[(sets.cut == 'sens80') & (sets.set == 'Rashomon eps=0.02')].iterrows():
        print(f'  seed {r.seed}: {r.members}')
    g = prof.groupby('ambiguous').agg(n=('ASD', 'size'), ASD=('ASD', 'mean'), p_c=('p_c', 'mean'), FIQ=('FIQ', 'mean'),
                                      FIQ_missing=('FIQ_missing', 'mean'), FIQ_site_gap=('FIQ_site_gap', 'mean'),
                                      log_mean_fd=('log_mean_fd', 'mean'), age=('age', 'mean'), male=('male', 'mean'))
    print('validation subjects, Rashomon eps = .02, sens80 (pooled over seeds):')
    print(g.round(3).to_string())
    prof['p_bin'] = pd.cut(prof.p_c, [0, .3, .4, .5, .6, .7, 1])
    print(prof.groupby('p_bin', observed=True).agg(n=('ambiguous', 'size'), ambiguous=('ambiguous', 'mean'),
                                                   rerun_ambiguous=('rerun_ambiguous', 'mean')).round(3).to_string())
    st = prof.groupby('site').agg(n=('ambiguous', 'size'), ambiguous=('ambiguous', 'mean')).sort_values('ambiguous')
    print(st.round(3).to_string())

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e4e3df', 'axes.axisbelow': True})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1.25, 1]))
    lc = {1: '#9ec5f4', 2: '#6250d6', 3: '#eda100'}
    order = mm[mm.layer.isin([2, 3])].sort_values('auc').index.tolist()
    rr = mm[mm.layer == 1]
    yy = np.arange(len(order) + 1)
    ax[0].plot([rr.auc.min(), rr.auc.max()], [0, 0], color=lc[1], lw=6, solid_capstyle='butt')
    ax[0].plot(mm.loc[REF, 'auc'], 0, 'o', color='#1baf7a', ms=7)
    for i, n in enumerate(order, 1):
        ax[0].errorbar(mm.loc[n, 'auc'], i, xerr=mm.loc[n, 'auc_sd'], fmt='o', color=lc[mm.loc[n, 'layer']], capsize=2)
    ax[0].set_yticks(yy, [f'(c) + {reps - 1} reruns (range of means)'] + order, fontsize=7.5)
    best = mm[mm.layer < 4].auc.max()
    for e, ls, ha in ((0.02, '--', 'left'), (0.05, ':', 'right')):
        ax[0].axvline(best - e, color='#52514e', lw=0.8, ls=ls)
        ax[0].text(best - e + (0.002 if ha == 'left' else -0.002), len(order) + 0.5, f'best − {e:.2f}', fontsize=7,
                   ha=ha, color='#52514e')
    ax[0].set_xlabel('Validation AUROC (mean ± sd over 5 seeds)')
    ax[0].set_title('a  The model pool', loc='left')
    sv = sets[sets.cut == 'sens80']
    names = ['reruns of (c)', 'candidates + members'] + [f'Rashomon eps={e:.2f}' for e in EPS] + ['all models']
    lab = ['reruns\nof (c)', 'cand. +\nmembers'] + [f'ε={e:.2f}'.replace('0.', '.') for e in EPS] + ['all']
    m_, s_ = sv.groupby('set').ambiguity.mean()[names], sv.groupby('set').ambiguity.std()[names]
    x = np.arange(len(names))
    ax[1].bar(x, m_, yerr=s_, color=['#9ec5f4', '#6250d6'] + ['#1757ac'] * len(EPS) + ['#52514e'], width=0.7,
              edgecolor='white', capsize=2)
    ax[1].plot(x, sv.groupby('set').discrepancy.mean()[names], 'D', color='#eb6834', ms=5, label='discrepancy vs (c)')
    for xi, v in zip(x, m_):
        ax[1].text(xi + 0.38, v + 0.008, f'{v:.0%}', ha='left', fontsize=7)
    sz = sv.groupby('set')['size'].mean()[names]
    ax[1].set_xticks(x, [f'{l}\nn≈{z:.0f}' for l, z in zip(lab, sz)], fontsize=7)
    ax[1].set_ylabel('Share of validation subjects')
    ax[1].legend(frameon=False, fontsize=7.5, loc='upper left')
    ax[1].set_title('b  Ambiguity: flag not unanimous (sens .80 cut)', loc='left')
    pr = prof
    rng = np.random.RandomState(0)
    jit = rng.uniform(-0.015, 0.015, len(pr))
    for cls, col, nm in ((0, '#2a78d6', 'TC'), (1, '#eb6834', 'ASD')):
        g = pr[pr.ASD == cls]
        ax[2].scatter(g.p_c, g.share_flagged + jit[pr.ASD == cls], s=7, color=col, alpha=0.55, lw=0, label=nm)
    ax[2].set_xlabel('P(ASD) from (c)')
    ax[2].set_ylabel('Share of ε = .02 models flagging ASD')
    ax[2].legend(frameon=False, fontsize=7.5, loc='upper left', markerscale=2)
    ax[2].set_title('c  Each validation child (5 seeds)', loc='left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(fig_dir, f'fig_dy_multiplicity.{ext}'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
