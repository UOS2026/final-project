"""Candidate (c) S+T+H trained with counterfactual head-motion augmentation. Validation only.

Same augmentations as dongyun_pairboost.py (FD block, and the motion block FD + func_quality/outlier/gsr) (Kaushik et al. 2020 style): every fit row with head-motion data is copied
once with its three FD columns mapped to the other group at the same rank (rank-preserving quantile mapping of
dongyun_mediation.py, fitted on the fit rows only). The four members of (c) (sth_lib, unchanged) are then fit on the
fit rows plus their copies. Validation rows are predicted as they are and, for the FD pathway share, with ASD rows
given TC-like FD (same fitted model). OOF scores (copies follow their originals into the same fold) give the
calibration, as for the cached (c).

Compared with: (c) as is, and (c) refit without the FD columns (dongyun_sth_cache 'nofd'), the two ways the team
discussed for head motion.

Usage: python -I dongyun_cfaug_sth.py <abide.csv> <sth_cache.pkl> <out_dir> <fig_dir> [n_jobs=4]
Per-job parts in <out_dir>/parts/cfaug_*.pkl. Test rows are never predicted and test labels are never read.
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
from sklearn.metrics import roc_auc_score

import dongyun_common as D
import dongyun_pairboost as P
import dongyun_sth_cache as K
import sth_lib as S


AUGS = {'(c) with FD-swap augmentation': 'FD', '(c) with motion-swap augmentation': 'motion'}


def job(csv, seed, k, aug, out_dir):
    path = os.path.join(out_dir, 'parts', f'cfaug_{aug}_{seed}_{k}.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    warnings.filterwarnings('ignore')
    t0 = time.time()
    df = pd.read_csv(csv).replace(-9999, np.nan)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    tr, va, _ = K.random_split(len(y), seed)  # test indices are never used
    folds = S.sth_folds(y[tr], seed)
    fit_rows = tr if k == 'val' else tr[folds[k][0]]
    Fr = P.frame(df, y, tr, va, fit_rows, aug)
    pred = np.concatenate([va, Fr['cf_idx']]) if k == 'val' else tr[folds[k][1]]
    out = S.sth_members(Fr['ctx'], P.with_copies(Fr, fit_rows), pred, seed, K.N_TREES, K.N_MI)
    res = dict(seed=seed, k=k, aug=aug, out=out, n_va=len(va), vrows=Fr['vrows'], n_copies=len(Fr['copy_idx']),
               sec=time.time() - t0)
    with open(path + '.tmp', 'wb') as fh:
        pickle.dump(res, fh)
    os.replace(path + '.tmp', path)
    print(f'done {aug} seed {seed} {k} {res["sec"]:.0f}s', flush=True)
    return res


def main():
    csv, cache, out_dir, fig_dir = sys.argv[1:5]
    n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    os.makedirs(os.path.join(out_dir, 'parts'), exist_ok=True)
    df, y, C, _, _ = D.load(csv, cache)
    t = time.time()
    res = Parallel(n_jobs=n_jobs)(delayed(job)(csv, s, k, aug, out_dir) for aug in AUGS.values() for s in C
                                    for k in ['val'] + list(range(5)))
    print(f'{len(res)} jobs, {time.time() - t:.0f} s')
    J = {(r['aug'], r['seed'], r['k']): r for r in res}
    site_all = S.sth_clean_cat(df['SITE_ID']).astype(str).to_numpy()
    lfd_all = np.log(df['func_mean_fd'].to_numpy(float))
    rows = []
    for s, R in C.items():
        tr, va = R['tr'], R['va']
        yv, grp, lfd = y[va], site_all[va], lfd_all[va]
        for name, aug in AUGS.items():
            rv = J[(aug, s, 'val')]
            nv, vrows = rv['n_va'], rv['vrows']
            V = {m: rv['out'][m][:nv] for m in S.STH_MEMBERS}
            Vcf = {m: rv['out'][m][nv:] for m in S.STH_MEMBERS}
            O = {m: np.zeros(len(tr)) for m in S.STH_MEMBERS}
            for k, (a, b) in enumerate(S.sth_folds(y[tr], s)):
                for m in S.STH_MEMBERS:
                    O[m][b] = J[(aug, s, k)]['out'][m]
            p, _ = D.ensemble_prob(S.STH_MEMBERS, O, V, y[tr])
            pcf = D.ensemble_prob(S.STH_MEMBERS, O, Vcf, y[tr])[0]
            rows.append(dict(seed=s, **P.measures(name, p, pcf, yv, grp, va, vrows, lfd),
                             val_rank_auc=roc_auc_score(yv, D.val_rank(S.STH_MEMBERS, V)),
                             **{f'member_{m}': roc_auc_score(yv, V[m]) for m in S.STH_MEMBERS}))
            with open(os.path.join(out_dir, 'parts', f'cfaug_scores_{aug}_{s}.pkl'), 'wb') as fh:
                pickle.dump(dict(val=V, oof=O, p_val=p), fh)
        p_c = D.ensemble_prob(S.STH_MEMBERS, R['oof'], R['val'], y[tr])[0]
        med = os.path.join(out_dir, 'parts', f'med_{s}_FD_ASD-TC.pkl')
        o = pickle.load(open(med, 'rb'))['out']
        p_c_cf = D.ensemble_prob(S.STH_MEMBERS, R['oof'], o, y[tr])[0][np.isin(va, vrows)]
        rows.append(dict(seed=s, **P.measures('(c) S+T+H', p_c, p_c_cf, yv, grp, va, vrows, lfd),
                         val_rank_auc=roc_auc_score(yv, D.val_rank(S.STH_MEMBERS, R['val'])),
                         **{f'member_{m}': roc_auc_score(yv, R['val'][m]) for m in S.STH_MEMBERS}))
        rows.append(dict(seed=s, **P.measures('(c) without FD', D.val_rank(S.STH_MEMBERS, R['nofd']), None, yv, grp,
                                              va, vrows, lfd),
                         val_rank_auc=roc_auc_score(yv, D.val_rank(S.STH_MEMBERS, R['nofd'])),
                         **{f'member_{m}': roc_auc_score(yv, R['nofd'][m]) for m in S.STH_MEMBERS}))
    rows = pd.DataFrame(rows)
    rows.to_csv(os.path.join(out_dir, 'cfaug_per_seed.csv'), index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    g = rows.groupby('model', sort=False)
    summ = g.mean(numeric_only=True).drop(columns='seed').join(g.auc.std().rename('auc_sd'))
    base = rows[rows.model == '(c) S+T+H'].set_index('seed')
    for m, gg in g:
        d = gg.set_index('seed').auc - base.auc
        summ.loc[m, 'minus_c'] = d.mean()
        summ.loc[m, 'seeds_above_c'] = int((d > 0).sum())
        summ.loc[m, 'p_vs_c'] = D.paired_t(d)
        e = gg.set_index('seed').rho_fd - base.rho_fd
        summ.loc[m, 'rho_fd_minus_c'] = e.mean()
    summ.round(4).to_csv(os.path.join(out_dir, 'cfaug_summary.csv'))
    print(summ.round(3).to_string())
    print(rows[['seed', 'model', 'auc', 'auc_fd_cf', 'fd_share', 'rho_fd']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
