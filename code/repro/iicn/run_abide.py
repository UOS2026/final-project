"""Part 2: IICN on the ABIDE phenotypic task (validation only, inductive). Test rows are never used.

Splits: abide_lab.random_split(1112, seed), seeds 0-4 (222 train / 222 val / 668 test; the test indices are dropped
right away). Everything (min-max scaling, mean / MICE imputers, networks) is fit on the 222 training rows.

Feature sets (IICN needs fully observed training rows and must not see the missingness mask):
  F4c  preprocess_v2(clean_cats, derived, indicators=False, drop_sparse=True) minus the two handedness columns
       (HANDEDNESS_SCORES 67 % missing, HANDEDNESS_CATEGORY 29 %; observed at disjoint sites, so with them no row is
       complete). 673 / 1112 rows complete (~134 of 222 training rows per seed).
  F4h  the same plus the two handedness columns, which are pre-filled with their training mean for IICN (so
       'complete' is defined over the core columns; same complete rows as F4c). The ablations impute all columns.
  F3   the project's standard F3 (with MISS_ indicator columns): impute-then-classify references only (no row is
       complete, and the indicators would hand the mask to IICN's discriminator).
Methods: 'mean' / 'miceclip' imputation + the same 4-layer 256-unit MLP (iicn.PlainMLP); 'iicn' with iicn.GRID.
Protocols:
  kfold  the paper's k-fold CV ensemble inside the 222 training rows: 5 models, each trained on 4/5 and early-stopped
         on the other 1/5; their P(ASD) is averaged on validation. Validation labels are not used at all. The inner
         out-of-fold AUROC selects the IICN configuration ('iicn_sel').
  full   the course-baseline protocol: trained on all 222 rows, early-stopped on the validation split; 5 network
         seeds averaged.
Architecture ('paper' default): the paper's UCI backbone, classifier 4 linear layers x 256 units, generator 256-256.
  'small': classifier with one hidden layer of 64 units (the course-baseline MLP shape), generator 64-64; a
  sensitivity check for 222 training rows, applied identically to every method.
Usage: python -I run_abide.py <abide.csv> <lib_dir with abide_lab.py> <out_dir> <n_jobs> [paper|small]
"""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

BASE = np.array([.667, .644, .633, .654, .593])  # course baseline (zero fill + MLP) val AUROC per seed
HAND = ('HANDEDNESS_SCORES', 'HANDEDNESS_CATEGORY')
FEATS = ('F4c', 'F4h', 'F3')


def features(L, df, feat):
    if feat == 'F3':
        return L.preprocess_v2(df, clean_cats=True, derived=True, indicators=True)
    X, y = L.preprocess_v2(df, clean_cats=True, derived=True, indicators=False, drop_sparse=True)
    if feat == 'F4c':
        X = X[[c for c in X.columns if not c.startswith(HAND)]]
    return X, y


def prepare(csv, lib, seed, feat):
    """Train-only scaled matrix (NaN kept), mean- and MICE-clip-imputed copies, IICN input."""
    sys.path.insert(0, lib)
    sys.path.insert(0, HERE)
    import abide_lab as L
    import iicn as I
    df = L.load_raw(csv)
    X, y = features(L, df, feat)
    cols = list(X.columns)
    tr, va, _ = L.random_split(len(y), seed)  # the test indices are discarded here
    keep = np.r_[tr, va]
    Xa = X.to_numpy(float)
    Z = I.MinMax().fit(Xa[tr]).transform(Xa)
    Z[np.setdiff1d(np.arange(len(Z)), keep)] = np.nan  # make sure no test row content can be used below
    miss = np.isnan(Z)
    mu = np.nanmean(Z[tr], 0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    Zmean = np.where(miss, mu, Z)
    imp = L.fit_imputer(Z[tr], 'miceclip')
    Zmice = np.where(miss, np.clip(np.nan_to_num(imp.transform(np.where(np.isnan(Z), np.nan, Z)), nan=0.0), 0, 1), Z)
    Ziicn = Z.copy()
    if feat == 'F4h':  # non-core handedness columns: training-mean pre-fill, so 'complete' = complete on the core
        hc = [i for i, c in enumerate(cols) if c.startswith(HAND)]
        Ziicn[:, hc] = Zmean[:, hc]
    comp_tr = int((~np.isnan(Ziicn[tr]).any(1)).sum())
    return dict(seed=seed, feat=feat, y=y, tr=tr, va=va, mean=Zmean, miceclip=Zmice, iicn=Ziicn,
                n_feat=Z.shape[1], comp_tr=comp_tr, comp_va=int((~np.isnan(Ziicn[va]).any(1)).sum()))


ARCH = {'paper': {}, 'small': dict(hidden=64, layers=2, g_hidden=64)}


def task(P, method, ci, protocol, j, arch='paper'):
    sys.path.insert(0, HERE)
    import torch
    torch.set_num_threads(1)
    from sklearn.model_selection import StratifiedKFold
    import iicn as I
    y, tr, va = P['y'], P['tr'], P['va']
    Z = P[method]
    t0 = time.time()
    seed = 100000 * P['seed'] + 1000 * j + 10 * ci + (0 if protocol == 'kfold' else 5)
    if protocol == 'kfold':
        a, b = list(StratifiedKFold(5, shuffle=True, random_state=P['seed']).split(tr, y[tr]))[j]
        fit_rows, es_rows = tr[a], tr[b]
    else:
        fit_rows, es_rows = tr, va
    cfg = dict((I.GRID if method == 'iicn' else I.MLP_GRID)[ci], **ARCH[arch])
    model = I.IICN(2, cfg=cfg, seed=seed) if method == 'iicn' else I.PlainMLP(2, cfg=cfg, seed=seed)
    model.fit(Z[fit_rows], y[fit_rows], Z[es_rows], y[es_rows])
    out = dict(seed=P['seed'], feat=P['feat'], method=method, ci=ci, protocol=protocol, j=j, n_iter=model.n_iter,
               sec=time.time() - t0, p_va=model.predict_proba(Z[va])[:, 1].astype(np.float32))
    if protocol == 'kfold':
        out.update(oof_idx=es_rows, p_oof=model.predict_proba(Z[es_rows])[:, 1].astype(np.float32))
    return out


def summarise(res, preps):
    from scipy.stats import ttest_rel
    from sklearn.metrics import accuracy_score, roc_auc_score
    import iicn as I
    ys = {s: preps[(s, 'F3')]['y'] for s in range(5)}
    vas = {s: preps[(s, 'F3')]['va'] for s in range(5)}
    df = pd.DataFrame([{k: r[k] for k in ('seed', 'feat', 'method', 'ci', 'protocol', 'j')} | {'i': i}
                       for i, r in enumerate(res)])
    per = []
    for (s, feat, method, ci, prot), g in df.groupby(['seed', 'feat', 'method', 'ci', 'protocol']):
        rr = [res[i] for i in g.i]
        y, va = ys[s], vas[s]
        p = np.mean([r['p_va'] for r in rr], 0)
        row = dict(seed=s, feat=feat, method=method, ci=ci, protocol=prot, n_models=len(rr),
                   cfg=json.dumps((I.GRID if method == 'iicn' else I.MLP_GRID)[ci]),
                   val_auc=roc_auc_score(y[va], p), val_acc=accuracy_score(y[va], (p >= .5).astype(int)),
                   mean_iter=np.mean([r['n_iter'] for r in rr]))
        if prot == 'kfold':
            idx = np.concatenate([r['oof_idx'] for r in rr])
            po = np.concatenate([r['p_oof'] for r in rr])
            row['inner_oof_auc'] = roc_auc_score(y[idx], po)
        per.append(row)
    per = pd.DataFrame(per)
    per['variant'] = per.method + '_c' + per.ci.astype(str)
    # each method's configuration selected per seed by the inner OOF AUROC of the kfold protocol (validation labels
    # unused); the same configuration is then also used for the 'full' protocol. '_def' = grid entry 0, no selection.
    sel = []
    for (s, feat, meth), g in per[per.protocol == 'kfold'].groupby(['seed', 'feat', 'method']):
        best = g.sort_values(['inner_oof_auc', 'ci'], ascending=[False, True]).iloc[0].ci
        for prot in ('kfold', 'full'):
            r = per[(per.seed == s) & (per.feat == feat) & (per.method == meth) & (per.ci == best) &
                    (per.protocol == prot)]
            sel.append(r.assign(variant=f'{meth}_sel'))
    for (s, feat, meth, prot), g in per[per.ci == 0].groupby(['seed', 'feat', 'method', 'protocol']):
        sel.append(g.assign(variant=f'{meth}_def'))
    per = pd.concat([per] + sel, ignore_index=True)
    summ = []
    for (feat, prot, var), g in per.groupby(['feat', 'protocol', 'variant']):
        g = g.sort_values('seed')
        if len(g) < 5:
            continue
        auc = g.val_auc.to_numpy()
        row = dict(feat=feat, protocol=prot, variant=var, auc_mean=auc.mean(), auc_sd=auc.std(ddof=1),
                   acc_mean=g.val_acc.mean(), acc_sd=g.val_acc.std(ddof=1), seeds_up=int((auc > BASE).sum()),
                   p_vs_base=ttest_rel(auc, BASE).pvalue,
                   oof_auc=g['inner_oof_auc'].mean() if 'inner_oof_auc' in g else np.nan,
                   cfgs=' '.join(g.cfg.map(lambda c: c.replace(' ', '')) if var.endswith('_sel') else []))
        for ref in ('mean', 'miceclip'):  # iicn_sel vs <ref>_sel, iicn_def / iicn_c<k> vs <ref>_def
            ref_var = ref + ('_sel' if var.endswith('_sel') else '_def')
            h = per[(per.feat == feat) & (per.protocol == prot) & (per.variant == ref_var)].sort_values('seed')
            if len(h) == 5 and var.startswith('iicn'):
                d = auc - h.val_auc.to_numpy()
                row[f'd_vs_{ref}'] = d.mean()
                row[f'up_vs_{ref}'] = int((d > 0).sum())
                row[f'p_vs_{ref}'] = ttest_rel(auc, h.val_auc.to_numpy()).pvalue
        summ.append(row)
    return per, pd.DataFrame(summ)


def main():
    csv, lib, out, n_jobs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    arch = sys.argv[5] if len(sys.argv) > 5 else 'paper'
    sfx = '' if arch == 'paper' else '_' + arch
    sys.path.insert(0, lib)
    import iicn as I
    os.makedirs(out, exist_ok=True)
    t = time.time()
    keys = [(s, f) for s in range(5) for f in FEATS]
    preps = dict(zip(keys, Parallel(n_jobs=n_jobs)(delayed(prepare)(csv, lib, s, f) for s, f in keys)))
    info = pd.DataFrame([{k: P[k] for k in ('seed', 'feat', 'n_feat', 'comp_tr', 'comp_va')} for P in preps.values()])
    print(info.to_string(index=False), flush=True)
    info.to_csv(os.path.join(out, 'abide_feature_info.csv'), index=False)
    jobs = []
    for (s, f), P in preps.items():
        methods = [(m, ci) for m in ('mean', 'miceclip') for ci in range(len(I.MLP_GRID))]
        methods += [('iicn', ci) for ci in range(len(I.GRID))] if f != 'F3' else []
        jobs += [(P, m, ci, prot, j, arch) for m, ci in methods for prot in ('kfold', 'full') for j in range(5)]
    jobs.sort(key=lambda jb: jb[1] != 'iicn')  # slow IICN jobs first
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(*jb) for jb in jobs)
    with open(os.path.join(out, f'abide_val_preds{sfx}.pkl'), 'wb') as fh:  # validation (and inner OOF) predictions only
        pickle.dump(res, fh)
    per, summ = summarise(res, preps)
    per.to_csv(os.path.join(out, f'abide_val_per_seed{sfx}.csv'), index=False)
    summ.to_csv(os.path.join(out, f'abide_val_summary{sfx}.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(summ.round(3).to_string(index=False))
    print('sec %.0f' % (time.time() - t))


if __name__ == '__main__':
    main()
