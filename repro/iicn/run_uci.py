"""Part 1: IICN vs "Mean + the same MLP" on the five UCI datasets of the paper's Table 3 (natural missingness).

Protocol (paper: "k-fold cross-validation ensemble ... train k separate models on different training/validation
folds and average their predictions at test time"; "mean +- std over 5-fold cross-validation"):
  outer StratifiedKFold(5, shuffle, random_state=rep): each fold is the test fold once.
  inside the outer training part: StratifiedKFold(5, shuffle, random_state=100*rep + fold) -> 5 models, each trained on
  4/5 and early-stopped on the remaining 1/5; their class probabilities are averaged on the outer test fold.
  Min-max scaling and the mean imputer are fit on the outer training part only (label-free). The test fold is used only
  for the final accuracy; nothing is selected on it.
  IICN hyper-parameters: GRID (lr x (L1, L2) x lam); Mean-MLP: MLP_GRID (lr). Per outer fold the configuration with
  the best inner out-of-fold accuracy is selected ('*_sel'); '*_def' is the a-priori default (entry 0), no selection.
Accuracy is reported separately on the complete and on the incomplete rows of each test fold.

Usage: python -I run_uci.py <data_dir> <out_dir> <n_jobs> [datasets comma] [reps comma, default 0]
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
from sklearn.model_selection import StratifiedKFold


def splits(y, rep):
    outer = list(StratifiedKFold(5, shuffle=True, random_state=rep).split(np.zeros(len(y)), y))
    res = []
    for f, (tr, te) in enumerate(outer):
        inner = list(StratifiedKFold(5, shuffle=True, random_state=100 * rep + f).split(np.zeros(len(tr)), y[tr]))
        res.append((tr, te, [(tr[a], tr[b]) for a, b in inner]))
    return res


def task(data_dir, ds, rep, f, method, ci, j):
    sys.path.insert(0, HERE)
    import torch
    torch.set_num_threads(1)
    import iicn as I
    import uci_data as U
    X, y, _ = U.load(ds, data_dir)
    n_cls = int(y.max() + 1)
    tr, te, inner = splits(y, rep)[f]
    a, b = inner[j]
    sc = I.MinMax().fit(X[tr])
    Z = sc.transform(X)
    seed = 100000 * rep + 1000 * f + 100 * j + ci
    t0 = time.time()
    if method == 'mean':
        mu = np.nanmean(Z[tr], 0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        Zi = np.where(np.isnan(Z), mu, Z)
        m = I.PlainMLP(n_cls, cfg=I.MLP_GRID[ci], seed=seed).fit(Zi[a], y[a], Zi[b], y[b])
        p_b, p_te = m.predict_proba(Zi[b]), m.predict_proba(Zi[te])
    else:
        m = I.IICN(n_cls, cfg=I.GRID[ci], seed=seed).fit(Z[a], y[a], Z[b], y[b])
        p_b, p_te = m.predict_proba(Z[b]), m.predict_proba(Z[te])
    return dict(ds=ds, rep=rep, fold=f, method=method, ci=ci, inner=j, n_iter=m.n_iter, sec=time.time() - t0,
                val_idx=b, p_val=p_b.astype(np.float32), te_idx=te, p_te=p_te.astype(np.float32))


def summarise(res, data_dir):
    import iicn as I
    import uci_data as U
    rows = []
    df = pd.DataFrame([{k: v for k, v in r.items() if k in ('ds', 'rep', 'fold', 'method', 'ci', 'inner')} | {'i': i}
                       for i, r in enumerate(res)])
    for (ds, rep, f), g in df.groupby(['ds', 'rep', 'fold']):
        X, y, _ = U.load(ds, data_dir)
        comp = ~np.isnan(X).any(1)
        per = {}
        for (method, ci), h in g.groupby(['method', 'ci']):
            rr = [res[i] for i in h.i]
            te = rr[0]['te_idx']
            p_te = np.mean([r['p_te'] for r in rr], 0)
            oof_ok = np.concatenate([r['p_val'].argmax(1) == y[r['val_idx']] for r in rr])
            pred = p_te.argmax(1)
            per[(method, ci)] = dict(ds=ds, rep=rep, fold=f, method=method, ci=ci,
                                     cfg=json.dumps((I.GRID if method == 'iicn' else I.MLP_GRID)[ci]),
                                     inner_oof_acc=oof_ok.mean(), n_models=len(rr),
                                     acc_all=(pred == y[te]).mean(),
                                     acc_complete=(pred == y[te])[comp[te]].mean(),
                                     acc_incomplete=(pred == y[te])[~comp[te]].mean() if (~comp[te]).any() else np.nan,
                                     n_te_complete=int(comp[te].sum()), n_te_incomplete=int((~comp[te]).sum()),
                                     mean_iter=np.mean([r['n_iter'] for r in rr]))
        rows += [dict(v, variant=f'{k[0]}_c{k[1]}') for k, v in per.items()]
        for meth in ('iicn', 'mean'):
            cand = [v for k, v in per.items() if k[0] == meth]
            if cand:
                best = max(cand, key=lambda v: (round(v['inner_oof_acc'], 10), -v['ci']))  # ties -> earlier entry
                rows.append(dict(best, variant=f'{meth}_sel'))
                rows.append(dict(per[(meth, 0)], variant=f'{meth}_def'))
    return pd.DataFrame(rows)


def main():
    data_dir, out, n_jobs = sys.argv[1], sys.argv[2], int(sys.argv[3])
    import uci_data as U
    import iicn as I
    dss = sys.argv[4].split(',') if len(sys.argv) > 4 else list(U.DATASETS)
    reps = [int(r) for r in sys.argv[5].split(',')] if len(sys.argv) > 5 else [0]  # CV repetitions (shuffle seeds)
    os.makedirs(out, exist_ok=True)
    jobs = [(ds, rep, f, 'mean', ci, j) for ds in dss for rep in reps for f in range(5) for ci in range(len(I.MLP_GRID))
            for j in range(5)]
    jobs += [(ds, rep, f, 'iicn', ci, j) for ds in dss for rep in reps for f in range(5) for ci in range(len(I.GRID))
             for j in range(5)]
    jobs.sort(key=lambda t: 0 if t[0] == 'thyroid' or t[0] == 'thyroid_hypo' else 1)  # longest first
    t = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(data_dir, *jb) for jb in jobs)
    tag = ('_'.join(dss) if len(dss) < 3 else 'all') + ('' if reps == [0] else '_rep' + ''.join(map(str, reps)))
    with open(os.path.join(out, f'uci_preds_{tag}.pkl'), 'wb') as fh:
        pickle.dump(res, fh)
    df = summarise(res, data_dir)
    df.to_csv(os.path.join(out, f'uci_folds_{tag}.csv'), index=False)
    agg = df.groupby(['ds', 'variant'])[['acc_complete', 'acc_incomplete', 'acc_all', 'inner_oof_acc']].agg(['mean', 'std'])
    print((agg * 100).round(2).to_string())
    print('sec %.0f' % (time.time() - t))


if __name__ == '__main__':
    main()
