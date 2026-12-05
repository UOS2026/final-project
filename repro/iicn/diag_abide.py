"""IICN sanity checks on ABIDE (training rows only; validation and test rows are not used).

Seeds 0-4, F4c, inner split 0 of the 'kfold' protocol (fit on 4/5 of the 222 training rows, early stopping on the
other 1/5). For a few configurations, with and without early stopping:
  * early-stopping iteration;
  * the discriminator's mean P("imputed") on complete vs incomplete fitting rows;
  * imputation RMSE of G (mean of 50 draws) on entries masked at random (MCAR 20 %) in the complete rows of the
    held-out inner fold, against the training-mean and MICE (BayesianRidge) imputers, in train-min-max units.
Usage: python -I diag_abide.py <abide.csv> <lib_dir> <out_csv> <n_jobs>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

CFGS = {'lr1e-3 (default)': dict(lam=10.0, L1=1, L2=1, lr=1e-3),
        'lr1e-4': dict(lam=10.0, L1=1, L2=1, lr=1e-4),
        'lr1e-4, eta_g 1e-3': dict(lam=10.0, L1=1, L2=1, lr=1e-4, eta_g=1e-3)}


def one(csv, lib, seed, name, es):
    sys.path.insert(0, HERE)
    import torch
    torch.set_num_threads(1)
    from sklearn.model_selection import StratifiedKFold
    import iicn as I
    import run_abide as RA
    sys.path.insert(0, lib)
    import abide_lab as L
    P = RA.prepare(csv, lib, seed, 'F4c')
    y, tr, Z = P['y'], P['tr'], P['iicn']
    a, b = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y[tr]))[0]
    fa, fb = tr[a], tr[b]
    cfg = dict(CFGS[name])
    if not es:
        cfg.update(patience=10 ** 9, eval_every=10 ** 9, max_iter=2000)
    m = I.IICN(2, cfg=cfg, seed=7).fit(Z[fa], y[fa], Z[fb], y[fb])
    n_iter = m.n_iter if es else cfg['max_iter']
    with torch.no_grad():
        Xa = Z[fa]
        M = torch.as_tensor(~np.isnan(Xa), dtype=torch.float32)
        Xm = torch.as_tensor(np.nan_to_num(Xa), dtype=torch.float32)
        pimp = np.mean([torch.softmax(m.D(Xm * M + m.G(Xm, M, torch.randn(len(Xa), Xa.shape[1])) * (1 - M)), 1)[:, 2]
                        .numpy() for _ in range(10)], 0)
    comp = ~np.isnan(Xa).any(1)
    Tc = Z[fb][~np.isnan(Z[fb]).any(1)]
    rng = np.random.default_rng(seed)
    mask = rng.random(Tc.shape) < 0.2
    Tm = np.where(mask, np.nan, Tc)
    with torch.no_grad():
        Mt = torch.as_tensor(~mask, dtype=torch.float32)
        Xt = torch.as_tensor(np.nan_to_num(Tm), dtype=torch.float32)
        G = np.mean([m.G(Xt, Mt, torch.randn(len(Tm), Tm.shape[1])).numpy() for _ in range(50)], 0)
    mu = np.nanmean(Z[fa], 0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    mice = np.clip(np.nan_to_num(L.fit_imputer(Z[fa], 'miceclip').transform(Tm)), 0, 1)
    rm = lambda Q: float(np.sqrt(np.mean((Q[mask] - Tc[mask]) ** 2)))
    return dict(seed=seed, cfg=name, early_stop=es, n_iter=n_iter, p_imputed_complete=pimp[comp].mean(),
                p_imputed_incomplete=pimp[~comp].mean(), rmse_G=rm(G),
                rmse_mean=rm(np.broadcast_to(mu, Tc.shape)), rmse_mice=rm(mice), n_masked=int(mask.sum()))


if __name__ == '__main__':
    csv, lib, out, n_jobs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    rows = Parallel(n_jobs=n_jobs)(delayed(one)(csv, lib, s, c, es) for s in range(5) for c in CFGS
                                   for es in (True, False))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    with pd.option_context('display.width', 200):
        print(df.groupby(['cfg', 'early_stop']).mean(numeric_only=True).drop(columns='seed').round(3).to_string())
