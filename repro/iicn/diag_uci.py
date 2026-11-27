"""Implementation sanity checks for IICN on the UCI data (rep 0, outer fold 0, inner split 0; nothing is tuned here).

For each dataset and for the default configuration, with the usual early stopping and with early stopping switched
off (4000 iterations, the last state kept):
  * the discriminator's mean P("imputed") on complete vs incomplete training rows (the adversarial game: after
    training, D should not separate them well if G fools it);
  * imputation RMSE of G (mean of 50 draws) on entries masked at random (MCAR 20 %) in the complete rows of the
    outer test fold, against the training-mean imputer and sklearn's IterativeImputer (scaled [0, 1] units);
  * accuracy on the incomplete rows of the outer test fold.
Usage: python -I diag_uci.py <data_dir> <out_csv> <n_jobs>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


def one(data_dir, ds, es):
    sys.path.insert(0, HERE)
    import torch
    torch.set_num_threads(1)
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    import iicn as I
    import run_uci as RU
    import uci_data as U
    X, y, _ = U.load(ds, data_dir)
    n = int(y.max() + 1)
    tr, te, inner = RU.splits(y, 0)[0]
    a, b = inner[0]
    Z = I.MinMax().fit(X[tr]).transform(X)
    cfg = dict(I.GRID[0]) if es else dict(I.GRID[0], patience=10 ** 9, eval_every=10 ** 9)
    m = I.IICN(n, cfg=cfg, seed=7).fit(Z[a], y[a], Z[b], y[b])
    if not es:
        m.n_iter = m.cfg['max_iter']
    # D's P(imputed) on training rows
    with torch.no_grad():
        Xa = Z[a]
        M = torch.as_tensor(~np.isnan(Xa), dtype=torch.float32)
        Xm = torch.as_tensor(np.nan_to_num(Xa), dtype=torch.float32)
        pimp = np.zeros(len(Xa))
        for _ in range(10):
            zz = torch.randn(len(Xa), Xa.shape[1])
            xh = Xm * M + m.G(Xm, M, zz) * (1 - M)
            pimp += torch.softmax(m.D(xh), 1)[:, n].numpy() / 10
    comp_a = ~np.isnan(Xa).any(1)
    # imputation RMSE on MCAR-masked entries of complete test rows
    rng = np.random.default_rng(0)
    Tc = Z[te][~np.isnan(Z[te]).any(1)]
    mask = rng.random(Tc.shape) < 0.2
    mask[mask.all(1), 0] = False
    Tm = np.where(mask, np.nan, Tc)
    with torch.no_grad():
        Mt = torch.as_tensor(~mask, dtype=torch.float32)
        Xt = torch.as_tensor(np.nan_to_num(Tm), dtype=torch.float32)
        G = np.mean([m.G(Xt, Mt, torch.randn(len(Tm), Tm.shape[1])).numpy() for _ in range(50)], 0)
    mu = np.nanmean(Z[tr], 0)
    it = IterativeImputer(max_iter=10, random_state=0, keep_empty_features=True).fit(Z[tr])
    rm = lambda P: float(np.sqrt(np.mean((P[mask] - Tc[mask]) ** 2)))
    p = m.predict_proba(Z[te]).argmax(1)
    inc_te = np.isnan(Z[te]).any(1)
    return dict(ds=ds, early_stop=es, n_iter=m.n_iter,
                p_imputed_complete=pimp[comp_a].mean(), p_imputed_incomplete=pimp[~comp_a].mean(),
                rmse_G=rm(G), rmse_mean=rm(np.broadcast_to(mu, Tc.shape)), rmse_mice=rm(it.transform(Tm)),
                acc_incomplete=(p == y[te])[inc_te].mean(), acc_complete=(p == y[te])[~inc_te].mean())


if __name__ == '__main__':
    import uci_data as U
    data_dir, out, n_jobs = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rows = Parallel(n_jobs=n_jobs)(delayed(one)(data_dir, ds, es) for ds in U.DATASETS for es in (True, False))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    with pd.option_context('display.width', 200):
        print(df.round(3).to_string(index=False))
