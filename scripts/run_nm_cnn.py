"""A convolutional network on the phenotypic table (validation only).

A CNN needs neighbouring inputs to mean something.  Table columns have no order, so the columns are first placed in
the leaf order of a hierarchical clustering of |correlation| (training rows): correlated columns become neighbours
(the idea of the table-to-image methods DeepInsight / IGTD, here in one dimension).

  input    numeric columns with at least 10 measured training rows, standardised on the training rows, missing = 0
  network  conv1d (1 -> 8 channels, kernel 3, same padding) -> ReLU -> flatten -> linear -> sigmoid
  fit      full-batch Adam, 300 steps, lr 0.01, weight decay 0.01; average of 10 initialisations
  ablations  random column order; kernel 1 (no mixing of neighbours)

Written in numpy (no PyTorch in the project venv).  Existing method family; code by Claude (on request).
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage

import nm_harness as H

C, STEPS, LR, WD, INITS = 8, 300, 0.01, 0.01, 10


def inputs(D, order):
    cols = [j for j in range(len(D['names'])) if D['kind'][j] in ('num', 'gap', 'dev')
            and (~np.isnan(D['X'][D['tr'], j])).sum() >= 10]
    X = D['X'][:, cols]
    tr = D['tr']
    sd = np.nanstd(X[tr], 0)
    Z = np.nan_to_num((X - np.nanmean(X[tr], 0)) / np.where(sd > 0, sd, 1.0))
    Z = np.clip(Z, -5, 5)
    if order == 'corr':
        R = np.nan_to_num(np.corrcoef(Z[tr].T))
        dist = 1 - np.abs(R)
        o = leaves_list(linkage(dist[np.triu_indices(len(cols), 1)], 'average'))
    else:
        o = np.random.RandomState(D['seed']).permutation(len(cols))
    return Z[:, o]


def windows(Z, k):
    pad = k // 2
    Zp = np.pad(Z, ((0, 0), (pad, pad)))
    return np.stack([Zp[:, i:i + Z.shape[1]] for i in range(k)], 2)             # (n, p, k)


def cnn(D, order='corr', k=3):
    Z = inputs(D, order)
    W = windows(Z, k)
    tr, y = D['tr'], D['y'][D['tr']]
    Wt = W[tr]
    n, p = Wt.shape[:2]
    out = np.zeros(len(Z))
    for init in range(INITS):
        rng = np.random.RandomState(1000 * D['seed'] + init)
        P = [rng.randn(C, k) * np.sqrt(2 / k), np.zeros(C), rng.randn(p, C) * np.sqrt(1 / (p * C)), np.zeros(1)]
        m, v = [np.zeros_like(a) for a in P], [np.zeros_like(a) for a in P]
        for t in range(1, STEPS + 1):
            Hd = np.maximum(Wt @ P[0].T + P[1], 0)                              # (n, p, C)
            z = (Hd * P[2]).sum((1, 2)) + P[3]
            d = (1 / (1 + np.exp(-z)) - y) / n
            dH = d[:, None, None] * P[2] * (Hd > 0)
            g = [np.einsum('npc,npk->ck', dH, Wt) + WD * P[0], dH.sum((0, 1)),
                 np.einsum('n,npc->pc', d, Hd) + WD * P[2], np.array([d.sum()])]
            for i in range(4):
                m[i] = 0.9 * m[i] + 0.1 * g[i]
                v[i] = 0.999 * v[i] + 0.001 * g[i] ** 2
                P[i] = P[i] - LR * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        out += (np.maximum(W @ P[0].T + P[1], 0) * P[2]).sum((1, 2)) + P[3]
    return out / INITS


if __name__ == '__main__':
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    models = {'CNN, correlation order, kernel 3': cnn, 'CNN, random order, kernel 3': lambda D: cnn(D, 'random'),
              'kernel 1 (no neighbours)': lambda D: cnn(D, 'corr', 1), 'CNN, correlation order, kernel 5': lambda D: cnn(D, 'corr', 5)}
    r, p = H.run(models, 'batch11_cnn')
    for a in models:
        for b in ('RF (scikit-learn)', 'quadratic-IQ GLM'):
            print(' ', H.paired(p, a, b, ref), '| ABIDE II', H.paired(p, a, b, ref, target=1).split(': ')[1])
