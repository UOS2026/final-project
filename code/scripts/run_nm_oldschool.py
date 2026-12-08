"""Older model families that had not been run in this project (validation only).

Already run earlier (results/stage9_note.md, stats_classical_note.md, leakfree_rerun_note.md): SVM-RBF, Gaussian
process, kNN, LDA / QDA, naive Bayes, kernel-density naive Bayes, GAM, GLMM, lasso, ExtraTrees.  Not run before:

  AE one-class   autoencoder (one tanh bottleneck of 3) trained on the training controls only; score = reconstruction
                 error (ASD rows should be reconstructed worse)
  AE two-class   one autoencoder per class; score = error under the control AE - error under the ASD AE
                 (the "autoassociator" classifier of the early 1990s)
  AE features    autoencoder on all training rows (labels unused), bottleneck of 4; logistic regression on the codes
                 and the reconstruction error
  RBF network    10 k-means centres, Gaussian units, logistic read-out (Broomhead & Lowe 1988; Moody & Darken 1989)
  LVQ1           3 prototypes per class (Kohonen)
  RBM            8 hidden units on inputs scaled to [0, 1], logistic read-out (the pre-training recipe of 2006)
  ELM            50 random tanh units, logistic read-out, average of 20 (Huang 2006)
  GMDH           two layers of pairwise quadratic polynomial units, fitted on one half of the training rows and
                 selected on the other half (Ivakhnenko 1968)

Each on two input sets: all numeric columns, and the four columns of the quadratic GLM (VIQ, FIQ, PIQ, mean FD).
All existing methods; fixed settings, no tuning.  Code by Claude (on request).
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import BernoulliRBM, MLPRegressor

import nm_harness as H

warnings.filterwarnings('ignore')
CORE = ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd')


def inputs(D, core):
    if core:
        cols = [D['names'].index(c) for c in CORE]
    else:
        cols = [j for j in range(len(D['names'])) if D['kind'][j] in ('num', 'gap') and (~np.isnan(D['X'][D['tr'], j])).sum() >= 60]
    X, _ = H.impute(D, cols)
    return np.clip((X - X[D['tr']].mean(0)) / X[D['tr']].std(0), -5, 5)


def ae(Z, rows, h, seed):
    m = MLPRegressor(hidden_layer_sizes=(h,), activation='tanh', alpha=1e-2, max_iter=3000, random_state=seed).fit(Z[rows], Z[rows])
    code = np.tanh(Z @ m.coefs_[0] + m.intercepts_[0])
    return code, ((m.predict(Z) - Z) ** 2).mean(1)


def ae_one(D, core):
    Z = inputs(D, core)
    c0 = D['tr'][D['y'][D['tr']] == 0]
    return np.mean([ae(Z, c0, min(3, Z.shape[1] - 1), 10 * D['seed'] + i)[1] for i in range(5)], 0)


def ae_two(D, core):
    Z = inputs(D, core)
    tr, y = D['tr'], D['y'][D['tr']]
    h = min(3, Z.shape[1] - 1)
    return np.mean([ae(Z, tr[y == 0], h, 10 * D['seed'] + i)[1] - ae(Z, tr[y == 1], h, 10 * D['seed'] + i)[1] for i in range(5)], 0)


def ae_feat(D, core):
    Z = inputs(D, core)
    tr = D['tr']
    out = 0
    for i in range(5):
        code, err = ae(Z, tr, min(4, Z.shape[1] - 1), 10 * D['seed'] + i)
        F = np.column_stack([code, np.log(err + 1e-6)])
        F = (F - F[tr].mean(0)) / F[tr].std(0)
        out = out + LogisticRegression(C=1.0, max_iter=2000).fit(F[tr], D['y'][tr]).decision_function(F)
    return out


def rbf_net(D, core, k=10):
    Z = inputs(D, core)
    tr = D['tr']
    c = KMeans(k, n_init=10, random_state=D['seed']).fit(Z[tr]).cluster_centers_
    sig = np.sqrt(((c[:, None] - c[None]) ** 2).sum(2))[np.triu_indices(k, 1)].mean()
    F = np.exp(-((Z[:, None] - c[None]) ** 2).sum(2) / (2 * sig ** 2))
    return LogisticRegression(C=1.0, max_iter=2000).fit(F[tr], D['y'][tr]).decision_function(F)


def lvq(D, core, k=3, epochs=30):
    Z = inputs(D, core)
    tr, y = D['tr'], D['y'][D['tr']]
    rng = np.random.RandomState(D['seed'])
    P = np.vstack([KMeans(k, n_init=5, random_state=D['seed']).fit(Z[tr][y == c]).cluster_centers_ for c in (0, 1)])
    lab = np.repeat([0, 1], k)
    for e in range(epochs):
        lr = 0.05 * (1 - e / epochs)
        for i in rng.permutation(len(tr)):
            x = Z[tr[i]]
            w = np.argmin(((P - x) ** 2).sum(1))
            P[w] += lr * (x - P[w]) * (1 if lab[w] == y[i] else -1)
    d = ((Z[:, None] - P[None]) ** 2).sum(2)
    return d[:, lab == 0].min(1) - d[:, lab == 1].min(1)


def rbm(D, core):
    Z = inputs(D, core)
    tr = D['tr']
    U = (Z + 5) / 10
    out = 0
    for i in range(5):
        m = BernoulliRBM(n_components=8, learning_rate=0.05, n_iter=200, random_state=10 * D['seed'] + i).fit(U[tr])
        F = m.transform(U)
        out = out + LogisticRegression(C=1.0, max_iter=2000).fit(F[tr], D['y'][tr]).decision_function(F)
    return out


def elm(D, core, h=50, n=20):
    Z = inputs(D, core)
    tr = D['tr']
    rng = np.random.RandomState(D['seed'])
    out = 0
    for _ in range(n):
        F = np.tanh(Z @ rng.randn(Z.shape[1], h) / np.sqrt(Z.shape[1]) + rng.randn(h))
        out = out + LogisticRegression(C=0.1, max_iter=2000).fit(F[tr], D['y'][tr]).decision_function(F)
    return out


def gmdh(D, core, keep=6, layers=2):
    Z = inputs(D, core)
    tr, y = D['tr'], D['y']
    perm = np.random.RandomState(D['seed']).permutation(tr)
    A, B = perm[:len(tr) // 2], perm[len(tr) // 2:]

    def unit(a, b):
        return np.column_stack([np.ones(len(a)), a, b, a * b, a ** 2, b ** 2])
    cur, best_err, best = Z, np.inf, None
    for _ in range(layers):
        cand = []
        for i in range(cur.shape[1]):
            for j in range(i + 1, cur.shape[1]):
                Fm = unit(cur[:, i], cur[:, j])
                w = np.linalg.solve(Fm[A].T @ Fm[A] + 1e-2 * np.eye(6), Fm[A].T @ y[A])
                o = np.clip(Fm @ w, -1, 2)
                cand.append((((o[B] - y[B]) ** 2).mean(), o))
        cand.sort(key=lambda t: t[0])
        if cand[0][0] >= best_err:
            break
        best_err, best = cand[0]
        cur = np.column_stack([o for _, o in cand[:keep]])
    return best


FAMS = {'AE one-class (controls only)': ae_one, 'AE two-class (error difference)': ae_two, 'AE features + logistic': ae_feat,
        'RBF network': rbf_net, 'LVQ1': lvq, 'RBM + logistic': rbm, 'ELM': elm, 'GMDH': gmdh}

if __name__ == '__main__':
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    models = {}
    for name, fn in FAMS.items():
        models[f'{name} | all numeric'] = lambda D, fn=fn: fn(D, False)
        models[f'{name} | four GLM columns'] = lambda D, fn=fn: fn(D, True)
    r, p = H.run(models, 'batch14_oldschool')
    print()
    for a in models:
        print(' ', H.paired(p, a, 'quadratic-IQ GLM', ref), '| ABIDE II', H.paired(p, a, 'quadratic-IQ GLM', ref, target=1).split(': ')[1])
