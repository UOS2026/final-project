"""Training-free prediction refinement on a subject graph, inductive version.  Validation only.

Idea borrowed from prediction-refinement work on graphs: keep a trained base model, and correct its output afterwards
with the labels of graph neighbours, without training anything more.  The published versions pass information between
test nodes; under the team rule (inductive only) a row may only look at TRAINING rows, so:

  graph     k nearest training rows of a row (Euclidean on control-standardised columns, median imputation)
  residual  e_j = y_j - sigmoid(out-of-fold base score of training row j)      (5-fold inside the training rows)
  refined   p(x) = sigmoid(base(x)) + alpha * mean of e_j over the k neighbours

Before that, the question that decides whether any neighbour method can work: do neighbours share the diagnosis?
  agreement   share of (row, neighbour) pairs among the training rows with the same label, against the share expected
              if labels were assigned at random (p^2 + (1 - p)^2).
Column sets: the four GLM columns; all numeric columns; IQ deviation columns + motion.  Code by Claude (on request).
"""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

import nm_harness as H
import run_nm_pcglm as G
from run_nm_batch3 import MOTION

SPACES = {'four GLM columns': lambda D: [D['names'].index(c) for c in ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd')],
          'all numeric columns': lambda D: [j for j in range(len(D['names'])) if D['kind'][j] in ('num', 'gap', 'dev')
                                            and (~np.isnan(D['X'][D['tr'], j])).mean() >= 0.7],
          'IQ deviation + motion': lambda D: [j for j, n in enumerate(D['names']) if D['kind'][j] == 'dev' or n in MOTION]}
_cache = {}


def space(D, name):
    X, _ = H.impute(D, SPACES[name](D))
    sd = X[D['tr']].std(0)
    return (X - X[D['tr']].mean(0)) / np.where(sd > 0, sd, 1.0)


def neighbours(Z, tr, k, same_site=None):
    """Index (into tr) of the k nearest training rows of every row; a training row is not its own neighbour."""
    d = ((Z[:, None, :] - Z[tr][None, :, :]) ** 2).sum(2)
    d[tr, np.arange(len(tr))] = np.inf
    if same_site is not None:
        d = np.where(same_site[:, None] == same_site[tr][None, :], d, d + 1e6)
    return np.argsort(d, 1)[:, :k]


def oof(D, base, key):
    if (key, D['seed']) not in _cache:
        tr, y = D['tr'], D['y'][D['tr']]
        full = np.asarray(base(D), float)
        o = np.zeros(len(tr))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=D['seed']).split(tr, y):
            o[b] = np.asarray(base({**D, 'tr': tr[a]}), float)[tr[b]]
        _cache[(key, D['seed'])] = (full, o)
    return _cache[(key, D['seed'])]


def refine(base, key, sp, k, alpha, same_site=False):
    def f(D):
        full, o = oof(D, base, key)
        e = D['y'][D['tr']] - expit(o - o.mean())
        nb = neighbours(space(D, sp), D['tr'], k, D['site'] if same_site else None)
        return expit(full - full[D['tr']].mean()) + alpha * e[nb].mean(1)
    return f


def knn_only(sp, k):
    return lambda D: D['y'][D['tr']][neighbours(space(D, sp), D['tr'], k)].mean(1)


if __name__ == '__main__':
    print('[neighbour label agreement among the training rows]  observed - expected at random, mean over seeds')
    rows = []
    for seed in range(5):
        D = H.data(seed)
        tr, y = D['tr'], D['y'][D['tr']]
        p = y.mean()
        for sp in SPACES:
            Z = space(D, sp)
            for k in (5, 10, 20):
                for ss in (False, True):
                    nb = neighbours(Z, tr, k, D['site'] if ss else None)[tr]
                    agree = (y[nb] == y[:, None]).mean()
                    rows.append(dict(space=sp, k=k, same_site=ss, agreement=agree, chance=p ** 2 + (1 - p) ** 2,
                                     asd_nb_of_asd=y[nb][y == 1].mean(), asd_nb_of_tc=y[nb][y == 0].mean()))
    a = pd.DataFrame(rows).groupby(['space', 'same_site', 'k'], sort=False).mean()
    a['excess'] = a.agreement - a.chance
    print(a.round(3).to_string())
    a.to_csv(H.os.path.join(H.OUT, 'neighbour_agreement.csv'))

    models = {'quadratic-IQ GLM': H.ref_glm, 'PC-GLM (strict pairs)': G.pc_glm}
    for sp in SPACES:
        models[f'kNN vote, k 20 | {sp}'] = knn_only(sp, 20)
        for k in (10, 20):
            for alpha in (0.5, 1.0):
                models[f'GLM refined, k {k}, alpha {alpha} | {sp}'] = refine(H.ref_glm, 'glm', sp, k, alpha)
        models[f'GLM refined, k 20, alpha 1.0, same site | {sp}'] = refine(H.ref_glm, 'glm', sp, 20, 1.0, True)
        models[f'PC-GLM refined, k 20, alpha 1.0 | {sp}'] = refine(G.pc_glm, 'pcglm', sp, 20, 1.0)
    r, pr = H.run(models, 'batch19_refine')
    for m in models:
        if 'refined' in m:
            b = 'PC-GLM (strict pairs)' if m.startswith('PC-GLM') else 'quadratic-IQ GLM'
            print(' ', H.paired(pr, m, b), '| ABIDE II', H.paired(pr, m, b, target=1).split(': ')[1])
