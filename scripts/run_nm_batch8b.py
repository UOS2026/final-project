"""Batch 8, ablation of SUB: is the ABIDE II gain from the subtype labels or from the linear form with log motion?"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import nm_harness as H
import run_nm_batch8 as B


def linear(D, logfd=True):
    Z = np.nan_to_num(B.zcols(D, logfd))
    return LogisticRegression(C=1.0, max_iter=2000).fit(Z[D['tr']], D['y'][D['tr']]).decision_function(Z)


def quad(D, logfd=True):
    Z = np.nan_to_num(B.zcols(D, logfd))
    F = np.column_stack([Z, Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 0] * Z[:, 1]])
    return LogisticRegression(C=1e6, max_iter=2000).fit(F[D['tr']], D['y'][D['tr']]).decision_function(F)


if __name__ == '__main__':
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    models = {'linear logistic, log motion (no subtype)': linear, 'linear logistic, raw motion': lambda D: linear(D, False),
              'quadratic GLM, log motion': quad, 'SUB': B.sub,
              'rank average SUB + quadratic-IQ GLM': lambda D: pd.Series(B.sub(D)).rank().to_numpy() + pd.Series(H.ref_glm(D)).rank().to_numpy()}
    r, p = H.run(models, 'batch8_sub_ablation')
    for a in models:
        print(' ', H.paired(p, a, 'quadratic-IQ GLM', ref), '| ABIDE II', H.paired(p, a, 'quadratic-IQ GLM', ref, target=1).split(': ')[1])
    print(' ', H.paired(p, 'SUB', 'linear logistic, log motion (no subtype)'), '| ABIDE II',
          H.paired(p, 'SUB', 'linear logistic, log motion (no subtype)', target=1).split(': ')[1])
