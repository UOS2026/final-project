"""Does the one correlation that differs between ASD and controls (func_quality x motion) carry signal?  (val only)"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import nm_harness as H


def glm_plus(D, extra):
    cols = ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd', 'func_quality', 'func_num_fd')
    X, _ = H.impute(D, [D['names'].index(c) for c in cols])
    Z = (X - X[D['tr']].mean(0)) / X[D['tr']].std(0)
    F = [Z[:, :4], Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 0] * Z[:, 1]]
    if extra >= 1:
        F += [Z[:, 4], Z[:, 5]]
    if extra >= 2:
        F += [Z[:, 4] * Z[:, 5], Z[:, 4] * Z[:, 3]]
    F = np.column_stack(F)
    return LogisticRegression(C=1e6, max_iter=5000).fit(F[D['tr']], D['y'][D['tr']]).decision_function(F)


if __name__ == '__main__':
    models = {'quadratic-IQ GLM': lambda D: glm_plus(D, 0), '+ func_quality, func_num_fd': lambda D: glm_plus(D, 1),
              '+ their products with motion': lambda D: glm_plus(D, 2)}
    r, p = H.run(models, 'batch13_corr_test')
    for a in list(models)[1:]:
        print(' ', H.paired(p, a, 'quadratic-IQ GLM'), '| ABIDE II', H.paired(p, a, 'quadratic-IQ GLM', target=1).split(': ')[1])
    D = H.data(0)
    tr, y = D['tr'], D['y'][D['tr']]
    for c in ('func_num_fd', 'func_quality'):
        x = H.col(D, c)[tr]
        print(c, 'sd ASD / sd control (seed 0 training rows):', round(np.nanstd(x[y == 1]) / np.nanstd(x[y == 0]), 2))
