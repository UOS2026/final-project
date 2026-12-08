"""PC-GLM with the two extra columns that the per-column table (run_nm_label_corr.py) brought up.  Validation only.

  HANDEDNESS_SCORES      r = -.19 with the diagnosis, measured for 63 of the 222 training rows
  qc_anat_rater_3=fail   r = +.13, measured for every row

PC-GLM sets a term to 0 where its column is not measured and compares a pair only on terms defined for both rows, so a
column measured for 63 rows can enter without imputation.  The same additions to the ordinary quadratic GLM (median
imputation) are run for comparison.  Code by Claude (on request).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import nm_harness as H
import run_nm_pcglm as G

HAND, QC = 'HANDEDNESS_SCORES', 'qc_anat_rater_3=fail'


def pc(extra):
    cols = G.BASE + tuple(extra)
    spec = G.TERMS + tuple((4 + i,) for i in range(len(extra)))
    return lambda D: G.pc_glm(D, True, cols, spec)


def glm(extra):
    def f(D):
        X, _ = H.impute(D, [D['names'].index(c) for c in G.BASE + tuple(extra)])
        sd = X[D['tr']].std(0)
        Z = (X - X[D['tr']].mean(0)) / np.where(sd > 0, sd, 1.0)
        F = np.column_stack([Z, Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 0] * Z[:, 1]])
        return LogisticRegression(C=1e6, max_iter=5000).fit(F[D['tr']], D['y'][D['tr']]).decision_function(F)
    return f


SETS = {'': (), ' + handedness score': (HAND,), ' + anat QC rater 3': (QC,), ' + both': (HAND, QC)}
MODELS = {**{'PC-GLM' + k: pc(v) for k, v in SETS.items()}, **{'GLM, median imputation' + k: glm(v) for k, v in SETS.items()}}

if __name__ == '__main__':
    r, p = H.run(MODELS, 'batch18_pcglm_cols')
    for fam in ('PC-GLM', 'GLM, median imputation'):
        for k in list(SETS)[1:]:
            print(' ', H.paired(p, fam + k, fam), '| ABIDE II', H.paired(p, fam + k, fam, target=1).split(': ')[1])
