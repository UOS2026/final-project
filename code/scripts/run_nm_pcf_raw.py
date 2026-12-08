"""PCF on the raw table (no cell blanking) against ordinary forests on the same table (validation only)."""
import numpy as np
import pandas as pd

import nm_harness as H
import run_nm_ablation as A
import run_nm_pcf as P


def no_instr(D):
    D2 = dict(D)
    keep = D['kind'] != 'instr'
    D2['X'], D2['names'], D2['kind'] = D['X'][:, keep], [n for n, k in zip(D['names'], keep) if k], D['kind'][keep]
    return D2


if __name__ == '__main__':
    models = {'RF, with instrument columns': P.rf_raw, 'RF, instrument columns removed': lambda D: H.ref_rf(no_instr(D)),
              'default-direction forest, instrument columns removed': lambda D: A.forest(no_instr(D), 'var', 'default', 'mean'),
              'PCF (third branch), site strata': P.pcf,
              'PCF (fractional), site strata': lambda D: A.forest(no_instr(D), 'cmh', 'frac', 'conditional')}
    r, p = H.run(models, 'batch2_pcf_rawtable', data=P.data_raw)
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    for a in models:
        print(' ', H.paired(p, a, 'RF (scikit-learn)', ref), '(RF on the leak-free table) | ABIDE II',
              H.paired(p, a, 'RF (scikit-learn)', ref, target=1).split(': ')[1])
