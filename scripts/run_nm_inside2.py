"""Inside ABIDE II (train 222 ABIDE II rows, score the other 892): the regime where sites truly differ in ASD ratio."""
import pandas as pd

import nm_harness as H
import run_nm_sitecond as B

if __name__ == '__main__':
    models = {'RF (scikit-learn)': H.ref_rf, 'quadratic-IQ GLM': H.ref_glm, 'balanced-site forest': B.balanced_site_forest,
              'within-site pairs GLM': B.pairs_glm, 'CMH forest': B.cmh_forest,
              'CMH forest, raw leaf labels': lambda D: B.cmh_forest(D, False)}
    r, p = H.run(models, 'batch1_inside_abide2', data=H.data2)
    for a in list(models)[2:]:
        print(' ', H.paired(p, a, 'RF (scikit-learn)', data=H.data2))
