"""Does site as an INPUT help the score?  (validation only)"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import nm_harness as H


def site_only(D):
    tr, y, site = D['tr'], D['y'], D['site']
    pi = y[tr].mean()
    rate = {s: (y[tr][site[tr] == s].sum() + 2 * pi) / ((site[tr] == s).sum() + 2) for s in np.unique(site[tr])}
    return np.array([rate.get(s, pi) for s in site])


def rf(D, with_site):
    cols = np.flatnonzero((D['kind'] != 'site') | with_site)
    X, _ = H.impute(D, cols)
    m = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features='sqrt', max_samples=0.5, n_jobs=-1,
                               random_state=D['seed']).fit(X[D['tr']], D['y'][D['tr']])
    return m.predict_proba(X)[:, 1]


if __name__ == '__main__':
    models = {'site only (ASD share of the site in training)': site_only, 'RF with site columns': lambda D: rf(D, True),
              'RF without site columns': lambda D: rf(D, False)}
    r, p = H.run(models, 'batch17_site_input')
    print(' ', H.paired(p, 'RF with site columns', 'RF without site columns'))
    D = H.data(0)
    y1, s1 = D['y'][:D['n1']], D['site'][:D['n1']]
    tr = D['tr']
    sh = pd.Series(y1[tr]).groupby(s1[tr]).agg(['mean', 'size'])
    print('  ASD share per site in the training rows (seed 0): min %.2f, max %.2f, sites %d, rows per site %d-%d'
          % (sh['mean'].min(), sh['mean'].max(), len(sh), sh['size'].min(), sh['size'].max()))
