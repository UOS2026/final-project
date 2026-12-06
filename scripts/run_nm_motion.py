"""How noisy is head motion compared with IQ, and what does it contribute?  (training rows for the description, val for the models)"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

import nm_harness as H


def glm(D, motion='raw'):
    cols = ['VIQ', 'FIQ', 'PIQ'] + ([] if motion == 'none' else ['func_mean_fd'])
    X, _ = H.impute(D, [D['names'].index(c) for c in cols])
    if motion == 'log':
        X[:, 3] = np.log(np.maximum(X[:, 3], 1e-6))
    if motion == 'rank':
        X[:, 3] = np.searchsorted(np.sort(X[D['tr'], 3]), X[:, 3]) / len(D['tr'])
    if motion == 'clip':
        X[:, 3] = np.minimum(X[:, 3], np.percentile(X[D['tr'], 3], 90))
    Z = (X - X[D['tr']].mean(0)) / X[D['tr']].std(0)
    F = np.column_stack([Z, Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 0] * Z[:, 1]])
    return LogisticRegression(C=1e6, max_iter=2000).fit(F[D['tr']], D['y'][D['tr']]).decision_function(F)


if __name__ == '__main__':
    rows = []
    for seed in range(5):
        D = H.data(seed)
        tr, va, y, site = D['tr'], D['va'], D['y'], D['site']
        for c in ('VIQ', 'FIQ', 'PIQ', 'func_mean_fd', 'log func_mean_fd', 'func_perc_fd', 'func_dvars', 'anat_snr'):
            x = H.col(D, c.replace('log ', '')).copy()
            if c.startswith('log'):
                x = np.log(np.maximum(x, 1e-6))
            xt, st = x[tr], site[tr]
            ok = ~np.isnan(xt)
            xt, st, yt = xt[ok], st[ok], y[tr][ok]
            med = np.median(xt)
            mad = np.median(np.abs(xt - med)) * 1.4826
            g = pd.Series(xt).groupby(st)
            eta = (g.size() * (g.mean() - xt.mean()) ** 2).sum() / ((xt - xt.mean()) ** 2).sum()
            v = ~np.isnan(x[va])
            a = H.pn.auroc(y[va][v], x[va][v])
            rows.append(dict(col=c, skew=stats.skew(xt), excess_kurtosis=stats.kurtosis(xt), beyond_3mad=(np.abs(xt - med) > 3 * mad).mean(),
                             site_share=eta, shift_sd=(xt[yt == 1].mean() - xt[yt == 0].mean()) / xt[yt == 0].std(),
                             var_ratio=xt[yt == 1].var() / xt[yt == 0].var(), val_auc_alone=max(a, 1 - a)))
    pd.set_option('display.width', 220)
    print(pd.DataFrame(rows).groupby('col', sort=False).mean().round(3).to_string())
    models = {'GLM, raw motion (reference)': glm, 'GLM without motion': lambda D: glm(D, 'none'), 'GLM, log motion': lambda D: glm(D, 'log'),
              'GLM, motion as rank': lambda D: glm(D, 'rank'), 'GLM, motion clipped at the 90th percentile': lambda D: glm(D, 'clip')}
    r, p = H.run(models, 'batch15_motion')
    for a in list(models)[1:]:
        print(' ', H.paired(p, a, 'GLM, raw motion (reference)'), '| ABIDE II', H.paired(p, a, 'GLM, raw motion (reference)', target=1).split(': ')[1])
