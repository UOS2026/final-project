"""Process-conditional family under a planted VALUE leak (validation only).

planted C   a synthetic IQ instrument 'X' at the four largest ABIDE I sites: used for an ASD row with probability
            0.8 and for a control row with probability 0.2; rows tested with 'X' get FIQ + 0.7 sd (a scale offset of
            the instrument).  Nothing is missing, so cell blanking and missing-value rules cannot see it.  The
            instrument label is known per row (as in ABIDE I) but is never an input.

Models: RF and quadratic GLM (no instrument column); PCF and PC-GLM with site strata; the same two with
site x instrument strata for the columns / terms that need FIQ.  Code by Claude (on request).
"""
import numpy as np
import pandas as pd

import nm_harness as H
import run_nm_pcf as P
import run_nm_pcglm as G

FIQ_TERMS = np.array([1 in k for k in G.TERMS])


def plant_c(D, shift=0.7):
    D2, X = dict(D), D['X'].copy()
    n1 = D['n1']
    rng = np.random.RandomState(900 + D['seed'])
    big = pd.Series(D['site'][:n1]).value_counts().index[:4]
    at = np.isin(D['site'], big)
    use = at & (rng.rand(len(X)) < np.where(D['y'] == 1, 0.8, 0.2))
    j = D['names'].index('FIQ')
    sd = np.nanstd(X[D['tr'], j])
    X[use, j] += shift * sd
    # derived columns follow FIQ
    X[use, D['names'].index('FIQ_minus_meanVP')] += shift * sd
    c0 = D['tr'][D['y'][D['tr']] == 0]
    X[:, D['names'].index('FIQ_dev')] = np.abs(X[:, j] - np.nanmean(X[c0, j])) / np.nanstd(X[c0, j])
    ins = np.where(use, 'x', 'std')
    D2['X'], D2['instr'] = X, {'FIQ': ins, 'VIQ': np.full(len(X), 'na'), 'PIQ': np.full(len(X), 'na')}
    return D2


def pc_glm_process(D):
    """PC-GLM with strict pairs; a FIQ term is compared only inside pairs tested with the same instrument."""
    from sklearn.linear_model import LogisticRegression
    T, M = G.terms(D)
    tr, y, site, ins = D['tr'], D['y'], D['site'], D['instr']['FIQ']
    diffs = []
    for s in np.unique(site[tr]):
        a, b = tr[(site[tr] == s) & (y[tr] == 1)], tr[(site[tr] == s) & (y[tr] == 0)]
        if len(a) and len(b):
            ok = M[a][:, None, :] & M[b][None, :, :]
            same = (ins[a][:, None] == ins[b][None, :])[:, :, None] | ~FIQ_TERMS[None, None, :]
            d = ((T[a][:, None, :] - T[b][None, :, :]) * (ok & same)).reshape(-1, T.shape[1])
            diffs.append(d / np.sqrt(len(a) * len(b)) * np.sqrt(len(a) + len(b)))
    d = np.vstack(diffs)
    m = LogisticRegression(C=1e6, fit_intercept=False, max_iter=5000).fit(np.vstack([d, -d]),
                                                                         np.r_[np.ones(len(d)), np.zeros(len(d))])
    return T @ m.coef_[0]


MODELS = {'RF (scikit-learn)': H.ref_rf, 'quadratic-IQ GLM': H.ref_glm,
          'PCF, site strata': lambda D: P.pcf(D, trees=300), 'PC-GLM, site strata': G.pc_glm,
          'PCF, site x instrument strata': lambda D: P.pcf(D, True, True, trees=300),
          'PC-GLM, site x instrument strata': pc_glm_process}

if __name__ == '__main__':
    out = []
    for tag, tf in (('clean', lambda D: plant_c(D, 0.0)), ('planted C', plant_c)):
        print(f'[{tag}]')
        r, _ = H.run({k: (lambda D, f=f: f(tf(D))) for k, f in MODELS.items()}, f'batch9_{tag.replace(" ", "_")}')
        r['table'] = tag
        out.append(r)
    r = pd.concat(out)
    for c in ('val_auc', 'val_within'):
        w = r.pivot_table(index='model', columns='table', values=c).reindex(list(MODELS))
        w['C - clean'] = w['planted C'] - w['clean']
        print(f'\n{c}, mean over seeds')
        print(w.round(3).to_string())
