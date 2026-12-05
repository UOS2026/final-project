"""New-model loop: held-out-site protocol and leak immunity of the linear models (validation only).

[1] newsite   the 20 ABIDE I sites are cut into 5 groups (hg.site_folds).  For each group the training rows of its
              sites are removed and the validation rows of its sites are scored.  Every validation row is scored once
              per seed by a model that never saw its site.  Cell blanking was fitted on all training rows of the seed
              (labels of the held-out sites' training rows are used only to blank cells, never to fit a model).
[2] planted   quadratic-IQ GLM and within-site pairs GLM under the two planted missingness leaks of run_nm_ablation.

Code by Claude (on request).
"""
import sys

import numpy as np
import pandas as pd

import nm_harness as H
import run_nm_ablation as A
import run_nm_sitecond as S1
from nm_harness import hg, pn


def newsite(models, tag, seeds=range(5)):
    rows, pooled = [], {}
    for seed in seeds:
        D = H.data(seed)
        folds = hg.site_folds(D['site'][:D['n1']], seed)
        for name, fn in models.items():
            s_all, got = np.full(len(D['y']), np.nan), np.zeros(len(D['y']), bool)
            for f, held in enumerate(folds):
                D2 = dict(D)
                D2['tr'] = D['tr'][~np.isin(D['site'][D['tr']], list(held))]
                va = D['va'][np.isin(D['site'][D['va']], list(held))]
                s = np.asarray(fn(D2), float)
                s_all[va], got[va] = s[va], True
                rows.append(dict(model=name, seed=seed, fold=f, n=len(va), auc=pn.auroc(D['y'][va], s[va]),
                                 within=pn.within_site_auroc(D['y'][va], s[va], D['site'][va])))
            va = D['va']
            pooled[(name, seed)] = s_all[va]
    r = pd.DataFrame(rows)
    r.to_csv(H.os.path.join(H.OUT, f'{tag}.csv'), index=False)
    pd.to_pickle(pooled, H.os.path.join(H.OUT, f'{tag}_preds.pkl'))
    out = []
    for name in models:
        q = r[r.model == name]
        fm = q.groupby('seed').apply(lambda g: np.average(g.auc, weights=g.n)).mean()
        wm = q.groupby('seed').apply(lambda g: np.average(g.within, weights=g.n)).mean()
        out.append(dict(model=name, fold_mean=fm, within_site=wm))
    print(pd.DataFrame(out).set_index('model').round(3).to_string())
    return r, pooled


def paired_fold(r, a, b, draws=2000):
    """Difference of the size-weighted fold mean, bootstrap over (seed, fold) cells."""
    w = r.pivot_table(index=['seed', 'fold'], columns='model', values='auc')
    n = r[r.model == a].set_index(['seed', 'fold']).n.reindex(w.index).to_numpy()
    d = (w[a] - w[b]).to_numpy()
    rng = np.random.RandomState(0)
    bs = [np.average(d[i], weights=n[i]) for i in (rng.randint(0, len(d), len(d)) for _ in range(draws))]
    return f'{a} - {b}: {np.average(d, weights=n):+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('all', 'planted'):
        print('[2] linear models under the planted leaks')
        for tag, tf in (('clean', lambda D: D), ('planted A', A.plant_a), ('planted B', A.plant_b)):
            print(f' {tag}')
            H.run({'quadratic-IQ GLM': lambda D: H.ref_glm(tf(D)), 'within-site pairs GLM': lambda D: S1.pairs_glm(tf(D)),
                   'RF (scikit-learn)': lambda D: H.ref_rf(tf(D))}, f'batch6_linear_{tag.replace(" ", "_")}')
    if what in ('all', 'newsite'):
        print('[1] held-out sites')
        models = {'RF (scikit-learn)': H.ref_rf, 'quadratic-IQ GLM': H.ref_glm, 'within-site pairs GLM': S1.pairs_glm,
                  'CMH forest, centred leaf': S1.cmh_forest, 'CMH forest, raw leaf': lambda D: S1.cmh_forest(D, False),
                  'PCF (third branch)': lambda D: A.forest(D, 'cmh', 'third', 'conditional'),
                  'PCF (fractional)': lambda D: A.forest(D, 'cmh', 'frac', 'conditional'),
                  'PCF (fractional), raw increments': lambda D: A.forest(D, 'cmh', 'frac', 'zerosum')}
        r, _ = newsite(models, 'batch6_newsite')
        for a in list(models)[1:]:
            print(' ', paired_fold(r, a, 'RF (scikit-learn)'))
