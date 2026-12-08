"""Paired comparison of the two best validation scores (leak-free inputs, validation only).

  A  team candidate (c) S + T + H: rank average, 1/4 each, of the averaged quadratic GLMs, the pattern submodels, the
     final RF and the site-hierarchical Gaussian model H (results/leakfree/stats3, results/leakfree/hiergen; 11-28)
  B  rank average of the within-site pairs GLM and the CMH forest (results/new_models/batch1_sitecond; 12-06)

Both prediction files are on this PC, in the validation-row order of the official split (checked below by
reproducing the AUROC of the note).  Subject-level bootstrap, 2000 draws, seeds 0-4 averaged.
"""
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import nm_harness as H

R = lambda p: rankdata(p) / len(p)

if __name__ == '__main__':
    Q = pickle.load(open(H.os.path.join(H.pn.ROOT, 'results', 'leakfree', 'stats3', 'stats3_preds.pkl'), 'rb'))
    P = pickle.load(open(H.os.path.join(H.pn.ROOT, 'results', 'leakfree', 'hiergen', 'hiergen_preds.pkl'), 'rb'))
    B1 = pd.read_pickle(H.os.path.join(H.OUT, 'batch1_sitecond_preds.pkl'))
    ref = pd.read_pickle(H.os.path.join(H.OUT, 'reference_preds.pkl'))
    S, Y, SITE = {}, {}, {}
    for s in range(5):
        D = H.data(s)
        Y[s], SITE[s] = D['y'][D['va']], D['site'][D['va']]
        mem = dict(glm=Q[('glmq_avg', 'equal', s)], pat=Q[('pattern', 'median_fallback', s)], rf=Q[('final_rf', 'same_inputs', s)],
                   H=P[('hier key4', s)])
        S[('A: S + T + H', s)] = sum(R(v) for v in mem.values()) / 4
        for k, v in mem.items():
            S[(f'  member of A: {k}', s)] = np.asarray(v, float)
        pg, cf = B1[('within-site pairs GLM', s)][0], B1[('CMH forest', s)][0]
        S[('B: pairs GLM + CMH forest', s)] = (R(pg) + R(cf)) / 2
        S[('  member of B: pairs GLM', s)], S[('  member of B: CMH forest', s)] = pg, cf
        S[('quadratic-IQ GLM (single model)', s)] = ref[('quadratic-IQ GLM', s)][0]
        S[('A + B (rank average of the two; for information)', s)] = (R(S[('A: S + T + H', s)]) + R(S[('B: pairs GLM + CMH forest', s)])) / 2
    names = list(dict.fromkeys(k for k, _ in S))
    rows = []
    for n in names:
        a = [H.pn.auroc(Y[s], S[(n, s)]) for s in range(5)]
        w = [H.pn.within_site_auroc(Y[s], S[(n, s)], SITE[s]) for s in range(5)]
        rows.append(dict(model=n, val_auc=np.mean(a), sd=np.std(a, ddof=1), within_site=np.mean(w), per_seed=' '.join(f'{x:.3f}' for x in a)))
    pd.set_option('display.width', 220)
    t = pd.DataFrame(rows).set_index('model')
    print(t.round(3).to_string())
    t.to_csv(H.os.path.join(H.OUT, 'top2_comparison.csv'))

    def paired(a, b, draws=2000):
        rng = np.random.RandomState(0)
        f = lambda ix: np.mean([H.pn.auroc(Y[s][ix[s]], S[(a, s)][ix[s]]) - H.pn.auroc(Y[s][ix[s]], S[(b, s)][ix[s]]) for s in range(5)])
        full = f({s: np.arange(len(Y[s])) for s in range(5)})
        d = [f({s: rng.randint(0, len(Y[s]), len(Y[s])) for s in range(5)}) for _ in range(draws)]
        per = [H.pn.auroc(Y[s], S[(a, s)]) - H.pn.auroc(Y[s], S[(b, s)]) for s in range(5)]
        return f'{a.strip()} - {b.strip()}: {full:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}], seeds up {sum(x > 0 for x in per)}/5'
    print()
    for a, b in (('A: S + T + H', 'B: pairs GLM + CMH forest'), ('A: S + T + H', 'quadratic-IQ GLM (single model)'),
                 ('B: pairs GLM + CMH forest', 'quadratic-IQ GLM (single model)'),
                 ('A + B (rank average of the two; for information)', 'A: S + T + H')):
        print(' ', paired(a, b))
    print('  rank correlation of the A and B scores on the val rows, per seed:',
          ' '.join(f"{spearmanr(S[('A: S + T + H', s)], S[('B: pairs GLM + CMH forest', s)]).correlation:.2f}" for s in range(5)))
