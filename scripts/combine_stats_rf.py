"""Combine the statistical models and the final RF by rank averaging (validation only, no new fits).

Inputs are the saved validation probabilities of run_stats3.py (one file per input condition):
  glm     plain average of the 12 quadratic-IQ GLM variants (no selection)
  pat     missing-data pattern submodels of the quadratic GLM (no imputation)
  rf      the final-RF recipe on the same inputs
Combinations are fixed beforehand, so no validation selection is involved:
  pat + rf            0.5 / 0.5
  glm + pat + rf      1/3 each
  stats block + rf    0.5 * rank(mean of the glm and pat ranks) + 0.5 * rank(rf), i.e. statistics and trees weighted equally
A weight sweep over w = .25 / .5 / .75 for (stats block, rf) is printed as a sensitivity check only.
AUROC only depends on the ranking, so ranks (scaled to 0-1 inside each validation set) are averaged.

Usage (from final/): python -I scripts/combine_stats_rf.py data_option3/abide.csv
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, ttest_rel
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abide_lab as L  # noqa: E402

COND = {'original': 'results/stats3', 'leak-free': 'results/leakfree/stats3'}


def R(p):
    return rankdata(p) / len(p)


def main(csv):
    y = (L.load_raw(csv)['DX_GROUP'] == 1).astype(int).to_numpy()
    va = {s: L.random_split(len(y), s)[1] for s in range(5)}
    rows = []
    for cond, d in COND.items():
        P = pickle.load(open(os.path.join(d, 'stats3_preds.pkl'), 'rb'))
        get = lambda m, v, s: P[(m, v, s)]  # noqa: E731
        combos = {
            'final RF': lambda s: get('final_rf', 'same_inputs', s),
            'GLM average (12 variants)': lambda s: get('glmq_avg', 'equal', s),
            'pattern submodels': lambda s: get('pattern', 'median_fallback', s),
            'GLM avg + RF (.5/.5)': lambda s: .5 * R(get('glmq_avg', 'equal', s)) + .5 * R(get('final_rf', 'same_inputs', s)),
            'pattern + RF (.5/.5)': lambda s: .5 * R(get('pattern', 'median_fallback', s)) + .5 * R(get('final_rf', 'same_inputs', s)),
            'GLM avg + pattern + RF (1/3 each)': lambda s: (R(get('glmq_avg', 'equal', s)) + R(get('pattern', 'median_fallback', s))
                                                            + R(get('final_rf', 'same_inputs', s))) / 3,
            'stats block + RF (.5/.5)': lambda s: .5 * R(.5 * R(get('glmq_avg', 'equal', s)) + .5 * R(get('pattern', 'median_fallback', s)))
            + .5 * R(get('final_rf', 'same_inputs', s)),
        }
        for w in (.25, .75):
            combos[f'sensitivity: stats block w = {w}'] = (
                lambda s, w=w: w * R(.5 * R(get('glmq_avg', 'equal', s)) + .5 * R(get('pattern', 'median_fallback', s)))
                + (1 - w) * R(get('final_rf', 'same_inputs', s)))
        per = {k: np.array([roc_auc_score(y[va[s]], f(s)) for s in range(5)]) for k, f in combos.items()}
        rf, glmrf = per['final RF'], per['GLM avg + RF (.5/.5)']
        for k, v in per.items():
            rows.append(dict(condition=cond, combination=k, val_auc=v.mean(), sd=v.std(ddof=1),
                             d_rf=(v - rf).mean(), p_rf=ttest_rel(v, rf).pvalue if k != 'final RF' else np.nan,
                             seeds_above_rf=int((v > rf).sum()),
                             d_glmrf=(v - glmrf).mean(),
                             per_seed=' / '.join(f'{x:.3f}' for x in v)))
    out = pd.DataFrame(rows)
    os.makedirs('results/leakfree/summary', exist_ok=True)
    out.to_csv('results/leakfree/summary/combos_stats_rf.csv', index=False)
    pd.set_option('display.width', 250)
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1])
