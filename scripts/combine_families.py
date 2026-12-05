"""Does adding more models to the rank average help? (validation only, no new fits)

Each family contributes ONE prediction: the plain average of all its configurations (no selection). The
statistical models contribute the GLM average and the pattern submodels (run_stats3.py), and the final-RF recipe
contributes its own prediction. Families are then rank-averaged with equal weights. The sets are fixed beforehand:
  S   statistics: GLM average + pattern submodels
  T   final RF
  B   boosters: CatBoost, LightGBM, XGBoost (stage-3 grid family averages)
  O   other strong-ish families: TabPFN v2, TabICL v2, RandomForest grid, ExtraTrees grid
  W   weak families: MLP, logistic regression, GRAPE, SVM / GP / kNN / LDA / TabM-lite, pytabkit models, HGNN
Combinations: S+T (reference), S+T+B, B, T+B, S+T+B+O, all families (S+T+B+O+W), all minus S.
Also the plain average over configurations (the grand ensemble) for comparison.

Usage (from final/): python -I scripts/combine_families.py data_option3/abide.csv
"""
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, ttest_rel
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abide_lab as L  # noqa: E402

CFG = ['feat', 'imp', 'model', 'hp']
GRID = ('improve', 'subsets', 'improve3c')
EXTRA = {'tabicl': ('icl', 'gpu_tabicl'), 'grape': ('grape', 'grape_g3_'), 'cpu9': ('cpu9', 'cpu9_'),
         'hgnn': ('hgnn', 'hgnn_'), 'ptk': ('ptk', 'ptk_')}


def family_preds(dirs, prefix=None):
    rows, preds = [], {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, '*.csv')):
            b = os.path.basename(f)
            if b.startswith(('posthoc', 'smoke')) or (prefix and not b.startswith(prefix)):
                continue
            rows.append(pd.read_csv(f))
            if os.path.exists(f[:-4] + '_preds.pkl'):
                preds.update(pickle.load(open(f[:-4] + '_preds.pkl', 'rb')))
    if not rows:
        return {}
    r = pd.concat(rows).drop_duplicates(CFG + ['seed'])
    out = {}
    for model, g in r.groupby('model'):
        n = g.groupby(CFG).seed.nunique()
        keys = [k for k, c in n.items() if c == 5 and all(k + (s,) in preds for s in range(5))]
        if keys:
            out[model] = {s: np.mean([preds[k + (s,)][0] for k in keys], 0) for s in range(5)}
    return out


def R(p):
    return rankdata(p) / len(p)


def main(csv):
    y = (L.load_raw(csv)['DX_GROUP'] == 1).astype(int).to_numpy()
    va = {s: L.random_split(len(y), s)[1] for s in range(5)}
    rows = []
    for cond, root, nm in (('original', 'results', 'results/newmodels'), ('leak-free', 'results/leakfree', None)):
        fam = family_preds([os.path.join(root, d) for d in GRID])
        for name, (sub, pre) in EXTRA.items():
            base = nm if (nm and name in ('hgnn', 'ptk')) else os.path.join(root, sub)
            for m, p in family_preds([base], pre).items():
                fam[m if name != 'cpu9' else f'cpu9_{m}'] = p
        st = pickle.load(open(os.path.join(root, 'stats3', 'stats3_preds.pkl'), 'rb'))
        fam['glm_avg'] = {s: st[('glmq_avg', 'equal', s)] for s in range(5)}
        fam['pattern'] = {s: st[('pattern', 'median_fallback', s)] for s in range(5)}
        fam['final_rf'] = {s: st[('final_rf', 'same_inputs', s)] for s in range(5)}
        S, T, B = ['glm_avg', 'pattern'], ['final_rf'], ['cat', 'lgbm', 'xgb']
        O = ['tabpfn', 'tabicl', 'rf', 'et']
        W = sorted(set(fam) - set(S + T + B + O))
        sets = {'S + T (statistics + final RF)': S + T, 'B (boosters only)': B, 'T + B': T + B,
                'S + T + B': S + T + B, 'S + T + B + O': S + T + B + O, 'all families': S + T + B + O + W,
                'all families minus statistics': T + B + O + W}
        per = {}
        for k, members in sets.items():
            mem = [m for m in members if m in fam]
            per[k] = (np.array([roc_auc_score(y[va[s]], np.mean([R(fam[m][s]) for m in mem], 0)) for s in range(5)]),
                      len(mem))
        rf = np.array([roc_auc_score(y[va[s]], fam['final_rf'][s]) for s in range(5)])
        ref = per['S + T (statistics + final RF)'][0]
        for k, (v, n) in per.items():
            rows.append(dict(condition=cond, combination=k, n_members=n, val_auc=v.mean(), sd=v.std(ddof=1),
                             d_rf=(v - rf).mean(), p_rf=ttest_rel(v, rf).pvalue, d_ST=(v - ref).mean(),
                             p_ST=ttest_rel(v, ref).pvalue if k != 'S + T (statistics + final RF)' else np.nan,
                             per_seed=' / '.join(f'{x:.3f}' for x in v)))
        print(cond, 'weak families:', W)
    out = pd.DataFrame(rows)
    out.to_csv('results/leakfree/summary/combos_families.csv', index=False)
    pd.set_option('display.width', 250)
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1])
