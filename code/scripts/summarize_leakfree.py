"""Side-by-side summary of every model family on the original notebook inputs and on the leak-free inputs
(validation only). Reads the saved per-configuration CSVs and predictions; no new fits.

For each family and condition:
  n       configurations that ran on all 5 seeds
  mean    mean over configurations of the mean validation AUROC (no selection)
  avg_ens validation AUROC of the plain average of all those configurations' probabilities (no selection)
  best    the configuration with the best mean validation AUROC (selected on validation, so optimistic)
Plus the pooled grand ensemble of every configuration of every family.

Usage (from final/): python -I scripts/summarize_leakfree.py data_option3/abide.csv results/leakfree/summary
"""
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abide_lab as L  # noqa: E402

CFG = ['feat', 'imp', 'model', 'hp']
# (group label, sub-directory, file glob)
SOURCES = [
    ('stage 3 grid (2,001 configs)', 'improve', 'cpu_*.csv'),
    ('stage 3 grid (2,001 configs)', 'improve', 'gpu_tabpfn.csv'),
    ('stage 3 grid (2,001 configs)', 'subsets', 'sub_*.csv'),
    ('stage 3 grid (2,001 configs)', 'improve3c', 'cpu3c_*.csv'),
    ('kNN / mean imputers', 'improve3d', 'cpu3c_*.csv'),
    ('GRAPE / diffusion imputers', 'grape_imp', 'cpu*.csv'),
    ('GRAPE / diffusion imputers', 'diff_imp', 'cpu*.csv'),
    ('SVM / GP / kNN / LDA / TabM-lite', 'cpu9', 'cpu9_*.csv'),
    ('TabICL v2', 'icl', 'gpu_tabicl.csv'),
    ('GRAPE classifier (g3)', 'grape', 'grape_g3_*.csv'),
    ('HGNN', 'hgnn', 'hgnn_*.csv'),
    ('pytabkit', 'ptk', 'ptk_*.csv'),
]
ROOTS = {'original': ('results', {'hgnn': 'results/newmodels', 'ptk': 'results/newmodels'}),
         'leak-free': ('results/leakfree', {})}


def load(root, override, sub, pattern):
    base = override.get(sub, os.path.join(root, sub))
    if sub in ('hgnn', 'ptk') and base.endswith('newmodels'):
        pattern = f'{sub}_*.csv'
    rows, preds = [], {}
    for f in sorted(glob.glob(os.path.join(base, pattern))):
        if os.path.basename(f).startswith(('posthoc', 'smoke')):
            continue
        rows.append(pd.read_csv(f))
        pk = f[:-4] + '_preds.pkl'
        if os.path.exists(pk):
            preds.update(pickle.load(open(pk, 'rb')))
    if not rows:
        return None, {}
    return pd.concat(rows)[CFG + ['seed', 'val_auc', 'val_acc']], preds


def main(csv, out):
    os.makedirs(out, exist_ok=True)
    y = (L.load_raw(csv)['DX_GROUP'] == 1).astype(int).to_numpy()
    va = {s: L.random_split(len(y), s)[1] for s in range(5)}
    res, pooled = [], {}
    for cond, (root, override) in ROOTS.items():
        allp = {}
        for group in dict.fromkeys(g for g, _, _ in SOURCES):  # all sources of a group together
            parts = [load(root, override, sub, pattern) for g2, sub, pattern in SOURCES if g2 == group]
            parts = [p for p in parts if p[0] is not None]
            if not parts:
                continue
            d = pd.concat([p[0] for p in parts]).drop_duplicates(CFG + ['seed'])
            preds = {k: v for p in parts for k, v in p[1].items()}
            for model, g in d.groupby('model'):
                a = g.groupby(CFG).agg(auc=('val_auc', 'mean'), n=('seed', 'size')).reset_index()
                a = a[a.n == 5]
                keys = [tuple(r[c] for c in CFG) for _, r in a.iterrows()]
                ens = []
                for s in range(5):
                    P = [preds[k + (s,)][0] for k in keys if k + (s,) in preds]
                    if len(P) == len(keys) and P:
                        ens.append(roc_auc_score(y[va[s]], np.mean(P, 0)))
                        for k in keys:
                            allp.setdefault(s, {})[(group,) + k] = preds[k + (s,)][0]
                res.append(dict(condition=cond, group=group, model=model, n=len(a), mean=a.auc.mean(),
                                avg_ens=np.mean(ens) if len(ens) == 5 else np.nan, best=a.auc.max()))
        if all(s in allp for s in range(5)):
            common = set.intersection(*(set(allp[s]) for s in range(5)))
            pooled[cond] = (len(common), np.mean([roc_auc_score(y[va[s]], np.mean([allp[s][k] for k in common], 0))
                                                   for s in range(5)]))
    r = pd.DataFrame(res)
    w = r.pivot_table(index=['group', 'model'], columns='condition', values=['n', 'mean', 'avg_ens', 'best'])
    w.columns = [f'{a}_{b}' for a, b in w.columns]
    order = [c for c in ('n_original', 'n_leak-free', 'mean_original', 'mean_leak-free', 'avg_ens_original',
                         'avg_ens_leak-free', 'best_original', 'best_leak-free') if c in w.columns]
    w = w[order]
    w.to_csv(os.path.join(out, 'family_summary.csv'))
    pd.set_option('display.width', 250)
    print(w.round(3).to_string())
    for cond, (n, a) in pooled.items():
        print(f'pooled grand ensemble, {cond}: {n} configurations, val AUROC {a:.3f}')
    pd.DataFrame([dict(condition=c, n=n, val_auc=a) for c, (n, a) in pooled.items()]).to_csv(
        os.path.join(out, 'pooled_grand.csv'), index=False)


if __name__ == '__main__':
    main(*sys.argv[1:3])
