"""Selection without validation labels: Caruana ensemble selection on the OOF training predictions (validation only).

For each seed, greedy forward selection *with replacement* (Caruana et al., ICML 2004; as in AutoGluon) picks
configurations that maximise the OOF AUROC of the averaged ensemble on the training split; bagging repeats it
on random halves of the candidate pool and averages the resulting weights. Validation labels are used only to
score the final weights. Also: logit averaging of every configuration (no selection).

Usage: python -I posthoc_caruana.py <abide.csv> <dir>[,<dir>...] <out_csv>
"""
import glob
import os
import pickle
import sys

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)

import numpy as np
import pandas as pd
from scipy.stats import rankdata, ttest_rel
from sklearn.metrics import accuracy_score, roc_auc_score

import abide_lab as L

BASE = np.array([.667, .644, .633, .654, .593])  # baseline val AUROC per seed


def auc_rows(P, y):
    """AUROC of every row of P (n_models x n) against y, vectorised via ranks."""
    r = rankdata(P, axis=1)  # vectorised; average ranks for ties
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def caruana(O, y, steps=50, bags=20, frac=0.5, seed=0):
    rng = np.random.default_rng(seed)
    w = np.zeros(len(O))
    for _ in range(bags):
        cand = rng.choice(len(O), int(frac * len(O)), replace=False)
        C = O[cand]
        cur, cnt = np.zeros(O.shape[1]), np.zeros(len(cand))
        for k in range(steps):
            a = auc_rows((cur[None] * k + C) / (k + 1), y)
            j = int(np.argmax(a))
            cur = (cur * k + C[j]) / (k + 1)
            cnt[j] += 1
        w[cand] += cnt / cnt.sum()
    return w / w.sum()


def main():
    csv, dirs, out = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
    df = L.load_raw(csv)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    preds = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, '*_preds.pkl'))):
            preds.update(pickle.load(open(f, 'rb')))
    preds = {k: v for k, v in preds.items() if len(k) == 5 and np.isfinite(v[1]).all()}
    rows = []
    for s in range(5):
        tr, va, _ = L.random_split(len(y), s)
        ks = [k for k in preds if k[4] == s]
        V = np.array([preds[k][0] for k in ks], dtype=float)
        O = np.array([preds[k][1] for k in ks], dtype=float)
        lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
        res = {'grand mean': V.mean(0), 'grand logit-mean': 1 / (1 + np.exp(-lg(V).mean(0)))}
        for steps, bags in ((25, 10), (50, 10), (100, 20)):
            w = caruana(O, y[tr], steps, bags, seed=s)
            res[f'caruana s{steps} b{bags}'] = w @ V
            if steps == 50:
                print(f'seed {s}: configs {len(ks)}, caruana picks {int((w > 0).sum())} distinct, OOF AUROC '
                      f'{roc_auc_score(y[tr], w @ O):.3f} vs grand {roc_auc_score(y[tr], O.mean(0)):.3f}', flush=True)
        for name, pv in res.items():
            rows.append(dict(name=name, seed=s, val_auc=roc_auc_score(y[va], pv), val_acc=accuracy_score(y[va], pv > 0.5)))
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    g = d.pivot(index='seed', columns='name', values='val_auc')
    for c in g.columns:
        p = ttest_rel(g[c], g['grand mean']).pvalue if c != 'grand mean' else np.nan
        print(f'{c:22s} val AUROC {g[c].mean():.3f} ± {g[c].std():.3f}  acc {d[d.name == c].val_acc.mean():.3f}  '
              f'up {(g[c].to_numpy() > BASE).sum()}/5  vs grand p={p:.3f}')


if __name__ == '__main__':
    main()
