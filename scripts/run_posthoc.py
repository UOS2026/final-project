"""Post-hoc step on the stage-3 predictions (validation only, inductive).

For the best configuration of each model family (by mean validation AUROC over seeds 0-4):
  * acc@0.5        : the plain decision rule
  * acc@thr        : threshold chosen on the 5-fold OOF training predictions (no validation labels)
  * acc@platt      : Platt scaling fit on the OOF training predictions, then the 0.5 rule
Ensembles average the probabilities of several family winners (members chosen by validation AUROC,
so their validation numbers are slightly optimistic; the single test run decides).

Usage: python -I run_posthoc.py <abide.csv> <improve_dir> <val_grid.csv>
"""
import glob
import json
import os
import pickle
import sys

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

import abide_lab as L

CFG = ['feat', 'imp', 'model', 'hp']
GRID = np.round(np.arange(0.30, 0.701, 0.01), 2)


def oof_threshold(y, p):
    acc = np.array([accuracy_score(y, p > t) for t in GRID])
    best = np.flatnonzero(acc == acc.max())
    return GRID[best[np.argmin(np.abs(GRID[best] - 0.5))]]


def platt(y, oof, p):
    z = lambda q: np.log(np.clip(q, 1e-4, 1 - 1e-4) / (1 - np.clip(q, 1e-4, 1 - 1e-4)))
    m = LogisticRegression(C=1e4).fit(z(oof)[:, None], y)
    return m.predict_proba(z(p)[:, None])[:, 1]


def score(name, members, preds, y, splits, base_auc):
    out = []
    for s, (tr, va) in splits.items():
        pv = np.mean([preds[m + (s,)][0] for m in members], axis=0)
        po = np.mean([preds[m + (s,)][1] for m in members], axis=0)
        t = oof_threshold(y[tr], po)
        out.append(dict(auc=roc_auc_score(y[va], pv), acc=accuracy_score(y[va], pv > 0.5),
                        acc_thr=accuracy_score(y[va], pv > t), thr=t,
                        acc_platt=accuracy_score(y[va], platt(y[tr], po, pv) > 0.5)))
    d = pd.DataFrame(out)
    up = int((d.auc.values > base_auc).sum())
    return dict(name=name, members=' + '.join('|'.join(m) for m in members), n_members=len(members),
                val_auc=d.auc.mean(), auc_sd=d.auc.std(), acc_05=d.acc.mean(), acc_thr=d.acc_thr.mean(),
                acc_platt=d.acc_platt.mean(), thr_mean=d.thr.mean(), seeds_auc_up=up)


def main():
    csv, d, grid_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, '*.csv')))
                      if not os.path.basename(f).startswith(('posthoc', 'smoke'))])
    preds = {}
    for f in sorted(glob.glob(os.path.join(d, '*_preds.pkl'))):
        if not os.path.basename(f).startswith('smoke'):
            preds.update(pickle.load(open(f, 'rb')))
    df = L.load_raw(csv)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    seeds = sorted(rows.seed.unique())
    splits = {s: L.random_split(len(y), s)[:2] for s in seeds}

    g = pd.read_csv(grid_csv)
    base = g[(g.feat == 'F0 baseline') & (g.imp == 'zero') & (g.fit_on == 'train') & (g.model == 'mlp')
             & (g.hp == '{}') & g.seed.isin(seeds)].sort_values('seed')
    base_auc = base.val_auc.to_numpy()
    print(f'baseline (zero + MLP): val AUROC {base_auc.mean():.3f}  acc {base.val_acc.mean():.3f}')

    a = rows.groupby(CFG).agg(val_auc=('val_auc', 'mean'), val_acc=('val_acc', 'mean'),
                              oof_auc=('oof_auc', 'mean'), n=('seed', 'size')).reset_index()
    a = a[a.n == len(seeds)].sort_values('val_auc', ascending=False)
    a.to_csv(os.path.join(d, 'posthoc_all_configs.csv'), index=False)
    winners = a.groupby('model').head(1)
    res = []
    for _, r in winners.iterrows():
        m = tuple(r[c] for c in CFG)
        res.append(score(f'single: {r.model}', [m], preds, y, splits, base_auc))
    fam = {r.model: tuple(r[c] for c in CFG) for _, r in winners.iterrows()}
    order = list(winners.model)  # families sorted by validation AUROC
    combos = {
        'ens: all families': order,
        'ens: top-3 families': order[:3],
        'ens: top-5 families': order[:5],
        'ens: rf + xgb + mlp': [x for x in ('rf', 'xgb', 'mlp') if x in fam],
        'ens: trees (rf, et, xgb, lgbm, cat)': [x for x in ('rf', 'et', 'xgb', 'lgbm', 'cat') if x in fam],
        'ens: top-3 + tabpfn': list(dict.fromkeys(order[:3] + ['tabpfn'])) if 'tabpfn' in fam else [],
    }
    for name, fams in combos.items():
        if len(fams) >= 2:
            res.append(score(name, [fam[x] for x in fams], preds, y, splits, base_auc))
    out = pd.DataFrame(res).sort_values('val_auc', ascending=False)
    out.to_csv(os.path.join(d, 'posthoc_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(out.drop(columns='members').round(3).to_string(index=False))
    print('\nfamily winners:')
    print(winners.round(3).to_string(index=False))
    json.dump({'baseline_val_auc': float(base_auc.mean()), 'baseline_val_acc': float(base.val_acc.mean())},
              open(os.path.join(d, 'posthoc_baseline.json'), 'w'))


if __name__ == '__main__':
    main()
