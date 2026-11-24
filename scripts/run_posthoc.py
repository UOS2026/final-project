"""Post-hoc step on the stage-3 predictions (validation only, inductive).

For the best configuration of each model family (by mean validation AUROC over seeds 0-4):
  * acc@0.5        : the plain decision rule
  * acc@thr        : threshold chosen on the 5-fold OOF training predictions (no validation labels)
  * acc@platt      : Platt scaling fit on the OOF training predictions, then the 0.5 rule
Ensembles average the probabilities of several family winners (members chosen by validation AUROC,
so their validation numbers are slightly optimistic; the single test run decides).

Usage: python -I run_posthoc.py <abide.csv> <dir>[,<dir>...] <val_grid.csv> [out_dir]
  Reads every <tag>.csv / <tag>_preds.pkl in the given directories (stage 3, GRAPE, subsets, ...);
  writes posthoc_summary.csv / posthoc_all_configs.csv to out_dir (default: the first directory).
  "stack:" rows use a logistic-regression meta-learner fit on the OOF training predictions.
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


def _logit(q):
    q = np.clip(q, 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q))


def combine(members, preds, s, y_tr, how):
    """(val, oof) probabilities of an ensemble for seed s. 'mean' averages probabilities; 'stack' fits a
    logistic-regression meta-learner on the members' OOF training predictions (training labels only) and
    applies it to their validation predictions (its own OOF output is the in-sample fit, used only for the
    threshold)."""
    V = np.column_stack([preds[m + (s,)][0] for m in members])
    O = np.column_stack([preds[m + (s,)][1] for m in members])
    if how == 'mean':
        return V.mean(1), O.mean(1)
    if how == 'stack':
        meta = LogisticRegression(C=1.0).fit(_logit(O), y_tr)
        return meta.predict_proba(_logit(V))[:, 1], meta.predict_proba(_logit(O))[:, 1]
    raise ValueError(how)


def score(name, members, preds, y, splits, base_auc, how='mean'):
    out = []
    for s, (tr, va) in splits.items():
        pv, po = combine(members, preds, s, y[tr], how)
        t = oof_threshold(y[tr], po)
        out.append(dict(auc=roc_auc_score(y[va], pv), acc=accuracy_score(y[va], pv > 0.5),
                        acc_thr=accuracy_score(y[va], pv > t), thr=t,
                        acc_platt=accuracy_score(y[va], platt(y[tr], po, pv) > 0.5)))
    d = pd.DataFrame(out)
    up = int((d.auc.values > base_auc).sum())
    return dict(name=name, members=' + '.join('|'.join(m) for m in members), n_members=len(members),
                val_auc=d.auc.mean(), auc_sd=d.auc.std(), acc_05=d.acc.mean(), acc_sd=d.acc.std(), acc_thr=d.acc_thr.mean(),
                acc_platt=d.acc_platt.mean(), thr_mean=d.thr.mean(), seeds_auc_up=up)


def grand_balanced(a, preds, y, splits, base_auc):
    """Average of the per-family averages over every configuration (no selection; each family weighs 1)."""
    fams = {m: [tuple(r[c] for c in CFG) for _, r in g.iterrows()] for m, g in a.groupby('model')}
    out = []
    for s, (tr, va) in splits.items():
        pv = np.mean([np.mean([preds[k + (s,)][0] for k in ks], 0) for ks in fams.values()], 0)
        po = np.mean([np.mean([preds[k + (s,)][1] for k in ks], 0) for ks in fams.values()], 0)
        t = oof_threshold(y[tr], po)
        out.append(dict(auc=roc_auc_score(y[va], pv), acc=accuracy_score(y[va], pv > 0.5),
                        acc_thr=accuracy_score(y[va], pv > t), thr=t,
                        acc_platt=accuracy_score(y[va], platt(y[tr], po, pv) > 0.5)))
    d = pd.DataFrame(out)
    return dict(name='grand: family-balanced', members=f'{len(a)} configs, {len(fams)} families',
                n_members=len(a), val_auc=d.auc.mean(), auc_sd=d.auc.std(), acc_05=d.acc.mean(), acc_sd=d.acc.std(),
                acc_thr=d.acc_thr.mean(), acc_platt=d.acc_platt.mean(), thr_mean=d.thr.mean(),
                seeds_auc_up=int((d.auc.values > base_auc).sum()))


def main():
    csv, dirs, grid_csv = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
    d = sys.argv[4] if len(sys.argv) > 4 else dirs[0]  # output directory
    os.makedirs(d, exist_ok=True)
    files = sorted(f for x in dirs for f in glob.glob(os.path.join(x, '*.csv')))
    rows = pd.concat([pd.read_csv(f) for f in files
                      if not os.path.basename(f).startswith(('posthoc', 'smoke', 'grape_smoke'))])
    rows = rows[CFG + ['seed', 'val_auc', 'val_acc', 'oof_auc']]
    preds = {}
    for f in sorted(f for x in dirs for f in glob.glob(os.path.join(x, '*_preds.pkl'))):
        if not os.path.basename(f).startswith(('smoke', 'grape_smoke')):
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
        'ens: top-3 + grape': list(dict.fromkeys(order[:3] + ['grape'])) if 'grape' in fam else [],
    }
    for name, fams in combos.items():
        if len(fams) >= 2:
            res.append(score(name, [fam[x] for x in fams], preds, y, splits, base_auc))
    for name in ('ens: all families', 'ens: top-3 families', 'ens: top-5 families'):
        fams = combos[name]
        if len(fams) >= 2:
            res.append(score(name.replace('ens:', 'stack:'), [fam[x] for x in fams], preds, y, splits, base_auc,
                             how='stack'))
    # Selection without validation labels: each family's configuration and the family ranking come from the
    # mean 5-fold OOF AUROC on the training splits, so these validation numbers are not inflated by selection.
    w_oof = a.sort_values('oof_auc', ascending=False).groupby('model').head(1)
    fam_oof = {r.model: tuple(r[c] for c in CFG) for _, r in w_oof.iterrows()}
    order_oof = list(w_oof.model)
    for k in (len(order_oof), 3, 5):
        if 2 <= k <= len(order_oof):
            nm = 'all families' if k == len(order_oof) else f'top-{k} families'
            res.append(score(f'oofsel ens: {nm}', [fam_oof[x] for x in order_oof[:k]], preds, y, splits, base_auc))
    for x in order_oof[:3]:
        res.append(score(f'oofsel single: {x}', [fam_oof[x]], preds, y, splits, base_auc))
    # No selection at all: average every configuration that ran on all seeds (plain, and family-balanced).
    allcfg = [tuple(r[c] for c in CFG) for _, r in a.iterrows()]
    res.append(score('grand: every config', allcfg, preds, y, splits, base_auc))
    by_oof = a.sort_values('oof_auc', ascending=False)
    for q in (0.1, 0.25, 0.5):  # the top q of all configurations by mean OOF AUROC (training labels only)
        top = by_oof.head(max(2, int(round(q * len(a)))))
        res.append(score(f'oofsel grand: top {int(q * 100)}% configs', [tuple(r[c] for c in CFG) for _, r in top.iterrows()],
                         preds, y, splits, base_auc))
    res.append(grand_balanced(a, preds, y, splits, base_auc))
    out = pd.DataFrame(res).sort_values('val_auc', ascending=False)
    out.to_csv(os.path.join(d, 'posthoc_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(out.drop(columns='members').round(3).to_string(index=False))
    print('\nfamily winners (by validation AUROC):')
    print(winners.round(3).to_string(index=False))
    print('\nfamily winners (by OOF AUROC, no validation labels):')
    print(w_oof.round(3).to_string(index=False))
    w_oof.to_csv(os.path.join(d, 'posthoc_oof_winners.csv'), index=False)
    json.dump({'baseline_val_auc': float(base_auc.mean()), 'baseline_val_acc': float(base.val_acc.mean())},
              open(os.path.join(d, 'posthoc_baseline.json'), 'w'))


if __name__ == '__main__':
    main()
