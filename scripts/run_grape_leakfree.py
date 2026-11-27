"""Inductive GRAPE (stage 4) on the leak-free inputs (scripts/leakfree.py); validation only.

Same as `grape_inductive.py <csv> <out> <task> <n_parts> <grid>`, but each seed's table first goes through the
leak-free rule (fit on that seed's training rows) and loses the IQ test-type columns. Test indices are never used.

Usage (UBAI): python -I scripts/run_grape_leakfree.py data/abide.csv results/leakfree/grape <task> <n_parts> g3
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402

import abide_lab as L  # noqa: E402
import grape_inductive as G  # noqa: E402
import leakfree as LF  # noqa: E402


def run(csv, out, feat, hps, seeds, tag):
    df = L.load_raw(csv)
    rows, preds = [], {}
    for seed in seeds:
        tr, va, _ = L.random_split(len(df), seed)
        kw = dict(G.FEATURES[feat])
        if kw.get('site_norm'):
            kw['site_rows'] = tr
        X, y = L.preprocess_v2(LF.leakfree_df(df, tr), **kw)
        X = X[LF.leakfree_cols(X.columns)]
        cells = G.Cells(X.to_numpy(float))
        for hp in hps:
            t = time.time()
            fn = G.run_config_cv if hp.get('select') == 'cv' else G.run_config
            p_va, oof, ep = fn(cells, y, tr, va, seed, hp)
            hj = json.dumps(hp, sort_keys=True)
            rows.append(dict(feat=feat, imp='graph', model='grape', hp=hj, seed=seed, n_feat=X.shape[1],
                             val_acc=accuracy_score(y[va], p_va > 0.5), val_auc=roc_auc_score(y[va], p_va),
                             oof_auc=roc_auc_score(y[tr], oof), best_epoch=ep, sec=time.time() - t))
            preds[(feat, 'graph', 'grape', hj, seed)] = (p_va.astype(np.float32), oof.astype(np.float32))
            print(f"seed {seed} {hj} val_auc {rows[-1]['val_auc']:.3f} ep {ep}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, f'{tag}.csv'), index=False)
        with open(os.path.join(out, f'{tag}_preds.pkl'), 'wb') as fh:
            pickle.dump(preds, fh)
    return rows


def main():
    csv, out, task, n_parts = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    grid = sys.argv[5] if len(sys.argv) > 5 else 'g3'
    os.makedirs(out, exist_ok=True)
    feats = list(G.FEATURES)
    feat, part = feats[task // n_parts], task % n_parts
    hps = G.configs(grid)[part::n_parts]
    rows = run(csv, out, feat, hps, range(5), f'grape_{grid}_{feat.split()[0]}_p{part}')
    d = pd.DataFrame(rows).groupby('hp')[['val_auc', 'val_acc', 'oof_auc']].mean()
    print(d.sort_values('val_auc', ascending=False).round(3).to_string())


if __name__ == '__main__':
    main()
