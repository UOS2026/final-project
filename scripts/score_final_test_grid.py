"""Scores the grid models of the final test (results/final_test/PLAN.md: L11a-d, L13, O13) from the predictions
written on UBAI by scripts/final_test_grid_predict.py (results/final_test/ubai/*.pkl).

Same rules as scripts/run_final_test.py, whose Book class does the scoring: validation gate first (5-seed mean
validation AUROC within .005 of the repository value), then the test labels are read, once per model.
Before the gate it also reports how closely the refit validation predictions match the stored ones.

Usage (from final/):
    python -I scripts/score_final_test_grid.py data_option3/abide.csv results/final_test --val-only
    python -I scripts/score_final_test_grid.py data_option3/abide.csv results/final_test
A model whose prediction file is missing is skipped and reported.  Code by Claude (on request).
"""
import argparse
import glob
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_final_test as R  # noqa: E402

CFG = ['feat', 'imp', 'model', 'hp']
S3 = [('improve', 'cpu_*.csv'), ('improve', 'gpu_tabpfn.csv'), ('subsets', 'sub_*.csv'), ('improve3c', 'cpu3c_*.csv')]
GRAND = {  # name -> (input setting, repository validation AUROC per seed, accuracy rule), stored results root, files
    'L13 stage-3 grand ensemble (2,109 configs)':
        ((R.LF, [.6352, .6219, .6557, .6450, .6427], 'prob'), 'results/leakfree', ('leakfree_cpu.pkl', 'leakfree_tabpfn.pkl')),
    'O13 stage-3 grand ensemble (2,109 configs)':
        ((R.ORIG, [.6872, .6707, .7045, .6844, .6772], 'prob'), 'results', ('original_cpu.pkl', 'original_tabpfn.pkl')),
}
SINGLE = {  # name -> (expected, prediction files, stored validation predictions, key without the seed)
    'L11a MLP (scikit-learn), chosen on validation':
        ((R.LF, [.6638, .5874, .6094, .5629, .6050], 'prob'), ('leakfree_cpu.pkl',),
         'results/leakfree/improve/cpu_missforest_preds.pkl',
         ('F1 clean', 'missforest', 'mlp', '{"hidden": [128], "alpha": 0.1}')),
    'L11b FT-Transformer (pytabkit), chosen on validation':
        ((R.LF, [.6175, .6568, .6944, .6536, .6182], 'prob'), ('leakfree_ftt.pkl',),
         'results/leakfree/ptk/ptk_missforest_preds.pkl', ('F1 clean', 'missforest', 'ftt', '{}')),
    'L11c TabPFN v2, chosen on validation':
        ((R.LF, [.6659, .6109, .6265, .6690, .6427], 'prob'), ('leakfree_tabpfn.pkl',),
         'results/leakfree/improve/gpu_tabpfn_preds.pkl', ('F3 clean+ind+derived', 'missforest', 'tabpfn', '{"n": 32}')),
    'L11d GRAPE (g3), chosen on validation':
        ((R.LF, [.6598, .6034, .5900, .6516, .6289], 'prob'), ('leakfree_grape.pkl',), None,
         ('G2 clean+derived', 'graph', 'grape',
          '{"aux": 1.0, "dim": 128, "dropout": 0.0, "epochs": 1500, "keep": 0.5, "layers": 1, "lr": 0.001, '
          '"norm": false, "select": "cv", "wd": 0.0001}')),
}


def load_pkls(d, files):
    out = {}
    for f in files:
        p = os.path.join(d, f)
        if not os.path.exists(p):
            return None, f
        out.update(pickle.load(open(p, 'rb')))
    return out, None


def stored_val(root):
    preds = {}
    for sub, pat in S3:
        for f in sorted(glob.glob(os.path.join(R.ROOT, root, sub, pat))):
            pk = f[:-4] + '_preds.pkl'
            if os.path.exists(pk):
                preds.update(pickle.load(open(pk, 'rb')))
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('out')
    ap.add_argument('--val-only', action='store_true')
    a = ap.parse_args()
    print(f'score grid models | val_only={a.val_only} | {time.strftime("%Y-%m-%d %H:%M:%S")}', flush=True)
    _, y = R.load(a.csv)
    B = R.Book(a.out, y, a.val_only)
    ub = os.path.join(a.out, 'ubai')
    man = pd.read_csv(os.path.join(a.out, 'grid_manifest.csv'))
    keys = [tuple(r) for r in man[CFG].to_numpy()]
    missing, rep = [], []

    for name, (exp, root, files) in GRAND.items():
        P, miss = load_pkls(ub, files)
        if P is None:
            missing.append(f'{name}: {miss} not found')
            continue
        lack = [k + (s,) for k in keys for s in R.SEEDS if k + (s,) not in P]
        if lack:
            missing.append(f'{name}: {len(lack)} of {len(keys) * 5} prediction sets missing')
            continue
        old = stored_val(root)
        d = np.array([np.abs(P[k + (s,)][0] - old[k + (s,)][0]).max() for k in keys for s in R.SEEDS])
        fam = np.array([k[2] for k in keys for _ in R.SEEDS])
        for m in np.unique(fam):
            rep.append(dict(model=name, family=m, n=int((fam == m).sum()), exact=int((d[fam == m] < 1e-6).sum()),
                            within_1e3=int((d[fam == m] < 1e-3).sum()), max_abs_diff=float(d[fam == m].max())))
        print(f'{name}: refit validation predictions vs stored ones: {int((d < 1e-6).sum())} of {len(d)} identical, '
              f'{int((d < 1e-3).sum())} within .001, largest difference {d.max():.4f}', flush=True)
        ens = {s: np.r_[np.mean([P[k + (s,)][0] for k in keys], 0), np.mean([P[k + (s,)][1] for k in keys], 0)]
               for s in R.SEEDS}
        B.score(name, ens, exp)

    for name, (exp, files, old_file, key) in SINGLE.items():
        P, miss = load_pkls(ub, files)
        if P is None or any(key + (s,) not in P for s in R.SEEDS):
            missing.append(f'{name}: {miss or "prediction sets"} not found')
            continue
        if old_file and os.path.exists(os.path.join(R.ROOT, old_file)):
            old = pickle.load(open(os.path.join(R.ROOT, old_file), 'rb'))
            d = max(np.abs(P[key + (s,)][0] - old[key + (s,)][0]).max() for s in R.SEEDS)
            rep.append(dict(model=name, family=key[2], n=5, exact=int(d < 1e-6), within_1e3=int(d < 1e-3), max_abs_diff=float(d)))
            print(f'{name}: largest difference to the stored validation predictions {d:.4f}', flush=True)
        B.score(name, {s: np.r_[P[key + (s,)][0], P[key + (s,)][1]] for s in R.SEEDS}, exp)

    if rep:
        pd.DataFrame(rep).to_csv(os.path.join(a.out, 'grid_repro_check.csv'), index=False)
    for m in missing:
        print('[not scored]', m)
    if not a.val_only and os.path.exists(B.res):
        R.summarize(a.out)


if __name__ == '__main__':
    main()
