"""Scores the added comparison baselines of the final test (results/final_test/PLAN.md section 9): one configuration
per model family of other people's methods, chosen on validation in the leak-free rerun (results/leakfree_rerun_note.md,
family_summary.csv column best_leak-free), leak-free inputs, each scored on the test rows once.

Group A (C1-C6: logistic regression, random forest, ExtraTrees, XGBoost, LightGBM, CatBoost) is read from the
predictions the test run already wrote on UBAI for the stage-3 grid (results/final_test/ubai/leakfree_cpu.pkl).
Group B (C7-C18) is read from results/final_test/ubai/leakfree_baselines_{cpu,gpu}.pkl, written on UBAI by
scripts/final_test_grid_predict.py with results/final_test/baseline_manifest*.csv (predictions only, no test label).

Same rules as scripts/run_final_test.py, whose Book class does the scoring: validation gate first (5-seed mean
validation AUROC within .005 of the repository value), then the test labels are read, once per model; a model that
is already in final_test_results.csv is not scored again.  The configuration of every family is frozen below (it was
selected from the stored validation results before this script was written; the script re-derives it from those files
and stops if it differs).

Usage (from final/):
    python -I scripts/score_final_test_baselines.py data_option3/abide.csv results/final_test --val-only
    python -I scripts/score_final_test_baselines.py data_option3/abide.csv results/final_test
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
F1, F3 = 'F1 clean', 'F3 clean+ind+derived'
A, B_CPU, B_GPU = 'leakfree_cpu.pkl', 'leakfree_baselines_cpu.pkl', 'leakfree_baselines_gpu.pkl'
# name -> (configuration, repository validation AUROC per seed, stored validation results (csv glob under
#          results/leakfree) the configuration was selected from, UBAI prediction file)
BASELINES = {
    'C1 logistic regression, chosen on validation':
        ((F3, 'missforest', 'lr', '{"C": 0.003}'), [.6504, .6193, .6100, .6203, .6202], 'stage3', A),
    'C2 random forest (scikit-learn), chosen on validation':
        ((F3, 'missforest', 'rf', '{"n": 1000, "leaf": 8, "mf": "sqrt"}'), [.6309, .6131, .6505, .6609, .6839], 'stage3', A),
    'C3 ExtraTrees, chosen on validation':
        ((F3, 'missforest', 'et', '{"n": 1000, "leaf": 5, "mf": "sqrt"}'), [.6417, .5692, .6522, .6318, .6526], 'stage3', A),
    'C4 XGBoost, chosen on validation':
        ((F3, 'missforest', 'xgb', '{"depth": 1, "mcw": 5, "col": 0.3}'), [.6130, .6861, .6208, .6730, .6988], 'stage3', A),
    'C5 LightGBM, chosen on validation':
        ((F3, 'mice', 'lgbm', '{"leaves": 2, "mcs": 10}'), [.6251, .7004, .6787, .6409, .6571], 'stage3', A),
    'C6 CatBoost, chosen on validation':
        ((F3, 'missforest', 'cat', '{"depth": 3}'), [.6232, .6432, .6328, .6811, .6899], 'stage3', A),
    'C7 SVM (RBF), chosen on validation':
        ((F3, 'missforest', 'svm', '{"C": 1.0}'), [.6769, .5634, .6321, .6083, .6331], 'cpu9/cpu9_*.csv', B_CPU),
    'C8 kNN, chosen on validation':
        ((F3, 'missforest', 'knn', '{"k": 31}'), [.6324, .5660, .6283, .6271, .6292], 'cpu9/cpu9_*.csv', B_CPU),
    'C9 Gaussian process classifier, chosen on validation':
        ((F3, 'missforest', 'gpc', '{}'), [.6584, .5752, .6202, .5702, .6362], 'cpu9/cpu9_*.csv', B_CPU),
    'C10 LDA, chosen on validation':
        ((F3, 'missforest', 'lda', '{}'), [.6831, .5942, .5769, .6133, .5586], 'cpu9/cpu9_*.csv', B_CPU),
    'C11 TabM-style MLP ensemble (own lite implementation), chosen on validation':
        ((F3, 'missforest', 'tabm', '{"hidden": 256, "dropout": 0.1}'), [.6363, .6167, .6217, .6378, .6401],
         'cpu9/cpu9_*.csv', B_CPU),
    'C12 TabM (pytabkit TabM_D), chosen on validation':
        ((F3, 'missforest', 'tabm_d', '{}'), [.6495, .6429, .6636, .6530, .6547], 'ptk/ptk_*.csv', B_CPU),
    'C13 MLP-PLR (pytabkit), chosen on validation':
        ((F3, 'missforest', 'mlpplr', '{}'), [.6232, .6656, .6667, .6591, .6536], 'ptk/ptk_*.csv', B_CPU),
    'C14 RealMLP (pytabkit), chosen on validation':
        ((F1, 'missforest', 'realmlp', '{}'), [.6250, .5651, .6306, .6604, .6078], 'ptk/ptk_*.csv', B_CPU),
    'C15 RealTabR (pytabkit), chosen on validation':
        ((F1, 'missforest', 'realtabr', '{}'), [.6110, .6360, .6632, .6025, .6474], 'ptk/ptk_*.csv', B_CPU),
    'C16 xRFM (pytabkit), chosen on validation':
        ((F1, 'miceclip', 'xrfm', '{}'), [.6361, .5263, .6432, .6560, .5925], 'ptk/ptk_*.csv', B_CPU),
    'C17 TabICL v2, chosen on validation':
        ((F3, 'missforest', 'tabicl', '{"n": 32}'), [.6542, .6201, .6452, .6666, .6181], 'icl/gpu_tabicl.csv', B_GPU),
    'C18 HGNN, inductive (own lite implementation), chosen on validation':
        ((F1, 'missforest', 'hgnn', '{"edges": "knn", "k": 10, "hidden": 32}'), [.6386, .5708, .6249, .6211, .6158],
         'hgnn/hgnn_*.csv', B_CPU),
}
STAGE3 = ['improve/cpu_*.csv', 'improve/gpu_tabpfn.csv', 'subsets/sub_*.csv', 'improve3c/cpu3c_*.csv']


def stored(pats, manifest_keys=None):
    """Stored leak-free validation results (validation AUROC per configuration and seed) and validation predictions."""
    fs = [f for p in pats for f in sorted(glob.glob(os.path.join(R.ROOT, 'results', 'leakfree', *p.split('/'))))]
    r = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates(CFG + ['seed'])
    if manifest_keys is not None:
        r = r[[tuple(k) in manifest_keys for k in r[CFG].to_numpy()]]
    preds = {}
    for f in fs:
        pk = f[:-4] + '_preds.pkl'
        if os.path.exists(pk):
            preds.update(pickle.load(open(pk, 'rb')))
    t = r.pivot_table(index=CFG, columns='seed', values='val_auc')
    return t.assign(mean=t[list(R.SEEDS)].mean(axis=1)), preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('out')
    ap.add_argument('--val-only', action='store_true')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print(f'score comparison baselines | val_only={a.val_only} | {time.strftime("%Y-%m-%d %H:%M:%S")}', flush=True)
    _, y = R.load(a.csv)
    B = R.Book(a.out, y, a.val_only)
    ub = os.path.join(a.out, 'ubai')
    man = set(map(tuple, pd.read_csv(os.path.join(a.out, 'grid_manifest.csv'))[CFG].to_numpy()))
    cache, files, missing, rep = {}, {}, [], []
    for name, (key, exp, src, pfile) in BASELINES.items():
        if src not in cache:
            cache[src] = stored(STAGE3, man) if src == 'stage3' else stored([src])
        tab, old = cache[src]
        fam = tab[tab.index.get_level_values('model') == key[2]].sort_values('mean', ascending=False)
        # the frozen configuration must be the family's best stored validation mean, and the frozen values the stored ones
        assert tuple(fam.index[0]) == key, f'{name}: stored validation results select {fam.index[0]}, not {key}'
        assert np.allclose(fam.iloc[0][list(R.SEEDS)].to_numpy(float), exp, atol=6e-5), f'{name}: stored values differ'
        if pfile not in files:
            p = os.path.join(ub, pfile)
            files[pfile] = pickle.load(open(p, 'rb')) if os.path.exists(p) else None
        P = files[pfile]
        if P is None or any(key + (s,) not in P for s in R.SEEDS):
            missing.append(f'{name}: predictions not found in {pfile}')
            continue
        if all(key + (s,) in old for s in R.SEEDS):
            d = max(np.abs(P[key + (s,)][0] - old[key + (s,)][0]).max() for s in R.SEEDS)
            rep.append(dict(model=name, family=key[2], n_in_family=len(fam), max_abs_diff_to_stored_val_pred=float(d)))
            print(f'{name}: {len(fam)} configurations in the family; largest difference of the refit validation '
                  f'predictions to the stored ones {d:.4f}', flush=True)
        B.score(name, {s: np.r_[P[key + (s,)][0], P[key + (s,)][1]] for s in R.SEEDS}, (R.LF, exp, 'prob'))
    if rep:
        pd.DataFrame(rep).to_csv(os.path.join(a.out, 'baselines_repro_check.csv'), index=False)
    for m in missing:
        print('[not scored]', m)
    if not a.val_only and os.path.exists(B.res):
        R.summarize(a.out)


if __name__ == '__main__':
    main()
