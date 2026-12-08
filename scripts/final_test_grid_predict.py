"""UBAI side of the final test (results/final_test/PLAN.md): predictions of the grid models for the validation and
the test rows.  No label of a test row is read here and nothing is scored on test: this script only writes
probabilities.  The scoring (validation gate first, then test once) is done by scripts/score_final_test_grid.py.

Every configuration is refit exactly as in the validation runs (scripts/run_val_improve.py `fit_with_oof`, first fit;
scripts/run_grape_leakfree.py): fit on the training rows of the seed, validation rows as the early-stopping set where
the model has one, same random seeds.  The only addition is the prediction of the test rows.

Usage (UBAI, from ~/ailab_final; ABIDE_LEAKFREE=1 for the leak-free inputs):
    python -I scripts/final_test_grid_predict.py data/abide.csv results/final_test/grid_manifest.csv <out.pkl> cpu 15
    python -I scripts/final_test_grid_predict.py data/abide.csv results/final_test/grid_manifest.csv <out.pkl> tabpfn 2
    python -I scripts/final_test_grid_predict.py data/abide.csv - <out.pkl> ftt 5        # F1 + MissForest, defaults
    python -I scripts/final_test_grid_predict.py data/abide.csv - <out.pkl> grape 1      # G2, best g3 configuration
Writes <out.pkl>: {(feat, imp, model, hp_json, seed): (p_val float32, p_test float32)}.
Code by Claude (on request).
"""
import json
import os
import pickle
import sys
import time

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

FTT = [('F1 clean', 'missforest', 'ftt', '{}')]
GRAPE_FEAT = 'G2 clean+derived'
GRAPE_HP = ('{"aux": 1.0, "dim": 128, "dropout": 0.0, "epochs": 1500, "keep": 0.5, "layers": 1, "lr": 0.001, '
            '"norm": false, "select": "cv", "wd": 0.0001}')


def task(csv, feat, imp, seed, cfgs):
    sys.path.insert(0, LIB)
    import abide_lab as L
    import run_val_improve as RV
    df = L.load_raw(csv)
    tr, va, te = L.random_split(len(df), seed)
    X, y = RV.features(L, df, feat, tr)
    Xs = RV.imputations(L, X, tr, imp, seed)
    out = {}
    for model, hp_json in cfgs:
        hp = json.loads(hp_json)
        if isinstance(hp.get('hidden'), list):  # scikit-learn MLP: layer sizes are a tuple; TabM-lite / HGNN-lite: an int
            hp['hidden'] = tuple(hp['hidden'])
        t = time.time()
        p_va, p_te = np.zeros(len(va)), np.zeros(len(te))
        for Xi in Xs:  # multiple imputation: average over the imputed copies (as fit_with_oof)
            f = L.fit_model(model, Xi[tr], y[tr], Xi[va], y[va], seed, hp)
            p_va += f(Xi[va]) / len(Xs)
            p_te += f(Xi[te]) / len(Xs)
        out[(feat, imp, model, hp_json, seed)] = (p_va.astype(np.float32), p_te.astype(np.float32))
        if model in ('tabpfn', 'ftt'):
            print(f'{feat} | {imp} | {model} {hp_json} seed {seed}: {time.time() - t:.0f} s', flush=True)
    return out


def grape(csv):
    import abide_lab as L
    import grape_inductive as G
    import leakfree as LF
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    assert LF.enabled(), 'GRAPE is tested on the leak-free inputs only'
    df = L.load_raw(csv)
    hp = json.loads(GRAPE_HP)
    out = {}
    for seed in range(5):
        tr, va, te = L.random_split(len(df), seed)
        X, y = L.preprocess_v2(LF.leakfree_df(df, tr), **G.FEATURES[GRAPE_FEAT])
        X = X[LF.leakfree_cols(X.columns)]
        cells = G.Cells(X.to_numpy(float))
        t = time.time()
        # grape_inductive.run_config_cv, same calls in the same order (the copy on UBAI has no return_model option):
        # epoch count by 5-fold CV AUROC inside the training rows, then one fit on all training rows
        epochs, every = hp.get('epochs', 600), 10
        curves = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y[tr]):
            _, P = G.fit_record(cells, y, tr[a], tr[b], seed, hp, epochs, every)
            curves.append([roc_auc_score(y[tr[b]], p) for p in P])
        cv = np.convolve(np.mean(curves, 0), np.ones(3) / 3, mode='same')
        ep = (int(np.argmax(cv[1:-1])) + 2) * every
        model, _ = G.fit_record(cells, y, tr, None, seed, hp, ep, every)
        p_va, p_te = G.predict(model, cells, tr, va), G.predict(model, cells, tr, te)
        out[(GRAPE_FEAT, 'graph', 'grape', GRAPE_HP, seed)] = (np.asarray(p_va, np.float32), np.asarray(p_te, np.float32))
        print(f'grape seed {seed}: epochs {ep}, {time.time() - t:.0f} s', flush=True)
    return out


def main():
    csv, manifest, out, which = sys.argv[1:5]
    n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    t0 = time.time()
    if which == 'grape':
        preds = grape(csv)
    else:
        if which == 'ftt':
            m = pd.DataFrame(FTT, columns=['feat', 'imp', 'model', 'hp'])
        else:
            m = pd.read_csv(manifest)
            m = m[m.model == 'tabpfn'] if which == 'tabpfn' else m[m.model != 'tabpfn']
        jobs = [(feat, imp, seed, list(zip(g.model, g.hp))) for (feat, imp), g in m.groupby(['feat', 'imp'])
                for seed in range(5)]
        jobs.sort(key=lambda j: -len(j[3]))  # long tasks first
        print(f'{which}: {len(m)} configurations, {len(jobs)} tasks, {n_jobs} workers, '
              f"leak-free={os.environ.get('ABIDE_LEAKFREE', '0')}", flush=True)
        res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, *j) for j in jobs)
        preds = {k: v for r in res for k, v in r.items()}
    with open(out, 'wb') as fh:
        pickle.dump(preds, fh)
    print(f'{which}: {len(preds)} prediction sets written to {out} in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
