"""Re-fit the selected configurations and save one model bundle per seed (inductive, train split only).

Each bundle (joblib) is a dict:
  name, family, feature_set, preprocess ('baseline' or the preprocess_v2 kwargs), imputer_name, hp, seed,
  columns            feature names, in order
  imputer            fitted sklearn imputer (None for zero-fill / native NaN)
  scaler             fitted StandardScaler (LogReg only, else None)
  model              fitted classifier: P(ASD) = model.predict_proba(scaler(imputed X))[:, 1]
  train_idx, val_idx the random_split(1112, seed) indices; the test indices are never scored
  val_acc, val_auc   validation scores (compared with the stage-2 grid numbers)
  versions           library versions used to fit
Usage: python -I save_models.py <abide.csv> <val_grid.csv> <models dir> [full]
  full: keep the fitted imputers unchanged (MICE bundles ~110 MB, 1.9 GB total; too big for GitHub)
  default: drop BayesianRidge.sigma_ from the MICE imputers (same predictions, a few MB per file)
"""
import json
import os
import sys

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import accuracy_score, roc_auc_score

import abide_lab as L
from run_val_grid import FEATURES

# stage 2, inductive only: provided baseline + the best configuration of each model family by mean
# validation AUROC over seeds 0-4 (imputer fit on the training rows, no all-subject site z-score)
SELECTED = [
    ('00_baseline_zero_mlp', 'F0 baseline', 'zero', 'mlp'),
    ('01_rf_F3_miceclip', 'F3 clean+ind+derived', 'miceclip', 'rf'),
    ('02_xgb_F3_mice', 'F3 clean+ind+derived', 'mice', 'xgb'),
    ('03_mlp_F3_mice', 'F3 clean+ind+derived', 'mice', 'mlp'),
    ('04_hgb_F1_mice', 'F1 clean', 'mice', 'hgb'),
    ('05_lr_F1_median', 'F1 clean', 'median', 'lr'),
]
FULL = len(sys.argv) > 4 and sys.argv[4] == 'full'  # keep the imputers exactly as fitted (large files)


def best_hp(grid, feat, imp, model):
    g = grid[(grid.feat == feat) & (grid.imp == imp) & (grid.fit_on == 'train') & (grid.model == model)]
    if model == 'mlp' and feat == 'F0 baseline':
        return '{}', g[g.hp == '{}']
    a = g.groupby('hp').val_auc.mean().sort_values(ascending=False)
    return a.index[0], g[g.hp == a.index[0]]


def slim(imputer):
    """Drop what transform() never reads: BayesianRidge's posterior covariance sigma_ (d x d per feature per
    round) is only used for return_std / sample_posterior, and makes a MICE bundle ~100 MB."""
    for step in getattr(imputer, 'imputation_sequence_', []):
        if hasattr(step.estimator, 'sigma_'):
            del step.estimator.sigma_
    return imputer


def predict_bundle(b, X):
    """P(ASD) for feature rows X (columns b['columns'], NaN allowed) with a saved bundle."""
    Xi = L.apply_imputer(b['imputer'], X, b['imputer_name'])
    return b['model'].predict_proba(Xi if b['scaler'] is None else b['scaler'].transform(Xi))[:, 1]


def main():
    csv, grid_csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
    grid = pd.concat([pd.read_csv(grid_csv), pd.read_csv(grid_csv.replace('val_grid.csv', 'val_grid_miceclip.csv'))])
    df = L.load_raw(csv)
    stage = os.path.join(out, 'stage2_inductive')
    rows = []
    for name, feat, imp, model in SELECTED:
        hp_json, ref = best_hp(grid, feat, imp, model)
        hp = json.loads(hp_json)
        if 'hidden' in hp:
            hp['hidden'] = tuple(hp['hidden'])
        kw = FEATURES[feat]
        X, y = L.preprocess_baseline(df) if kw is None else L.preprocess_v2(df, **kw)
        os.makedirs(os.path.join(stage, name), exist_ok=True)
        for seed in range(5):
            tr, va, _ = L.random_split(len(y), seed)
            Xa = np.array(X, dtype=float, copy=True)
            imputer = L.fit_imputer(Xa[tr], imp)
            Xi = L.apply_imputer(imputer, Xa, imp)
            est, sc = L.fit_estimator(model, Xi[tr], y[tr], Xi[va], y[va], seed, hp)
            p = est.predict_proba(Xi[va] if sc is None else sc.transform(Xi[va]))[:, 1]
            auc, acc = roc_auc_score(y[va], p), accuracy_score(y[va], p > 0.5)
            r = ref[ref.seed == seed].iloc[0]
            ok = abs(auc - r.val_auc) < 1e-9 and abs(acc - r.val_acc) < 1e-9
            bundle = dict(name=name, family=model, feature_set=feat, preprocess='baseline' if kw is None else kw,
                          imputer_name=imp, hp=hp, seed=seed, columns=list(X.columns), imputer=imputer, scaler=sc,
                          model=est, train_idx=tr, val_idx=va, val_acc=acc, val_auc=auc,
                          versions=dict(sklearn=sklearn.__version__, xgboost=xgboost.__version__,
                                        numpy=np.__version__, pandas=pd.__version__),
                          protocol='inductive: imputer and model fit on the training split only; '
                                   'validation used for early stopping/selection; test never scored')
            if not FULL:
                bundle['imputer'] = slim(imputer)
            f = os.path.join(stage, name, f'seed{seed}.joblib')
            joblib.dump(bundle, f, compress=3)
            p2 = predict_bundle(joblib.load(f), Xa[va])  # reload check: the saved file gives the same scores
            assert np.allclose(p, p2, atol=1e-12), (name, seed)
            rows.append(dict(name=name, family=model, feature_set=feat, imputer=imp, hp=hp_json, seed=seed,
                             val_acc=round(acc, 4), val_auc=round(auc, 4), matches_grid=ok,
                             file=os.path.relpath(f, out).replace(os.sep, '/'),
                             size_kb=round(os.path.getsize(f) / 1024)))
            print(name, seed, f'auc {auc:.4f} acc {acc:.4f}', 'OK' if ok else f'MISMATCH grid {r.val_auc:.4f}')
    idx = pd.DataFrame(rows)
    idx.to_csv(os.path.join(out, 'index.csv'), index=False)
    print(idx.groupby('name')[['val_acc', 'val_auc', 'size_kb']].agg(['mean']).round(3))
    print('all match grid:', bool(idx.matches_grid.all()))


if __name__ == '__main__':
    main()
