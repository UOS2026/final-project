"""Save the final random forest (best RF of results/rf_focus by mean validation AUROC), one file per seed.

Model: F3 features + IQ-deviation features, MissForest imputation, RandomForest(1000 trees, min_samples_leaf 5,
max_features sqrt, max_samples .5, criterion entropy). Imputer, IQ-deviation statistics and forest are fit on the
training split of each seed only. Validation is only scored; the test split is never scored here.

Usage (from final/): python -I scripts/save_final_rf.py data_option3/abide.csv models
Writes models/final_rf/seed{0..4}.joblib and models/final_rf/index.csv, and checks that
  1. every seed reproduces the validation AUROC / accuracy of results/rf_focus/rf_focus_val.csv, and
  2. the reloaded file gives the same predictions.

Load and predict:
    import sys, joblib
    sys.path.insert(0, 'scripts')
    import abide_lab as L, save_final_rf as F
    b = joblib.load('models/final_rf/seed0.joblib')
    p_asd = F.predict_bundle(b, L.load_raw('data_option3/abide.csv'))   # P(ASD) for all 1112 rows
    # score only b['val_idx'] now; the test rows only once, at the final report
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abide_lab as L  # noqa: E402
from run_rf_focus import FEAT, apply_iqdev, iqdev_stats  # noqa: E402
from run_val_grid import FEATURES  # noqa: E402

NAME = 'rf_final_F3iqdev_missforest'
IMP = 'missforest'
HP = dict(leaf=5, mf='sqrt', ms=0.5, cw=None, crit='entropy')


def features(df):
    """F3 feature table (NaN for missing values) in the saved column order."""
    X, _ = L.preprocess_v2(df, **FEATURES[FEAT])
    return X


def predict_bundle(b, df_or_X, rows=None):
    """P(ASD) with a saved bundle. df_or_X: the raw table (L.load_raw) or the F3 feature DataFrame."""
    X = features(df_or_X) if 'DX_GROUP' in df_or_X.columns else df_or_X
    Xa = X[b['columns']].to_numpy(float)
    if rows is not None:
        Xa = Xa[rows]
    Xi = L.apply_imputer(b['imputer'], Xa, b['imputer_name'])
    Z, _ = apply_iqdev(Xi, b['columns'], b['iqdev'])
    return b['model'].predict_proba(Z)[:, 1]


def main(csv, out):
    df = L.load_raw(csv)
    X, y = L.preprocess_v2(df, **FEATURES[FEAT])
    cols = list(X.columns)
    Xa = X.to_numpy(float)
    hp_json = json.dumps(HP)
    ref = pd.read_csv('results/rf_focus/rf_focus_val.csv')
    ref = ref[(ref.feat == f'{FEAT}|iqdev') & (ref.imp == IMP) & (ref.hp == hp_json)].set_index('seed')
    d = os.path.join(out, 'final_rf')
    os.makedirs(d, exist_ok=True)
    rows = []
    for seed in range(5):
        tr, va, _ = L.random_split(len(y), seed)
        imputer = L.fit_imputer(Xa[tr], IMP)
        Xi = L.apply_imputer(imputer, Xa, IMP)
        st = iqdev_stats(Xi, cols, tr, y)
        Z, zcols = apply_iqdev(Xi, cols, st)
        rf = RandomForestClassifier(n_estimators=1000, min_samples_leaf=HP['leaf'], max_features=HP['mf'],
                                    max_samples=HP['ms'], class_weight=HP['cw'], criterion=HP['crit'],
                                    random_state=seed, n_jobs=-1).fit(Z[tr], y[tr])
        rf.n_jobs = 1
        p = rf.predict_proba(Z[va])[:, 1]
        auc, acc = roc_auc_score(y[va], p), accuracy_score(y[va], (p >= .5).astype(int))
        ok = abs(auc - ref.loc[seed, 'val_auc']) < 1e-12 and abs(acc - ref.loc[seed, 'val_acc']) < 1e-12
        bundle = dict(name=NAME, family='rf', feature_set=FEAT, preprocess=FEATURES[FEAT], imputer_name=IMP,
                      hp=HP, seed=seed, columns=cols, model_columns=zcols, iqdev=st, imputer=imputer,
                      model=rf, train_idx=tr, val_idx=va, val_acc=acc, val_auc=auc,
                      versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__),
                      protocol='inductive: imputer, IQ-deviation statistics and forest fit on the training split '
                               'only; selected by mean validation AUROC (results/rf_focus); test never scored')
        f = os.path.join(d, f'seed{seed}.joblib')
        joblib.dump(bundle, f, compress=3)
        p2 = predict_bundle(joblib.load(f), df)[va]
        assert np.allclose(p, p2, atol=1e-12), seed
        rows.append(dict(name=NAME, family='rf', feature_set=f'{FEAT}|iqdev', imputer=IMP, hp=hp_json, seed=seed,
                         val_acc=round(acc, 4), val_auc=round(auc, 4), matches_sweep=ok,
                         file=f'final_rf/seed{seed}.joblib', size_kb=round(os.path.getsize(f) / 1024)))
        print(seed, f'auc {auc:.4f} acc {acc:.4f}', 'OK' if ok else 'MISMATCH', f'{rows[-1]["size_kb"]} KB', flush=True)
    idx = pd.DataFrame(rows)
    idx.to_csv(os.path.join(d, 'index.csv'), index=False)
    print(f'mean val AUROC {idx.val_auc.mean():.3f} ± {idx.val_auc.std():.3f}, acc {idx.val_acc.mean():.3f}; '
          f'all match sweep: {bool(idx.matches_sweep.all())}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
