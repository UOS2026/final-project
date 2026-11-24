# Trained models (ABIDE, Option 3)

The `.joblib` model files are **not in git** (several are ~110 MB, 1.9 GB in total; GitHub refuses files over 100 MB).
They are kept on a separate server. This folder in the repo holds only this README and `index.csv`.

## What is saved
`stage2_inductive/<name>/seed{0..4}.joblib`: one file per seed (splits from `random_split(1112, seed)`).
Every file was re-fit on that seed's **training split only** (inductive). The validation split was used only for
early stopping and model selection, and **the test split was never scored**.

| name | model | features | imputation | mean val acc / AUROC |
|---|---|---|---|---|
| 00_baseline_zero_mlp | MLP (notebook baseline) | F0 (notebook) | zero fill | .622 / .638 |
| 01_rf_F3_miceclip | RandomForest | F3 | MICE + clip | .631 / .673 |
| 02_xgb_F3_mice | XGBoost | F3 | MICE | .618 / .665 |
| 03_mlp_F3_mice | MLP | F3 | MICE | .637 / .656 |
| 04_hgb_F1_mice | HistGradientBoosting | F1 | MICE | .607 / .654 |
| 05_lr_F1_median | LogReg (L1) | F1 | median | .608 / .642 |

`index.csv` lists every file with its seed, hyper-parameters and validation scores. The first five rows reproduce the
stage-2 grid exactly. LogReg differs slightly (by at most .013 AUROC on one seed): its liblinear solver was unseeded in
the grid and is now seeded.

## File format
Each file is a Python dict saved with `joblib` (pickle-based; load only files you trust). It was written with
scikit-learn 1.9.1, xgboost 3.4.1, numpy 2.5.5 and pandas 3.1.1; load it with the same versions.

| key | meaning |
|---|---|
| `model` | fitted classifier |
| `imputer` | fitted sklearn imputer (`None` for zero fill) |
| `scaler` | fitted `StandardScaler` (LogReg only, else `None`) |
| `columns` | feature names in order |
| `feature_set`, `preprocess`, `imputer_name`, `hp`, `seed` | how it was built |
| `train_idx`, `val_idx` | the split used |
| `val_acc`, `val_auc` | validation scores |

```python
import sys, joblib
sys.path.insert(0, 'scripts')
import abide_lab as L
from run_val_grid import FEATURES

b = joblib.load('models/stage2_inductive/01_rf_F3_miceclip/seed0.joblib')
df = L.load_raw('data_option3/abide.csv')
kw = FEATURES[b['feature_set']]
X, y = L.preprocess_baseline(df) if kw is None else L.preprocess_v2(df, **kw)
Xi = L.apply_imputer(b['imputer'], X.to_numpy(float), b['imputer_name'])
Z = Xi if b['scaler'] is None else b['scaler'].transform(Xi)
p_asd = b['model'].predict_proba(Z)[:, 1]   # P(ASD) for every subject; score only b['val_idx']
```

Rebuild everything with: `python -I scripts/save_models.py data_option3/abide.csv results/val_grid.csv models full`
(add nothing after `models` for small files: this drops an unused covariance matrix from the MICE imputers, which
gives the same predictions).
