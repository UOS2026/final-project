# Stage 3 / 3b / 3c results note (validation only, inductive)

Written 2026-11-25 00:20. All numbers are **validation**, mean ± sd over seeds 0–4 (`random_split(1112, seed)`, 222 train / 222 val).
Every imputer, the F4i site z-score and every model are fit on the training split only (`fit_on=train`).
Validation labels are used for early stopping (XGBoost / LightGBM / CatBoost / MLP, as in the notebook baseline) and for selection where stated. **No test numbers.**

"Seeds up" counts the seeds on which the method's val AUROC beats the baseline's val AUROC **on the same seed**.
Baseline (notebook: zero fill + MLP): AUROC .638 ± .028, acc .622 ± .027. Per seed AUROC: .667 / .644 / .633 / .654 / .593.

## 1. Recommended headline numbers (no validation-based selection)

| method | setting | val AUROC | val acc | seeds up |
|---|---|---|---|---|
| Grand ensemble, stage 3 + 3b + 3c | mean P(ASD) of **every** configuration that ran on all 5 seeds: 2001 configs = 8 families (xgb 468, rf 426, cat 351, lgbm 228, et 228, mlp 183, lr 99, tabpfn 18) × features F1 / F3 / F4i / F3 subsets × imputers miceclip / mice / missforest / median / none / mi5 | **.685 ± .013** | .623 ± .021 | 5/5 |
| Grand ensemble, stage 3 only | the same over the 456 stage-3 configurations | .679 ± .015 | .623 ± .026 | 5/5 |
| OOF-selected ensemble, stage 3 + 3b + 3c | each family's configuration chosen by mean 5-fold OOF AUROC on the training split (no validation labels); the 8 family winners averaged | .681 ± .017 | .625 ± .026 | 5/5 |
| OOF-selected ensemble, stage 3 only | as above over the stage-3 grid | .675 ± .016 | .636 ± .017 | 5/5 |

These numbers are not inflated by choosing on validation, so they are the fair comparison with the baseline: **about +.04 to +.05 AUROC**. Accuracy barely moves (.62–.64 vs .622), because averaging pulls the probabilities toward 0.5. Thresholds and Platt scaling fit on the OOF predictions did not raise accuracy.

## 2. Validation-selected results (optimistic upper reference)

These are chosen by validation AUROC among 456 (stage 3) or 2001 (all) configurations, so they carry selection bias. Compare "single: cat" chosen by validation (.687) with the CatBoost chosen by OOF (.669).

| method | setting | val AUROC | val acc | seeds up |
|---|---|---|---|---|
| Top-5 family ensemble (all stages) | cat F3+missforest {depth 4, l2 1, lr .1} + lgbm F3+missforest {leaves 2, mcs 10} + xgb F3+missforest {depth 1, mcw 1, col .6} + rf F3+miceclip {leaf 3, sqrt} + tabpfn F3+none {n 8} | .698 ± .018 | .631 ± .025 | 5/5 |
| All-family ensemble (all stages) | the 8 family winners by validation | .693 ± .015 | **.644 ± .020** | 5/5 |
| All-family ensemble (stage 3 only) | stage-3 family winners | .690 ± .016 | **.646 ± .016** | 5/5 |
| Best single: CatBoost | F3 clean+ind+derived, missforest, depth 4, l2 1, lr 0.1 | .687 ± .017 | .612 ± .026 | 5/5 |
| CatBoost (stage-3 grid) | F3, missforest, depth 4 | .678 ± .022 | .626 ± .020 | 4/5 |
| TabPFN v2 (GPU) | F3, no imputation (native NaN), 8 estimators | .669 ± .038 | .619 ± .054 | 5/5 |
| Stage-2 winner, for reference | RF, F3 + MICE-clip, leaf 3, sqrt | .673 ± .027 | .632 ± .029 | 4/5 |

**Is the stage-2 winner (RF F3 + MICE-clip, .673) still the best?** No. On AUROC the honest ensembles (.681–.685) and the validation-chosen CatBoost (.687) are higher. On accuracy no method clearly beats it, except the validation-selected all-family ensemble (.644–.646).

## 3. Other findings

- **Stacking** (a logistic-regression meta-learner on the OOF predictions) is worse than plain averaging: .645–.687 with a larger sd.
- **Column subsets of F3 (stage 3b)** are all worse than the full F3. The best AUROC per family:
  - Dropping the QC / head-motion measures (anat_*, func_*, qc_*): RF .673 → .637, CatBoost .678 → .665.
  - Dropping site: RF → .659.
  - Demographics + IQ only: RF → .665.
  - So the QC measures carry signal. Part of it may be the motion confound found earlier, which is a caveat for interpretation.
- **MissForest** (iterative ExtraTrees imputation) is the imputer of most validation-chosen tree winners. MICE is the imputer of most OOF-chosen winners.
- **Inductive GRAPE (stage 4)** is still running on UBAI. A note will follow.

## Files (under final/results/)

- `improve/`: stage 3 CSVs, one row per feature, imputer, model, hp and seed (`cpu_<imputer>.csv`, `gpu_tabpfn.csv`), plus `posthoc_summary.csv`.
- `subsets/`: stage 3b (`sub_<imputer>.csv`).
- `improve3c/`: stage 3c wider grids (`cpu3c_<imputer>.csv`).
- `posthoc_s3all/posthoc_summary.csv`: every number in sections 1–2 for all stages. `improve/posthoc_summary.csv` covers stage 3 only.
- `*_preds.pkl`: validation and OOF probabilities. They contain no test predictions.
- Rebuild the post-hoc tables with `python -I scripts/run_posthoc.py data_option3/abide.csv results/improve,results/subsets,results/improve3c results/val_grid.csv results/posthoc_s3all`.
