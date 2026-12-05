# RF-only sweep note (validation only, inductive)

Question: if the final model must be a random forest, can RF itself go higher than the stage-2 RF (.673)?

Script: `scripts/run_rf_focus.py`. Outputs: `results/rf_focus/rf_focus_val.csv`, `results/rf_focus/rf_focus_preds.pkl`
(keys `(feat, imp, 'rf', hp_json, seed)` → `(val_prob, None)`).

## Setup
- Splits come from `random_split(1112, seed)`, seeds 0–4.
- Imputation and the new features are estimated on the 222 training rows of each seed. Validation is only scored. Test is never used.
- Earlier RF grids already covered leaf 1–8, max_features sqrt–.5, 7 imputers, and the F1 / F3 / F4i feature sets (390 configurations).
- This sweep tries what they did not. It uses F3 with 1000 trees, 288 configurations in total:
  - **imputation**: MICE-clip, MissForest, or none (sklearn RF splits on NaN natively);
  - **IQ-deviation features** (`iqdev`):
    - |z| and z² of FIQ, VIQ and PIQ, with z taken from the training TC rows;
    - VIQ·FIQ.
    - Motivation: ASD has a wider IQ spread than TC (`stats_classical_note.md`, part 2).
  - **min_samples_leaf**: 3, 5, 12;
  - **max_features**: sqrt, .2;
  - **max_samples**: full bootstrap or .5;
  - **class_weight**: none or balanced_subsample;
  - **criterion**: gini or entropy.

## Effect of each option
Each option is compared with the other options held fixed. "Better" is the share of matched (configuration, seed) pairs where it was higher.

| option | mean val AUROC | effect |
|---|---|---|
| IQ-deviation features | .666 vs .659 without | **+.007, better in 68%** |
| imputer | MissForest .670, MICE-clip .666, none .651 | native NaN is worse (−.015) |
| leaf | 3: .665, 5: .664, 12: .658 | large leaves are worse |
| max_features | sqrt .665, .2 .659 | sqrt is better |
| max_samples .5 | .663 vs .661 | no effect |
| class_weight balanced | .662 vs .662 | no effect |
| criterion entropy | .663 vs .661 | no effect |

## Results

| RF | val AUROC | val acc | vs stage-2 RF |
|---|---|---|---|
| stage-2 RF (F3, MICE-clip, leaf 3, sqrt), saved in `models-stage2` | .673 ± .027 | .632 | — |
| **best new configuration**: F3 + IQ-deviation, MissForest, leaf 5, sqrt, max_samples .5, entropy | **.680 ± .026** | .631 | +.008, 3/5 seeds, p = .50 |
| average of all 288 new configurations (no selection) | .678 ± .025 | .623 | +.005, 3/5 seeds |
| average of the 390 earlier RF configurations | .677 ± .021 | — | — |
| average of all 678 RF configurations | .679 ± .024 | .622 | +.006, 3/5 seeds |

- RF is saturated at about .67–.68.
  - The best new configuration is the maximum over 288 configurations. Its .680 is therefore optimistic.
  - None of the gains are significant on 5 seeds × 222 validation subjects.
- The only option with a consistent direction is the IQ-deviation features: +.007, better in about two thirds of matched pairs.
- Per-seed scores of the best new configuration: .661 / .656 / .670 / .717 / .698. Stage-2 RF: .670 / .627 / .692 / .685 / .690.

## Saved as the final RF
- The best configuration is saved as `models/final_rf/seed{0..4}.joblib` by `scripts/save_final_rf.py`. See `models/README.md`.
- All 5 seeds reproduce the validation scores above exactly.
