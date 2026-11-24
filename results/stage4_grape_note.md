# Stage 4 results note: inductive GRAPE and learning curve (validation only)

Written 2026-11-25 01:10. These are **validation** numbers, mean ± sd over seeds 0–4. Everything is inductive (`fit_on=train`), and **no test numbers** are used.
"Seeds up" counts the seeds whose val AUROC is above the baseline's val AUROC on the same seed. The baseline is .638 ± .028, acc .622 ± .027.

## Inductive GRAPE (`scripts/grape_inductive.py`)

GRAPE is a bipartite graph: one node per subject, one node per feature column, and one edge per observed cell, labelled with the cell's value. Missing cells are simply absent edges. The network uses EGraphSAGE layers and a 2-layer MLP head. An optional auxiliary loss reconstructs dropped edges, which is GRAPE's imputation task.

What makes it inductive:
- Feature nodes aggregate messages from training subjects only.
- A scored subject receives messages only from its own observed cells.

So each validation prediction depends only on the training data and that subject's own values. This was checked: the prediction for one validation subject is the same whether it is scored alone or together with all the other validation subjects.

How the grids differ:
- **g1** early-stopped on validation BCE. Most runs collapsed at epoch 5–10, because the network overfits before it beats the constant predictor on BCE.
- **g2, g3 and g4** choose the number of epochs by 5-fold CV AUROC inside the training split. Validation is used only for the final score. This is stricter than the boosting and MLP runs, which early-stop on validation.

| setting | val AUROC | val acc | seeds up |
|---|---|---|---|
| **GRAPE g3, plain average of all 48 configurations (no selection)**: features G1 / G2 / G4i (F1, F1+derived, +train-only site z-score; no missingness flags) × layers 1/2 × dim 64/128 × aux 0/1 × edge-keep .5/.7, up to 1500 epochs | **.671 ± .019** | .630 ± .032 | 5/5 |
| GRAPE g3, best single configuration by validation: G2, 2 layers, dim 128, aux 1, keep .5, about 976 CV-chosen epochs (optimistic) | .680 ± .022 | .627 ± .028 | 5/5 |
| GRAPE g3, the configuration chosen by OOF AUROC (no validation labels) | .662 ± .034 | .595 ± .043 | 3/5 |
| GRAPE g2, best by validation (dim ≤ 64, ≤ 600 epochs) | .660 ± .028 | .614 ± .034 | — |

- GRAPE improves with width and training length: dim 16 → 32 → 64 → 128, with the chosen epochs close to the cap. g4 (dim 256, up to 3000 epochs) is running.
- GRAPE now matches single tree models (.67) but not the tree ensembles. Adding GRAPE to the selection-free grand ensemble leaves it unchanged (.686 vs .685).
- **GRAPE as an imputer** (label-free, fit on the training subjects' cells) followed by the stage-3 model grids gives a mean val AUROC of .647 over all configurations, against .650 for MICE / MissForest and .643 for median. The best is .671. So it brings no gain over the classical imputers, and the imputer choice matters little (about .01).

## Learning curve (`results/lc/learning_curve.{pdf,png,csv}`)

Strong stage-3 configurations (CatBoost, RF, ET, XGB, LGBM, MLP, LR; MICE-clip / MissForest / none) were refit on a stratified 25 / 50 / 75 / 100 % of each training split (3 draws per seed for the smaller shares) and scored on the full validation split.

| training subjects | 55 | 111 | 166 | 222 |
|---|---|---|---|---|
| ensemble val AUROC | .623 ± .024 | .650 ± .026 | .658 ± .032 | .683 ± .020 |
| ensemble val acc | .582 | .598 | .615 | .636 |

The curve is not saturated: about +.03 AUROC per doubling, and every model family rises. More labelled subjects should help, which supports the ABIDE II plan (E3).

## Files (final/results/)

- `grape/grape_g{1,2,3,4}_*.csv` and `*_preds.pkl` (validation and OOF probabilities only).
- `grape_imp/cpu_grape.csv` and `cpu3c_grape.csv`.
- `lc/lc_*.csv` and `learning_curve.*`.
