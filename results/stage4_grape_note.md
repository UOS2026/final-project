# Stage 4 results note: inductive GRAPE and learning curve (validation only)

Written 2026-11-25 01:10, updated 03:50 (g4, g5, blends, GRAPE learning curve). These are **validation** numbers, mean ± sd over seeds 0–4. Everything is inductive (`fit_on=train`), and **no test numbers** are used.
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
| GRAPE g4, plain average of 24 configurations (dim 128 / 256, up to 3000 epochs) | .673 ± .021 | .632 ± .029 | 4/5 |
| GRAPE g5, plain average of 24 configurations (2–3 layers, lr 3e-3, edge-keep .3 / .5) | .669 ± .021 | .635 ± .021 | 4/5 |
| GRAPE g3 + g4 + g5, plain average of all 96 configurations | .673 ± .019 | .637 ± .027 | 5/5 |

- GRAPE improved with width and training length up to dim 128 (g2 → g3). Going further (g4: dim 256, up to 3000 epochs; g5: deeper, faster lr, more edge dropping) did not help: GRAPE plateaus at about .67, so the progress-report number (.671, g3) stands.
- GRAPE now matches single tree models (.67) but not the tree ensembles. Adding GRAPE to the selection-free grand ensemble leaves it unchanged (.686 vs .685).
- Fixed-weight blends (set in advance, no selection) of the tree grand ensemble with the GRAPE average do not beat the trees alone: 50/50 probability average .679 ± .015, 50/50 rank average .682 ± .012, trees / GRAPE / TabPFN in thirds .681 ± .012, against .685 ± .013 for the trees alone. GRAPE does not add a signal the trees miss.
- **GRAPE as an imputer** (label-free, fit on the training subjects' cells) followed by the stage-3 model grids gives a mean val AUROC of .647 over all configurations, against .650 for MICE / MissForest and .643 for median. The best is .671. So it brings no gain over the classical imputers, and the imputer choice matters little (about .01).

## Learning curve (`results/lc/learning_curve.{pdf,png,csv}`)

Strong stage-3 configurations (CatBoost, RF, ET, XGB, LGBM, MLP, LR; MICE-clip / MissForest / none) were refit on a stratified 25 / 50 / 75 / 100 % of each training split (3 draws per seed for the smaller shares) and scored on the full validation split.

| training subjects | 55 | 111 | 166 | 222 |
|---|---|---|---|---|
| ensemble val AUROC | .623 ± .024 | .650 ± .026 | .658 ± .032 | .683 ± .020 |
| ensemble val acc | .582 | .598 | .615 | .636 |

The curve is not saturated: about +.03 AUROC per doubling, and every model family rises. More labelled subjects should help, which supports the ABIDE II plan (E3).

**GRAPE learning curve** (`results/lc_grape/`, `results/lc/learning_curve_grape.{pdf,png,csv}`). Four GRAPE configurations (G2, dim 128, 1 / 2 layers, aux 0 / 1, edge-keep .5, epochs by inner 5-fold CV) were refit on the **same** subsamples (same stratified draws) and averaged:

| training subjects | 55 | 111 | 166 | 222 |
|---|---|---|---|---|
| GRAPE (average of 4) val AUROC | .587 ± .026 | .619 ± .026 | .651 ± .034 | .670 ± .029 |
| tree ensemble (above) | .623 | .650 | .658 | .683 |
| gap GRAPE − trees | −.036 | −.031 | −.007 | −.013 |

GRAPE gains more per doubling of the training data: slope +.042 AUROC per doubling, against +.028 for the tree ensemble (per-seed log2 fit; GRAPE is steeper on 5/5 seeds; paired t-test p = 0.025, n = 5). The gap to the trees shrinks from −.036 to about −.01. This is a reason to try GRAPE again once ABIDE II adds labelled subjects, but it is an extrapolation from 5 seeds and four points, not a result.

## Files (final/results/)

- `grape/grape_g{1,2,3,4,5}_*.csv` and `*_preds.pkl` (validation and OOF probabilities only).
- `lc_grape/lc_grape_p*.csv` and `*_preds.pkl` (GRAPE learning curve).
- `grape_imp/cpu_grape.csv` and `cpu3c_grape.csv`.
- `lc/lc_*.csv`, `learning_curve.*` (trees) and `learning_curve_grape.*` (trees + GRAPE).
