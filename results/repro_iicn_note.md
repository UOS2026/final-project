# IICN reproduction note: UCI Table 3 and ABIDE (ABIDE numbers are validation only)

Written 2026-11-27 21:20. Paper: "Integrated Imputation-Classification for Supervised Learning with Missing Data" (IICN), Liu, Liang, Tizghadam, Albanese, NeurIPS 2026, arXiv 2610.04273 v2 (read from the HTML version).
The code link in the paper (github.com/yuel5304/IICN) returns 404, so this is an **independent reimplementation from the paper text**.
Part 1 uses public UCI data and reports test-fold accuracy, as the paper does. Part 2 (ABIDE) reports **validation** numbers only, seeds 0–4, inductive. **No ABIDE test-split metric was computed.**

## Verdict in one paragraph

- **UCI (Part 1): not reproduced.**
  - Over 25 test folds (5-fold CV × 5 shuffles), IICN − (Mean + the same MLP) on the incomplete test rows is −0.2 / −0.4 / **−1.1** / +1.1 / −0.1 pp on Mammographic / Credit / Diabetes / Hepatitis / Thyroid. The paper reports +2.0 / +1.0 / +2.2 / +8.4 / +3.5.
  - No dataset shows a significant gain; Diabetes is significantly worse (p = .02).
  - Our Mean baseline matches the paper's on Mammographic, Credit and Diabetes, which validates the data preparation. It is far above the paper's on Hepatitis and on Thyroid's incomplete rows, which is where their largest gaps come from.
- **ABIDE (Part 2): no gain.**
  - IICN reaches .609–.625 validation AUROC. That is below the course baseline (.638; 2–3/5 seeds up, p ≥ .19) and below or level with the same network using mean imputation (−.020 to +.000; none significant).
  - It is far below the project's best models (.673–.687).
- **Likely mechanism (sanity checks):**
  - The generator's reconstruction loss covers only the observed entries, which G also receives as input. The missing entries are learned only from a one-bit-per-row adversarial signal.
  - The result: imputations worse than column means on all five UCI tables and on ABIDE, and a discriminator that is not fooled.

## 1. Implementation

What the paper states, and what had to be chosen here. Code: `repro/iicn/iicn.py`.

| item | paper | here |
|---|---|---|
| imputation | x̂ = x̃⊙m + G(x̃, m, z)⊙(1−m) | same |
| generator G | "an MLP backbone" (no sizes) | input [x̃⊙m, m, z] → 256 → 256 → d, ReLU, sigmoid output |
| noise z | sampled from P_Z (not specified) | z ~ N(0, I_d), dimension d |
| classifier / discriminator D | sees x̂ only; n + 1 outputs; UCI: 4-layer FC, ReLU, 256 units | 4 linear layers, 3 hidden layers of 256, ReLU, n + 1 outputs |
| pseudo-label | y_adv = y if the row is complete, else class n + 1 | same |
| schedule | t mod (L1 + L2) < L1: D on CE(D(x̂), y_adv), lr η_d; else D on CE(D(x̂), y), lr η_c; then G | same |
| G loss | mean over the batch of (1 − r)·[−CE(D(x̂), y_adv) + λ·MSE], MSE = ‖(x̃ − G)⊙m‖² / ‖m‖² | same (complete rows get weight 0; the sum is divided by the batch size) |
| optimiser | Adam, constant lr, no weight decay | same |
| η_d, η_c, η_g | not given | η_d = η_c = η_g ∈ {1e-3, 1e-4} |
| λ, (L1, L2) | not given | λ ∈ {1, 10, 100}, (L1, L2) ∈ {(1, 1), (1, 3)} |
| batch, iterations | not given | batch 64; at most 4,000 iterations; early stopping on a held-out fold every 25 iterations (n-class log-loss, patience 1,000 iterations) |
| inference | K draws, average the normalised class outputs; K = 50 on the synthetic task, not given for UCI | K = 50 (K = 5 inside early stopping); softmax over n + 1, first n renormalised |
| normalisation | "basic normalization" | min-max to [0, 1] from the observed training values |
| tabular protocol | "k-fold cross-validation ensemble": k models on different training / validation folds, predictions averaged | 5 inner models per outer training set, each early-stopped on its inner fold, probabilities averaged |
| "Mean" baseline | mean imputation + the same backbone | training-fold column means + the same 4×256 network (n outputs), same optimiser, batch, early stopping and ensemble; lr ∈ {1e-3, 1e-4} |

- **Tuning.** The 12 IICN configurations (lr × (L1, L2) × λ) and the 2 Mean-MLP learning rates are selected separately in each outer training set, by the inner out-of-fold accuracy (UCI) or AUROC (ABIDE). Test folds (UCI) and validation labels (ABIDE) are never used for selection. The a-priori default (λ 10, L1 = L2 = 1, lr 1e-3) is also reported without any selection.
- **Deviations / guesses.** The generator design, noise, normalisation, early stopping and all step sizes are mine. Early stopping is the largest guess: the paper gives no iteration count, and without it the 4×256 classifier overfits within a few hundred iterations on these small tables.

## 2. Part 1: UCI Table 3

### 2.1 Data

The paper does not name the files. `repro/iicn/uci_data.py` documents the choices.
P_miss reproduces the paper's values when it is read as the share of missing entries **among the incomplete rows** (4 of 5 match exactly).

| dataset | source used | rows | features | complete rows | P_miss | paper: rows / features / #Comp / P_miss |
|---|---|---|---|---|---|---|
| Mammographic Mass | UCI `mammographic_masses.data` | 961 | 5 | 830 | .2473 | 961 / 5 / 831 / .2473 |
| Credit Approval | UCI `crx.data` (9 categorical columns integer-encoded) | 690 | 15 | 653 | .1207 | 690 / 15 / 653 / .1207 |
| Diabetes | Pima Indians (OpenML 37); a 0 in **any** of the 8 columns read as missing | 768 | 8 | 336 | .2208 | 768 / 8 / 336 / .2207 |
| Hepatitis | UCI `hepatitis.data` | 155 | 19 | 80 | .1172 | 155 / 19 / 80 / **.1001** |
| Thyroid | UCI `sick.data` + `sick.test`; 16 binary / demographic + TSH, T3, TT4, T4U, FTI (TBG, the `*_measured` flags and referral source dropped); label sick vs negative | 3772 | 21 | 2643 | .0967 | 3772 / 21 / 2642 / .0966 |

- Diabetes matches only if a zero in *every* column (including pregnancies) counts as missing. Zeros in only the five physiological columns would give 392 complete rows.
- Thyroid: the `allhypo` labels of the same rows (4 classes) were also run (`thyroid_hypo`). Its complete-row accuracy (97.4) fits the paper's 95.9 worse than the `sick` label (96.2), so `sick` is the main reading.
- Hepatitis is the only count I could not match (P_miss .117 vs .100).

### 2.2 Protocol

- Outer stratified 5-fold CV; every row is a test row once. 5 different shuffles (CV seeds 0–4), so 25 test folds per dataset (Thyroid-allhypo: 1 shuffle only).
- Inside each outer training set, an inner stratified 5-fold split gives the 5 ensemble members. Scaling and the mean imputer are fit on the outer training set only.
- Accuracy is computed separately on the complete and the incomplete rows of each test fold. "±" is the sd over the test folds.
- The paper's sds cannot be fold-to-fold sds. On Thyroid one test row is 0.13 pp, yet the paper reports ±0.012. They are probably sds over training seeds on fixed folds, so **compare means, not sds**.
- "Pooled" = correct incomplete test rows / all incomplete test rows, over all folds. Incomplete test rows per fold: Mammographic ≈ 26, Credit ≈ 7, Diabetes ≈ 86, Hepatitis ≈ 15, Thyroid ≈ 226.

### 2.3 Results (accuracy %)

| dataset | method | ours complete | ours incomplete | ours incomplete, pooled | paper complete | paper incomplete | IICN − Mean, incomplete: ours (folds up / down, paired p) / paper |
|---|---|---|---|---|---|---|---|
| mammo (25 folds) | Mean | 81.30 ± 2.64 | 81.15 ± 8.61 | 81.22 | 82.66 ± 0.20 | 80.91 ± 1.59 |  |
| mammo (25 folds) | IICN | 81.47 ± 2.32 | 80.93 ± 7.59 | 80.76 | 83.15 ± 0.15 | 82.86 ± 1.17 | -0.22 (9 / 12 of 25, p 0.86) / +1.95 |
| mammo (25 folds) | Mean, default (no tuning) | 81.28 ± 2.76 | 81.05 ± 8.12 | 81.07 | 82.66 ± 0.20 | 80.91 ± 1.59 |  |
| mammo (25 folds) | IICN, default (no tuning) | 81.54 ± 2.27 | 79.13 ± 6.98 | 78.78 | 83.15 ± 0.15 | 82.86 ± 1.17 | -1.92 (8 / 12 of 25, p 0.16) / +1.95 |
| credit (25 folds) | Mean | 87.03 ± 2.88 | 75.19 ± 16.28 | 75.68 | 85.90 ± 0.29 | 74.77 ± 6.00 |  |
| credit (25 folds) | IICN | 87.06 ± 2.95 | 74.81 ± 18.76 | 75.68 | 85.92 ± 0.22 | 75.72 ± 4.77 | -0.39 (2 / 2 of 25, p 0.78) / +0.95 |
| credit (25 folds) | Mean, default (no tuning) | 86.97 ± 2.93 | 76.43 ± 17.04 | 76.76 | 85.90 ± 0.29 | 74.77 ± 6.00 |  |
| credit (25 folds) | IICN, default (no tuning) | 86.97 ± 2.90 | 75.27 ± 17.00 | 75.68 | 85.92 ± 0.22 | 75.72 ± 4.77 | -1.17 (0 / 2 of 25, p 0.17) / +0.95 |
| diabetes (25 folds) | Mean | 78.41 ± 4.93 | 76.23 ± 3.50 | 76.25 | 77.84 ± 0.36 | 75.11 ± 0.30 |  |
| diabetes (25 folds) | IICN | 78.71 ± 4.40 | 75.10 ± 3.84 | 75.14 | 78.11 ± 0.56 | 77.26 ± 0.22 | -1.12 (5 / 14 of 25, p 0.02) / +2.15 |
| diabetes (25 folds) | Mean, default (no tuning) | 78.48 ± 5.23 | 76.31 ± 3.64 | 76.34 | 77.84 ± 0.36 | 75.11 ± 0.30 |  |
| diabetes (25 folds) | IICN, default (no tuning) | 79.14 ± 4.77 | 74.73 ± 3.83 | 74.77 | 78.11 ± 0.56 | 77.26 ± 0.22 | -1.58 (5 / 16 of 25, p 0.00) / +2.15 |
| hepatitis (25 folds) | Mean | 85.83 ± 6.94 | 83.63 ± 7.59 | 83.20 | 76.47 ± 2.00 | 60.00 ± 1.66 |  |
| hepatitis (25 folds) | IICN | 85.81 ± 7.88 | 84.75 ± 8.01 | 84.53 | 77.98 ± 3.40 | 68.36 ± 2.66 | +1.12 (9 / 5 of 25, p 0.38) / +8.36 |
| hepatitis (25 folds) | Mean, default (no tuning) | 86.46 ± 7.79 | 84.34 ± 7.30 | 84.00 | 76.47 ± 2.00 | 60.00 ± 1.66 |  |
| hepatitis (25 folds) | IICN, default (no tuning) | 85.80 ± 7.82 | 83.49 ± 8.19 | 83.20 | 77.98 ± 3.40 | 68.36 ± 2.66 | -0.85 (5 / 7 of 25, p 0.57) / +8.36 |
| thyroid (25 folds) | Mean | 96.25 ± 0.79 | 98.45 ± 0.55 | 98.46 | 95.85 ± 0.04 | 94.86 ± 0.35 |  |
| thyroid (25 folds) | IICN | 96.11 ± 0.85 | 98.36 ± 0.53 | 98.37 | 95.53 ± 0.01 | 98.38 ± 0.01 | -0.09 (2 / 7 of 25, p 0.11) / +3.52 |
| thyroid (25 folds) | Mean, default (no tuning) | 96.33 ± 0.74 | 98.45 ± 0.56 | 98.46 | 95.85 ± 0.04 | 94.86 ± 0.35 |  |
| thyroid (25 folds) | IICN, default (no tuning) | 96.03 ± 0.74 | 98.38 ± 0.57 | 98.39 | 95.53 ± 0.01 | 98.38 ± 0.01 | -0.07 (6 / 8 of 25, p 0.38) / +3.52 |
| thyroid_hypo (5 folds) | Mean | 97.35 ± 0.61 | 97.45 ± 1.08 | 97.43 | 95.85 ± 0.04 | 94.86 ± 0.35 |  |
| thyroid_hypo (5 folds) | IICN | 97.72 ± 0.54 | 97.82 ± 1.15 | 97.79 | 95.53 ± 0.01 | 98.38 ± 0.01 | +0.37 (4 / 1 of 5, p 0.17) / +3.52 |
| thyroid_hypo (5 folds) | Mean, default (no tuning) | 97.35 ± 0.61 | 97.45 ± 1.08 | 97.43 | 95.85 ± 0.04 | 94.86 ± 0.35 |  |
| thyroid_hypo (5 folds) | IICN, default (no tuning) | 97.64 ± 0.63 | 97.82 ± 1.27 | 97.79 | 95.53 ± 0.01 | 98.38 ± 0.01 | +0.38 (3 / 0 of 5, p 0.10) / +3.52 |

- Rows: "Mean" and "IICN" use the inner-OOF-selected configuration in each outer fold. "default" rows use the fixed a-priori configuration with no selection.
- `thyroid_hypo` (the allhypo labels, rep 0 only) is shown only for the label check in 2.1.
- On the **complete** rows, IICN − Mean is +0.17 / +0.03 / +0.30 / −0.02 / −0.14 pp (Mammographic, Credit, Diabetes, Hepatitis, Thyroid); p ≥ .24 for all. The paper reports +0.49 / +0.02 / +0.27 / +1.51 / −0.32.
- The selected IICN configuration varies from fold to fold: every λ and both (L1, L2) settings get chosen, and lr 1e-3 in 77 % of folds. The inner OOF accuracy has no stable optimum, which is itself a sign of a flat response.

### 2.4 Verdict per dataset

The paper claims IICN beats Mean on the **incomplete** test rows of all five datasets: +1.95, +0.95, +2.15, +8.36 and +3.52 pp. (On Hepatitis and Credit, SupMIWAE / LAC are better than IICN, but IICN is still above Mean.)

| dataset | data check: our Mean vs paper Mean | IICN − Mean on incomplete rows, ours | verdict |
|---|---|---|---|
| Mammographic | matches (81.3 / 81.2 vs 82.7 / 80.9) | −0.22 pp (9 up / 12 down of 25 folds, p .86); default config −1.92 (p .16). Paper +1.95 | **not reproduced**: no gain |
| Credit | matches (87.0 / 75.2 vs 85.9 / 74.8) | −0.39 (2 / 2 of 25, p .78); default −1.17 (p .17). Paper +0.95 | **not reproduced**, but the paper's +0.95 is far inside its own sd (±4.8 / ±6.0). The 37 incomplete rows miss only 1–2 of 15 entries, so IICN and Mean almost always predict the same |
| Diabetes | matches (78.4 / 76.2 vs 77.8 / 75.1) | **−1.12** (5 / 14 of 25, p .018); default **−1.58** (5 / 16, p .003). Paper +2.15 | **not reproduced: the sign is reversed**. IICN is worse on incomplete rows |
| Hepatitis | **does not match** (85.8 / 83.6 vs 76.5 / 60.0). The paper's 60.0 is below the 79.4 % majority-class rate | +1.12 (9 / 5 of 25, p .38); default −0.85 (p .57). Paper +8.36 | **not reproduced**. The paper's large gap comes from a Mean baseline I cannot reproduce |
| Thyroid (sick) | complete rows match (96.3 vs 95.9); incomplete rows **do not** (98.5 vs 94.9) | −0.09 (2 / 7 of 25, p .11); default −0.07. Paper +3.52 | **not reproduced**. Our IICN matches the paper's IICN (98.4), but our Mean is just as good; the paper's +3.5 again comes from a weaker Mean |

- **Overall: not reproduced.** IICN − Mean on incomplete rows is between −1.1 and +1.1 pp on every dataset. It is never significantly positive, and it is significantly negative on Diabetes. The paper reports +1 to +8 pp.
- **Where the gap comes from:**
  - **Mammographic and Diabetes**: our Mean matches the paper's Mean, but our IICN on incomplete rows is about 2 pp below the paper's IICN (80.9 vs 82.9; 75.1 vs 77.3). Their IICN result is the part I cannot reach. This could be the unstated hyper-parameters or generator design, or seed-level variation (their sds are tiny).
  - **Hepatitis and Thyroid**: our IICN equals or exceeds the paper's IICN (84.8 vs 68.4; 98.4 vs 98.4). But our Mean is 4–24 pp above the paper's Mean, so their large gaps come from a weak Mean baseline.
  - **Credit**: no measurable difference in either direction.

### 2.5 Why IICN does not help here: sanity checks (`diag_uci.py`, one fold per dataset)

Rep 0, outer fold 0, inner split 0, default configuration. The RMSE is measured on entries masked at random (MCAR 20 %) in the complete rows of the outer test fold, in min-max units. G is scored as the mean of 50 draws.

| dataset | stop iter | P("imputed"), complete / incomplete rows (early-stopped) | same, no early stopping (4,000 iter) | RMSE G (early-stopped / 4,000 iter) | RMSE column mean | RMSE MICE |
|---|---|---|---|---|---|---|
| Mammographic | 750 | .06 / .07 | .05 / .13 | .50 / .39 | .30 | .21 |
| Credit | 375 | .03 / .09 | .01 / .51 | .39 / .40 | .33 | .30 |
| Diabetes | 550 | .26 / .28 | .13 / .38 | .22 / .21 | .16 | .13 |
| Hepatitis | 25 | .22 / .25 | .00 / .50 | .40 / .54 | .40 | .38 |
| Thyroid | 2,900 | .10 / .14 | .12 / .17 | .19 / .19 | .18 | .17 |

- **G's imputations are worse than plain column means on every dataset**, with or without early stopping, and far from MICE. ABIDE shows the same (`diag_abide.csv`, F4c, 5 seeds): G .26–.31, column mean .22, MICE .16, for lr 1e-3, lr 1e-4, and a 10× faster generator (η_g = 1e-3, η_d = η_c = 1e-4).
- This is built into the objective as the paper states it. The λ·MSE term is computed on the **observed** entries, which G also receives as input, so it only teaches G to copy its input. The missing entries are shaped only by D's row-level "imputed vs real" signal: one bit per row, against GAIN's per-entry mask prediction with hints.
- Without early stopping, D separates imputed rows from real ones anyway on Credit / Hepatitis / Diabetes: P("imputed") .38–.51 on incomplete rows vs .00–.13 on complete rows. In this setting G does not fool D.
- On Mammographic and Thyroid the separation stays small (.13 vs .05; .17 vs .12), but G's imputations are still no better than means.
- With early stopping, the classifier is chosen long before the game settles (Hepatitis: 25 iterations).
- In both regimes, IICN's classifier is trained on imputations that are worse than means. That fits Section 2.3: IICN ties or slightly trails Mean + MLP.

## 3. Part 2: ABIDE (validation only)

### 3.1 Setup

- Splits come from `random_split(1112, seed)`, seeds 0–4. The test indices are discarded at once (their rows are set to NaN before anything else).
- Fit on the 222 training rows only: min-max scaling (re-applied on top of `preprocess_v2`'s scaling, so it is train-only), the mean imputer, MICE-clip (`abide_lab.fit_imputer('miceclip')`, clipping only the imputed cells) and all networks.
- As in every earlier stage, `preprocess_v2`'s `drop_sparse` rule and one-hot category lists come from all 1112 rows' features (label-free).
- **Complete rows.** IICN needs fully observed training rows, and its discriminator must not see the mask. F3 has neither: no row is complete (WISC-IV, BMI, handedness score), and the `MISS_*` indicator columns are the mask itself. Even `drop_sparse=True` leaves 0 complete rows, because HANDEDNESS_SCORES (67 % missing) and HANDEDNESS_CATEGORY (29 %) are recorded at disjoint sites. Two feature sets were therefore used, both `preprocess_v2(clean_cats, derived, indicators=False, drop_sparse=True)`:
  - **F4c**: also drop the two handedness columns. 93 columns; 673 / 1112 rows complete, 131–137 of the 222 training rows per seed.
  - **F4h**: keep the handedness columns (99 columns), pre-filled with the training mean for IICN, so "complete" means complete on the core columns. The same rows are complete.
  - **F3** (with indicators): only the impute-then-classify ablations, to link to the earlier F3 results.
- **Protocols.**
  - `kfold` is the paper's k-fold CV ensemble inside the 222 training rows: 5 members, each early-stopped on its inner fold. Validation labels are not used at all.
  - `full` is the course-baseline protocol: trained on all 222 rows and early-stopped on validation, 5 network seeds averaged.
  - The configuration (IICN: 12; MLP: 2 learning rates) is chosen per seed by the inner OOF AUROC.
- **Networks.**
  - `paper 4×256`: IICN's UCI backbone.
  - `small 1×64`: one hidden layer of 64 units (the course-baseline MLP shape), generator 64-64. A sensitivity check for 222 rows.
  - The ablations ("Mean + MLP", "MICE-clip + MLP") use exactly the same classifier, optimiser, early stopping and ensembling as IICN.
- "Seeds up" and "p vs base" are against the course baseline per seed (.667 / .644 / .633 / .654 / .593, mean .638), with a paired t-test. "IICN − Mean" and "IICN − MICE" are paired over seeds against the ablation with the identical network (selected vs selected, default vs default).

### 3.2 Results

| arch | features | protocol | method | val AUROC | val acc | seeds up | p vs base | IICN − Mean (up, p) | IICN − MICE (up, p) |
|---|---|---|---|---|---|---|---|---|---|
| paper 4×256 | F4c | kfold | Mean + MLP | 0.632 ± 0.039 | 0.587 ± 0.038 | 3/5 | 0.74 |  |  |
| paper 4×256 | F4c | kfold | MICE-clip + MLP | 0.626 ± 0.036 | 0.588 ± 0.039 | 3/5 | 0.46 |  |  |
| paper 4×256 | F4c | kfold | IICN | 0.625 ± 0.041 | 0.585 ± 0.055 | 2/5 | 0.39 | -0.007 (2/5, 0.52) | -0.001 (3/5, 0.91) |
| paper 4×256 | F4c | kfold | IICN, default cfg (no tuning) | 0.623 ± 0.043 | 0.571 ± 0.049 | 2/5 | 0.46 | -0.007 (1/5, 0.45) | -0.001 (1/5, 0.87) |
| paper 4×256 | F4c | full | Mean + MLP | 0.630 ± 0.051 | 0.588 ± 0.029 | 3/5 | 0.74 |  |  |
| paper 4×256 | F4c | full | MICE-clip + MLP | 0.621 ± 0.047 | 0.586 ± 0.041 | 2/5 | 0.39 |  |  |
| paper 4×256 | F4c | full | IICN | 0.615 ± 0.060 | 0.589 ± 0.036 | 2/5 | 0.32 | -0.015 (2/5, 0.31) | -0.005 (3/5, 0.66) |
| paper 4×256 | F4c | full | IICN, default cfg (no tuning) | 0.609 ± 0.062 | 0.562 ± 0.036 | 2/5 | 0.23 | -0.020 (1/5, 0.22) | -0.017 (1/5, 0.21) |
| paper 4×256 | F4h | kfold | Mean + MLP | 0.624 ± 0.049 | 0.584 ± 0.040 | 3/5 | 0.55 |  |  |
| paper 4×256 | F4h | kfold | MICE-clip + MLP | 0.613 ± 0.050 | 0.576 ± 0.045 | 2/5 | 0.26 |  |  |
| paper 4×256 | F4h | kfold | IICN | 0.623 ± 0.034 | 0.580 ± 0.045 | 3/5 | 0.39 | -0.001 (3/5, 0.90) | +0.010 (3/5, 0.29) |
| paper 4×256 | F4h | kfold | IICN, default cfg (no tuning) | 0.618 ± 0.033 | 0.588 ± 0.050 | 2/5 | 0.28 | -0.014 (1/5, 0.06) | -0.008 (1/5, 0.22) |
| paper 4×256 | F4h | full | Mean + MLP | 0.623 ± 0.055 | 0.581 ± 0.044 | 2/5 | 0.52 |  |  |
| paper 4×256 | F4h | full | MICE-clip + MLP | 0.612 ± 0.054 | 0.576 ± 0.043 | 2/5 | 0.26 |  |  |
| paper 4×256 | F4h | full | IICN | 0.620 ± 0.061 | 0.586 ± 0.042 | 2/5 | 0.47 | -0.003 (2/5, 0.69) | +0.008 (4/5, 0.19) |
| paper 4×256 | F4h | full | IICN, default cfg (no tuning) | 0.612 ± 0.065 | 0.576 ± 0.072 | 2/5 | 0.30 | -0.016 (2/5, 0.26) | -0.007 (3/5, 0.55) |
| paper 4×256 | F3 | kfold | Mean + MLP | 0.627 ± 0.043 | 0.574 ± 0.045 | 2/5 | 0.54 |  |  |
| paper 4×256 | F3 | kfold | MICE-clip + MLP | 0.631 ± 0.032 | 0.584 ± 0.042 | 2/5 | 0.68 |  |  |
| paper 4×256 | F3 | full | Mean + MLP | 0.623 ± 0.049 | 0.573 ± 0.044 | 2/5 | 0.49 |  |  |
| paper 4×256 | F3 | full | MICE-clip + MLP | 0.632 ± 0.053 | 0.580 ± 0.055 | 3/5 | 0.80 |  |  |
| small 1×64 | F4c | kfold | Mean + MLP | 0.627 ± 0.039 | 0.576 ± 0.047 | 3/5 | 0.51 |  |  |
| small 1×64 | F4c | kfold | MICE-clip + MLP | 0.622 ± 0.039 | 0.577 ± 0.036 | 2/5 | 0.32 |  |  |
| small 1×64 | F4c | kfold | IICN | 0.615 ± 0.042 | 0.577 ± 0.056 | 2/5 | 0.19 | -0.011 (1/5, 0.06) | -0.007 (1/5, 0.15) |
| small 1×64 | F4c | full | Mean + MLP | 0.622 ± 0.042 | 0.585 ± 0.031 | 2/5 | 0.37 |  |  |
| small 1×64 | F4c | full | MICE-clip + MLP | 0.618 ± 0.044 | 0.586 ± 0.038 | 2/5 | 0.28 |  |  |
| small 1×64 | F4c | full | IICN | 0.621 ± 0.049 | 0.582 ± 0.033 | 2/5 | 0.38 | -0.001 (3/5, 0.86) | +0.003 (4/5, 0.31) |
| small 1×64 | F4h | kfold | Mean + MLP | 0.619 ± 0.036 | 0.582 ± 0.045 | 2/5 | 0.22 |  |  |
| small 1×64 | F4h | kfold | MICE-clip + MLP | 0.616 ± 0.040 | 0.583 ± 0.044 | 1/5 | 0.19 |  |  |
| small 1×64 | F4h | kfold | IICN | 0.614 ± 0.042 | 0.572 ± 0.037 | 2/5 | 0.28 | -0.005 (2/5, 0.65) | -0.002 (1/5, 0.81) |
| small 1×64 | F4h | full | Mean + MLP | 0.624 ± 0.046 | 0.586 ± 0.039 | 3/5 | 0.50 |  |  |
| small 1×64 | F4h | full | MICE-clip + MLP | 0.610 ± 0.045 | 0.575 ± 0.043 | 2/5 | 0.15 |  |  |
| small 1×64 | F4h | full | IICN | 0.624 ± 0.047 | 0.579 ± 0.042 | 2/5 | 0.47 | +0.000 (3/5, 0.93) | +0.014 (5/5, 0.01) |
| small 1×64 | F3 | kfold | Mean + MLP | 0.622 ± 0.032 | 0.579 ± 0.031 | 1/5 | 0.22 |  |  |
| small 1×64 | F3 | kfold | MICE-clip + MLP | 0.633 ± 0.033 | 0.593 ± 0.028 | 2/5 | 0.73 |  |  |
| small 1×64 | F3 | full | Mean + MLP | 0.620 ± 0.037 | 0.583 ± 0.033 | 3/5 | 0.31 |  |  |
| small 1×64 | F3 | full | MICE-clip + MLP | 0.628 ± 0.048 | 0.598 ± 0.044 | 3/5 | 0.64 |  |  |

References on the same seeds (validation): baseline zero fill + MLP .638 ± .028; MLP F3 + MICE .656; RF F3 + MICE-clip .673; CatBoost ≈ .687 (validation-selected); selection-free grand ensemble .685 ± .013.

### 3.3 Findings

- **IICN does not beat impute-then-classify with the identical network.**
  - Paper network: IICN − Mean + MLP is negative in 8 of 8 matched comparisons (−.001 to −.020; none significant).
  - Small network: −.011 to +.000.
  - Against MICE-clip + MLP the differences scatter around zero (−.017 to +.014). One comparison has p = .01 (small, F4h, `full`, +.014, 5/5 seeds), but the same pair under `kfold` is −.002. It is 1 of 16 tests, so I do not read it as an effect.
- **Every IICN variant is below the course baseline:** .609–.625 vs .638, 2–3/5 seeds up, paired p .19–.47.
- It is far below the project references: MLP F3 + MICE .656, RF .673, grand ensemble .685. The best IICN (.625 ± .041, paper network, F4c, `kfold`) is .060 below the grand ensemble.
- **The network recipe is itself weak on 222 rows.** The same 4×256 Adam MLP with mean or MICE imputation reaches only .61–.64 (F3 + MICE-clip .628–.640). The sklearn MLP reference reaches .656 on F3 + MICE: one hidden layer of 64, weight decay, accuracy-based early stopping.
  - At lr 1e-3 the classifier peaks after 25–50 iterations (≈ 7–15 epochs); at lr 1e-4 after ≈ 200.
  - So IICN's generator gets only 40–230 updates before the run is stopped. Without stopping, the classifier overfits.
- **ABIDE breaks the paper's assumptions:**
  - Missingness is site-driven, not MCAR. Handedness score and category are recorded at disjoint sites; IQ test types differ by site.
  - Complete rows exist only after dropping columns (673 / 1112 on F4c).
  - The `MISS_*` indicators must also be dropped. That costs little: alone they score .491 AUROC in the column-group analysis (`result_summary.json`), and F3 with them is no better here than F4c without them.
- Accuracy follows the same pattern: .56–.60 for every network here, vs .622 for the baseline (selected by validation accuracy).

## 4. What was not done

- The other Table 3 baselines (GAIN, SupMIWAE, LAC, CO†) and the paper's synthetic "Burger" and image experiments were not reimplemented. Only IICN and Mean were run, as asked.
- The authors' code is unavailable (404). Every unstated choice in section 1 could differ from theirs. Their exact preprocessing (one-row differences on Mammographic / Thyroid, the Hepatitis P_miss) could not be matched exactly.
- ABIDE: no ABIDE II, no test numbers. IICN was not added to the grand ensemble, since it is below every reference and below the course baseline.

## Files

Code (`final/repro/iicn/`, mirrored at `~/ailab_final/repro/iicn/` on UBAI):
- `iicn.py`: the IICN model (Algorithm 1), the same-network `PlainMLP` baseline, the grids (`GRID`, `MLP_GRID`), and `MinMax`.
- `uci_data.py`: loaders and preprocessing for the five UCI datasets. `python -I uci_data.py data_uci` prints the counts in 2.1.
- `run_uci.py`: Part 1, outer 5-fold CV with the inner 5-model ensemble and inner-OOF selection.
- `run_abide.py`: Part 2, F4c / F4h / F3, `kfold` / `full`, architecture `paper` or `small`.
- `diag_uci.py`, `diag_abide.py`: the sanity checks in 2.5 (the ABIDE one uses training rows only).
- `make_tables.py`: the markdown tables of this note (`python -I -X utf8 make_tables.py results/repro_iicn [uci|abide]`).
- `ubai/*.sbatch` (`uci`, `uci_r12`, `uci_r3`, `uci_r4`, `abide`, `abide_small`, `diag`) and `ubai/smoke.py`.
- `data_uci/`: the downloaded UCI / OpenML files (archive.ics.uci.edu, openml.org dataset 37).

Raw outputs (`final/results/repro_iicn/`):
- `uci_folds_all.csv` (rep 0, plus `thyroid_hypo`), `uci_folds_all_rep12.csv`, `uci_folds_all_rep3.csv`, `uci_folds_all_rep4.csv`: one row per (dataset, rep, outer fold, variant), with complete / incomplete / all test-fold accuracy and inner OOF accuracy.
- `abide_val_per_seed[_small].csv`, `abide_val_summary[_small].csv`: validation AUROC / accuracy per seed and summarised. They also hold every one of the 12 IICN configurations (`iicn_c<k>`), not used for selection.
- `abide_val_preds[_small].pkl`: validation and inner-OOF P(ASD) per member. **No test predictions.**
- `abide_feature_info.csv`: columns and complete rows per seed and feature set.
- `diag_uci.csv`, `diag_abide.csv`: the sanity checks.
- The UCI prediction pickles (`uci_preds_all*.pkl`, about 80 MB in total) stay on UBAI in `~/ailab_final/results/repro_iicn/`.
