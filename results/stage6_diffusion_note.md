# Stage 6 results note: tabular diffusion with an MLP denoiser (validation only)

Written 2026-11-25 13:20. All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers** appear here.
Code is in `scripts/diffusion_tab.py`. Runners are `run_val_improve.py` (imputer `diff`, group `aug:<imp>`) and `ubai/diff_*.sbatch` / `aug_cpu.sbatch`.

## 6a. Diffusion imputer (CSDI-style, Tashiro et al., NeurIPS 2021, with an MLP denoiser)

- **Training.** Label-free, on the training rows of each seed only. Each step hides a random share of a row's observed cells, noises them and trains the network to predict the noise from the remaining observed cells (values plus mask). Cosine schedule, T = 100.
- **Inference.** Each row is conditioned on its own observed cells only. Its missing cells are the mean of 10 reverse-process samples, using x0-clipped DDPM steps.
- **Tuning.** Label-free, using no labels and no validation rows: hide 10 % of the observed training cells and score the RMSE on them, over seeds 0–2.

| imputer | held-out RMSE on hidden training cells |
|---|---|
| MICE-clip | **.0735** |
| MissForest | .0761 |
| diffusion, 12000 steps, hidden 512 (chosen) | .134 |
| diffusion, 4000 steps | .159 |
| diffusion + CSDI "historical" masks | .135–.185 (no help) |
| median | ≈ .24 |

Classification uses the stage-3 / 3c model grids, 405 configurations per seed. "Plain avg" is the average of the same 405 configurations under each imputer.

| imputer | plain avg val AUROC | seeds up | mean single config |
|---|---|---|---|
| MissForest | .685 ± .015 | 5/5 | .651 |
| MICE | .680 ± .014 | 5/5 | .649 |
| MICE-clip | .679 ± .017 | 5/5 | .649 |
| **diffusion** | **.678 ± .025** | 4/5 | .645 |
| median | .676 ± .011 | 5/5 | .641 |
| GRAPE imputer | .675 ± .018 | 5/5 | .646 |

- The diffusion imputer reconstructs worse than MICE (RMSE .134 vs .074) but classifies the same: .678 vs .679, paired p = .86.
- This confirms stage 3: once a reasonable imputer is used, the imputer choice moves AUROC by about .01. The imputation is not the bottleneck.

## 6b. Diffusion data augmentation (TabDDPM-style, Kotelnikov et al., ICML 2023)

- **Generator.** A class-conditional Gaussian DDPM with an MLP denoiser, trained on the imputed training rows of the seed only (MICE-clip or MissForest).
- **Synthetic rows.** Drawn with the training class ratio, at 1× or 2× the number of training subjects. One-hot blocks are snapped to the arg-max and flags rounded.
- **Classifiers.** The 9 learning-curve configurations (CatBoost ×2, RF, ET, XGB, LGBM, MLP, LR), trained on real plus synthetic rows.
- **Baseline.** SMOTE with the same ratios.
- **Sanity check.** Synthetic column means match the real ones (mean absolute difference .027). Column sd is about half the real one, so the samples are somewhat under-dispersed.

| augmentation | ensemble val AUROC | vs none |
|---|---|---|
| none | **.685 ± .018** | — |
| SMOTE ×1 / ×2 | .668 / .668 | −.017 (p = .10 / .06) |
| diffusion ×1 / ×2 | .680 / .676 | −.004 / −.008 (p = .37 / .18) |

- Diffusion beats SMOTE but does not beat no augmentation.
- Synthetic rows from 222 subjects carry no information beyond those subjects. The gains in the learning curve came from new real subjects.
- Validation accuracy moves from .625 to .633–.638, a small change and not tested.

## Files (final/results/)

- `diff_imp/cpu_diff.csv`, `cpu3c_diff.csv` and `*_preds.pkl` (imputer)
- `aug/aug_{miceclip,missforest}.csv` and `*_preds.pkl` (augmentation; no OOF predictions)
- The tuning logs are on UBAI in `~/ailab_final/logs/abide_difftune-1090564.out`.
