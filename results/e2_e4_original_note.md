# E2 / E4 first pass on the original inputs (validation only)

Run 2026-11-25 for the progress report. Committed 2026-12-01 on branch `myeonghee`.
- **Validation only.** All numbers are validation AUROC, seeds 0–4, inductive. **No test numbers.**
- **Original inputs.** These runs use the original notebook inputs, not the leak-free ones: they predate the 11-28
  leakage decision. The leak-free E2 rerun is in `e2_leakfree_note.md`.
- **E4 status.** E4 belongs to 김동윤. The FD-control and SHAP numbers below are a first pass for the progress report
  only. They are kept here so that the E4 issue can build on them or replace them.

## E2 (Q1): extra missingness, original inputs (`scripts/e2_robust.py`, `results/e2_original/`)

**Masking.** Same as the leak-free rerun (MCAR / site-block / MNAR, r = .2 / .4 / .6, observed numeric cells, same
random streams).

**Models.**
- baseline: zero + MLP on F0
- MICE-clip + RF on F3
- MissForest + RF on F3
- median + RF on F3
- native-NaN HistGB on F3
- GRAPE: G2, 400 epochs fixed, r = 0 and .4 only

All configurations are fixed, with no selection.

**Results.**
- MissForest + RF stays above the baseline in all 9 settings.
  - By +.03–.04 under MNAR, where zero fill errs most (IQ error 76–77 points vs 6–13).
  - By < .01 at r = .6 under MCAR and site-block.
- MissForest has the lowest IQ error everywhere.
- Native-NaN HistGB is the weakest.
- GRAPE drops like the trees (.659 → .628 / .631 / .652 at r = .4) and stays .006–.016 below MissForest + RF.
- Figure: `figures/fig_e2_robustness_original.{pdf,png}`.

**Known gap.** `rmse_val` is empty under site-block when a column loses every value. Fixed in `run_e2_leakfree.py`.

## E4 first pass (Q3): head motion and SHAP, original inputs (`scripts/e4_fd_shap.py`, `results/e4_original/`)

**Variants** (F3 + MICE-clip; models: RF and the 4-model average of RF, ET, HistGB and LR):
- drop the 3 FD columns
- regress FD out of every numeric column, fit on the training rows
- drop all MRI QC metrics
- FD alone

**Results.**
- FD alone gives .54–.61.
- Dropping FD changes AUROC by −.004 (RF) and −.005 (average). Regressing FD out gives +.005 (RF) and −.001
  (average), with p > .6.
- So the original-input gain is not a motion artefact.
- The group-drop analysis of `run_val_groups.py` (RF leaf 1, MICE, imputation after column removal) gives −.014 for
  motion and −.027 for all QC. The two pipelines bracket the effect.
- RF TreeSHAP on validation rows:
  - IQ 59 % (top: FIQ, VIQ−PIQ, VIQ, WISC-IV subscores)
  - other MRI QC 19 %
  - demographics 10 %
  - FD 7 %
  - QC verdicts, missingness flags and site ≤ 3 % each
- Not yet done:
  - SHAP on the leak-free candidates
  - an FD-matched subsample check
  Both are left to the E4 issue.
