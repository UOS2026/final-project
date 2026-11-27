# Classical statistics results note (validation only, inductive)

Question: how far do classical statistical methods go, without neural nets, trees or foundation models?

Script: `scripts/run_stats.py`. Outputs are in `results/stats/`.

## Setup
- Splits come from `random_split(1112, seed)`, seeds 0–4.
- Everything is estimated on the 222 training subjects of each seed:
  - imputation;
  - standardisation;
  - univariate tests;
  - variable selection;
  - coefficients.
- Validation is only scored. Test is never used.
- Features: F1 (clean) and F3 (clean + missingness flags + derived IQ differences).
- Imputers: median and MICE-clip.
- Univariate tests:
  - continuous columns: Welch t-test, with Cohen's d;
  - binary columns: Fisher exact test;
  - multiple testing: BH-FDR.
- Columns observed in fewer than half of the training rows are not tested and not given to the GLM, LDA or QDA. This covers WISC-IV, BMI and AGE_AT_MPRAGE.
- GLMs are fit by maximum likelihood (IRLS). Their coefficients have Wald standard errors.

## Validation AUROC
Each row shows the best configuration of that model, ranked by mean val AUROC. This is the same optimistic rule as in the other notes.

| model | features / imputer | val AUROC | val acc |
|---|---|---|---|
| additive logistic model, B-splines + elastic net | F1 / median | **.660 ± .019** | .625 |
| adaptive lasso (Zou 2006) | F1 / median | .646 ± .015 | .610 |
| lasso / elastic-net logistic | F1 / median | .643 | .604–.615 |
| ridge logistic | F3 / median | .635 ± .022 | .591 |
| stepwise GLM, AIC (12 variables on average) | F3 / median | .632 ± .040 | .603 |
| fixed clinical GLM: age, sex, FIQ/VIQ/PIQ, mean FD, eyes, handedness | F3 / MICE-clip | .623 ± .012 | .586 |
| GLM on FDR-significant columns (q < .2) | F3 / MICE-clip | .617 ± .073 | .601 |
| naive Bayes, QDA, LDA (on q < .1 columns) | — | .601–.614 | .55–.60 |
| stepwise GLM, BIC (2.6 variables on average) | F3 / median | .599 ± .065 | .581 |
| selection-free average of all 132 statistical configurations | — | .655 ± .019 | — |
| *reference: notebook baseline MLP* | F0 / zero | .638 | .622 |
| *reference: CatBoost; grand ensemble* | F3 | *.687; .685* | — |

## What the statistics say
- Only three signals hold up within 222 training subjects:
  1. **VIQ.** ASD is lower, d ≈ −.44. FDR q < .10 in 3 of 5 seeds. BIC/AIC stepwise pick it in 4 of 5 seeds.
  2. **FIQ.** d ≈ −.36. q < .10 in 2 of 5 seeds.
  3. **Head motion** (mean FD, % FD). ASD moves more, d ≈ +.31. In the fixed GLM, the OR per SD is about 1.5, with p < .05 in 3 of 5 seeds.
- In the fixed GLM, FIQ, VIQ and PIQ are strongly collinear, so none of them is significant on its own.
- Sex, age, handedness and eye status have ORs of 0.91–1.13. They are not significant in most seeds; sex and eye status reach p < .05 in 1 of 5.
- Variable selection is unstable at n = 222.
  - The FDR GLM's val AUROC ranges from .53 to .71 across seeds.
  - BIC picks a different set of 2–3 columns on every seed.
  - Penalised models are more stable than hard selection (SD .015–.02 vs .04–.07).
- Classical models reach about .60–.66.
  - The best ones, the spline additive model and adaptive lasso, beat the baseline MLP (.638).
  - They stay .02–.03 below the tree models and the grand ensemble.
  - Splines beat the linear models (.660 vs .643), and stage 12's GAM scored .656. Both point to non-linear effects. The extra .02–.03 that trees gain probably comes from interactions, but this was not tested here.

## Files
`results/stats/`:
- `stats_val.csv`: one row per model × configuration × seed. It includes the columns each GLM used.
- `stats_preds.pkl`: keys `(feat, imp, model, hp_json, seed)` → `(val_prob, None)`.
- `stats_univariate.csv`: the univariate tests of every seed, training rows only.
- `stats_glm_coefs.csv`: GLM coefficients and standard errors.
