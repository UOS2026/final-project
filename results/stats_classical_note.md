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

# Part 2: more classical methods (`scripts/run_stats2.py`, `results/stats2/`)

Same rules as part 1: everything is estimated on the training split, validation is only scored, test is never used.

New options:
- **Site handling.**
  - `none`
  - `combat`: ComBat-style harmonisation (Johnson et al. 2007).
    - Site location and scale come from the training residuals after removing the diagnosis effect, shrunk by empirical Bayes.
    - The same shift is applied to training and validation rows without their labels.
- **Imputation.** Median, MICE-clip, or `mi5`: 5 MICE posterior draws, with each model's probabilities averaged over the draws (Rubin-style pooling at the prediction level).

## Validation AUROC (best configuration per model)

| model | best variant | val AUROC | val acc |
|---|---|---|---|
| **quadratic-IQ GLM**: VIQ, FIQ, PIQ, mean FD + VIQ², FIQ², VIQ·FIQ (7 slopes) | F1 / median | **.679 ± .056** | **.644** |
| same model, average over all 12 feature / imputer / site variants (no selection) | — | .675 | — |
| spline additive model (part 1) | F1 / median | .660 ± .019 | .625 |
| QDA on VIQ, FIQ, PIQ, mean FD | F1 / MICE-clip / combat | .655 ± .049 | .605 |
| larger quadratic GLM: all IQ squares and products, FD², sex, age (13 slopes) | F3 / median | .653 ± .044 | .623 |
| Bayesian logistic, Cauchy(0, .25) priors (Gelman et al. 2008) | F1 / median / combat | .644 ± .024 | .616 |
| PLS-DA, 5 components | F1 / median / combat | .642 ± .016 | .624 |
| restricted cubic splines on IQ, FD, age + interactions, ridge | F1 / median | .641 ± .023 | .620 |
| Firth logistic on the AIC set | F3 / median | .637 ± .036 | .600 |
| GLMM with a random site intercept, AIC fixed set | F3 / median | .636 ± .034 | .597 |
| GLM with pairwise interactions of VIQ, FIQ, FD, age, sex | F3 / MICE-clip | .636 ± .022 | .611 |
| principal-component logistic regression, 5 PCs | F1 / MICE-clip | .636 ± .069 | .598 |
| kernel-density naive Bayes | F3 / median | .624 ± .088 | .582 |
| GLMM / Firth on the fixed clinical set | — | .620–.622 | .59 |

The quadratic GLM scores by seed: .617 / .729 / .644 / .745 / .660. It is good on average but unstable.

## What part 2 adds

### The IQ variance finding
- **ASD subjects spread much wider in IQ.**
  - On every training split, the SD of FIQ, VIQ and PIQ is about 15–18 in ASD and 11–13 in TC.
  - Levene p < .05 in 14 of 15 (seed × IQ) tests.
  - So ASD is more likely at both low and high IQ, not only at low IQ.
- **A linear GLM cannot express this, but squared IQ terms can.**
  - The likelihood-ratio test of the three quadratic terms gives p < .05 in 4 of 5 seeds.
  - In the interaction GLM, VIQ·FIQ is the only term significant in 3 of 5 seeds.
- **A 7-slope quadratic GLM is the best classical model** (.675–.679).
  - It comes within .01 of CatBoost (.687) and the grand ensemble (.685).
  - Its accuracy (.644) is higher than the grand ensemble (.623) and CatBoost (.612), but the seed-to-seed spread is large (SD .056).

### Exploratory blend with the grand ensemble
Averaging the rank of the quadratic-GLM predictions with the 1,914-config stage-3 grand ensemble gives .695 at weight .25 and .697 at weight .5.
- The quadratic-GLM input is the average of all 12 variants, so no variant was chosen.
- It is better in only 3 of 5 seeds (paired p = .26 / .45), so it is not a reliable gain.

### Methods that did not help
- **Site random effects (GLMM)** add nothing over the plain GLM (.620 vs .623): once IQ and motion are in the model, site carries little information.
- **ComBat harmonisation** does not help on average (mean val AUROC over all configurations .613 vs .614 without it).
- **Multiple imputation** (`mi5`, pooled) is slightly worse than a single imputation (.607 vs .614–.618).
- **Firth correction** changes almost nothing. With 222 subjects and 7–15 predictors, there is no separation to correct.

## Files
`results/stats2/`:
- `stats2_val.csv`: one row per model × configuration × seed.
- `stats2_preds.pkl`: keys `(feat, 'imp|harm', model, hp_json, seed)` → `(val_prob, None)`.
