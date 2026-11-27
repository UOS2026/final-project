# AugMask reproduction and ABIDE application (ABIDE: validation only)

Written 2026-11-27 by the AugMask reproduction session.
Paper: Kim, Park & Lee, "AugMask: Training Diffusion Models on Incomplete Tabular Data via Stochastic Augmentation and Masking", ICML 2026 (arXiv 2606.03347). Official code: github.com/normal-kim/AugMask, release 0.1.2 (commit 26185e0), MIT.

Part 1 uses the paper's own UCI benchmarks; its numbers are the paper's evaluation, scored on the UCI test splits. Part 2 is ABIDE: all numbers are **validation** AUROC / accuracy, mean ± sd over `random_split` seeds 0–4. Everything is fit on the 222 training rows only. **No ABIDE test number was computed.**

## Part 1. Reproducing the paper's own results

### What was run

- **Code.** Upstream `augmask/` read before running. It downloads the UCI tables from archive.ics.uci.edu and checks them by sha256; nothing else touches the network. The upstream test suite passes (49 passed, 2 skipped).
- **Environment.** Own venv on UBAI (`~/ailab_final/repro/augmask/venv`, on top of the w9g conda env that supplies torch).
  - Pins from `environment.yml`: numpy 1.26.4, pandas 2.2.3, scikit-learn 1.6.1, lightgbm 4.6.0, xgboost 2.1.4 (`xgboost-cpu`), sdmetrics 0.17.1.
  - Deviations: Python 3.12 (pinned 3.10), torch 2.6.0+cu124 (2.2.2+cu121), scipy 1.15.3 (1.11.4 does not resolve with sdmetrics on Python 3.12).
  - GPU: one RTX A6000 per job. Two runs share it at a time (four in the follow-up job), so the run times are not benchmarks.
- **Command.** `python -m augmask.run --dataset <d> --mechanism mcar --p 0.5 --seed <s> --method <m> --fills <f>`, with the release defaults (30k steps, batch 4096, paper Appendix C.6 configurations).
- **Two fill settings:**
  - `--fills 5`: the release default, which produced the README reference table. Used for the README check.
  - `--fills 1`: one fixed LGBM-S fill, the paper's setting. Used for the core claim on Magic.
- **Metrics.** Shape, Trend, α-Precision, β-Recall and Utility, ×100. Utility is the TSTR XGBoost AUROC on the UCI test split divided by TRTR.
- **Not comparable to the paper's tables.** The paper reports ranks over 6 datasets × 5 rates × 3 seeds (Table 3), and per-dataset means over the 5 rates (Appendix D.2). It has no single-rate numbers. Its data pipeline also differs from the release, by the README's own note. So the single-seed, 50 % numbers here are compared with the **README** table, and only the **direction** of the claim is compared with the paper.

### 1a. README check: Adult, MCAR 50 %, seed 0, `--fills 5`

| method | Shape | Trend | α-Precision | β-Recall | Utility |
|---|---|---|---|---|---|
| TabDiff + AugMask, this run | 99.1 | 97.7 | 99.5 | 44.9 | 98.2 |
| TabDiff + AugMask, README | 99.1 | 97.8 | 99.4 | 45.4 | 97.7 |
| CDTD + AugMask, this run | 98.9 | 97.2 | 97.6 | 45.7 | 98.1 |
| CDTD + AugMask, README | 98.9 | 97.2 | 97.3 | 46.0 | 97.9 |
| TabDiff + AugFull, this run | 97.0 | 94.1 | 97.9 | 36.2 | 97.5 |
| TabDiff + AugFull, README | 97.1 | 94.2 | 98.1 | 36.5 | 97.2 |
| TabDiff + NoAug, this run | 81.2 | 72.5 | 51.1 | 16.0 | 96.5 |
| TabDiff + NoAug, README | 81.0 | 72.3 | 50.8 | 15.9 | 95.1 |

- Every number is within ±0.5 of the README, except NoAug Utility (+1.4). The small gaps fit the different torch / CUDA / GPU, since the runs are not bit-reproducible across hardware.
- **Verdict: reproduced.**

### 1b. Core claim on Magic: AugMask > AugFull > NoAug (MCAR 50 %, `--fills 1` as in the paper)

TabDiff and CDTD use seeds 0–2 (mean ± sd); TabDDPM and MeanMask use seed 0 only. The MCAR masks and the LGBM-S fill are shared by all methods of a seed.

| method | Shape | Trend | α-Precision | β-Recall | Utility | mean of 5 |
|---|---|---|---|---|---|---|
| TabDiff + NoAug | 76.6 ± 0.2 | 87.9 ± 0.5 | 58.9 ± 0.4 | 14.0 ± 0.6 | 91.1 ± 2.5 | 65.7 |
| TabDiff + MeanMask (seed 0) | 92.7 | 95.9 | 88.2 | 26.3 | 94.3 | 79.5 |
| TabDiff + AugFull | 96.1 ± 0.1 | 97.1 ± 0.1 | 91.7 ± 0.6 | 41.0 ± 0.9 | 96.4 ± 0.6 | 84.5 |
| **TabDiff + AugMask** | **98.1 ± 0.2** | **97.8 ± 0.3** | **98.5 ± 0.4** | **45.9 ± 0.8** | **97.2 ± 0.5** | **87.5** |
| CDTD + NoAug | 75.7 ± 0.1 | 87.8 ± 0.2 | 57.0 ± 0.8 | 15.1 ± 0.2 | 91.6 ± 1.0 | 65.4 |
| CDTD + MeanMask (seed 0) | 91.9 | 95.4 | 90.9 | 34.6 | 93.7 | 81.3 |
| CDTD + AugFull | 95.4 ± 0.2 | 96.4 ± 0.3 | 90.6 ± 0.5 | 44.0 ± 0.5 | 96.0 ± 0.5 | 84.5 |
| **CDTD + AugMask** | **96.8 ± 0.2** | **97.1 ± 0.3** | **98.7 ± 0.5** | **45.9 ± 0.4** | **97.0 ± 0.3** | **87.1** |
| TabDDPM + NoAug (seed 0) | 79.6 | 83.7 | 60.9 | 13.1 | 85.2 | 64.5 |
| TabDDPM + AugFull (seed 0) | 96.1 | 94.0 | 92.4 | 39.3 | 96.3 | 83.6 |
| TabDDPM + AugMask (seed 0) | 97.1 | 93.4 | 95.6 | 40.4 | 97.4 | 84.8 |

Metric-by-metric ordering per seed:

| backbone | seeds | AugMask > AugFull | AugFull > NoAug |
|---|---|---|---|
| TabDiff (Magic) | 0, 1, 2 | 5/5 metrics on every seed | 5/5 on every seed |
| CDTD (Magic) | 0, 1, 2 | 5/5 on every seed | 5/5 on every seed |
| TabDDPM (Magic) | 0 | 4/5 (Trend 93.4 vs 94.0) | 5/5 |
| TabDiff (Adult, `--fills 5`) | 0 | 5/5 | 5/5 |

The paper's Appendix D.2 gives Magic α-Precision as a mean over the 5 rates, not at 50 %, so it is shown only for orientation. NoAug / AugFull / AugMask there are TabDiff 59.0 / 93.3 / 97.8, CDTD 62.6 / 93.5 / 97.6 and TabDDPM 74.5 / 83.4 / 90.0. Here, at 50 %: 58.9 / 91.7 / 98.5, 57.0 / 90.6 / 98.7 and 60.9 / 92.4 / 95.6.

Fill setting on Magic, seed 0, TabDiff (`--fills 1` vs `--fills 5`):
- AugMask: mean of 5 is 87.5 vs 86.4, β-Recall 46.1 vs 41.3.
- AugFull: mean of 5 is 84.4 vs 84.5.
- So the paper's single fill was at least as good here. That agrees with the paper's ablation (cycling cached fills lowered β-Recall), not with the README's preference for 5 fills. It is one seed at one rate.

### Verdicts (part 1)

| claim | verdict |
|---|---|
| README reference numbers (Adult 50 %, TabDiff / CDTD + AugMask, TabDiff AugFull / NoAug) | **Reproduced**, within ±0.5 on all metrics but one (NoAug Utility +1.4) |
| AugFull ≫ NoAug (sampling the missing inputs instead of mean-filling) | **Reproduced**, large: the mean of 5 metrics rises by about +19 points on Magic for all three backbones, and by +21 on Adult (TabDiff) |
| AugMask > AugFull for TabDiff and CDTD | **Reproduced on Magic 50 %**: every metric, every seed. The margin is +3.0 (TabDiff) and +2.6 (CDTD) on the mean of 5, driven by α-Precision (+7 to +8) and β-Recall (+2 to +5). The seed-to-seed sd is ≤ 0.9. |
| AugMask ≈ AugFull for TabDDPM (paper ranks 7.0 vs 7.5) | **Consistent**: AugMask better on 4 of 5 metrics (Trend slightly worse), mean of 5 +1.2, one seed |
| The Table 3 ranks themselves | **Not tested**: they need 6 datasets × 5 rates × 3 seeds |
| Also seen: MeanMask (loss masking with mean fills) sits between NoAug and AugFull | Consistent with the README table |

## Part 2a. LGBM-S as a stochastic, inductive imputer for ABIDE

### Setup

- **Features.** F3 (`preprocess_v2`: clean categories, missingness flags, derived IQ gaps). It has 39 numeric columns (min-max scale), 12 one-hot blocks and 46 `MISS_` flags.
- **Augmenter.** The official `augmask.augment.LGBMSAugmenter` (Algorithm 1, paper hyper-parameters: 31 leaves, lr .1, 50 trees, smoothing α = .05). It is fit on the training rows of the seed only.
  - Numeric columns are quantile-normal transformed with the paper's encoder (`NumQuantile`, fit on the observed training values). The fills go back through the inverse transform, so they stay inside the training range.
  - Each one-hot block becomes one categorical column (code −1 = missing).
  - The `MISS_` flags are not augmenter inputs, because LGBM-S adds its own mask indicators. They stay unchanged.
- **Draws.** Draw k = 0…9 is `LGBMSAugmenter(seed=42+seed, draw=k)`. It fills the missing training and validation cells. The test rows are never imputed.
- **Students.** The stage-11 students (CatBoost, RF, ET, XGB, LGBM, LR; `run_stage11_synth.fit_student`). Each student is fit once per draw. The boosters early-stop on the validation rows of the same draw, as in stage 3. Validation probabilities are averaged over the first M draws (M = 1, 5, 10). The "ensemble" is the plain average of the 6 students.
- **References on the same students and seeds:**
  - MICE-clip and MissForest (single imputation). These reproduce the stage-11 `F3|none` rows exactly: the largest difference per (student, seed) is 0.
  - LGBM mean: the same LightGBM models without sampling (numeric = μ, categorical = arg-max). This is an ablation, not in the paper.
  - MICE posterior draws (`micepost<k>`, M = 1, 5, 10): the classical stochastic multiple imputation.

### Results (ensemble of the 6 students)

Baseline per-seed val AUROC: .667 / .644 / .633 / .654 / .593 (mean .638). The paired t-test is over the 5 seeds (df = 4) against the same 6 students with MICE-clip.

| imputer | val AUROC | val acc | seeds up | Δ vs MICE-clip | paired p | seeds > MICE-clip |
|---|---|---|---|---|---|---|
| MICE-clip | .675 ± .021 | .616 ± .017 | 4/5 | — | — | — |
| MissForest | .681 ± .012 | .629 ± .017 | 5/5 | +.007 | .24 | 4/5 |
| LGBM mean (no sampling) | .672 ± .016 | .622 ± .012 | 4/5 | −.003 | .53 | 2/5 |
| **LGBM-S, M = 1** | .679 ± .026 | **.644 ± .016** | 4/5 | +.004 | .72 | 3/5 |
| **LGBM-S, M = 5** | .680 ± .012 | .634 ± .016 | 4/5 | +.005 | .61 | 3/5 |
| **LGBM-S, M = 10** | **.681 ± .012** | .635 ± .013 | 5/5 | +.006 | .48 | 3/5 |
| MICE posterior, M = 1 | .624 ± .037 | .594 ± .030 | 3/5 | −.051 | .06 | 1/5 |
| MICE posterior, M = 5 | .662 ± .025 | .616 ± .019 | 3/5 | −.013 | .35 | 2/5 |
| MICE posterior, M = 10 | .669 ± .021 | .624 ± .014 | 3/5 | −.006 | .64 | 3/5 |
| LGBM-S with variance correction, M = 1 (follow-up) | .673 ± .030 | .630 ± .022 | 4/5 | −.002 | .90 | 2/5 |
| LGBM-S with variance correction, M = 5 | .678 ± .014 | .633 ± .009 | 5/5 | +.003 | .69 | 2/5 |
| LGBM-S with variance correction, M = 10 | .679 ± .013 | .638 ± .017 | 4/5 | +.005 | .61 | 3/5 |
| MICE-clip + MissForest (= stage 11 "none", 12 members) | .684 ± .016 | .635 ± .019 | 5/5 | +.010 | .04 | 5/5 |
| MICE-clip + MissForest + LGBM-S M = 10 (18 members; vs stage-11 "none": +.001, p = .58) | .685 ± .014 | .636 ± .031 | 5/5 | +.010 | .07 | 5/5 |
| Reference: selection-free grand ensemble (stage 3 + 3b + 3c) | .685 ± .013 | .623 ± .021 | 5/5 | | | |

Per-seed AUROC: MICE-clip .680 / .642 / .695 / .689 / .669; LGBM-S M = 10 .668 / .676 / .690 / .696 / .676.

Other paired comparisons (5 seeds):
- LGBM-S M = 10 vs MissForest: −.000 (p = .93).
- LGBM-S vs LGBM mean (the effect of sampling): +.008 / +.008 / +.009 for M = 1 / 5 / 10 (p = .46 / .15 / .09).
- Accuracy, LGBM-S vs MICE-clip: +.028 / +.018 / +.019 for M = 1 / 5 / 10 (p = .05 / .15 / .13).

Mean val AUROC per student:

| imputer | CatBoost | RF | ET | XGB | LGBM | LR |
|---|---|---|---|---|---|---|
| MICE-clip | .680 | .668 | .661 | .661 | .664 | .634 |
| MissForest | .687 | .674 | .653 | .664 | .672 | .648 |
| LGBM mean | .667 | .661 | .649 | .659 | .657 | .633 |
| LGBM-S, M = 1 | .664 | .659 | .661 | .651 | .658 | .634 |
| LGBM-S, M = 10 | .698 | .666 | .657 | .673 | .672 | .636 |
| MICE posterior, M = 10 | .687 | .661 | .646 | .669 | .669 | .619 |

Over all 30 (seed, student) pairs, LGBM-S M = 10 vs MICE-clip is +.0055 (18/30 better, p = .23).

### Label-free check of the fills (training rows only)

- **Method.** Hide 10 % of the observed numeric training cells and score the RMSE on the min-max scale. Seeds 0–2, about 480 cells each.
- **Which columns this covers.** Most hidden cells fall in the well-observed QC columns (anat_* / func_*, 99 % observed).
- **Spread.** The spread of a stochastic imputer is the sd across its 10 draws, averaged over cells. It is given for the hidden cells and for the cells that are really missing in the training rows (about 3.7k per seed, mostly the sparse WISC / BMI / MPRAGE-age / handedness columns).

| imputer | RMSE on hidden cells | spread, hidden cells | spread, really missing cells |
|---|---|---|---|
| MissForest | **.082 ± .013** | — | — |
| MICE posterior, mean of 10 draws | .093 ± .009 | | |
| MICE-clip | .097 ± .015 | — | — |
| LGBM-S with variance correction, mean of 10 draws | .103 ± .002 | | |
| LGBM-S, mean of 10 draws | .104 ± .003 | | |
| LGBM mean | .105 ± .003 | — | — |
| LGBM-S, single draw | .109 ± .006 | .018 | .116 |
| LGBM-S with variance correction, single draw | .115 ± .011 | .034 | .179 |
| MICE posterior, single draw | .127 ± .005 | .078 | .254 |

### Findings

- **LGBM-S as an imputer ties with MissForest and is not better than MICE-clip in a significant way.** M = 10 gives .681 ± .012 (5/5 seeds up), +.006 over MICE-clip (p = .48, 3/5 seeds) and the same as MissForest (.681). The imputer moves AUROC by less than .01 again, as in stages 3, 4 and 6.
- **Averaging over draws matters, not single draws.** One draw (M = 1) has the same mean but twice the sd (.026). The single-draw ensemble AUROC on seed 4 ranges from .593 to .699 over the 10 draws. M = 5–10 removes this lottery.
- **Sampling helps a little over the conditional mean** (+.009 at M = 10, p = .09). That is the direction the paper argues ("a missing entry is unrealised data, sample it"), but it is not significant with 5 seeds.
- **LGBM-S is under-dispersed on the well-observed columns.**
  - On the hidden QC cells its draws spread by sd .018, while its error is about .10. A calibrated sampler would spread about as much as it errs; the MICE posterior spreads .078.
  - The variance model regresses log r² on the in-sample residuals of a 50-tree booster. That shrinks the residuals, and the log fit carries the known downward bias.
  - On the sparsest columns (WISC, BMI, MPRAGE age) only about 10–20 training rows are observed, at or below `min_child_samples` = 20, so the booster can hardly split. There the fill is close to the column mean plus noise. Over all missing cells the spread is .116.
  - So on 222 rows, LGBM-S acts like a jittered conditional mean where data are plentiful and like a narrowed marginal where they are not. It is not a posterior draw.
  - This is why M = 1 LGBM-S is far better than M = 1 MICE posterior (.679 vs .624): the posterior draws of a BayesianRidge MICE on 222 × 161 cells are very wide (spread .254 on the missing cells).
- **Widening the fills does not help (follow-up).** The README's optional correction, `log_var_offset = LOG_CHI2_BIAS`, roughly doubles the spread (.018 → .034 on hidden cells, .116 → .179 on missing cells). It gives .679 ± .013 at M = 10, against .681 uncorrected, so no gain.
- **LGBM-S is a worse point imputer** (RMSE .104–.109 vs MissForest .082) but classifies as well. As in stage 6, reconstruction quality does not drive validation AUROC.
- **It adds nothing to the ensembles.** Added to the 12 stage-11 students it gives .685 vs .684 (p = .58), equal to the grand ensemble (.685 ± .013).
- **Accuracy.** LGBM-S has the highest accuracy of the single-imputer rows (.635–.644 vs .616 for MICE-clip; p = .05 at M = 1, .13 at M = 10). This was not a planned endpoint, and the rows were not corrected for multiple comparisons.
- **The best single student here** is CatBoost on LGBM-S M = 10 (.698). It was picked after seeing 54 student × imputer cells on validation, so it is optimistic. It is not a recommendation.

## Part 2b. TabDiff + AugMask as a generator of synthetic training rows

### Setup

- **Data.** The generator is trained on the 222 training rows of each seed only. Its table has 39 numeric F3 columns and 59 categorical columns:
  - the DX label (always observed), so labels come out of the generator;
  - the 12 categorical columns (missing = masked);
  - the 46 `MISS_` flags as 0/1 columns (always observed), so the generator also produces a missingness pattern.
- **Encoding and model.** Numeric columns use the paper's pipeline: quantile-normal, LGBM-S fill, standardise on the observed entries. The model is the official `augmask.models.tabdiff.TabDiff` in its paper configuration (30k steps, batch = all 222 rows).
- **Two generators:**
  - **AugMask**: LGBM-S fills (5 alternated, the release default), loss on observed entries.
  - **NoAug**: mean / mode fill, loss on everything (the paper's plain baseline).
- **Synthetic rows.** 5 × 222 per seed, mapped back to F3; the generated flags become the `MISS_` columns.
- **Labels.** Either the generated DX ("gen") or P(ASD) from the stage-11 teacher, fit on the real MICE-clip training rows ("teacher", soft labels as two weighted copies).
- **Training the students.** Real rows are MICE-clip imputed. Students and early stopping are as in stage 11, so "none" equals the MICE-clip row of part 2a (.675).
- **Cost.** About 30 min of GPU time per generator (8 trainings in parallel on one A10).

### Results (ensemble of the 6 students)

| variant | val AUROC | val acc | seeds up | Δ vs none | paired p | seeds > none | stage 11, same variant with its MLP TabDDPM (MICE-clip students) |
|---|---|---|---|---|---|---|---|
| none (real MICE-clip rows only) | .675 ± .021 | .616 ± .017 | 4/5 | — | — | — | .675 |
| AugMask, gen labels, ×1 | .662 ± .016 | .608 ± .015 | 4/5 | −.013 | .10 | 1/5 | .670 |
| AugMask, gen labels, ×5 | .651 ± .025 | .599 ± .034 | 4/5 | −.024 | .10 | 1/5 | .659 |
| AugMask, teacher labels, ×1 | .670 ± .022 | .614 ± .027 | 4/5 | −.005 | .05 | 1/5 | .673 |
| AugMask, teacher labels, ×5 | .676 ± .026 | .616 ± .024 | 4/5 | +.002 | .75 | 3/5 | .676 |
| NoAug, gen labels, ×1 | .663 ± .026 | .606 ± .017 | 4/5 | −.012 | .22 | 2/5 | |
| NoAug, gen labels, ×5 | .659 ± .032 | .608 ± .015 | 5/5 | −.016 | .28 | 2/5 | |
| NoAug, teacher labels, ×1 | .673 ± .026 | .615 ± .018 | 4/5 | −.002 | .67 | 2/5 | |
| NoAug, teacher labels, ×5 | .676 ± .026 | .629 ± .029 | 5/5 | +.001 | .85 | 3/5 | |

Stage 11's ".684" is the 12-member ensemble of the MICE-clip **and** MissForest students. The matched 6-student MICE-clip number is .675, and that is the reference used here.

Label-free checks against the real training rows (mean over seeds):

| check | AugMask | NoAug |
|---|---|---|
| mean absolute difference of the F3 column means | .019 | .022 |
| median column sd ratio (synthetic / real) | 1.02 | 0.99 |
| median distance to the closest real training row: synthetic rows | 1.76 | 1.74 |
| the same for real validation rows | 0.78 | 0.78 |
| share of synthetic rows closer than the median validation row | .001 | .000 |
| generated P(ASD) (real .496) | .477 | .471 |

### Findings

- **No gain.**
  - With generator labels, the synthetic rows hurt: −.012 to −.024, worse with ×5, the same pattern as stages 6b and 11.
  - With teacher labels, they are neutral: +.001 / +.002 at ×5.
  - AugMask vs NoAug makes no difference here: .662 vs .663 (gen ×1) and .676 vs .676 (teacher ×5).
  - TabDiff + AugMask does not beat stage 11's simpler MLP TabDDPM trained on imputed rows.
- **No memorisation, but low fidelity.**
  - The synthetic rows are 2.3 times farther from the training rows than real validation rows are, and only 0.1 % are closer than a typical validation row.
  - The flag shares and site shares are reproduced: WISC flagged in 96 % of rows vs 95 % real.
  - The numeric columns are about 1.3–1.5 times too wide against the observed training values, with too much mass at the training minimum / maximum (for example func_mean_fd: 90th percentile .47 vs .19 real). Both generators show this.
  - A likely contributor is the release encoder: for 222 rows it uses 10 quantiles (n // 30, floor 10), which gives coarse tails. This was not tested.
- **AugMask's selling point did not show up.** On UCI tables, NoAug collapses the missing entries onto the fill value. On ABIDE, NoAug did not visibly collapse: the most common synthetic WISC value covers ≤ 13 % of rows (seeds 0–1) although 95 % of the training WISC cells are mean-filled. With 222 rows the TabDiff samples are too noisy for the fill-versus-sample difference to matter.

## Files

Code (`final/repro/augmask/`):
- `abide_lgbms.py`: part 2a. It builds the LGBM-S / LGBM-mean / corrected draws and the MICE-clip / MissForest / MICE-posterior references, and fits the stage-11 students. `--rmse` runs the label-free fill check, and `--corrected` the variance-corrected follow-up.
- `abide_tabdiff_gen.py`: part 2b (TabDiff generators and students).
- `summarize_abide.py`: all part 2 tables, built from the CSV / pickle files.
- `summarize_part1.py`: the part 1 tables, built from the run JSONs.
- `p1_gpu.sbatch`, `p1b_gpu.sbatch` + `p1b_items.txt`: part 1 runs.
- `p2_cpu.sbatch`: part 2a. `p2c_cpu.sbatch`: the corrected follow-up. `p2b_gpu.sbatch`: part 2b.

Raw outputs (`final/results/repro_augmask/`):
- `abide_lgbms.csv`, `abide_lgbms_preds.pkl`: one row per variant, draw, student and seed; validation probabilities and the `('y_va', seed)` labels.
- `abide_lgbms_corrected.csv`, `_preds.pkl`: the variance-corrected LGBM-S draws.
- `abide_lgbms_rmse.csv`, `abide_lgbms_rmse2.csv`: the hidden-cell check; rmse2 also has the corrected draws and the spreads on really missing cells.
- `abide_gen.csv`, `abide_gen_checks.csv`, `abide_gen_preds.pkl`: part 2b.
- `abide_summary.md`: output of `summarize_abide.py`.
- `part1/runs_f{1,5}/<dataset>/mcar/p0.5/seed<s>/<method>.json` and `*_loss.csv`: the upstream metric files and training-loss logs.
- `part1/part1_all_runs.csv`, `part1/part1_summary.md`: output of `summarize_part1.py`.
- **No ABIDE file contains a test-split prediction or metric.**

Left on UBAI (`~/ailab_final/repro/`, about 0.6 GB):
- `upstream/AugMask`: the clone.
- `augmask/venv`: own venv, 0.5 GB.
- `augmask/datasets`, `augmask/artifacts`: UCI tables and the LGBM-S masks / fills.
- `augmask/runs_f*`: also holds the synthetic UCI tables as CSV.
- `augmask/results_abide/abide_gen_synthetic.pkl`: the synthetic ABIDE F3 rows (training-derived only).
- `augmask/logs`.

Rebuild the tables:
- `python -I repro/augmask/summarize_abide.py results/repro_augmask results/s11`
- `python -I repro/augmask/summarize_part1.py results/repro_augmask/part1`

## Not done / cut

- Part 1 covers MCAR 50 % only, and Adult only at seed 0. MAR, the other rates, Default / Shoppers / Beijing / News, ForestDiff / MIWAE and the TabDDPM rows on Adult were not run. The paper's Table 3 ranks (90 scenarios) cannot be recomputed from this.
- Part 2b used the paper's TabDiff configuration without tuning; tuning would need validation-based selection. CDTD was not tried as a generator.
- Not run: an LGBM-S hyper-parameter search for the 222-row setting (fewer leaves, larger `min_child_samples`, out-of-fold residuals for the variance model). It might give better-calibrated draws, but it is new scope.
