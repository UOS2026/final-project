# Diff-Joint reproduction note (Part 1: paper's synthetic data; Part 2: ABIDE, validation only)

Written 2026-11-27. Paper: Zhang, Ouyang, Li, Zhu, Cheng, Xie, "Learning What Not to Impute: An Uncertainty-Aware
Diffusion Framework for Meaningful Missingness" (Diff-Joint), NeurIPS 2026, arXiv 2606.05073 (HTML v1).
The authors' repository (github.com/lxzhang1/Diff-Joint) is empty, so this is an **independent reimplementation**
from the paper text. Code: `repro/diffjoint/`. Raw outputs: `results/repro_diffjoint/`.
Part 1 uses the paper's own synthetic data (train / test as in the paper). Part 2 uses ABIDE: **validation only,
no test numbers**.

## Verdict

- **Part 1 (paper's synthetic Bayesian-network data, MCAR): reproduced.** Our Diff-Joint gets ACC_out 77.9 % /
  66.0 % at 10 / 30 % missing (paper 78.34 / 63.65), MM recall 92.8 / 80.6 % (paper 92.02 / 76.55) and precision
  73.2 / 51.1 % (paper 73.45 / 50.80). Mean/Mode matches the paper too (31.1 / 50.4 vs 30.40 / 49.23), which
  validates the data generator and the metric definitions.
- **But the headline gain is mostly a metric effect.** Only Diff-Joint may answer "na"; the baselines cannot, and
  more than half of the scored cells are na at 10 %. A trivial rule ("every missing cell of an MM-candidate column
  is na", mode elsewhere) already scores 69.4 / 49.8 %. Diff-Joint's own imputations without the MM step score
  32.9 / 52.7 %, i.e. Mean/Mode level. The Bayes-optimal reference is 93.3 / 84.6 %.
- MM detection works for the discrete columns (D2 recall 95 %, precision 84 % at 10 %) and poorly for the continuous
  candidate C1 (recall 82 %, precision 61 % at 10 %; 54 / 36 % at 30 %). Refinement iterations raise recall and
  lower precision; ACC after 10 iterations is no better than after the first refinement (iteration 1).
- **Part 2 (ABIDE, validation only): no gain.** The Diff-Joint treatment (imputable cells imputed, MM cells left
  NaN / sentinel) gives a 22-config ensemble val AUROC of .652 ± .012 (3/5 seeds up), against .667 ± .024 for the
  same models with MICE-clip (paired p = .34) and .670 ± .012 for our CSDI-style diffusion imputer. It also stays
  below the reference grand ensemble (.685 ± .013). Diff-Joint labels only 10–24 % of the WISC-IV cells MM, although
  all of them come from sites that never ran the test.

## Part 1 results: Bayesian network, MCAR, test split ("out")

Seeds 0 and 1 in every table of this part (data, mask and model all reseeded), mean ± sd over seeds. At 10 % a third
seed was also run; it is shown on the extra row. ACC_out and MM recall / precision in %, RMSE_out raw scale.
"Paper" = Table 1 / Table 2 (Table 2 is mean ± sd over 5 seeds; Table 1 does not state its seeds).

| missing | method | ACC_out | RMSE_out | MM recall | MM precision |
|---|---|---|---|---|---|
| 10 % | Mean/Mode (ours) | 31.11 ± .08 | 5.24 ± .08 | – | – |
| 10 % | Mean/Mode (paper) | 30.40 | 4.85 | – | – |
| 10 % | missForest (ours) | 33.84 ± .00 | 5.14 ± .11 | – | – |
| 10 % | missForest (paper) | 30.40 | 4.76 | – | – |
| 10 % | **Diff-Joint (ours)** | **77.93 ± .54** | 5.18 ± .16 | **92.78 ± .60** | **73.21 ± .18** |
| 10 % | Diff-Joint (ours), seed 2 alone | 78.51 | 5.18 | 89.91 | 74.73 |
| 10 % | Diff-Joint (ours), seeds 0–2 | 78.12 ± .51 | 5.18 ± .11 | 91.82 ± 1.71 | 73.72 ± .88 |
| 10 % | Diff-Joint (paper) | 78.34 | 5.09 | 92.02 ± 1.34 | 73.45 ± .34 |
| 30 % | Mean/Mode (ours) | 50.35 ± .46 | 5.15 ± .01 | – | – |
| 30 % | Mean/Mode (paper) | 49.23 | 5.02 | – | – |
| 30 % | missForest (ours) | 50.90 ± .31 | 5.46 ± .08 | – | – |
| 30 % | missForest (paper) | 49.23 | 5.04 | – | – |
| 30 % | **Diff-Joint (ours)** | **65.97 ± .23** | 5.18 ± .02 | **80.57 ± .40** | **51.11 ± 1.02** |
| 30 % | Diff-Joint (paper) | 63.65 | 5.06 | 76.55 ± 2.55 | 50.80 ± 2.50 |

- Diff-Joint rows use the paper's Algorithm 4 on the test table (2-means on the test rows' own uncertainties). With
  the training-row thresholds instead (strictly inductive) the numbers are the same within .2 points
  (10 %: 77.81 / 92.94 / 73.00; 30 %: 65.97 / 80.02 / 51.17).
- RMSE: Diff-Joint is no better than the column mean (5.18 vs 5.24 at 10 %, 5.18 vs 5.15 at 30 %), as in the paper
  (5.09 vs 4.85). C2 depends on C1 only through 0.1 · C1, so no method can do much better than the mean here.
- The paper's missForest has exactly the Mean/Mode ACC in every cell of Table 1, so its discrete predictions were
  probably the mode. Ours (a plain default) is 2.7 points higher at 10 %. Neither predicts na.
- The paper's own ablation (Table 12, single run) gives a different 30 % ACC for the same method: 72.67 % vs 63.65 % in
  Table 1. Our 65.97 % lies between them.

### Context: what the ACC_out numbers mean

| missing | always-na rule | Diff-Joint values, no MM step | Diff-Joint, vote only | Diff-Joint (OR rule) | Bayes-optimal |
|---|---|---|---|---|---|
| 10 % | 69.35 (rec 100, prec 67.8) | 32.89 | 72.27 (rec 48.2, prec 99.5) | 77.93 | 93.3 (rec 98.4, prec 88.2) |
| 30 % | 49.76 (rec 100, prec 40.9) | 52.68 | **72.14** (rec 44.8, prec 94.0) | 65.97 | 84.6 (rec 73.7, prec 86.9) |

- **always-na rule:** Mean/Mode values, plus "na" for every missing cell of C1, D2 and D3. Same seeds.
- **no MM step:** the same Diff-Joint samples, never answering na. The imputation by itself is at the baselines' level.
- **vote only:** ĉ = majority vote of the sampled c, without the uncertainty clustering. In the paper's Table 13 the
  vote never fires (recall 0 %, ACC 51.27 % at 30 %). In our implementation it does fire, with about 94-99 %
  precision, and at 30 % it beats the OR rule by 6 points. So the c channel learns MM; the 2-means step adds most of
  the false positives.
- **Bayes-optimal:** for each missing cell, the most frequent truth among cells with the same observed information.
  It is estimated on 4M simulated rows and scored on 2M fresh rows (`bn_bayes.py`). So the task is far from solved.

### Per column (10 % / 30 %, test, OR rule)

| column | ACC_out | MM recall | MM precision |
|---|---|---|---|
| D1 (never MM) | 74.8 / 72.3 (missForest 85.2 / 76.0) | – | – |
| D2 | 83.4 / 69.4 | 95.0 / 85.5 | 84.1 / 59.0 |
| D3 | 74.8 / 58.8 | 99.0 / 95.8 | 75.4 / 56.2 |
| C1 (continuous) | – | 81.6 / 53.8 | 61.4 / 35.7 |

- D2's na region (C1 ≤ 26, C2 ≤ 55, D1 = 1) can be read off the observed parents, and Diff-Joint finds it.
- C1's na (C1 > 27) is only weakly predictable from the other columns, so C1 detection is close to the base rate.
- Diff-Joint predicts the never-MM column D1 worse than missForest (74.8 vs 85.2 %).

### Outer iterations (training rows, in-sample, mean of the 2 seeds)

| outer iteration | 0 | 1 | 2 | 5 | 9 (final) |
|---|---|---|---|---|---|
| 10 %: ACC / recall / precision | 80.4 / 79.7 / 80.8 | 80.8 / 77.9 / 80.7 | 77.4 / 84.9 / 73.9 | 78.2 / 91.1 / 73.4 | 78.5 / 92.7 / 73.2 |
| 30 %: ACC / recall / precision | 61.8 / 71.2 / 50.3 | 69.5 / 72.8 / 57.2 | 64.4 / 77.5 / 50.5 | 65.5 / 79.0 / 50.9 | 66.4 / 79.9 / 52.1 |

- Iteration 0 is the first model, trained on the random initial fill with C = 0, so its MM labels come from the
  uncertainty clustering only.
- From iteration 1 on, the model is trained on the MM labels and its sampled c votes add MM labels. Over the
  iterations recall rises and precision falls; ACC does not improve after iteration 1.
- The paper's Table 12 reports a large gain from 10 iterations over one (30 %: 60.26 → 72.67). We see +4.6 points
  at 30 % and −1.9 at 10 %. Most of the paper's "iterations help" claim does not show up here.

### Runtime

One run took 24 min (10 %) / 33 min (30 %) on one A10 or A6000 GPU: about 2 / 3 min of conditional sampling and
15-25 s of training per outer iteration. The paper reports about 15 min on an RTX 5090.

## 1. What was implemented

### 1a. Data and metrics (Appendix C.1 / C.3, Sec. 4)

- **Bayesian network.** C1 ~ N(25, 2); C2 | C1 ~ N(0.1 C1 + 50, 5); D1 ~ Bernoulli(.3); D2 | (C1, C2, D1) from the
  C.1 table (D1 = 0: Ca(.05, .05, .9); C1 > 26, C2 > 55: Ca(.3, .6, .1); C1 > 26, C2 <= 55: Ca(.2, .3, .5);
  C1 <= 26, C2 > 55: Ca(.7, .1, .2); C1 <= 26, C2 <= 55: na); D3 | D2: Bernoulli(.2) / na / Bernoulli(.8) / na
  for D2 = 0 / 1 / 2 / na; C1 is recoded to na when C1 > 27.
- **N(a, b) = mean a, sd b.** C2's sd must be 5 for the paper's Mean/Mode RMSE (4.85) to be possible (sd √5 would
  give ≈ 2.2). For C1, sd 2 and sd √2 were both simulated against the Mean/Mode ACC row (10 data seeds): sd 2 gives
  30.2 / 42.9 / 49.9 / 54.2 at 10 / 20 / 30 / 40 %, sd √2 gives 29.2 / 41.9 / 49.0 / 53.4; the paper has
  30.40 / 42.40 / 49.23 / 53.83. Both are within about 1 point; sd 2 is used.
- D2's parents use the latent C1 (before the C1 > 27 recoding). 20,000 rows per seed, the first 14,000 = train,
  the last 6,000 = test. MCAR masks every cell of both splits with probability p (an MM cell is missing anyway).
- **ACC_out pools the missing cells of all three discrete columns D1, D2, D3**, na counted as a class. The paper's
  text says "discrete MM-candidate columns" (D2, D3 only), but with D2 + D3 only the Mean/Mode ACC is 23.3 / 43.6 at
  10 / 30 % instead of the paper's 30.40 / 49.23. Pooling D1 in reproduces the paper's row (and its rise with p,
  which comes from the falling share of always-missing na cells). This is the main definitional choice.
- **RMSE_out** = RMSE on the missing C2 cells (the only continuous column that cannot be MM), raw scale.
- **MM recall / precision** over the missing cells of the candidate columns C1, D2, D3 (MM = positive class).
- Baselines see MM cells as ordinary NaN and therefore never predict na. Mean/Mode: training-split mean / mode.
  missForest: sklearn IterativeImputer with RandomForestRegressor (100 trees, mtry = sqrt, leaf 5, 10 rounds),
  D2 as one-hot + arg-max, binaries rounded, fit on train and applied to test. The paper's missForest is the
  HyperImpute one with a 50-configuration search; ours is a plain default.

### 1b. Diff-Joint (Sec. 3, Alg. 1-4, App. D.1, Table 9) - `repro/diffjoint/diffjoint.py`

Taken from the paper: joint state s = (x, c); init = missing cells drawn from the column's observed values, C = 0;
EDM (P_mean −1.2, P_std 1.2, σ_data .5, σ_min .002, σ_max 80, ρ 7); TabDDPM-style MLP (input projection +
sinusoidal noise embedding through a 2-layer time MLP, three SiLU layers, linear output, width 1024); Adam lr 1e-4,
batch 4096, at most 1001 epochs per outer iteration with early-stopping patience 200; K = 30 samples, 50 Heun
steps, 10 inpainting repeats per noise level; aggregation continuous = mean / discrete = mode, uncertainty = sd /
entropy, per-candidate-column 2-means on the missing cells, ĉ = high cluster OR majority vote of sampled c;
10 outer iterations on the BN data.

Choices the paper leaves open (ours):

| item | choice |
|---|---|
| encoding | continuous and integer columns one scalar each, (x − mean) / (2 sd) from training rows; categorical one-hot {0, 1}; c one {0, 1} scalar per candidate column. D1, D3 = integer (rounded to the nearest valid value), D2 = categorical (arg-max) |
| initial fill | continuous: a random observed entry; discrete: uniform over the observed categories ("uniformly from the observed values") |
| network per outer iteration | re-initialised each outer iteration (DiffPuter style); best-loss state kept |
| inner width | 1024 in every layer (TabSyn's MLP uses 2 × 1024 inside; the paper only says "hidden 1024") |
| early stopping | on the epoch-mean training loss |
| sampler | deterministic Heun (no churn); RePaint jump-back: after each step, observed coordinates are replaced by the observed value + σ_next noise, and for the first 9 of 10 repeats the state is re-noised to σ_cur; the last step (σ → 0) runs once |
| conditioning | observed x coordinates and c = 0 for observed cells are known; x and c of missing cells are sampled |
| uncertainty | from all K samples (also those whose sampled c = 1) |
| 2-means | sklearn KMeans(2, n_init 10) on the 1-D uncertainty of the column's missing training cells |
| test rows ("out") | sampled with the last model, each conditioned on its own observed cells; 2-means either on the test rows' own uncertainties ("own", the paper's Alg. 4 applied to the test table) or with the threshold fitted on the training rows ("train", strictly inductive) |

## Part 2: Diff-Joint on ABIDE (validation only, inductive)

All numbers are **validation**, mean ± sd over `random_split` seeds 0–4 (222 train / 222 val). **No test numbers**:
test rows are never imputed, predicted or scored. "Seeds up" counts the seeds where the val AUROC beats the
notebook baseline on the same seed (.667 / .644 / .633 / .654 / .593, mean .638). p = paired t-test over the 5
seeds against the same models with MICE-clip.

### Setup

- **Table for the diffusion.** The 49 raw columns of `abide_lab.column_lists`: 37 numeric, plus 12 categorical
  cleaned like `preprocess_v2`, as one-hot blocks. Derived columns and MISS_ flags are left out.
- **MM candidates.** A column is a candidate if some site with ≥ 3 training rows has it missing in every one of them.
  This is computed on each seed's training split and gives the same 24 columns every time: WISC-IV × 14,
  FIQ / VIQ / PIQ, HANDEDNESS_SCORES / _CATEGORY, AGE_AT_MPRAGE, BMI and the three *_TEST_TYPE columns. The QC
  columns (anat_*, func_*, qc_*) are never candidates, so they are always imputed.
- **Fit.** Diff-Joint is fit on the 222 training rows only, with no labels. 5 outer iterations; each trains a fresh
  denoiser for 6000 full-batch Adam steps (lr 1e-4, width 1024, no early stopping). K = 30, 50 Heun steps, 10
  repeats. This is our setting: the paper gives nothing for a dataset this small, and it used 3 outer iterations on
  MIMIC.
- **Validation rows.** Each is sampled from its own observed cells only. Its MM / impute decision uses the 2-means
  thresholds fitted on the training rows (strictly inductive). About 70 s per seed on an A6000.
- **Back to F3 features.** Imputable cells get the Diff-Joint value: numeric columns are min-max scaled like F3,
  categorical columns become one-hot, and the derived IQ gaps are recomputed. MM cells stay NaN.
- **Models.** Native-NaN boosting (XGB ×4, LGBM ×4, HistGB ×4 configurations) gets the MM cells as NaN. RF ×6 and
  ET ×4 get them as sentinel −1, plus one MM flag per candidate column. XGB and LGBM use the validation rows for
  early stopping, as everywhere in this project.
- **Same models and seeds for every treatment:**
  - MICE-clip and MissForest: `abide_lab`, fit on the training rows.
  - The stage-6 CSDI-style diffusion imputer: refit here on the training rows.
  - "dj_impute_all": Diff-Joint values in every missing cell (its MM decision ignored).
  - "none": every missing cell NaN, or sentinel −1 for RF / ET.
- The ensemble is the mean P(ASD) over the 22 configurations.

### Results

| treatment | 22-config ensemble val AUROC | val acc | seeds up | Δ vs MICE-clip | paired p | mean single config |
|---|---|---|---|---|---|---|
| MICE-clip | .667 ± .024 | .611 ± .012 | 4/5 | – | – | .657 |
| MissForest | .669 ± .021 | .613 ± .021 | 3/5 | +.001 | .83 | .656 |
| CSDI-style diffusion (stage 6) | **.670 ± .012** | .620 ± .012 | 5/5 | +.003 | .66 | .657 |
| **Diff-Joint (MM kept as NaN / sentinel)** | .652 ± .012 | .593 ± .009 | 3/5 | −.015 | .34 | .640 |
| Diff-Joint values everywhere (no MM) | .653 ± .007 | .596 ± .013 | 4/5 | −.014 | .28 | .642 |
| none (all missing NaN / sentinel) | .649 ± .020 | .607 ± .032 | 3/5 | −.018 | .06 | .633 |
| reference: grand ensemble, stages 3–3c (2001 configs) | .685 ± .013 | .623 ± .021 | 5/5 | | | |
| reference: notebook baseline (zero fill + MLP) | .638 ± .028 | .622 ± .027 | – | | | |

Per model group (ensemble val AUROC):

| treatment | native-NaN boosting (xgb + lgbm + hgb) | p vs MICE-clip | RF + ET | p vs MICE-clip |
|---|---|---|---|---|
| MICE-clip | .659 ± .024 | – | .667 ± .028 | – |
| MissForest | .659 ± .017 | .96 | .667 ± .028 | .87 |
| CSDI-style diffusion | .661 ± .018 | .70 | .669 ± .025 | .87 |
| **Diff-Joint** | .648 ± .016 | .51 | .644 ± .023 | .16 |
| Diff-Joint, no MM | .640 ± .021 | .30 | .655 ± .013 | .18 |
| none | .635 ± .024 | .07 | .643 ± .023 | .02 |

Per-seed val AUROC of the 22-config ensembles:

| seed | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| baseline | .667 | .644 | .633 | .654 | .593 |
| MICE-clip | .676 | .632 | .677 | .695 | .658 |
| Diff-Joint | .636 | .662 | .665 | .644 | .653 |

### What Diff-Joint decided on ABIDE

- Diff-Joint labels **20 %** of the missing candidate cells MM on the training rows and 19 % on the validation rows.
  The rest are imputed. The share swings strongly with the seed: .46 / .08 / .06 / .26 / .17 (training rows).
- By column (mean over seeds, training / validation rows):
  - HANDEDNESS_CATEGORY .79 / .81
  - the *_TEST_TYPE columns .37–.53 / .40–.66
  - FIQ / VIQ / PIQ .29–.52 / .19–.29
  - **WISC-IV only .10–.24 / .10–.23**
- Yet every missing WISC-IV cell belongs to one of the 19 sites that never ran WISC-IV (the one WISC-IV site is
  complete). By the domain definition these cells are all meaningfully missing. Diff-Joint's 2-means on sample uncertainty
  does not recover this site structure: it splits each column's missing cells into a low- and a high-uncertainty
  half, whatever the cause.
- The sampled-c vote fires on ABIDE. From iteration 1 on, 650–730 of the 710–780 MM labels per outer iteration
  (training rows, mean over seeds) are vote-positive. After the first iteration, the labels are mostly carried
  forward by the model's own c channel.

### Reading

- On ABIDE, Diff-Joint is **not better** than plain imputation. Its 22-config ensemble is .652 vs .667 for MICE-clip
  (−.015, p = .34) and .670 for the CSDI-style diffusion imputer. It beats the notebook baseline on only 3/5 seeds.
- Leaving its MM cells as NaN gives about the same as imputing everything with its values (.652 vs .653). Both sit
  near "everything NaN" (.649). So the extra MM structure does not help these models.
- None of these 22-config ensembles reaches the selection-free grand ensemble (.685 ± .013, 2001 configurations).
  That grand ensemble is a reference, not a like-for-like comparison.
- This matches stages 3 and 6: on ABIDE the choice of missing-value treatment moves validation AUROC by about .01–.02,
  within one seed-sd. The F3 features already carry the missingness pattern through the MISS_ flags and the site
  one-hot.

## Not done / limits

- **Seeds.** Part 1 has seeds 0 and 1 at 10 % and 30 % MCAR, plus seed 2 at 10 %. Seed 2 at 30 % was **not run**
  (stopped to finish on time). 20 / 40 % MCAR (Diff-Joint),
  MAR, MNAR, Table 3 (downstream XGBoost) and the DiffPuter / CMAE baselines were **not run**.
  - `bn_data.mask_mar` is written but unused. The paper does not say which columns are always observed under MAR.
- **No hyperparameter search.** No search for Diff-Joint or for missForest. The paper's missForest is HyperImpute
  with 50 sampled configurations.
- **ABIDE settings are ours and were not tuned.** 5 outer iterations, 6000 steps per iteration. No label-free
  reconstruction check was run for Diff-Joint on ABIDE, unlike stage 6.
- **Paper ambiguities.** Part 1 depends on the reading of ACC_out (D1 + D2 + D3 pooled) and on N(a, b) = (mean, sd).
  Both are chosen to match the paper's Mean/Mode row. Table 1 vs Table 12 of the paper disagree on the 30 % ACC.

## Files

Code, in `repro/diffjoint/`:
- `diffjoint.py`: the method (codec, EDM denoiser, RePaint / Heun inpainting, Alg. 4 aggregation, outer loop)
- `bn_data.py`: generator, MCAR / MAR masks, metrics, Mean/Mode, missForest
- `run_bn.py` + `bn_gpu.sbatch`: Part 1 runs
- `bn_bayes.py`: Bayes-optimal reference
- `summarize_bn.py`: Part 1 tables
- `abide_dj.py`: raw table, candidates, write-back to F3
- `run_abide_gpu.py` + `abide_gpu.sbatch`: Diff-Joint and CSDI fits, training rows only
- `run_abide_eval.py`: validation classification
- `summarize_abide_mm.py`: MM shares

Outputs, in `results/repro_diffjoint/`:
- `bn/bn_mcar_{10,30}_s{0,1,...}.json`: one per run, with baselines, Diff-Joint variants, per-iteration history,
  per-column metrics
- `bn/bn_summary.csv`, `bn/bn_all_seeds.csv`, `bn/bn_history.csv` (these include seed 2 at 10 %)
- `abide_npz/abide_s{0-4}.npz`: Diff-Joint values and MM masks, and the CSDI imputations, for training + validation
  rows only
- `abide/abide_val_configs.csv`: one row per seed × treatment × model × hp
- `abide/abide_val_summary.csv`: ensembles, seeds up, paired p
- `abide/abide_val_preds.pkl`: validation probabilities only
- `abide/abide_mm_share.csv`
- `dj_abide-1098333.out`: the ABIDE GPU log

Rebuild:
- `python -I repro/diffjoint/summarize_bn.py results/repro_diffjoint/bn`
- `python -I repro/diffjoint/run_abide_eval.py data_option3/abide.csv results/repro_diffjoint/abide_npz results/repro_diffjoint/abide`
