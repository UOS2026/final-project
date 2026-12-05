# Results summary: all stages so far (validation only)

Updated 2026-11-28 by the session that owns `progress_report/`. It collects the results notes in `results/`. The notes stay the primary source; this file only puts them side by side.

**Protocol:**
- Splits come from `random_split` with seeds 0–4: 222 train, 222 val and 668 test subjects.
- Everything is fit on the training rows only (inductive). Validation rows are only scored.
- **No test number appears here** except the notebook baseline's, which is the only test run so far.
- "Seeds up" counts the seeds whose validation AUROC beats the baseline's on the same seed: .667 / .644 / .633 / .654 / .593.

## Headline numbers

| model | val AUROC | val acc | selection |
|---|---|---|---|
| baseline: zero fill + MLP (notebook) | .638 ± .028 | .622 | test .585 acc / .632 AUROC (the only test run) |
| **grand ensemble: plain average of all 2,001 stage-3 configurations** | **.685 ± .013** | .623 | none; 5/5 seeds up, paired p = .024 |
| ensemble of the family winners, chosen by OOF on training rows | .681 ± .017 | .625 | training labels only; p = .012 |
| **final RF** (F3 + IQ-deviation features, MissForest, leaf 5, sqrt, max_samples .5, entropy) | .680 ± .026 | .631 | best of 288 by validation, so slightly optimistic. Saved in Release `models-final-rf` (1aa187e). Without the IQ test-type columns: .655 ± .030 (sensitivity, reported alongside; `ablation_testtype_note`). |
| leak-free RF: final RF recipe after removing measurement-process leakage (11-28) | .659 ± .028 | .616 | same recipe; the baseline under the same fix gives .564, so the gain is +.095 (5/5, p = .017); `leakage_note` |
| CatBoost (best single model) | .687 ± .017 | .612 | chosen by validation, so optimistic; chosen by OOF instead it gives .669 |
| top-5 family ensemble | .698 ± .018 | .631 | chosen by validation, so optimistic |
| quadratic-IQ GLM (7 slopes) | .679 ± .056 | **.644** | best classical model; unstable across seeds |

## Stage by stage

| stage | what changed | result (val AUROC) | verdict | note |
|---|---|---|---|---|
| 2 | 806 configurations: 5 feature sets × 7 imputers × 5 models | best RF F3 + MICE-clip .673; MLP F3 + MICE .656 | zero fill is the worst choice for trees | progress report |
| 3 / 3b / 3c | MissForest, MI, ET / LGBM / CatBoost / TabPFN v2, site z, column subsets (2,001 configs) | grand ensemble .685 | **headline** | stage3_results_note |
| 3d | + kNN / mean imputers, GRAPE pooled | .683 | saturated | stage3_results_note |
| 4 | inductive GRAPE (bipartite GNN), 96 configs | .673 ± .019 | below the trees | stage4_grape_note |
| 4 | learning curve, 55 / 111 / 166 / 222 subjects | trees .623 / .650 / .658 / .683; GRAPE .587 / .619 / .651 / .670 | not saturated; GRAPE is steeper | stage4_grape_note |
| 5 | ABIDE II simulation: added subjects without QC / WISC columns | keeps 40–60 % of the full gain | worth adding; nothing downloaded | stage5_abide2_sim_note |
| 6 | diffusion imputer; TabDDPM / SMOTE augmentation | .678 (MICE-clip .679, MissForest .685); .676–.680; .668 | no gain | stage6_diffusion_note |
| 7 | graph Feature Propagation; graph-denoiser diffusion | .672; .663 (same config MICE-clip .676) | no gain | stage7_graph_diffusion_note |
| 8 | IQ test-type z, site target encoding, SRS as training target | .679–.684 (base .681) | ±.003 | stage8_features_note |
| 9 | TabICL v2; SVM / GP / kNN / LDA / TabM; Caruana; logit mean | .676; .640–.656; .667; .681 | no gain | stage9_note |
| 10 | normative-model deviation z; QC-note flags | −.013 (p = .07); +.001 | no gain | stage10_norm_note |
| 11 | synthetic rows: generator labels / teacher labels | −.002 to −.023 / ±.001 | no gain | stage11_synth_note |
| 12 | fold bagging; monotone IQ; rank objective; spline GAM | +.007 per config (ensemble .687, p = .086); −.010; .644; .656 | helps single models only | stage12_note |
| 13 | DSM subtypes as subclasses; k-means subclasses; label cleaning; per-site correction | .685 (±.000); −.009 to −.012; −.011 to −.019; .614–.658 | no gain; DSM helps XGB +.015 | stage13_subclass_note |
| 14 | feature selection inside train (univariate, permutation, stability, Boruta; k 10–80) | 6 students: all .684 → .670–.684; TabPFN + TabICL: .668 → .663–.675 | no gain | summarised below; no note from its session |
| stats | classical statistics: GLM, lasso, GAM, LDA / QDA, GLMM, ComBat, Firth, Bayesian | .599–.679; quadratic-IQ GLM best | ASD has a wider IQ spread | stats_classical_note |
| RF | RF-only sweep (288 new configurations) | best .680; average .678 | IQ-deviation features +.007 | rf_focus_note |

## Stage 14 (feature selection), summarised here

Its session saved `results/s14/*.csv` and `*_preds.pkl` on 11-25 but wrote no note and did not commit them. I recomputed the summary from the saved validation predictions, with no new runs:
- Each column subset is the plain average of 6 students × 2 imputers (MICE-clip, MissForest).
- The columns are ranked on the training rows of each seed.

| subset | 6 CPU students | TabPFN v2 + TabICL v2 |
|---|---|---|
| all 161 F3 columns | .684 ± .016 | .668 ± .017 |
| univariate top 40 / 80 | .684 / .684 | .671 / .674 (+.006, p = .011) |
| permutation importance, top 10–80 | .674–.679 | .663–.672 |
| stability selection, top 10–80 | .670–.678 | .665–.673 |
| Boruta | .670 | .667 |

- Selecting columns does not beat using all of them for the tree students. The tree models already ignore the noise columns.
- The foundation models gain at most +.008 from a univariate pre-filter, and they still stay below the trees.
- Stage 15 (`run_stage15_extra_cols.py`: SUB_IN_SMP, medication status) has an empty results folder, so it has not run.

## Paper reproductions: NeurIPS 2026 / ICML 2026 (11-27)

Four 2026 papers close to our task were checked on their own benchmarks, then applied to ABIDE.
- On the papers' own benchmarks the numbers are **test** numbers, as in each paper's protocol; they have nothing to do with ABIDE.
- On ABIDE everything is validation only and inductive.
- Each verdict was verified by recomputing from the saved outputs.

| paper | venue | code | own benchmark: verdict | ABIDE val AUROC | notes |
|---|---|---|---|---|---|
| IICN: joint imputer + classifier, adversarial (arXiv 2610.04273) | NeurIPS 2026 | link 404, so own reimplementation | **not reproduced**. On UCI (25 folds) it never beats mean imputation + the same MLP on incomplete rows (Diabetes −1.1 pp, p = .018). The paper's large gaps come from weak "Mean" numbers on Hepatitis and Thyroid. | .615–.625 (same MLP with mean fill .623–.632) | repro_iicn_note |
| Diff-Joint: diffusion + "meaningful missingness" mask (arXiv 2606.05073) | NeurIPS 2026 | repo empty, so own reimplementation | **reproduced** on its synthetic BN data (MCAR 10 %: ACC 77.9 vs 78.3, MM recall / precision 92.8 / 73.2 vs 92.0 / 73.5). Most of the ACC gain is the metric: marking every candidate cell as missing already gives 69 %. | .652 (MICE-clip .667, our diffusion imputer .670; p = .34) | repro_diffjoint_note |
| GNNmim: zero fill + mask into a GNN (arXiv 2601.04855) | ICML 2026 | MIT; read, not run | **partly reproduced**. Robust everywhere (within .012 of the best), but the gain over mean imputation is mostly one dataset (Electric), and about 2/3 of that gap comes from the paper giving the two models different encoders. The released code restores the last weights, not the best. | .617 on an inductive kNN graph; the same MLP without the graph gives .634 (graph −.017, p = .036) | repro_gnnmim_note |
| AugMask: augment, then mask the loss when training diffusion models on incomplete tables (arXiv 2606.03347) | ICML 2026 | MIT; official code run | **reproduced**. README numbers within ±0.5; AugMask > AugFull > NoAug on Magic, 3 seeds, for TabDiff and CDTD. | LGBM-S as a stochastic imputer, M = 10 draws: .681 (MICE-clip .675, MissForest .681; p = .48). Synthetic rows from a generator: no gain. | repro_augmask_note |

- TabICLv2 (ICML 2026) was already part of stage 9, at .676.
- None of the four methods beats the final RF (.680) or the grand ensemble (.685) on ABIDE.
- The two reproduced papers make claims about generation or imputation quality, not about classification on a small labelled set.

## Leakage review (11-28)

Full write-up in `leakage_note.md` (literature, data audit, training). Rule: a column leaks if its value, or
whether it was measured, depends on the diagnosis.
- **Literature.** ABIDE papers drop the diagnostic instruments (ADOS, ADI-R, SRS, SCQ, Vineland) as label leakage.
  They use age, sex, handedness, IQ and site as inputs, or control them as confounds. They treat head motion
  and QC as confounds. No paper discusses the IQ test type.
- **Data audit** (train + val rows only). Process leakage sits inside the notebook inputs:
  - the IQ test type at UCLA_1/2, UM_1/2, SBL and TRINITY;
  - IQ and BMI measured for ASD only at SBL;
  - QC metrics and AGE_AT_MPRAGE missing for ASD only at UCLA_1.
- **Leak-free recipe.** Per seed, a rule on the training rows blanks each site × column whose missingness or test
  name belongs to one group only. All IQ test-type columns are also dropped.

| validation AUROC | final RF recipe | notebook baseline | RF − baseline |
|---|---|---|---|
| all notebook inputs | .680 ± .026 | .638 ± .028 | +.042 (4/5, p = .10) |
| leak-free | .659 ± .028 | .564 ± .033 | **+.095** (5/5, p = .017) |

The baseline depends on the leak far more (−.074) than the final RF does (−.021). QC and motion are confounds,
not leakage. Removing them changes the leak-free RF by −.003 on average, with unstable seeds.

## Leak-free rerun of every family (11-28)

Full write-up: `leakfree_rerun_note.md`. Every stage-3/3c/3d/9 family, TabPFN, TabICL, GRAPE, the classical
statistics, six new deep tabular models (pytabkit) and an inductive HGNN were rerun on the leak-free inputs.
Validation only.

| validation AUROC | original inputs | leak-free |
|---|---|---|
| notebook baseline | .638 | .564 |
| final RF recipe | .680 | .659 |
| stage-3 grand ensemble (2,001 configs, no selection) | .685 | .641 |
| quadratic-IQ GLM, average of 12 variants (no selection) | .671 | .670 |
| **rank average: GLM average + final RF** (weight .5 fixed) | .685 | **.675 ± .034** (5/5 seeds above baseline) |
| pattern submodels of the GLM (no imputation) | .680 | .676 |
| **GLM average + pattern submodels + RF, rank average 1/3 each** (fixed) | .688 | **.680 ± .035** (4/5 seeds above RF, p = .17) |
| site-hierarchical generative model (new, 11-28; `leakfree_rerun_note` §3e) | .685 | .678 ± .024 |
| **S + T + site-hierarchical model, rank average 1/4 each** (fixed) | .694 | **.685 ± .034** (4/5 seeds above S + T, +.005, p = .049) |
| best family average (LightGBM / XGBoost, no selection) | .684 / .683 | .663 / .663 |
| best by validation (top-3 families + TabPFN; optimistic) | .697 | .670 |

- Every family loses .02–.06. The boosters lose least; MLP, LR, ExtraTrees, SVM, GRAPE and TabICL lose most.
- Without the leak, the 7-slope GLM, which uses only IQ and head motion, is as good as any model. None of the
  leak-free rows differs significantly from the final RF (p ≥ .15).
- **Clinical knowledge (11-28, `clinical_priors_note.md`).** Clinicians diagnose from behaviour (DSM-5,
  ADOS-2, ADI-R), which in ABIDE is the label. The non-behavioural correlates were added as clinically scored
  features with literature priors: sex, handedness, IQ on norms, VIQ–PIQ gap, WISC-IV PSI/WMI profile, BMI.
  Their coefficients go in the published direction, but they add nothing. Alone they reach .57–.59; added to the
  GLM, RF or rank average they change it by −.002 to −.006.
- **Site-hierarchical generative model (11-28, `run_hier_gen.py`).** A Gaussian model of IQ and head motion with
  separate group covariances, missing values integrated out, and a site offset shared by both groups and
  partially pooled across sites. Leak-free it scores .678, versus .661 without the offset and .597 with an
  unpooled offset per site. The largest site effect is head motion (.40 SD). As a fourth member of the rank
  average it gives .685 (+.005 over .680, 4/5 seeds), which is within noise.
- **LLM teacher and distillation (11-29, `llm_distill_note.md`).** Claude rated the anonymised leak-free records
  zero-shot (no site, no labels, no examples): val .649, driven by IQ, head motion and sex in their published
  directions. A student distilled from it reaches .671 (GLM .675). As one more vote in the rank average it adds
  +.001 (S + T + H + LLM .686 vs .685). No gain.
- New models stay below the boosters, leak-free: TabM .653, MLP-PLR .654, FT-T .648, RealTabR .632, RealMLP .618,
  xRFM .611, HGNN .614 (best configurations).

## Open team decisions
- **Which leak-free model takes the single test run on 12/7.** Leak-free inputs are decided. The candidates, all chosen without validation selection, are:
  - (a) rank average of the GLM average, the pattern submodels and the RF, 1/3 each: .680 ± .035
  - (b) the RF recipe alone: .659 ± .028
  - (c) since 11-28: (a) plus the site-hierarchical generative model, 1/4 each: .685 ± .034

  See `leakfree_rerun_note.md` §3b–3c and §3e.
- **SRS (stage 8) and DSM-IV-TR subtype (stage 13) as training-only targets.** Neither is ever a feature, but both touch columns the team excluded. Neither changes the ensemble.
- **Medication status (stage 15).** It is almost a label proxy: 134 of 136 medicated subjects are ASD. Use it, if at all, as a sensitivity analysis only.
- **ABIDE II.** It is allowed only as a separate, clearly labelled experiment, and needs the user's NITRC login.
- **The test run on 12/7.** The team chose the RF as the final model (11-27), so the saved final RF gets the single test run. Whether the grand ensemble is also tested once, as a compared model, is still open.

## Decided
- **Leak-free inputs are the main setting (11-28, the user's decision; supersedes the 11-27 entry below).**
  - Every main result, the final model and the 12/7 test use the leak-free inputs of `leakage_note.md`. They are built by `scripts/leakfree.py`, with the rule fit on each seed's training rows.
  - Numbers on the original notebook inputs are kept as a reference column only.
  - Like-for-like comparisons use the leak-free baseline (.564 val). The official notebook baseline (.638 val, .632 test) is reported next to it.
  - Still open: which leak-free model takes the test run (see Open team decisions).
- **IQ test-type columns (11-27), superseded on 11-28.** At some sites the IQ test depended on the diagnosis (UCLA_1, UCLA_2, UM_1, SBL, TRINITY). Without these columns the final RF gives .655 ± .030 instead of .680 (5/5 seeds lower, p = .006). The columns are notebook inputs and the baseline uses them too, so the final model stays as it is. Reports give both numbers: ".680 with all notebook inputs, .655 without the IQ test-type columns". See `ablation_testtype_note.md` (5b84da6).

## Conclusion so far
- Every axis has been tried: features, imputers, models, graphs, diffusion, augmentation, distillation, labels, ensembling, classical statistics and four 2026 NeurIPS / ICML methods. All of them saturate at val AUROC .67–.69.
- The selection-free grand ensemble (.685) has not been beaten significantly on the original inputs.
- On the leak-free inputs (11-28) everything falls by .02–.06. The grand ensemble drops to .641, and the
  simple quadratic-IQ GLM (.670), alone or rank-averaged with the RF (.675), is as good as any model.
- The learning curves point to the 222 labelled training subjects as the limit.
