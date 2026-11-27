# Results summary: all stages so far (validation only)

Updated 2026-11-27 by the session that owns `progress_report/`. It collects the results notes in `results/`. The notes stay the primary source; this file only puts them side by side.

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

## Open team decisions
- **SRS (stage 8) and DSM-IV-TR subtype (stage 13) as training-only targets.** Neither is ever a feature, but both touch columns the team excluded. Neither changes the ensemble.
- **Medication status (stage 15).** It is almost a label proxy: 134 of 136 medicated subjects are ASD. Use it, if at all, as a sensitivity analysis only.
- **ABIDE II.** It is allowed only as a separate, clearly labelled experiment, and needs the user's NITRC login.
- **The test run on 12/7.** The team chose the RF as the final model (11-27), so the saved final RF gets the single test run. Whether the grand ensemble is also tested once, as a compared model, is still open.

## Decided
- **IQ test-type columns (11-27).** At some sites the IQ test depended on the diagnosis (UCLA_1, UCLA_2, UM_1, SBL, TRINITY). Without these columns the final RF gives .655 ± .030 instead of .680 (5/5 seeds lower, p = .006). The columns are notebook inputs and the baseline uses them too, so the final model stays as it is. Reports give both numbers: ".680 with all notebook inputs, .655 without the IQ test-type columns". See `ablation_testtype_note.md` (5b84da6).

## Conclusion so far
- Every axis has been tried: features, imputers, models, graphs, diffusion, augmentation, distillation, labels, ensembling and classical statistics. All of them saturate at val AUROC .67–.69.
- The selection-free grand ensemble (.685) has not been beaten significantly.
- The learning curves point to the 222 labelled training subjects as the limit.
