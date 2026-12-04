# Generalization study (ideas 1–3) and phenotype Fightin' Words (idea 5): results

Written 2026-12-03 on branch `myeonghee` (조명희). Every number is **validation**, mean ± sd over seeds 0–4.
**No test numbers.** `RUN_TEST=False`, so the test rows are never used.

- Notebooks: `notebooks/generalization_study.ipynb`, `notebooks/phenotype_fightin_words.ipynb`
  (builders in `scripts/nb_builders/`).
- Executed copies (UBAI, full mode, 8 CPUs): `results/generalization/generalization_study_executed.ipynb`,
  `results/fightin_words/phenotype_fightin_words_executed.ipynb`.
- Tables: `results/generalization/*.csv`, `results/fightin_words/*.csv`. Figures: `figures/myeonghee_nb/`.
  - The CSVs and figures come from a second full run with the same code. Its printed tables match the UBAI run.
- Inputs: the notebook table with the IQ test-type one-hots removed (`DROP_TEST_TYPE=True`, see `leakage_note.md`).
  - Exception: the baseline in notebook B (5) is the original notebook baseline on all 118 columns, test types included.

> **2026-12-05 업데이트:** 강한 모델(소연 방식 S+T+H, leak-free 입력)로 다시 분석한 결과는 `results/sth_v2_note.md`에 있습니다.
> 특히 아래 Part 1의 결론("IQ를 빼면 사이트 의존이 사라진다")은 v2에서 재현되지 않았습니다. IQ를 뺀 RF도 ρ = .56 (p = .024)이었고, 1-c의 +.031도 재현되지 않았습니다(+.001).
> 최종 보고서에는 v2 노트의 해석을 쓰세요. 참고문헌은 `references/`에 있습니다.

## One-paragraph summary

- **Where the signal comes from.** The phenotype signal is mostly IQ, and the IQ signal depends on how each site
  recruited controls.
  - Sites where TC out-scores ASD on FIQ in the training rows get higher validation AUROC (rf: Spearman ρ = .62).
  - In IQ-matched sites, the IQ descriptors lose their discriminative power, but head motion and handedness keep theirs.
- **Subgroups.** Performance is uneven across sex × age groups, and the worst group sits below chance.
  - Group DRO raises the worst group for hgb on every seed. The gain is small, and the worst group changes from seed to seed.
- **Real prevalence (3.2%).** Every model is close to useless as a screening tool.
  - At sensitivity .8 the PPV is 3.4–4.1%. That means 25–29 positive calls per true case.
  - The models are miscalibrated: slope .25–.30 for logreg/hgb/MLP, and their Brier score is worse than always predicting 0.5.

## Part 1. Recruitment design: is IQ a disease signal or a recruitment artefact?

Site matching index *d* = standardized FIQ gap (TC − ASD), computed on each seed's training rows only.
- Matched: |d| < .3.
- Unmatched: d ≥ .5.

| check | result |
|---|---|
| 1-a site AUROC vs *d* (16 sites, pooled over seeds) | ALL: rf ρ = .62 (p = .010), hgb .51 (p = .041), MLP .45, logreg .31. NO_IQ: .21–.45, all n.s. |
| 1-b AUROC in matched vs unmatched sites | no consistent gap (rf ALL .645 vs .621). Matched sites hold ~44 val rows per seed, sd .11–.22 |
| 1-c train on matched-site training rows only vs a random subset of the same size | matched-only higher in 7 of 9 (seed, model) pairs, mean +.031. Only seeds 0, 1, 3 have ≥ 30 such rows (39–83) |
| 1-d random vs site-grouped 5-fold CV inside the 222 training rows | optimism ≈ 0 (logreg +.017, hgb +.011, rf −.016) |

**Reading.**
- 1-a is the clearest result.
  - The more a site's recruitment separated the groups on IQ, the better the models do there.
  - Without IQ, that dependence weakens and is no longer significant.
- 1-b is inconclusive because the site labels are noisy. Each site has ~11 training rows, and the matching label of 9 of 19 sites flips across seeds (agreement ≤ .6).
- 1-c points the same way as 1-a. A model trained on less IQ-confounded rows generalizes at least as well with fewer rows. With 3 seeds this is suggestive only.
- 1-d says site mixing inside the training rows does not inflate CV. The site problem is about recruitment, not about leaking site identity.

Evidence:
- Case-control designs overestimate diagnostic accuracy (Lijmer 1999 JAMA; Rutjes 2006 CMAJ).
- Multi-site biomarkers are fragile under dataset shift (Traut 2022 NeuroImage).

## Part 2. Sex × age subgroups and Group DRO

Validation AUROC by group, pooled over seeds, with bootstrap 95% CIs (`subgroup_auc.csv`, `fig2a_subgroup_auc.png`):

| group (val n pooled) | MLP | logreg | rf | hgb |
|---|---|---|---|---|
| F-child (45) | .680 | .656 | .766 | .644 |
| F-adolescent (62) | .521 | .548 | .632 | .679 |
| F-adult (45) | .530 | .603 | .611 | .492 |
| M-child (281) | .541 | .547 | .623 | .532 |
| M-adolescent (395) | .546 | .582 | .633 | .607 |
| M-adult (282) | .597 | .626 | .577 | .613 |

- The CIs of the female groups are about ±.16 wide, so no female-vs-male difference is established.
  - The weak spots are M-child for MLP/logreg/hgb, and F-adult for hgb.
- Worst-group AUROC (per seed, groups with ≥ 4 per class) is .42–.46, which is below chance.
  - The worst group changes across seeds: F-adolescent, F-adult, M-child, M-adult. So part of it is small-sample noise.

| model | method | AUROC | worst-group AUROC | Δ worst vs ERM (seeds up, paired t p) |
|---|---|---|---|---|
| logreg | ERM | .587 ± .025 | .462 ± .106 | |
| logreg | balanced 1/n_g | .585 ± .033 | .441 ± .130 | −.022 (3/5, .67) |
| logreg | Group DRO | .590 ± .027 | .475 ± .106 | +.013 (4/5, .40) |
| hgb | ERM | .590 ± .042 | .422 ± .103 | |
| hgb | balanced 1/n_g | .586 ± .044 | .434 ± .140 | +.013 (3/5, .56) |
| hgb | Group DRO | .587 ± .052 | .459 ± .112 | **+.037 (5/5, .011)** |

**Reading.**
- Group DRO (Sagawa 2020) improves the worst group without costing overall AUROC.
  - For hgb it improves on all 5 seeds, mostly by lifting F-adult from .37 to .48.
  - Simple group re-weighting does not help.
- The effect is small next to the seed-to-seed spread. Report it as "worst-group improvement at no average cost", not as a fairness fix.

## Part 3. Clinical utility at real prevalence

Target prevalence: 3.2%, i.e. 1 in 31 (CDC ADDM, Shaw et al. MMWR 2025). Probabilities are moved by a prior shift from the training-row ASD rate.

| model | Brier | calib. slope | Se .8 → Sp | PPV at 48% | PPV at 3.2% | NPV at 3.2% | positives per true case at 3.2% |
|---|---|---|---|---|---|---|---|
| MLP | .280 | .27 | .24 | .51 | .034 | .973 | 29 |
| logreg | .267 | .25 | .30 | .53 | .037 | .979 | 27 |
| hgb | .265 | .30 | .32 | .54 | .038 | .980 | 27 |
| rf | .238 | 1.28 | .36 | .56 | .041 | .983 | 25 |

- **Calibration.** A slope well below 1 means the predictions are too extreme.
  - Constant 0.5 has Brier .25, so MLP, logreg and hgb are worse than not predicting at all, on the probability scale.
  - rf is the only one near calibrated (slightly under-confident).
- **PPV.** At 3.2% the PPV barely rises above the prevalence (3.2% → 3.4–4.1%).
- **Decision curve.** Measured as net benefit over the better of "refer all" and "refer none":
  - The models add 3–5 per 1,000 only for threshold probabilities p_t ≈ .02–.05, i.e. right at the prevalence.
  - Above p_t ≈ .06 the gain is ~0 (rf ≤ .6 per 1,000).
- **Reading.** The ABIDE-trained phenotype classifier is not a screening tool. Its numbers come from a ~50:50 case-control sample. This is a strong argument for the report's limitations section.

## Idea 5. Phenotype "Fightin' Words" (Monroe et al. 2008)

Setup:
- 24 clinical descriptor tokens per subject, with cut-offs set by external clinical norms:
  - IQ bands at 85 / 115
  - VIQ–PIQ gap ≥ 15
  - Edinburgh handedness ±40
  - mean FD ≥ .25 mm
  - eyes open/closed, sex, age band
- Rare tokens (< 2% of subjects) are dropped: all BMI tokens.
- Weighted log-odds with an informative Dirichlet prior, computed on training rows only (`fightin_words_summary.csv`).

| ASD-leaning token | z (sd), sign-agreeing seeds | TC-leaning token | z (sd), seeds |
|---|---|---|---|
| VIQ<85 | +2.18 (.67), 5/5 | VIQ≥115 | −1.42 (.50), 5/5 |
| FIQ<85 | +2.07 (.41), 5/5 | FIQ≥115 | −1.23 (.48), 5/5 |
| V<P(15+) | +1.99 (.46), 5/5 | female | −.96 (.75), 5/5 |
| PIQ<85 | +1.65 (.49), 5/5 | V~P | −.83 (.31), 5/5 |
| motion:high | +1.29 (1.17), 4/5 | motion:low | −.72 (.43), 5/5 |
| left-handed | +.96 (.30), 5/5 | right-handed | −.49 (.39), 4/5 |

Literature check:
- **Atypical handedness:** a meta-analysis finds ASD individuals 2.49 times more likely to be left-handed (Markou et al. 2017, Neuropsychol Rev).
- **Head motion:** ASD participants move more in the scanner in ABIDE-II (2026, Diagnostics).
- **Verbal < performance profile:** Joseph et al. 2002.

### Subgroup clouds: what survives IQ matching (`fig5c`, `fig5d`, `fightin_words_subgroups.csv`)

| token | matched sites | unmatched sites | male | female | child | adult |
|---|---|---|---|---|---|---|
| FIQ<85 | +.23 | +1.50 | +2.03 | +.35 | +.60 | +.65 |
| FIQ≥115 | +.23 | −1.61 | −1.09 | −.48 | −1.70 | −.20 |
| VIQ≥115 | +.10 | −1.10 | −1.42 | −.30 | −1.53 | −.12 |
| motion:high | +.70 | +1.07 | +.99 | +.83 | +1.49 | −.04 |
| left-handed | +.73 | +.12 | +.99 | −.06 | +.35 | +.76 |

- **IQ matching.** In IQ-matched sites, every IQ descriptor falls to |z| ≤ .5. In unmatched sites, they keep |z| ≈ 1.1–1.6.
  - Motion and handedness remain ASD-leaning in matched sites.
  - This is the token-level version of Part 1.
- **Sex and age.** The IQ descriptors are strong in males and children, and weak in females and adults.
  - Part of that is shrinkage in small groups.
  - It is consistent with the female-phenotype literature and with Part 2.
- **Cross-subgroup token-z correlation:** male–female ρ = .47, child–adult .52, matched–unmatched .40. So the descriptor profile is only moderately shared across groups.

### Token classifier

| model (24 binary tokens) | val AUROC | val acc |
|---|---|---|
| Bernoulli NB | .605 ± .034 | .576 |
| L1 logistic | .598 ± .034 | .575 |
| notebook baseline (all 118 columns, test types included) | .638 ± .028 | .622 |

- The fair reference is the leak-free set of Part 2.1: MLP .566, logreg .591, rf .629.
  - 24 binary clinical descriptors match or beat the 80-column MLP and logreg.
- The rule card (`fig5e`) keeps VIQ<85 (+1.34) and V<P(15+) on all 5 seeds.

## Caveats

- Matching labels and subgroup estimates rest on ~11 training rows per site and ~9 validation rows per female group per seed. Read the effects as direction, not size.
- The FD threshold .25 mm is one common exclusion value, not a validated clinical cut-off. It is configurable (`FD_HIGH`).
- Pooled-over-seed AUROCs reuse subjects across seeds. They are descriptive.

## Suggested use in the final report

- **Discussion / limitations:**
  - Part 1 (site AUROC vs *d*, plus the matched-site token cloud) as evidence of spectrum bias.
  - Part 3 (PPV at 3.2%, decision curve) as the clinical-utility limit.
- **Fairness paragraph:** Part 2 (subgroup table, plus Group DRO hgb +.037 worst-group on 5/5 seeds).
- **Figures:** `fig1a_site_auc_vs_d.png`, `fig5c_wordcloud_subgroups.png`, `fig3c_decision_curve.png`.
