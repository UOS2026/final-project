# Leakage review: literature, data audit, and leak-free training (validation only)

Written 2026-11-28. Every model number here is a **validation** AUROC (mean ± sd over seeds 0–4, inductive).
**No test numbers.**

| what | code | raw output |
|---|---|---|
| data audit | `scripts/leak_audit.py` | `results/leak_audit/leak_audit.csv` |
| training | `scripts/run_leakfix.py` | `results/leakfix/leakfix_{val,summary}.csv` |

## 1. What counts as leakage

**A column leaks if its value, or whether it was measured at all, depends on the diagnosis.** A new, undiagnosed
subject would not have it in the same form.

Four questions:

1. **Label or outcome?** Is it the diagnosis itself, a diagnostic instrument, or a consequence of the diagnosis?
   This is type L2 in Kapoor & Narayanan 2023, "a feature that is a proxy for the outcome".
2. **Process?** Did the diagnosis decide whether the column was measured, or which test was given? Then the
   missingness or the test name carries the label.
3. **Artefact?** Is it a trace of data collection, such as an ID or the row order?
4. **Otherwise legitimate.** A value measured the same way for both groups is not leakage, even when the groups
   differ on it (IQ, age, sex, motion).
   - It can still be a **confound** (a site or motion difference) or carry **recruitment bias**.
   - Those limit generalisation and are reported, but the columns are not removed.

## 2. What the literature does

The literature search was done by a sub-agent and checked against the full text where accessible.
- **[R]** = read in the full text.
- **[A]** = abstract or secondary source only.

| column group | how papers treat it | papers |
|---|---|---|
| DSM_IV_TR | never an input; it is a label subtype | Di Martino 2014 (DiM14) [R]; Kapoor & Narayanan 2023, L2 [R] |
| ADOS, ADI-R, SRS, SCQ, AQ | **excluded as leakage**; used only for post-hoc checks | Ghorbani 2021 drops phenotypes that exist only for ASD patients "to prevent label leakage" [R]. Stephens 2023 drops columns with a direct relation to the label [R]. Nielsen 2013 and Heinsfeld 2018 use them only post hoc [R]. Plitt 2015 calls its SRS classifier (95 %) somewhat circular [R]. In DiM14, ADOS/ADI-R defined the diagnosis in 13 of 20 samples, and controls were screened by SRS/SCQ cut-offs [R]. |
| Vineland | not an input; collected for ASD at some sites | Nielsen 2013, post hoc [R] |
| medication, comorbidity | not used | Yale did not collect TC history (ABIDE site pages) [R]. Medication is the L2 example in Kapoor & Narayanan [R]. |
| SUB_ID, row order, SUB_IN_SMP | not discussed | only the general taxonomy (L2/L3) |
| IQ test type, WISC-IV | not discussed as features | ABIDE site pages: the test varies by site and age [R]. No paper reports that it depends on the diagnosis; our data shows it does at some sites (section 3). |
| FIQ / VIQ / PIQ | **input** in phenotype-only classifiers; **confound** (matched or covariate) in imaging work | Input: Parikh 2019 (IQ alone .641) [R], Ghiassian 2016 [R]. Covariate: DiM14 [R]. Recruitment rules differ by group: Caltech excluded FIQ < 80 for ASD only, KKI used a looser cut-off for ASD, Pittsburgh matched controls to ASD within 12 IQ points (ABIDE site pages) [R]. |
| age, sex, handedness | input and confound | Parisot 2017/2018, EV-GCN 2020, Mueller 2024, Parikh 2019, Ghiassian 2016 [R]; DiM14 (TC more often right-handed) [R] |
| site, eye status | **input** in population-graph papers; **confound** elsewhere (leave-site-out, harmonisation) | Parisot 2017/2018 [R]; Abraham 2017, Heinsfeld 2018 [R]; Saponaro 2022 [R]; Serra 2023 warns that harmonising before the split is leakage [A]; Traut 2022 [A] |
| anat_* / func_* QC, head motion | **confound**: ASD participants move more, and motion mimics ASD connectivity. Two GNN papers use QC metrics as input without checking them. | DiM14, Nielsen 2013, Abraham 2017 (motion-only classifier at chance after QC) [R]; Deen & Pelphrey 2012 [R]; Nebel 2022 [R]; MRIQC: metrics cluster by site [R]; MMGL 2022, DeepASD 2024 use them as input [R] |
| qc_rater pass/fail | never an input; an exclusion variable that correlates with diagnosis | Abraham 2017 [R]; Nebel 2022 [R]; MRIQC, rater κ = .39 [R] |

DiM14 filled missing FIQ with diagnosis-group means within site for its own analysis. That would put the label
into the feature.
- We checked the released table for this:
  - Its 80 non-integer FIQ values are (VIQ + PIQ) / 2 at UM_1 and UM_2 (54 + 19 rows, exact match).
  - At OHSU (7 rows) they are prorated short-form scores.
  - None is a group mean, so this leak is not in our data.

Papers the agent could not open:
- Full text blocked: Traut 2022.
- Abstract only: Dennis 2009, Serra 2023, Wachinger 2021.
- Not checked: Yan 2013.

## 3. Data audit of the 49 notebook inputs

The audit reads labels only from each seed's training and validation rows (444 subjects). Test labels are never
read. Values below are the mean over the 5 seeds.

An **exclusive cell** is a site where at least 3 subjects of one group have a given state and none of the other
group does, while the other group has at least 3 subjects there. The state is a test name, or measured vs missing.

| column | exclusive-cell subjects / 444 | where | AUROC, column alone | verdict |
|---|---|---|---|---|
| VIQ / PIQ / FIQ_TEST_TYPE | 27 / 29 / 21 | UCLA_1, UCLA_2 (WISC-IV for ASD), UM_1 (DAS-II for ASD), SBL (GIT for ASD), UM_2 (WASI for TC) | .61 / .60 / .54 | **process leakage** |
| FIQ / VIQ / PIQ, BMI: measured or not | 2–5 | SBL: measured for ASD only | values .57 / .60 / .56 (BMI .50) | **process leakage at SBL**; the values themselves are legitimate |
| AGE_AT_MPRAGE, QC metrics: missing | 1–2 | UCLA_1: missing for ASD only | ≈ .50 | **process leakage at UCLA_1** (small) |
| func_num_fd, func_perc_fd, func_outlier, func_mean_fd (motion) | ≈ 1 (UCLA_1 missingness only) | — | .57 / .55 / .55 / .54 | confound, not leakage |
| qc_rater_* | 2–9 (YALE "maybe", LEUVEN_2 "OK": both small counts) | — | .48–.52 | weak selection variable |
| site / eye status / age / sex / handedness | 0–3 | — | .50 / .49 / .49 / .52 / .49–.52 | legitimate |
| WISC_IV_* (95 % missing) | 0 | — | ≈ .50 | legitimate |

Earlier audits, kept for reference:
- SUB_ID alone gives .959.
- ADOS is missing for 94–100 % of TC.
- 134 of 136 medicated subjects are ASD.

None of these columns is a notebook input.

## 4. Verdicts and handling

| verdict | columns | handling |
|---|---|---|
| leakage: label or outcome | DSM_IV_TR, ADOS, ADI-R, SRS, SCQ, AQ, Vineland, medication, comorbidity | never used (not notebook inputs) |
| leakage: artefact | SUB_ID, FILE_ID, row index | never used; never sort or split by them |
| leakage: process | IQ test type (all three); site-specific measured / missing patterns (SBL IQ + BMI, UCLA_1 QC + AGE_AT_MPRAGE, and others the rule finds) | **removed in the leak-free recipe**, see below |
| confound | site, eye status, head motion and QC metrics, qc_rater | kept; a sensitivity run without the QC columns |
| legitimate, with recruitment bias | FIQ / VIQ / PIQ values, sex | kept; the bias is noted in the report |
| legitimate | age, handedness, WISC-IV, BMI values | kept |

**Leak-free recipe** (`harmonised_no_tt`). The rule was fixed before looking at validation scores.
1. **Harmonisation.** For each seed, look only at the 222 training rows. If a site × column shows a process
   state (measured vs missing, or the test name) in at least 2 subjects of one group and none of the other,
   blank that column for every subject at that site (train, val and test alike).
   - This flags 11–35 cells per seed; the list is in `leakfix_val.csv`.
   - After blanking, the column's missingness carries no label at that site.
2. **Drop all three IQ test-type columns and their MISS_ flags.** The rule sees only about 11 training subjects
   per site, so it misses a leaking site in some seeds; dropping the columns closes that gap.

Everything else is the final RF recipe: F3 + IQ-deviation features, MissForest, 1000 trees, leaf 5, sqrt,
max_samples .5, entropy, all fit on the training rows only.

## 5. Results (validation AUROC)

| variant | features | final RF recipe | notebook baseline (zero fill + MLP) | RF − baseline |
|---|---|---|---|---|
| full (as specified) | 168 / 118 | .680 ± .026 | .638 ± .028 | +.042 (4/5 seeds, p = .10) |
| no test type | 131 / 80 | .655 ± .030 | .566 ± .033 | +.088 (5/5, p = .023) |
| harmonised only | 162 / 112 | .658 ± .029 | .577 ± .032 | +.081 (5/5, p = .029) |
| **leak-free (harmonised + no test type)** | 131 / 80 | **.659 ± .028** | **.564 ± .033** | **+.095 (5/5, p = .017)** |
| harmonised, no QC columns | 113 | .656 ± .052 | — | — |
| strict (leak-free, no QC) | 82 | .625 ± .043 | — | — |

- Per seed:
  - leak-free RF: .642 / .630 / .651 / .700 / .672
  - leak-free baseline: .619 / .548 / .570 / .532 / .551
- Accuracy:
  - leak-free RF .616
  - leak-free baseline .570
- The `full` rows reproduce `models/final_rf/index.csv` and the baseline's .638 exactly.

## 6. Reading

- **The baseline depends on the leak much more than our model does.**
  - Removing the process leakage costs the final RF .021, on every seed (p < .001).
  - It costs the baseline .074, on every seed (p = .008).
  - The zero-fill MLP leans on the test-type one-hots, which encode site × diagnosis at the leaking sites.
  - Like for like, the gain over the baseline grows from +.042 to +.095.
- Our model's leak-free score (.659) is close to the earlier "no test type" sensitivity (.655). Harmonisation keeps
  some legitimate test-type information at non-leaking sites, but it adds little.
- **QC and motion.** Removing them changes the mean by −.003 but makes the seeds unstable (.575–.717). The model
  does not lean on motion, so we keep them.
- **Strict variant.** Removing the QC columns as well drops it to .625. With the QC columns kept, dropping the
  test types costs nothing (.658 vs .659); without them it costs .03. The seeds are unstable, so the cause is
  unclear. This variant is shown for completeness only.
- **What is still left:**
  - IQ values carry recruitment bias: TC were recruited with IQ cut-offs and matching rules that differed by
    group and site. The IQ-deviation features use the wider ASD IQ spread, and part of that spread comes from
    recruitment. This is a generalisation limit, not leakage.
  - Site is not a shortcut in these splits (alone .504).

## 7. Suggestion

- Report both comparisons: ".680 vs .638 with all notebook inputs" and ".659 vs .564 after removing
  measurement-process leakage".
- For the single test run on 12/7, test the leak-free RF and the leak-free baseline once each, as compared
  models, next to the final RF.
- Whether the leak-free RF becomes the main model is a team decision.
