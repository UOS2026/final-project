# Clinical knowledge as features and priors (validation only)

Written 2026-11-28. All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers.**

| | |
|---|---|
| Code | `scripts/run_clinical.py` |
| Raw outputs | `results/leakfree/clinical/` (leak-free inputs), `results/clinical/` (original inputs) |
| Literature | collected by a sub-agent. **[read]** = seen in the abstract or full text; **[secondary]** = taken from another source. Unverified items are listed at the end. |

## 1. How clinicians diagnose ASD

- **DSM-5** (reprinted in AAP 2020, Table 1) [read]:
  - all three social-communication deficits (A1–A3);
  - at least two of four restricted or repetitive behaviours (B1–B4);
  - early onset and impairment;
  - not better explained by intellectual disability.
  - IQ and language enter as **specifiers and differential diagnosis**, not as criteria.
- **ICD-11 6A02** [secondary] uses the same two domains. Its subcodes record intellectual disability and language.
- **NICE CG128** (2011) [read]:
  - diagnosis rests on a developmental history and direct observation, often with an autism-specific tool;
  - the physical exam looks for causes (head size, dysmorphic features), not for the diagnosis;
  - clinical judgement integrates all sources, and no single tool is enough;
  - "Autism may be under-diagnosed in girls".
- **AAP 2020** (Hyman et al., Pediatrics 145:e20193447) [read]:
  - there is no laboratory test;
  - ADOS-2, CARS-2 and ADI-R support the clinician;
  - a cognitive test is needed to attribute symptoms and to diagnose co-occurring intellectual disability.
- **Tool accuracy:** ADI-R and ADOS together are 80.8 % correct against the multidisciplinary gold standard (Falkmer 2013) [read]. In the Cochrane review for preschool children, ADOS has sensitivity .94 and specificity .80 (Randall 2018) [read].

**So what clinicians weight is behaviour**: social communication and restricted or repetitive behaviour, observed and taken from the history. In ABIDE those are ADOS, ADI-R, SRS, SCQ and the DSM code. **They are the label** and stay excluded (`leakage_note.md`). Handedness is not mentioned in either guideline. Sex enters only as a warning about missed girls.

## 2. What can be reflected: non-behavioural correlates in the notebook inputs, with literature effect sizes

The features are scored on clinical (population-norm) scales. Priors are Gaussian on the log-odds ratio per unit of the feature. There are two prior sets:
- **Population**: literature values taken at face value.
- **Design-aware**: ABIDE matched controls on sex and IQ at many sites and mostly excluded intellectual disability, so the matched variables are centred at 0. Handedness is shrunk for samples with IQ > 70.

| feature (unit) | literature | population prior (mean, sd) | design-aware prior |
|---|---|---|---|
| male | M:F 3.32 in high-quality studies, 4.20 pooled (Loomes 2017 JAACAP, 54 studies) [read]; ADDM 2022 3.4 (Shaw 2025 MMWR) [read] | (1.19, 0.3) | (0, 0.5): matched |
| non-right-handed | 3.48× more often non-right-handed (Markou 2017 Neuropsychol Rev, 723 ASD vs 476 TD) [read, abstract; OR form unconfirmed] | (1.25, 0.5) | (0.6, 0.5) |
| FIQ ≤ 70 | 39.6 % of 8-year-olds with ASD (ADDM 2022) [read], vs about 2.3 % under the norm curve | (3.3, 1.0) | (0, 0.5): mostly excluded |
| FIQ z² on the norm (wider spread) | wide or bimodal IQ distribution (Charman 2011; Wolff 2022) [read]; no meta-analysis of the variance | (0.3, 0.5) | (0, 0.5) |
| unsigned VIQ–PIQ gap ≥ 15 | significant gap in 56–62 % vs about 30 % in the norms (Joseph 2002; Ankenman 2014) [read] | (1.1, 0.5) | same |
| signed VIQ − PIQ | direction inconsistent (Chiang 2014 meta-analysis compares ASD subgroups only) [read] | (0, 0.5) | same |
| WISC-IV PRI − PSI (/15) | meta-analysis vs norms: PSI g = −.75, PRI g = +.01 (Ferreira 2026) [read] | (0.76, 0.4) | same |
| WISC-IV PRI − WMI (/15) | WMI g = −.48 (Ferreira 2026) [read] | (0.49, 0.4) | same |
| Block Design − Coding (/3) | 10.5 vs 7.3 in a WISC-IV sample with IQ > 70 (Oliveras-Rentas 2012) [read]; not found in SNAP | (0.5, 0.5) | same |
| BMI (/5) | obesity OR 1.93 over the lifespan (meta-analysis, 62 studies) [read]; huge heterogeneity | (0.3, 0.3) | same |
| missing indicators | — | (0, 1) | same |

Head motion is not a clinical variable. ASD participants are excluded for motion more often (Nebel 2022) [read]; it stays in the models as a confound, as before.

## 3. Results (validation AUROC)

| model | original inputs | **leak-free** |
|---|---|---|
| clinical features only, ridge logistic (flat priors) | .574 | .572 ± .040 |
| clinical features only, population priors | .589 | .585 ± .046 |
| clinical features only, design-aware priors | .584 | .583 ± .051 |
| quadratic-IQ GLM (reference) | .679 | .675 |
| quadratic-IQ GLM + male, non-right, VIQ − PIQ, PRI − PSI | .667 | .669 |
| final-RF recipe (reference) | .680 | .659 |
| final-RF recipe + all clinical features | .677 | .656 |
| statistics + RF, rank average 1/3 each (reference) | .688 | **.680** |
| … with the clinical RF in place of the RF | .686 | .678 |
| … plus the design-aware clinical model (1/4 each) | .686 | .677 |

The coefficients fitted on the training rows (leak-free, mean over seeds) all go in the literature's direction:
- male +.09 (flat) / +.16 (design-aware)
- non-right-handed +.11 / +.42
- unsigned VIQ–PIQ gap +.27 / +.78
- signed VIQ − PIQ −.28, i.e. VIQ < PIQ goes with ASD
- PRI − PSI +.02 flat, +.56 with the prior

The WISC-IV and intellectual-disability coefficients are mostly the prior. WISC-IV is observed in 5 % of subjects, and FIQ ≤ 70 is rare in ABIDE.

## 4. Reading

- **The clinical knowledge can be written into the model, but it does not raise performance.** On its own it reaches .57–.59. Added to the GLM, the RF or the rank average, it changes them by −.002 to −.006.
- **Why:**
  1. What clinicians weight is behaviour, and in ABIDE that is the label.
  2. The non-behavioural correlates are weak in a case-control sample matched on sex and IQ, with intellectual disability mostly excluded. Sex and intellectual disability carry almost no signal by design.
  3. The IQ shape that is left (wider spread, uneven profile) is already captured by the quadratic GLM and the IQ-deviation features.
- **The literature priors help only the clinical-only model** (+.01–.02 over flat priors). There the data are too thin to estimate the WISC-IV and handedness effects.
- **For the report**, this is a check worth one sentence: "clinically informed features and literature priors reproduce the published directions but add nothing (−.002 to −.006); the diagnostic information clinicians use is behavioural and therefore excluded as label leakage."

## Unverified items from the literature search

- Markou 2017: confidence intervals, and whether 3.48 is an OR (paywalled).
- Kahathuduwa 2019: the confidence interval of its RR.
- Hill 2015: the OR of about 1.10 (seen only in a secondary source).
- Mayes & Calhoun 2008: the index means.
- Charman 2011: the discrepancy rates.
- Ankenman 2014: the final published numbers.
- ICD-11: the subcode wording.
- Packheiser 2025: an autism-specific handedness OR.
- Ferreira 2026: the number of studies per index. Its PSI g appears as both −.75 and −.76.
- NICE: section numbers are from the 2011 PDF.
