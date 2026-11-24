# Stage 5 pre-check: ABIDE II readiness (validation only)

Written 2026-11-25 04:30. All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers** appear here.
Nothing from ABIDE II has been downloaded. Downloading needs the user's OK, and the composite file needs a NITRC login.

## What ABIDE II offers (public pages only)

- **Phenotypic file.** `ABIDEII_Composite_Phenotypic_File` (517 KB) and `ABIDEII_Longitudinal_Composite_Phenotypic_File` (38 KB), both on NITRC (https://www.nitrc.org/frs/?group_id=404). Both are dated 2016-06-24 and need a NITRC login.
- **Size.** 19 sites, 1,114 subjects (521 ASD / 593 TC) according to https://fcon_1000.projects.nitrc.org/indi/abide/abide_II.html.
  - The 2016 composite file probably holds 1,044 subjects. Stanford and Miami (70 subjects) were added in 2017 as separate site files. This is not confirmed.
- **Columns** (ABIDE II data legend, https://fcon_1000.projects.nitrc.org/indi/abide/ABIDEII_Data_Legend.pdf):
  - Same as ABIDE I: DX_GROUP, AGE_AT_SCAN, SEX, handedness, FIQ / VIQ / PIQ and their test types, EYE_STATUS_AT_SCAN, BMI, medication.
  - Missing: the QAP quality / head-motion measures (anat_*, func_*), the qc_* ratings and the WISC-IV subscales.
  - Label-leaking scores (ADOS, ADI-R, SRS, SCQ, AQ) are there too but must stay excluded, as in ABIDE I.
- **Quality metrics.** A public `ABIDEII_MRI_Quality_Metrics.zip` (196 KB) is linked from the ABIDE II page. It is not known whether it uses the same QAP definitions as ABIDE I's columns.
- **Overlap with ABIDE I.**
  - The longitudinal collections ABIDEII-UCLA_Long (21 subjects) and ABIDEII-UPSM_Long (17 subjects) reuse ABIDE I SUB_IDs. Drop every SUB_ID that appears in ABIDE I.
  - All other ABIDE II IDs fall in 28675–30151, outside ABIDE I's 50002–51606.
- **Terms.** INDI data are free for non-commercial research (CC BY-NC-SA) after registering at NITRC. No ABIDE II-specific statement about course use was found.

## Simulation: adding subjects that lack the QC / WISC columns

The experiment uses ABIDE I only (`run_val_improve.py lcm:<imp>`, `grape_inductive.py lcm`).
- For each seed, a stratified 25 % or 50 % **core** of the training split keeps every column. It uses the same draws as the learning curve.
- The **rest** of the training split is added with the columns ABIDE II lacks blanked: anat_*, func_*, qc_*, WISC_IV_*. The missingness flags follow.
- **qcsite** additionally gives the added subjects new site labels, because ABIDE II uses its own site IDs.
- Validation subjects are never altered.
- Trees: the 9 learning-curve configurations (CatBoost, RF, ET, XGB, LGBM, MLP, LR) × MICE-clip / MissForest / none, averaged.
- GRAPE: the 4 learning-curve configurations (G2, dim 128), averaged. Blanked cells are simply absent edges.

| ensemble val AUROC | trees | GRAPE |
|---|---|---|
| 55-subject core only | .623 ± .024 | .587 ± .026 |
| 55 core + 167 added without QC / WISC | .657 ± .019 (+.034, 5/5, p = .020) | .623 ± .029 (+.036, 5/5, p = .005) |
| … and relabelled sites | .653 ± .020 (+.030, 5/5) | .618 ± .017 (+.031, 5/5) |
| 111-subject core only | .650 ± .026 | .619 ± .026 |
| 111 core + 111 added without QC / WISC | .667 ± .017 (+.017, 4/5, p = .07) | .650 ± .032 (+.031, 5/5, p = .003) |
| … and relabelled sites | .662 ± .020 (+.012, 5/5) | .641 ± .023 (+.023, 5/5) |
| all 222 unmasked (upper bound) | .683 ± .020 | .670 ± .029 |

- Added subjects help even without the QC / WISC columns and with unseen site labels. They keep about 40–60 % of the gain that the same subjects bring with all their columns (trees +.060 and GRAPE +.083 from the 55 core).
- GRAPE gains as much or more in absolute terms (+.031 vs +.017 from the 111 core), but it stays below the trees at every point.
- The plan for ABIDE II is therefore reasonable even though its QAP columns are missing. Possible next steps:
  - add the quality-metrics zip if its measures match;
  - otherwise keep the QC columns as missing for ABIDE II subjects.
- Caveat: real ABIDE II subjects also differ in scanner, site and recruitment. That shift is only partly simulated here by the site relabelling.

## Files (final/results/)

- `lcm/lcm_{miceclip,missforest,none}.csv` and `*_preds.pkl` (trees)
- `lcm_grape/lcm_grape_p*.csv` and `*_preds.pkl` (GRAPE)
- The baselines for comparison are `lc/` and `lc_grape/` (learning curve on the same core draws).
