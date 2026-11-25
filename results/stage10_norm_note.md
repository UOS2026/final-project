# Stage 10 results note: normative-model deviations and QC-note flags (validation only)

Written 2026-11-25 14:20 by the '데이터 구조 (fork)' session. All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers** appear here.
Code is in `scripts/run_stage10_norm.py` and `ubai/s10n_cpu.sbatch`. The model families SVM / GP / kNN / LDA / TabM are covered by the main session's `cpu9` run and are not repeated here.

## What was tried

- **Normative modelling** (Marquand et al. 2016; Bethlehem et al. 2020 for autism on ABIDE).
  - Each IQ, handedness, BMI and image-quality numeric gets a norm: a ridge regression on age, age², sex and site, fit on the **training controls only**.
  - Every subject's deviation z = (value − norm) / control residual sd is appended to F3.
  - Training rows get out-of-fold z's: their norms come from the controls of the other 4 folds, so no control shapes its own norm. Validation rows use norms from all training controls.
- **QC-note flags.**
  - The free-text QC rater notes in df_raw are not in the notebook's feature list. Examples: "headmotion", "noise", "dorsal cropped", "skull-striping fail", "no func images".
  - They become a note-present flag per rater column plus 7 keyword flags.
  - Without any fitting, rater-3 anatomical notes go with an ASD rate of .65 when present against .47 when absent (108 subjects).

## Results

All rows use the stage-3 CPU grid × MICE-clip / MissForest / none, 65 configurations per seed, plain average.

| variant | plain avg val AUROC | acc | vs base | seeds better |
|---|---|---|---|---|
| F3 (base) | .681 ± .018 | .630 | — | — |
| + normative z | .668 ± .016 | .622 | −.013 (p = .07) | 1/5 |
| + QC-note flags | .682 ± .024 | .633 | +.001 (p = .85) | 2/5 |
| + both | .667 ± .018 | .624 | −.014 (p = .03) | 0/5 |

- **Normative deviations hurt**, mostly through the boosting models (XGB −.021, LGBM −.017, CatBoost −.015). The z-scores carry no more univariate signal than the raw values on the training rows: mean |AUC − .5| is .067 for both. So they mainly add 21 near-duplicate, noisier columns that the boosters split on. With about 115 training controls spread over 20 sites (about 6 per site), the norms themselves are noisy.
- **QC notes add nothing.** Their signal is head motion, which the func_*_fd columns already carry.

## Files (final/results/)

`s10n/s10n_{miceclip,missforest,none}.csv` and `*_preds.pkl` (validation and OOF probabilities; keys `(feat, imp, model, hp_json, seed)` with feat `F3+base|norm|notes|norm+notes`)
