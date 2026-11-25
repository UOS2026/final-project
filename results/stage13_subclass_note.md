# Stage 13 results note: subclass training, label cleaning and per-site correction (validation only)

Written 2026-11-25 17:10 by the '데이터 구조 (fork)' session. All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers** appear here.
Code is in `scripts/run_stage13_subclass.py` and `ubai/s13_cpu.sbatch`. This stage is not in the progress report: the user asked for that report to cover only the work up to stage 12.

## What was tried

Every earlier stage changed the features, imputer or model. This stage changes only the **training labels**, never the features or the validation rows.

- **Subclass training** ("hidden stratification", Sohoni et al., NeurIPS 2020).
  - ASD is heterogeneous: autistic-disorder subjects have lower IQ, Asperger subjects normal or high IQ.
  - The training rows get K > 2 subclass labels and a multi-class model is fit. P(ASD) is the sum of the ASD subclass probabilities.
  - `dsm3` / `dsm4`: the DSM-IV-TR subtype (`DSM_IV_TR`) as subclasses. dsm3 is TC / autistic / Asperger + PDD-NOS; dsm4 is TC / autistic / Asperger / PDD-NOS. ASD rows with code 0 or a missing code go to "autistic".
    - **Team decision needed**: `DSM_IV_TR` is a diagnostic refinement of the label. It is used **only as a training target**, like the stage-8 privileged SRS target. It is never a feature and is never read for validation rows.
  - `kmcore2/3`, `kmiq2`: k-means inside each class on age, IQ and mean FD, or on IQ only. No extra columns are used.
  - `none2` is the same multi-class code with the 2 original classes. It separates the effect of the multi-class machinery from the effect of the subclasses.
- **Label cleaning** (confident learning, Northcutt et al., JAIR 2021).
  - A teacher (RF + XGB + LR) gives 5-fold OOF P(ASD) on the training rows.
  - `clean10` / `clean20` drop the 10 % / 20 % of rows with the lowest probability of their own label.
  - `cl` drops a row when the other class is at least as likely as that class's mean self-confidence, and more likely than the row's own label. This drops 23–42 % of the rows.
- **Students**: CatBoost, RF, ET, XGB, LGBM and LR, as in stage 11, with F3 and MICE-clip or MissForest. The boosters early-stop on the binary validation log-loss of P(ASD), whatever K is.

## Results

"Ensemble" is the plain average of the 6 students × 2 imputers. The reference, `none`, is the same students fit the standard binary way: **.684 ± .016**.

| variant | ensemble val AUROC | vs none | seeds better |
|---|---|---|---|
| dsm4 (DSM subtypes, 4 classes) | .685 ± .017 | +.000 (p = .90) | 4/5 |
| dsm3 | .684 ± .017 | ±.000 | 4/5 |
| none2 (multi-class code, 2 classes) | .683 ± .017 | −.002 | 1/5 |
| k-means subclasses, core 2 / IQ 2 / core 3 | .676 / .674 / .672 | −.009 / −.011 (p = .008) / −.012 (p = .017) | 0–1/5 |
| label cleaning, 10 % / 20 % / CL rule | .673 / .670 / .665 | −.011 / −.015 / −.019 | 1–2/5 |

- **DSM subtypes help only the weaker single models.**
  - XGB gains +.015 (p = .037, 8/10 imputer × seed pairs) and RF +.005 (p = .07, 8/10). CatBoost and LGBM do not change.
  - About +.005 of the XGB gain comes from the multi-class machinery itself (none2).
  - The ensemble does not move.
- **Unsupervised subclasses hurt.** The k-means clusters are not ASD subtypes, so the extra boundaries only cost data per class. CatBoost loses .03.
- **Label cleaning hurts.** The "suspicious" rows are mostly hard but correctly labelled subjects, such as high-IQ ASD. Removing them loses information and shrinks the training set. CatBoost loses .02–.04.

### Per-site correction of the grand ensemble (13b, post-hoc, local)

- Setup: a logistic regression of the training labels on [logit(OOF grand-ensemble score), site one-hot], fit on training rows only and applied to validation.
- Result: it **lowers** validation AUROC from .683 to .658 / .632 / .614 (C = 0.1 / 1 / 10; p ≤ .03; 0/5 seeds better).
- About 11 training subjects per site are too few for a site intercept. The trees already use site where it helps.
- Script: scratchpad `s13b_site.py`. Nothing was saved to results/.

## Conclusion

The label side does not lift the ensemble either. Together with stages 6–12, every axis has now been tried — features, imputer, model, augmentation, distillation, ensembling and labels — and the selection-free grand ensemble (.685) still holds. For the final report, a DSM-subtype-trained XGB (.677 vs .663) is one more way, like fold bagging and distillation, to bring a single model close to ensemble level. It needs the team's OK on using `DSM_IV_TR` as a training target.

## Files (final/results/)

`s13/s13_{miceclip,missforest}.csv` and `*_preds.pkl` (validation probabilities only; keys `(feat, imp, model, hp_json, seed)` with feat `F3|<variant>`)
