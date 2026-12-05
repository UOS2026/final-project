# E2 note: robustness of the leak-free test candidates to extra missingness (validation only)

Written 2026-12-01 on branch `myeonghee` (E2, 조명희). All numbers are **validation** AUROC, mean over seeds 0–4,
inductive, on the leak-free inputs (`ABIDE_LEAKFREE=1`). **No test numbers.** The test rows are never used.
Code: `scripts/run_e2_leakfree.py`, figure `scripts/make_e2_leakfree_fig.py`.
Outputs: `results/e2_leakfree/`, `figures/fig_e2_robustness_leakfree.{pdf,png}`.

## Question

Q1 asks how robust the chosen pipeline is when more values are missing, or missing for another reason. Which of the
three leak-free candidates for the 12/7 test run keeps its advantage over the notebook baseline?

## Setup

- **Masking.** A further fraction r ∈ {.2, .4, .6} of the *observed numeric* cells of every subject is hidden
  before any processing. Labels are never used. Three mechanisms:
  - MCAR: each observed cell independently with probability r.
  - site-block: for each numeric column, each site loses the whole column with probability r.
  - MNAR: probability min(1, 2rq), with q the value's percentile in its column, so high values go missing more often.
- **Same pipeline as on new data.** The leak-free rule of `leakfree.py` is fit on the *masked* training rows. Every
  model is fit on the 222 training rows only.
- **Models.** Every recipe was fixed before this run, and nothing is selected on validation.
  - **baseline:** zero fill + MLP on the leak-free table, as in `run_leakfix.py`.
  - **glm, pat, rf:** the three members of `run_pattern_ensemble.members_fit_predict`. glm is the quadratic-IQ GLM
    with F1 + median imputation. pat is its pattern submodels. rf is the final-RF recipe, i.e. candidate (b).
  - **hier:** `run_hier_gen.py` 'hier key4', with λ chosen by 5-fold OOF on the training rows.
  - **(a) S+T:** the rank average glm + pat + rf, 1/3 each.
  - **(c) S+T+H:** the rank average of glm, pat, rf and hier, 1/4 each.
  - **Caveat for (a) and (c):** they use the single median-imputed GLM in place of the 12-variant GLM average.
    Unmasked, this gives .681 / .686, against .680 / .685 for the official (a) / (c).
- **Check.** Unmasked, every member reproduces the saved leak-free runs seed by seed:
  - baseline .564: seed 0 .6187, as in `baseline_grid.csv`
  - rf .659: seed 0 .6415
  - glm .675 and pat .676: as in `pattern_ensemble_val.csv`
  - hier .678: seed 0 .6477, as in `hiergen_val.csv`

## 1. Validation AUROC (Fig. `fig_e2_robustness_leakfree`)

| mechanism | r | baseline | (b) RF | hier | (a) S+T | **(c) S+T+H** |
|---|---|---|---|---|---|---|
| none | 0 | .564 | .659 | .678 | .681 | **.686** |
| MCAR | .2 / .4 / .6 | .543 / .549 / .548 | .633 / .628 / .571 | .662 / .641 / .608 | .661 / .643 / .619 | **.671 / .652 / .621** |
| site-block | .2 / .4 / .6 | .567 / .567 / .541 | .640 / .626 / .615 | .665 / .647 / .580 | .670 / .653 / .624 | **.677 / .659** / .619 |
| MNAR | .2 / .4 / .6 | .549 / .545 / .537 | .648 / .623 / .606 | .667 / .634 / .593 | .666 / .653 / .607 | **.674 / .654 / .607** |

**Above the baseline.**
- (c) beats the baseline on 4–5/5 seeds in every one of the 9 settings, with paired p ≤ .035 everywhere.
- (a) does the same with p ≤ .045.
- (b) RF alone loses significance under MCAR r = .4 / .6 (p = .051 / .42; it drops to .571 at r = .6) and under
  MNAR r = .2 / .4 (p = .06 / .09).

**Between candidates** (45 mechanism × r × seed units, paired):

| comparison | mean ΔAUROC | units where the first is higher | p |
|---|---|---|---|
| (a) − (b) RF | +.023 | 36/45 | < .001 |
| (c) − (b) RF | +.027 | 40/45 | < .001 |
| (c) − (a) | +.004 | 28/45 | .017 |

- The statistical members make the rank average robust, and the RF alone is the most fragile candidate.
- At r = .6 under MCAR, RF loses .088 from its unmasked score, while (c) loses .065.
- The site-hierarchical model alone degrades most under site-block r = .6 (.580): it needs several observed key
  variables per site. Inside (c) the other members cover for it.

**Mean over the 9 settings:** baseline .550, (b) .621, (a) .644, (c) .648.

## 2. Imputation error on the hidden validation cells

Median absolute IQ error in IQ points, and RMSE in units of each column's full-data range. Columns that lose every value are skipped; this fixes the empty site-block RMSE of the earlier run.

| mechanism | r | MissForest IQ / RMSE | median IQ / RMSE |
|---|---|---|---|
| MCAR | .2 / .4 / .6 | 7.1 / 7.9 / 9.6 · .104 / .109 / .120 | 11.0 / 10.7 / 10.7 · .157 / .159 / .156 |
| site-block | .2 / .4 / .6 | 8.4 / 8.2 / 8.9 · .140 / .157 / .166 | 11.5 / 10.0 / 10.7 · .151 / .151 / .159 |
| MNAR | .2 / .4 / .6 | 6.9 / 8.8 / 13.2 · .114 / .140 / .192 | 12.6 / 14.7 / 18.0 · .190 / .203 / .215 |

- MissForest has the lower IQ error everywhere.
- Under site-block with r ≥ .4 its RMSE over all columns is no better than the median: a column removed for a whole
  site has no within-site donor.
- MNAR hurts both imputers most, because the hidden values are the high ones.

## 3. Side finding: the leak-free rule over-blanks under random missingness

The rule detects site × column cells whose process state belongs to one group, with K = 2.
- Unmasked it blanks 20.4 cells on average.
- Under site-block masking it blanks 15–19, since whole columns are already gone.
- Under MCAR and MNAR masking it blanks **70–79**. With ~11 training subjects per site, random gaps easily create
  "missing only in one group" patterns.

So on sparser data than ABIDE's the rule removes far more real information. Part of the drop of every model under
MCAR and MNAR is this over-blanking, not the masking itself. A larger K, or a test of the group difference instead of
exclusivity, would be the fix if the rule is reused elsewhere. That is outside E2.

## Takeaways for the 12/7 decision

- Under every mechanism and rate tried, (c) S+T+H is the most robust leak-free candidate. (a) is a close second, and
  the RF alone is the weakest.
- This supports (c) or (a) over (b), on top of (c)'s small unmasked edge (+.005, `leakfree_rerun_note` §3e).

## Reproduce

```bash
python -I scripts/run_e2_leakfree.py data_option3/abide.csv results/e2_leakfree 2   # ~25 s per unit, 50 units
python -I scripts/make_e2_leakfree_fig.py results/e2_leakfree figures/fig_e2_robustness_leakfree.pdf
```
`results/e2_leakfree/parts/` makes the run resumable; it is not committed.
