# Stage 14 note: selective prediction (reject option), validation only

Written 2026-11-26 on branch `dongyun`. All numbers are **validation**, mean ± sd over seeds 0–4, inductive. **No test numbers.**
Code: `scripts/run_selective.py`. Outputs: `results/selective/`, `figures/fig9_selective.{png,pdf}`.

## Why

At AUROC 0.685, overall accuracy is close to its ceiling (about 0.63 under a binormal model), and every stage so far left accuracy at 0.62–0.64.
A reject option changes the question: the model labels only the subjects it is most confident about (largest |P(ASD) − 0.5|) and refers the rest for a full clinical assessment.
Accuracy is then reported **together with coverage**, the share of subjects that get a label. No model is refit. The script reads the saved stage-3 predictions and refits only the notebook baseline (zero fill + MLP), which reproduces .638 AUROC.

Models (none chosen on validation): the grand ensemble of all 2,001 stage-3/3b/3c configurations, the OOF-selected 8-family ensemble, the OOF-selected CatBoost, and the baseline.

## 1. Accuracy–coverage curve (validation)

The top *c* % of validation subjects by confidence are labeled. The validation labels are used only to score the curve.

| coverage | baseline | grand ensemble | OOF ens. (8 fam.) | OOF CatBoost |
|---|---|---|---|---|
| 100 % | .622 ± .027 | .622 ± .021 | .625 ± .026 | .630 ± .020 |
| 70 % | .617 ± .029 | .670 ± .010 | .667 ± .025 | .654 ± .027 |
| 50 % | .647 ± .032 | **.714 ± .027** | .694 ± .017 | .690 ± .044 |
| 30 % | .669 ± .074 | .764 ± .059 | .758 ± .016 | .731 ± .044 |
| 20 % | .720 ± .078 | .800 ± .042 | .796 ± .048 | .764 ± .051 |
| AURC (mean error over 10–100 %) | .349 ± .038 | **.290 ± .017** | .295 ± .017 | .311 ± .026 |

- At full coverage the models are tied (the known accuracy plateau). **The gap opens once uncertain subjects are referred**: the ensembles rank subjects much better than the baseline does.
- Grand ensemble vs baseline, same seed, paired *t* (df = 4): +.054 at 70 % (5/5 seeds, p = .031), **+.067 at 50 % (5/5, p = .021)**, +.096 at 30 % (4/5, p = .049).
- Grand ensemble at 50 %: sensitivity .716, specificity .716. At high coverage specificity is higher; below ~45 % coverage sensitivity is higher (the most confident calls are mostly ASD), see Fig. 9b.

## 2. Test-ready rule: cutoff fixed on training OOF predictions

For a target coverage *c*, the confidence cutoff is the (1 − *c*) quantile of |OOF P(ASD) − 0.5| on that seed's **training** rows. It uses no validation labels or validation predictions. It is then applied to validation unchanged, as it would be to the test set.

| model | target | realized coverage | accuracy | sens. | spec. |
|---|---|---|---|---|---|
| grand ensemble | 30 % | .330 ± .031 | .767 ± .054 | .771 | .773 |
| grand ensemble | 50 % | .529 ± .007 | **.709 ± .024** | .710 | .713 |
| grand ensemble | 70 % | .707 ± .024 | .674 ± .011 | .658 | .691 |
| OOF ens. (8 fam.) | 50 % | .540 ± .039 | .687 ± .021 | .677 | .698 |
| OOF CatBoost | 50 % | .514 ± .052 | .683 ± .037 | .660 | .704 |

The OOF-fixed cutoff transfers well: realized coverage stays within ±.04 of the target, and accuracy matches the curve in section 1.

## 3. Who is referred (grand ensemble, 50 % coverage, medians)

| group | ASD rate | FIQ | FIQ missing | mean FD (mm) | female | age |
|---|---|---|---|---|---|---|
| labeled | .532 | 108.0 | .061 | .089 | .142 | 14.3 |
| referred | .476 | 109.1 | .074 | .084 | .132 | 14.7 |

The labeled and referred halves look alike on these medians. The abstention is not simply "subjects with missing IQ" or one sex or age group. Breaking it down by site and by the IQ tails is a natural next step (E4, with SHAP).

## Caveats

- Selective accuracy is **not** comparable with full-coverage accuracy. Always report it with its coverage, or as the whole curve and AURC.
- Below 30 % coverage each seed has fewer than 67 labeled validation subjects, so the sd is large.
- For the single test run, fix the rule now: model (grand ensemble), target coverage (50 %), and the per-seed OOF cutoff from section 2 (mean 0.088). Then report test accuracy, coverage, sensitivity and specificity at that rule, plus the test accuracy–coverage curve and AURC, for every compared model.

## Reproduce

```powershell
.venv\Scripts\python -I scripts\run_selective.py data_option3\abide.csv results results\selective figures
```
About 1 minute on a laptop CPU; most of it is loading the prediction pickles and refitting the baseline MLP.
