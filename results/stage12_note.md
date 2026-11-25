# Stage 12 results note: fold bagging, monotone GBMs, rank objective, spline GAM (validation only)

Written 2026-11-25 14:30. All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers** appear here.
Code is in `scripts/run_stage12.py` and `ubai/s12_cpu.sbatch`; results are in `results/s12/`. Every variant uses F3 with MICE-clip / MissForest / none and is compared with the **same configuration** fit the stage-3 way (`F3|full`).

| variant | what it does | result |
|---|---|---|
| **fold bagging** (`bag5`) | Averages the validation predictions of the 5 fold models that already exist for the OOF predictions, each fit on 4/5 of train. | Per configuration **+.007** (n = 100 matched): CatBoost +.012 (23/30 better), MLP +.012 (8/10), ET / XGB +.006, RF / LR / LGBM +.002–.003. Ensemble of the 20 learning-curve configurations .684 → .687 (p = .086). |
| full + bag (`fullbag`) | Averages the two above. | +.006 per configuration; ensemble .686 |
| monotone GBMs (`mono`) | XGB / LGBM / CatBoost with P(ASD) non-increasing in FIQ, VIQ, PIQ. | **Worse**: −.006 per configuration, ensemble −.010 (p = .011, 0/5 seeds better) |
| pairwise-rank XGBoost (`rank`) | Optimises AUROC directly; probabilities by Platt on OOF scores. | **Worse**: .644 ± .039 vs .673 for the same XGB fit normally |
| spline GAM (`gam`) | Cubic B-splines on numeric columns plus L2 logistic regression. | .656 ± .021, better than plain LR (.643) but below the trees |
| grand ensemble + bag5 / mono / gam pooled | — | .685 → .685 (p = .66) |

- **Fold bagging is a small, consistent gain for single models**, largest for the high-variance ones (CatBoost, MLP). The fold models cost nothing extra, since they are already trained for the OOF predictions. It is worth using for any *single* model in the final report, e.g. CatBoost .669 → .681 on average over imputers.
- It does not move the grand ensemble: averaging 2,000 configurations already removes that variance.
- The monotone IQ constraint hurts. The IQ–diagnosis relation is not monotone once site, test type and the other columns are in the model.
- Optimising AUROC directly through the pairwise objective is unstable with 222 subjects.
- The GAM is a reasonable interpretable model at about LR+.01, but it is not competitive.

## Files (final/results/)

`s12/s12_{miceclip,missforest,none}.csv` and `*_preds.pkl` (keys use feat = `F3|full`, `F3|bag5`, `F3|fullbag`, `F3|mono`, `F3|rank` or `F3|gam`)
