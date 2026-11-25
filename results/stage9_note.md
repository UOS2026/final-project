# Stage 9 results note: TabICL, new model families, Caruana selection, thresholds (validation only)

Written 2026-11-25 14:40. All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers** appear here.
"vs grand" is the paired difference to the selection-free grand ensemble: the plain average of the 2,109 stage-3/3b/3c configurations, .685 ± .013.

## TabICL v2 (pretrained in-context tabular model)

- Setup: `tabicl` 2.2.0 with checkpoint `tabicl-classifier-v2-20260212.ckpt` from HuggingFace `jingang/TabICL`. Group `gpu_icl` in `run_val_improve.py`, results in `results/icl/`.
- Grid: F1 / F3 / F4i × imputer none / MICE-clip / MissForest × n_estimators 8 / 32.

| setting | val AUROC |
|---|---|
| TabICL best single (F3, no imputation, n = 8) | .673 ± .026 |
| TabPFN v2 best single (same setting) | .669 ± .038 |
| TabICL, plain average of its 18 configurations | .676 ± .023 |
| grand ensemble + TabICL configurations pooled | .685 ± .013 (±.000) |
| ½ grand + ½ TabICL average | .683 ± .018 (−.002, p = .68) |

TabICL is the best and most stable single model so far, ahead of CatBoost chosen by OOF (.669) and TabPFN. It adds nothing to the grand ensemble.

## New model families (group `cpu9:<imp>`, results in `results/cpu9/`)

Models: SVM-RBF, Gaussian-process classifier, kNN, shrinkage LDA, and a TabM-style BatchEnsemble MLP (`scripts/tabm_lite.py`). Features F1 / F3 / F4i, imputers MICE-clip / MissForest.

| family | plain average | best configuration |
|---|---|---|
| TabM-style MLP | .656 ± .024 | .660 |
| SVM-RBF | .655 ± .034 | .658 |
| GP classifier | .652 ± .034 | .652 |
| LDA (shrinkage) | .642 ± .033 | .646 |
| kNN | .640 ± .034 | .641 |
| all five pooled into the grand ensemble | .685 ± .013 (±.000) | — |

All five families are below the trees, and none adds to the ensemble.

## Selection without validation labels: Caruana ensemble selection

`scripts/posthoc_caruana.py` runs greedy forward selection with replacement on the OOF training predictions (as in AutoGluon), bagged over random halves of the 2,109 configurations.

| combination | val AUROC | vs grand |
|---|---|---|
| grand (plain mean) | **.685 ± .013** | — |
| grand, logit mean | .681 ± .012 | −.004 (p = .27) |
| Caruana, 25 / 50 / 100 steps | .667–.668 ± .018 | −.018 (p = .16) |

Caruana raises the **OOF** AUROC from .61–.69 to .71–.75 but **lowers** validation AUROC. With 222 training subjects, any selection on OOF overfits. This matches stage 3, where OOF top-q% and stacking also did worse. The plain average stays the most reliable.

## Accuracy and the decision threshold

The grand ensemble's validation accuracy is .624 at 0.5. Thresholds chosen on the OOF training predictions do no better:
- accuracy-maximising: .626
- prior-matched: .623
- Youden: .623

The classes are about 50/50, so 0.5 is already near-optimal. Under a binormal model, AUROC .685 implies a best accuracy of about .633. So accuracy can only rise if AUROC rises.

## Everything so far: selection-free plain averages

| approach (stage) | val AUROC |
|---|---|
| baseline: zero fill + MLP (notebook) | .638 ± .028 |
| **grand ensemble, 2,109 configs, trees / MLP / LR / TabPFN (3)** | **.685 ± .013** |
| + KNN / mean imputers, GRAPE, TabICL, new families pooled (3d, 4, 9) | .683–.686 |
| GRAPE inductive GNN, 96 configs (4) | .673 ± .019 |
| diffusion imputer, 405 configs (6a) | .678 ± .025 |
| diffusion / SMOTE augmentation (6b) | .676–.680 / .668 |
| graph Feature Propagation / graph-denoiser diffusion imputer (7) | .672 / .663 |
| IQ test-type z, site TE, privileged SRS (8) | .679–.684 (base .681) |
| TabICL average (9) | .676 ± .023 |
| Caruana selection / logit mean (9) | .667 / .681 |

Every inductive approach on the 222 training subjects and the phenotypic columns lands at .66–.69. The learning curve (+.03 per doubling of labelled subjects) is the only lever that still moves the number, and more labelled subjects would mean external data (ABIDE II), which notebook rule 3 limits.

## Files (final/results/)

- `icl/gpu_tabicl.csv` and `*_preds.pkl`
- `cpu9/cpu9_{miceclip,missforest}.csv` and `*_preds.pkl`
- `posthoc_caruana.csv` (per-seed validation AUROC and accuracy of each combination)
