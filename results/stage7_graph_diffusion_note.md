# Stage 7: diffusion + graphs (validation only)

Written 2026-11-25 13:40. All numbers are **validation** results, mean ± sd over seeds 0–4, inductive. **No test numbers** are used.
"Up" counts seeds above the baseline's validation AUROC on the same seed (.667 / .644 / .633 / .654 / .593). The baseline mean is .638.

## Papers looked at

"Diffusion" means two different things here.

**Generative (denoising) diffusion combined with a graph**

| paper | what it is | inductive for us? |
|---|---|---|
| CSDI, Tashiro et al., NeurIPS 2021 ([arXiv 2107.03502](https://arxiv.org/abs/2107.03502)) | Conditional score-based diffusion imputer. Observed cells condition the model; a random share of observed cells is hidden during training. No graph. | Yes. Each row is conditioned only on its own values. The basis of both diffusion imputers here. |
| PriSTI, Liu et al., ICDE 2023 ([arXiv 2302.09746](https://arxiv.org/abs/2302.09746)) | CSDI for spatio-temporal sensors. A given adjacency graph builds the conditional features that guide the denoiser. | The graph is a sensor network, not a table. We take only the idea: a graph network inside the denoiser. |
| Graph-guided diffusion for parametric data completion, Zhou et al. 2024 ([arXiv 2406.11934](https://arxiv.org/abs/2406.11934)) | A GAT over a domain graph conditions a tabular diffusion imputer. The authors say GNNs had not been combined with diffusion imputation before. | Its graph is a given assembly graph. Our analogue is the GRAPE bipartite graph. |
| GRAPE, You et al., NeurIPS 2020 ([arXiv 2010.16418](https://arxiv.org/abs/2010.16418)) | Bipartite subject–feature graph; edges are observed cells (EGraphSAGE). Not diffusion. | Yes (our `grape_inductive.py`). Used as the denoiser network. |
| DiffImpute 2024 ([arXiv 2403.13863](https://arxiv.org/abs/2403.13863)), BCGNN 2024 ([arXiv 2411.04907](https://arxiv.org/abs/2411.04907)) | DiffImpute is a tabular DDPM imputer with MLP/ResNet/Transformer denoisers. BCGNN is a bipartite + complete-graph GNN imputer. Neither combines diffusion with a graph. | Background only. |

**Graph diffusion / propagation**

| paper | what it is | inductive for us? |
|---|---|---|
| Feature Propagation (FP), Rossi et al., LoG 2022 ([arXiv 2111.12128](https://arxiv.org/abs/2111.12128)) | Fills missing node features by heat diffusion on a graph (minimises Dirichlet energy); observed features are the boundary condition. | Transductive as published. Made inductive here (below). |
| Population GCN, Parisot et al., MICCAI 2017 / MedIA 2018 ([arXiv 1806.01738](https://arxiv.org/abs/1806.01738)) | ABIDE population graph. Edge weights combine feature similarity with phenotype agreement (site, sex). Semi-supervised GCN over all subjects. | The GCN is transductive (val/test nodes are in the graph during training). We reuse only its edge weighting, with no labels. |
| PCFI, Um et al., ICLR 2023 ([arXiv 2305.16618](https://arxiv.org/abs/2305.16618)) | FP weighted by pseudo-confidence, plus an inter-channel step. | Transductive. Not implemented: the column-wise diffusion already sits below MICE, and the inter-channel step is close to what MICE does. |
| GRAND, Chamberlain et al., ICML 2021 ([arXiv 2106.10934](https://arxiv.org/abs/2106.10934)) | GNN layers as a discretised diffusion PDE: a classifier on a given graph. | Possible on a population graph where val nodes link only to training nodes. Not implemented, because population-graph classifiers are teammate E4's experiment. |
| Distribution-aware rectification 2025 ([arXiv 2512.06356](https://arxiv.org/abs/2512.06356)) | Notes that FP-style methods are tuned for transductive tasks and shift on unseen nodes. | A caution that supports the inductive check below. |

## What was implemented (`scripts/graph_diffusion.py`, `scripts/run_gdiff.py`)

**1. Inductive Feature Propagation on a Parisot-style population graph (`fp_impute`)**
- Nodes are subjects. A kNN graph is built with Gaussian weights on the nan-Euclidean distance over observed features.
- Weights are multiplied by (1 + boost × number of equal phenotypes: site, sex). The label is never used.
- Missing cells are filled by X ← A X with the observed cells reset after each step (heat diffusion).
- Inductive:
  - Diffusion runs on the training-subject graph only.
  - Every other subject is linked to its k nearest **training** subjects, using its own observed values, and takes one diffusion step from them.
  - It never affects training subjects or other scored subjects.

**2. Graph-denoiser conditional diffusion (`gdiff_impute`)**
- Training objective: CSDI.
- Denoiser: the GRAPE bipartite network (EGraphSAGE layers from `grape_inductive.py`).
  - Observed cells are edges carrying their value.
  - Cells to impute are target edges carrying the current noisy value, a target flag and the diffusion-time embedding.
  - An edge head predicts the noise of each target edge.
- Training hides a random share of the observed training cells per subject.
- Inductive like GRAPE: feature nodes aggregate only the observed cells of training subjects; a scored subject receives only feature → subject messages from its own cells.
- Missing cells are the mean or median of K reverse-diffusion samples (cosine schedule, T = 50).

**Selection was label-free.** For seeds 0–2, 10 % of the observed cells of the training rows were hidden; the imputer was fit on the training rows and the hidden cells were scored by RMSE. The hidden cells are the same as in `ubai/diff_tune.sbatch`, and validation rows were not used. Each imputer's chosen setting then fed the 8 learning-curve model configurations (CatBoost × 2, RF, ET, XGB, LGBM, MLP, LR; F3 features). Those configurations were averaged with no selection, and compared with the same configurations on MICE-clip / MissForest (`results/lc`, full training split).

## Results

**Imputation quality: held-out RMSE on hidden observed training cells, label-free, seeds 0–2**

| imputer | RMSE |
|---|---|
| MICE-clip | **.0735** |
| MissForest | .0761 |
| FP, best (k = 5, random-walk, site/sex boost 4) | .101 |
| kNN (k = 10) | .131 |
| GRAPE as a deterministic imputer | .170 |
| median | .243 |
| graph-denoiser diffusion, best (d 64, 2 layers, 3000 steps, mean of 30 samples) | .245 |
| graph-denoiser diffusion, median of 30 samples | .282 |
| graph-denoiser diffusion, larger / longer (d 128 or 3 layers or 8000 steps) | .29–.42 |

**Classification: validation AUROC, plain average of the 8 configurations per seed**

| imputer | val AUROC | val acc | up | p vs baseline | vs MICE-clip |
|---|---|---|---|---|---|
| MICE-clip (reference) | .676 ± .031 | .623 | 4/5 | .044 | — |
| MissForest (reference) | .677 ± .018 | .629 | 5/5 | .018 | — |
| **FP on population graph** | .672 ± .020 | .618 | 5/5 | .017 | −.004 (p = .54) |
| **graph-denoiser diffusion** | .663 ± .027 | .619 | 5/5 | .010 | −.013 (p = .21) |

Other reference points: the tree grand ensemble is .685 ± .013 and GRAPE (plain average, g3) is .671 ± .019.

## Conclusions

- Neither graph-diffusion imputer beats the classical imputers. FP (graph heat diffusion) matches them within noise. The graph-denoiser generative diffusion is about .01 lower.
- The generative diffusion imputers (this graph one and the MLP CSDI in `diffusion_tab.py`) reconstruct the table poorly with only 222 training subjects.
  - Their RMSE is near median imputation.
  - Larger or longer-trained denoisers got worse, a sign of overfitting.
  - Averaging the reverse-diffusion samples adds sampling noise that a regression imputer such as MICE does not have.
- This agrees with the earlier finding that the choice of imputer moves AUROC by only about .01. Missingness handling is not what limits performance here.

## Files (final/results/gdiff/)

- `tune_fp_p0.csv` and `tune_gd_p*.csv`: label-free RMSE tuning.
  - A further FP grid (k 3 / 5 / 7 × boost 1 / 2 / 4 × 10 / 40 iterations; RMSE .101–.107) was run locally and is not saved as a file.
  - The extra diffusion runs (GRAPE reference; 30 samples, mean vs median) are in the UBAI log `logs/abide_gdtune2-1090590.out`.
- `gdiff_fp.csv`, `gdiff_gd.csv` and `*_preds.pkl`: keys `(feat, imp, model, hp_json, seed)` → (val_prob, oof_prob).
