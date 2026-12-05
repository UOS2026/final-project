# GNNmim (Ferrini et al., ICML 2026): reproduction check and ABIDE application

Written 2026-11-27 21:05.
- **Part 1** re-runs the paper's own benchmarks with our own code. Its numbers are **test** macro-F1 on the paper's graphs (Synthetic, Air, Electric, Tadpole). That is the paper's protocol and has nothing to do with ABIDE.
- **Part 2** (ABIDE) is **validation only**, mean ± sd over seeds 0–4, inductive. **No ABIDE test metric was computed.**
- "Up" counts seeds above the baseline's validation AUROC on the same seed (.667 / .644 / .633 / .654 / .593, mean .638). p is a two-sided paired t-test over the 5 seeds.

## Paper

"Rethinking GNNs and Missing Features: Challenges, Evaluation and a Robust Solution", Ferrini et al., ICML 2026 poster ([OpenReview E4gftzjqoh](https://openreview.net/forum?id=E4gftzjqoh), [arXiv 2601.04855 v2](https://arxiv.org/abs/2601.04855)). Code: github.com/francescoferrini/gnnmim (MIT). We **read** its source to match details; none of it was run or imported.

- **GNNmim**: zero-filled features concatenated with the missingness mask (in the code, 1 = observed), fed to a standard GNN.
- Claims checked here:
  1. GNNmim is consistently robust across mechanisms and rates (high F1-vs-μ AUC everywhere).
  2. GNNmim ≥ GNNmi (the same GNN with mean imputation, "gcnmi" in the code).
  3. Propagation-based imputation (Feature Propagation, FP) degrades on dense features and under MNAR.
- The paper's Appendix G gives F1 tables for every dataset, mechanism and μ. All "paper" numbers below come from those tables (Tables 23, 26, 28, 31, 33, 36, 38, 41), not from figures.

## Part 1: re-check of the paper's claims (benchmark graphs, test macro-F1)

### What was run (`repro/gnnmim/common.py`, `bench.py`, `bench.sbatch`)

- **Own implementation** in PyTorch + torch_geometric layers (GCNConv / SAGEConv / GINConv). Settings follow the released code:
  - GNNmim, GNNmi, GNNzero: 2-layer GCN, hidden 128, dropout .5, Adam lr .01, no weight decay, ≤ 500 epochs, early stopping on validation macro-F1 (patience 50).
  - GNNmi fills with the column mean of the train + val rows. GNNzero fills with 0 and has no mask.
  - FP: 40 propagation steps (symmetric normalisation without self-loops, observed entries reset after every step, test nodes do not send), then a 2-layer GCN (hidden 64, ≤ 1000 epochs, patience 40).
  - MLP + MIM: the same 2-layer network as GNNmim without the graph. It isolates the graph's contribution.
- **Data.** The repository's `data/air.pt`, `electric.pt`, `tadpole.pt` and `synthetic.pt` were downloaded to their own folder on UBAI.
  - A static scan of the pickle opcodes (`inspect_pt.py`) found only torch tensor rebuilders and four torch_geometric storage classes (`Data`, `DataEdgeAttr`, `DataTensorAttr`, `GlobalStorage`).
  - These four were allow-listed with `torch.serialization.add_safe_globals`, and every file was loaded with `torch.load(..., weights_only=True)` (`convert_data.py`). All four loaded and were re-saved as plain `.npz`.
  - Electric gets node degree and clustering coefficient appended, as the released `main.py` does (5 → 7 features).
- **Synthetic, two versions.**
  - `synth_own`: our own graph from the paper's recipe. Barabási–Albert, 1000 nodes, m = 5 (the m found in the authors' file), 5 N(0, 1) features. Binary labels come from a fixed random 2-layer GCN (hidden 16, no bias) on the complete features, thresholded at the median score (500 / 500). The paper does not give its hard-coded weights.
  - `synth_auth`: the authors' `synthetic.pt` (512 / 488).
- **Protocol (released code).**
  - Stratified 70 / 10 / 20 splits: `train_test_split` with test .2, then val .125 of the rest, `random_state` in {1, 43, 15, 118, 222}.
  - R1 regime: the same mechanism and rate for all nodes. μ ∈ {0, .3, .5, .7, .9}.
  - U-MCAR: each entry is missing with probability μ, and every column keeps at least one observed value.
  - FD-MNAR: per column, entries at or above the 0.9 quantile are "high". μ_lo = μ / (s·r + 1 − s) and μ_hi = r·μ_lo, with r = .95 / .65 and s the high share, clipped to [1e-6, 1 − 1e-6]. At μ = .9 the realised rate is .87 because μ_hi hits 1.
  - Metric: test macro-F1, 5 seeds. AUC = trapezoid area under F1 vs μ on these five points, divided by .9, so it sits on the F1 scale. The paper's AUC is recomputed from its tables on the same five points. Its Figure 2 heatmap uses all 11 rates, so those values are not comparable.

**Deviations from the paper**
- Hyper-parameters are the released code's fixed values. The paper says encoder type, depth, lr and weight decay were tuned on validation for GNNmim / GNNmi / FP. Its Table 5 lists GNNmim's chosen encoder as GraphSAGE on Air and GIN on Electric, while the released code always uses GCN. One extra run gives **both** GNNmim and GNNmi the paper's GNNmim encoder on those cells.
- Early stopping restores the best-validation weights. The released code stores `best_weights = model.state_dict()` without a copy, so it actually restores the **final** weights (best epoch + 50, or epoch 500). Both variants were run for GNNmim and GNNmi (`restore` = best / last).
- Masks come from our own numpy RNG, so individual masks differ from the authors'. Same for our Synthetic labels.
- The Air file has **2** balanced classes (215 / 215). The paper's text describes 3.

### Results: AUC of test macro-F1 vs μ, ours (paper, same 5 points)

GCN, best-validation weights, mean over 5 seeds. The paper's Synthetic row is compared with both synthetic versions.

| dataset | mech | GNNmim | GNNmi | GNNzero | FP | MLP + MIM (no graph) |
|---|---|---|---|---|---|---|
| Synthetic (authors' file) | U-MCAR | .755 (.774) | .761 (.774) | **.763** (.766) | .755 (.769) | .643 |
| | FD-MNAR | .753 (.780) | .752 (.773) | **.756** (.771) | .745 (.764) | .642 |
| Synthetic (our graph) | U-MCAR | **.784** | .779 | .779 | .775 | .650 |
| | FD-MNAR | .746 | .741 | **.751** | .741 | .638 |
| Air | U-MCAR | **.798** (.804) | .791 (.794) | .775 (.804) | .779 (.791) | .753 |
| | FD-MNAR | .794 (.837) | **.802** (.824) | .783 (.807) | .765 (.821) | .758 |
| Electric | U-MCAR | **.754** (.818) | .690 (.695) | .679 (.671) | .695 (.670) | .565 |
| | FD-MNAR | **.753** (.824) | .714 (.711) | .653 (.643) | .637 (.649) | .569 |
| Tadpole | U-MCAR | .778 (.802) | **.786** (.769) | .782 (.804) | .772 (.787) | .606 |
| | FD-MNAR | .790 (.802) | .761 (.779) | .779 (.810) | **.802** (.797) | .599 |

- Absolute agreement is good. Mean |ours − paper| AUC is .014 for GNNmi, .017 for GNNzero, .019 for FP and .031 for GNNmim. Ours are slightly lower overall, as expected without the paper's per-dataset tuning.
- Sanity checks against the paper: authors' Synthetic at μ = 0, GNNmim .971 (paper .983); MLP + MIM .741 (paper App. L .752).
- The largest gap is GNNmim on Electric (−.07). With the paper's encoder for Electric (GIN), our GNNmim reaches .812 / .808 (U / FD), close to the paper's .818 / .824.
- Our own Synthetic graph is harder at μ = 0 (F1 .91 vs .97 on the authors' file). The random label GCN is not the authors' and labels are a median split. The method ranking is the same.

**Claim-level contrasts: test F1 difference averaged over μ ∈ {.3, .5, .7, .9} and 5 seeds**

| dataset | mech | GNNmim − GNNmi, ours (best wts / last wts) | paper | same encoder for both (paper's GNNmim choice) | FP − GNNmi, ours | paper |
|---|---|---|---|---|---|---|
| Synthetic (authors') | U-MCAR | −.003 / +.002 | −.002 | — (GCN) | −.004 | −.004 |
| | FD-MNAR | +.003 / −.002 | +.010 | — (GCN) | −.009 | −.012 |
| Synthetic (ours) | U-MCAR | +.006 / +.005 | | — | −.007 | |
| | FD-MNAR | +.012 / +.008 | | — | +.003 | |
| Air | U-MCAR | +.013 / +.026 | +.022 | −.019 (SAGE, p = .12) | −.015 | −.006 |
| | FD-MNAR | −.008 / +.018 | +.019 | −.020 (SAGE, p = .20) | −.045 | −.004 |
| Electric | U-MCAR | **+.075 / +.079** | +.159 | **+.047** (GIN, 95 % of cells > 0, p = 6e-6) | −.003 | −.026 |
| | FD-MNAR | **+.055 / +.055** | +.145 | **+.038** (GIN, 90 %, p = 5e-5) | **−.096** | −.070 |
| Tadpole | U-MCAR | +.006 / +.026 | +.087 | — (GCN) | −.008 | +.070 |
| | FD-MNAR | +.051 / +.033 | +.039 | +.019 (SAGE, p = .16) | **+.056** | +.039 |

Pooled over all 200 seed-cells with μ > 0 (best weights):
- GNNmim − GNNmi = +.021, positive in 62 % of cells (Wilcoxon p = 5e-6).
- Without Electric: +.010 (55 %, p = .04).
- Without Electric and Tadpole: +.004 (53 %, p = .35).
- FP − GNNmi = −.013 (negative in 60 %, p = .0015). GNNmim − MLP + MIM = +.132 (positive in 95 %).

### Verdict per claim

| claim | verdict | evidence |
|---|---|---|
| 1. GNNmim is consistently robust across mechanisms and rates | **Reproduced in the weak sense** | GNNmim's AUC is within .012 of the best of the four graph methods in all 10 dataset × mechanism cells, and best in 4. It never collapses. But it is clearly ahead only on Electric. Elsewhere GNNmi, GNNzero or FP are as good or slightly better. Only 3 of the paper's 9 competitors were re-implemented. |
| 2. GNNmim ≥ GNNmi | **Direction reproduced, size not** | It is never meaningfully worse: the worst dataset mean is −.008, and with the same SAGE encoder on Air −.020 (n.s.). On Synthetic and Air the gain is ≈ 0 (−.008 to +.013; paper −.002 to +.022). On Tadpole it is +.006 (U-MCAR; paper +.087, driven by the paper's GNNmi outlier of .408 at μ = .9) and +.051 (FD-MNAR; paper +.039). The large gain is Electric only: +.06 to +.08 F1 vs the paper's +.15. With the same GIN encoder for both, it is +.04 to +.05. Our GCN GNNmi matches the paper's GNNmi (AUC .690 / .714 vs .695 / .711), and our GIN GNNmim matches the paper's GNNmim. So about two-thirds of the paper's Electric gap comes from comparing a GIN GNNmim with a GCN GNNmi, not from the mask. |
| 3. FP degrades on dense features / under MNAR | **Partly reproduced, dataset-dependent** | FP is .013 below GNNmi on average. Under FD-MNAR it falls clearly behind on Electric (−.096; AUC .637, the lowest) and Air (−.045). On Synthetic it is ≈ GNNmi. On **Tadpole under FD-MNAR FP is the best method** (+.056 over GNNmi; the paper's own table also shows +.039). "FP degrades under MNAR" is not a general rule. It depends on whether the graph's neighbours carry the missing values. |

### Other findings

- **Released-code weight restoring.** Keeping the final weights (what the released code does, `restore = last`) gives a higher AUC than restoring the best-validation weights, for both models: +.004 to +.035. The 10 % validation set is small, so best-epoch selection is noisy and stops early. With `last`, our numbers move closer to the paper (mean |Δ AUC| GNNmim .031 → .023). The GNNmim − GNNmi gap grows slightly (+.021 → +.025 pooled; +.0095, p = .03, without Electric and Tadpole).
- **Noise floor.** At μ = 0, GNNmim and GNNmi get the same information (the mask is constant), yet they differ by up to .034 F1 (Tadpole: .797 vs .824; paper .809 vs .832). Single-cell differences below about .03 are noise.
- **The graph matters on these benchmarks.** GNNmim beats MLP + MIM by +.13 F1 on average (synthetic +.09–.12, Electric +.19, Tadpole +.21–.24, Air +.05). That is the opposite of ABIDE (Part 2).
- **Reporting oddities in the paper's tables.** Most cells show "± 0.00" sd over 5 runs, except GNNzero / GNNmedian. GNNmi has an isolated .408 on Tadpole U-MCAR μ = .9 (ours: .698).

## Part 2: GNNmim on ABIDE (validation only, inductive)

### Setup (`repro/gnnmim/abide_gnnmim.py`, `repro/gnnmim/abide.sbatch`)

- Splits: `random_split(1112, seed)`, seeds 0–4. Test rows are dropped before any model, graph or fitted statistic is built. The project's `preprocess_v2` column set and its label-free [0, 1] scaling come from all rows, but the training-row re-scaling below makes the numeric values independent of that.
- Features: F3 without its MISS_ block (115 columns: numeric + derived + one-hot), re-scaled with the min / max of the 222 training rows.
- Indicator: one column per source variable (numeric column or one-hot block), 1 = observed. Variables that are constant on the training rows are dropped, which leaves 44.
- Inputs:
  - **GNNmim**: [zero-filled X | indicator], 159 columns.
  - **GNNmi (gcnmi)**: X with the training-row column means, 115 columns.
- Graph: the stage-7 inductive population graph (`graph_diffusion._knn_weights` reused).
  - Gaussian kNN weights on the nan-Euclidean distance over the F3 columns (training-rescaled).
  - Parisot boost: weight × (1 + 4 × number of equal site / sex).
  - The headline setting is k = 5, boost 4. That is stage 7's label-free FP choice, fixed before this run.
  - Training–training edges are symmetric. Each validation subject gets directed edges **from** its 5 nearest training subjects only. There are no val–val and no val → train edges, and test subjects are not nodes.
  - Checked in code: changing every validation feature leaves all training-node outputs exactly unchanged.
- Network: the paper code's GCN (2 layers, hidden 128, dropout 0.5, Adam lr .01, no weight decay, ≤ 500 epochs). Early stopping is on validation macro-F1 with patience 50, as the course baseline also stops on validation.
- **MLP (no graph)**: the same 2-layer network without message passing, on the same inputs.
- Each (seed, model) is trained from 5 initialisations. The table gives the mean of their val AUROCs. For the four headline rows the AUROC of the 5-initialisation probability average is .003–.004 higher (`auc_ens5` in `abide_summary.csv`).

### Results: validation AUROC

| method | input | val AUROC | val acc | up | p vs baseline |
|---|---|---|---|---|---|
| **GNNmim** (GCN, graph k 5 / boost 4) | zero fill + indicator | .617 ± .034 | .615 ± .027 | 1/5 | .16 |
| **GNNmi / gcnmi** (same GCN and graph) | training mean | .613 ± .037 | .613 ± .031 | 2/5 | .18 |
| **MLP + MIM, no graph** | zero fill + indicator | .634 ± .026 | .621 ± .021 | 3/5 | .64 |
| MLP, no graph | training mean | .636 ± .039 | .627 ± .032 | 3/5 | .91 |
| course baseline (zero fill + MLP) | | .638 ± .028 | .622 ± .027 | — | — |
| reference: inductive FP + 8 models (stage 7) | | .672 ± .020 | .618 | 5/5 | .017 |
| reference: RF, F3 + MICE-clip (stage 2) | | .673 ± .027 | .632 ± .029 | 4/5 | |
| reference: grand ensemble, no selection (stage 3) | | **.685 ± .013** | .623 ± .021 | 5/5 | |

Per-seed val AUROC: GNNmim .671 / .600 / .629 / .597 / .587; MLP + MIM .675 / .635 / .637 / .621 / .604.

**Paired contrasts (5 seeds)**

| contrast | Δ val AUROC | seeds > 0 | p |
|---|---|---|---|
| GNNmim − MLP + MIM (graph effect) | −.017 ± .012 | 0/5 | .036 |
| GNNmi − MLP mean-fill (graph effect) | −.023 ± .011 | 0/5 | .009 |
| GNNmim − GNNmi (indicator effect, with graph) | +.004 ± .011 | 4/5 | .42 |
| MLP + MIM − MLP mean-fill (indicator effect, no graph) | −.002 ± .023 | 2/5 | .86 |
| GNNmim − RF F3 + MICE-clip | −.056 ± .043 | 1/5 | .044 |

**Sensitivity (validation-scored; nothing is selected from this table)**

| variant | GNNmim | GNNmi | MLP + MIM |
|---|---|---|---|
| headline (k 5, boost 4, min-max inputs) | .617 | .613 | .634 |
| graph k 5, no boost | .621 | .622 | — |
| graph k 10, boost 0 / 4 | .609 / .599 | .611 / .590 | — |
| graph k 20, boost 0 / 4 | .588 / .581 | .602 / .582 | — |
| z-scored inputs (zero fill = training mean, so GNNmim = GNNmi + indicator) | .634 | .638 | .643 |
| weight decay 5e-4, hidden 64 (Kipf GCN defaults) | .616 | .613 | .640 |
| no early stopping, fixed 50 / 20 epochs (validation not used at all) | .598 / .579 | .608 / .587 | .628 / .605 |

**Graph diagnostics** (`abide_graph_diag.csv`; validation labels used only to score)

| graph | same-label share, train–train edges | val ← train edges | chance | neighbour-vote val AUROC |
|---|---|---|---|---|
| k 5, boost 4 | .555 | .553 | .500 | .614 |
| k 10, boost 0 | .537 | .548 | .500 | .624 |
| k 20, boost 0 | .517 | .524 | .500 | .603 |

- The feature-kNN graph has a homophily lift of +.02 to +.06. That is a little above the ≤ +.027 found earlier for subject groups, but the lift is not new information: the graph is built from the same features, so a neighbour vote (.60–.62) is weaker than the subject's own features (MLP .634).

### Conclusions for ABIDE

- **The graph hurts.** Adding the population graph to the same network lowers val AUROC by .017 (GNNmim vs MLP + MIM, 0/5 seeds better, p = .036) and by .023 for mean imputation (p = .009). More neighbours hurt more (k 20: .58–.60). Message passing averages each subject with weakly homophilous neighbours and blurs its own signal.
- **The missingness indicator does nothing here.** GNNmim vs GNNmi is +.004 (p = .42), and −.002 without the graph. This agrees with the earlier finding that the MISS_ flags and the imputer move AUROC by about .01 at most. ABIDE missingness is structural: 93 % of the missing cells (train + val rows, seed 0) lie in (variable, site) blocks that are ≥ 90 % missing, i.e. sites that never collected that measure. Site is already a feature, so the indicator carries almost nothing new.
- **GNNmim does not beat the baseline** (.617 vs .638, 1/5 seeds up) and is well below the tree references (RF .673, FP + trees .672, grand ensemble .685). No GCN variant tried beats the baseline on average. The best are GNNmi .638 and GNNmim .634, both with z-scored inputs.
- The paper's argument for GNNmim needs a graph that is informative on its own and missingness that is MNAR. Neither holds for ABIDE phenotypes: there is no natural graph (only a feature-similarity graph), and the indicator adds nothing beyond site.

## What was not done

- Only GNNmim, GNNmi, GNNzero, FP and MLP + MIM were re-implemented. GCNmf, PCFI, GOODIE, GSPN and FairAC were not, so claim 1 is checked against 3 of the paper's 9 competitors.
- Only U-MCAR and FD-MNAR at 5 rates were run. S-MCAR, LD-MCAR, CD-MNAR, the R2 shift regime, the 11-point rate grid, Cora / Citeseer / PubMed and RelBench were not.
- No per-dataset tuning of encoder, depth, lr or weight decay (the paper tuned them on validation). Only the paper's chosen GNNmim encoder was tried, as an extra check.

## Files

Code: `final/repro/gnnmim/`
- `common.py`: GCN / SAGE / GIN / MLP, the training loop (early stopping, `restore` best / last), feature propagation and input builders.
- `bench.py`, `bench.sbatch`: Part 1 grid. `summarize_bench.py`: comparison with the paper and claim tests.
- `inspect_pt.py`: static pickle scan. `convert_data.py`: `weights_only=True` load → `.npz`.
- `parse_paper_tables.py`: Appendix G tables from the arXiv HTML.
- `abide_gnnmim.py`, `abide.sbatch`: Part 2. `abide_missing_by_site.py`: the 93 % structural-missingness check.

Outputs: `final/results/repro_gnnmim/`
- `bench_main.csv`: one row per dataset × mechanism × μ × seed × model × encoder × restore. Columns: test F1 / acc, val F1, epochs, realised missing rate. `bench_log.txt` is the job log.
- `bench_auc.csv`, `bench_vs_paper_long.csv`, `bench_paired_cells.csv`, `bench_sensitivity.csv`: the Part 1 tables.
- `paper_appendixG_tables.json`: the paper's numbers used here.
- `abide/abide_runs.csv`: one row per seed × initialisation × variant. Validation AUROC / acc only.
- `abide/abide_summary.csv`, `abide/abide_contrasts.csv`, `abide/abide_graph_diag.csv`: the Part 2 tables.
- `abide/abide_val_probs.npz`: init-averaged **validation** probabilities and validation labels. No test predictions exist.

UBAI: `~/ailab_final/repro/gnnmim/`
- `data_untrusted/`: the downloaded `.pt` files (sha256 air 82d78604…, electric 0aeb3e6d…, tadpole 5526463e…, synthetic 83438092…).
- `data_npz/`, `out/`, `logs/`: jobs 1098187 (bench, 30 min on 8 CPUs) and 1098198 / 1098208 (ABIDE, 2 min).

Rebuild:
- Part 1 tables: `python -I repro/gnnmim/summarize_bench.py results/repro_gnnmim/bench_main.csv results/repro_gnnmim/paper_appendixG_tables.json results/repro_gnnmim`
- Part 2 tables: `python -I repro/gnnmim/abide_gnnmim.py summarize results/repro_gnnmim/abide`

