# Multi-site heterogeneity, harmonization, domain generalization and input-dependent model combination for small multi-site clinical tabular data (ABIDE-I phenotypes + MRI-QC)

Scope reminder (from the assignment, labelled [project context] below): random split 222 train / 222 validation / 668 test over the SAME 20 sites (sites are seen at test time). Expert T = bagged monotone-constrained XGBoost on knowledge-based imputation. Expert G = additive construct-wise GP classifier with an expected-RBF kernel over EM conditional distributions. Current best = equal-weight logit average of T and G (0.652 acc / 0.712 AUROC). Validation-tuned global weights did worse than equal weights. G degrades much less than trees when IQ is removed at test time.

---

## Objective: ranked, testable candidates (12) with implementation recipes

### Takeaway
The best-supported direction is heavily regularized, input-dependent stacking of T and G. Two forms lead:
- Bayesian hierarchical (partially pooled) stacking whose prior mode is the current equal-weight model. It is gated by a few pre-registered missingness and test-type indicators. Mask augmentation makes the rare IQ-missing cells identifiable.
- A label-free gate built from between-imputation variance, after making the tree marginalize over the same EM conditionals the GP already uses.

Site harmonization is defensible only for the measurement-driven QC block, and only when leak-free: train-fitted and label-free, or label-pretending (PrettYharmonize). Domain generalization (DG), test-time adaptation (TTA), meta-learning and federated learning (FL) target a risk (unseen sites or shifted batches) that the random-split protocol does not measure. The literature shows they rarely beat ERM on tabular or clinical data.

### Cited Findings
- Stacking is most effective when model predictive performance is heterogeneous in inputs. Hierarchical stacking makes weights vary as a function of inputs, partially pooled and inferred by Bayesian inference. — [Yao et al. 2022, arXiv abstract](https://arxiv.org/abs/2101.08954v2)
- Hierarchical stacking weight form: w(x) = softmax(w*(x)), with w*_k(x) = µ_k + Σ_m α_mk f_m(x) (Eq. 13), and one reference model fixed at w*_K = 0. Discrete inputs use indicators f_m(x) = 1(x = m) with α_jk ~ N(µ_k, σ_k). The additive model uses α_mk ~ N(0, σ_k), µ_k ~ N(µ_0, τ_µ), σ_k ~ N⁺(0, τ). With standardized features, τ_µ = τ = 1 is typical; with many features, τ = O(√(1/M)) or a horseshoe. — [Yao et al. 2022 PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf)
- The objective sums log(Σ_k w_k(x_i) p_k,i) over leave-one-out predictive densities (PSIS-LOO). The paper states the MAP of the hierarchical posterior is "not meaningful", so it samples by MCMC and uses posterior-mean weights. — [Yao et al. 2022 PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf)
- No-pooling stacking (separate weights per cell) has larger variance and overfits. With flexible features it degenerates to pointwise model selection. The paper recommends a small feature set; an additive model of discrete plus rectified continuous features, without interactions, is "often adequate". — [Yao et al. 2022 PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf)
- In Yao et al.'s well-switching example, hierarchical stacking was best on all metrics for training sizes 100–1200. In the election example its advantage was largest when data were scarce. — [Yao et al. 2022 PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf)
- ComBat without the target removes target signal when site and target are dependent. ComBat with the target needs test labels, which is leakage. Label-pretending (PrettYharmonize) matched or beat the leaky variants. Under site–target independence, no harmonization scheme beat unharmonized pooling. — [Nieto et al. 2024](https://arxiv.org/pdf/2410.19643v4)
- On TableShift, domain-robustness methods narrow the ID–OOD gap but lower in-distribution accuracy. ID and OOD accuracy follow a linear trend, and the shift gap is strongly related to label-distribution shift. — [Gardner, Popovic, Schmidt 2023](https://arxiv.org/abs/2312.07577)
- Current DG methods "do not consistently achieve significant gains in out-of-distribution performance" over ERM on real medical imaging. Only a subset of induced-shift scenarios in clinical time series showed limited gains. — [Zhang et al. 2021](https://arxiv.org/abs/2103.11163)
- TENT-style entropy minimization fell below the no-adaptation baseline on several tabular shift benchmarks. Examples with an MLP: Hypertension 41.67 vs 58.76; ASSIST 50.87 vs 55.86. — [FTAT, arXiv:2412.10871](https://arxiv.org/abs/2412.10871)
- DESlib implements KNORA-E/U, META-DES, DES-P/DES-KL, OLA/LCA, MCB, KNOP and others. It accepts any scikit-learn-compatible pool and is fitted on a "DSEL" set. — [DESlib GitHub](https://github.com/scikit-learn-contrib/DESlib)

### Inferences

#### Summary ranking (novelty N and plausibility P on 1–5; sorted by N×P, ties broken by P)
| # | Candidate | N | P | N×P | Placement | Labels used |
|---|---|---|---|---|---|---|
| 1 | Mask-augmented hierarchical logit stacking (missingness/test-type gates + pooled site term, equal-weight prior) | 4 | 3 | 12 | On top (replaces the 0.5/0.5 averaging step) | train (experts, OOF); validation (stacker) |
| 2 | Imputation-marginalized trees + between-imputation-variance ("Rubin") gate | 4 | 3 | 12 | Modifies T's missing-value path; replaces averaging | train; validation (2 scalars) |
| 3 | Shared-pattern-submodel stacker (pattern-wise weights + recalibration, shared parameters) | 3 | 3 | 9 | On top | train OOF + validation |
| 4 | PrettYharmonize (label-pretending ComBat-GAM) on the QC block | 4 | 2 | 8 | Extra expert, or replaces QC preprocessing | train only; test labels never |
| 5 | Test-version-aware IQ measurement model (test-family equating and/or reliability-aware expected kernel) | 4 | 2 | 8 | Modifies G (and T's inputs) | label-free (+ train type-II ML) |
| 6 | Within-site (Mundlak) deviation kernel with empirical-Bayes-shrunk site moments | 2 | 3 | 6 | Modifies G | label-free |
| 7 | Selective, train-fitted, label-free harmonization of QC metrics (ComBat-GAM / CovBat / per-site quantile mapping) | 3 | 2 | 6 | Preprocessing for both experts | label-free |
| 8 | Smoothed local-competence weighting / dynamic ensemble selection (DESlib) | 3 | 2 | 6 | On top | validation as DSEL |
| 9 | Partial-pooling residual model with site-varying motion/IQ slopes | 2 | 2 | 4 | On top | train OOF + validation |
| 10 | Site-robust objectives (GroupDRO / V-REx) for T, only for leave-one-site-out (LOSO) robustness | 2 | 1 | 2 | Modifies T | train |
| 11 | Tabular TTA (AdapTable / FTAT style), only for the missingness-shift stress test | 2 | 1 | 2 | On top | unlabeled test features |
| 12 | Sites-as-tasks meta-learning / personalized FL (not recommended; reduces to #6/#7/#9) | 1 | 1 | 1 | — | — |

#### Cross-cutting protocol for every weight-fitting candidate (#1, #2, #3, #8, #9)
- P1. **Honest stacking set.**
  - Validation predictions must come from experts trained on train only.
  - Optionally add 5-fold cross-fitted out-of-fold (OOF) predictions on the 222 train rows, doubling the stacking set to about 444 rows.
  - If T uses validation for early stopping, its validation logits are optimistically biased toward T. Use train-OOF rows, a fixed n_estimators, or split validation in halves.
- P2. **Fit weights on log-loss** (a proper score), never on accuracy.
- P3. **Center priors and penalties on the current equal-weight logit average.** "All gate parameters = 0" must equal the current best model.
- P4. **Pre-register at most 3 gating features** plus an optional partially pooled site term. Do not search features on validation.
- P5. **No unregularized per-cell weights.** Use MCMC posterior averaging or fixed-scale penalized fits. Yao et al. show no-pooling overfits and the hierarchical MAP is degenerate ([PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf)).
- P6. **Deployment rule (validation only).**
  - Repeat 50 random 50/50 splits of the stacking set.
  - Deploy the gated combiner only if its mean held-out log-loss beats equal weights.
  - Then report paired test differences across the 20 seeds, plus the IQ-removal stress test, with and without SBL.
- P7. **Magnitude bound.**
  - The in-distribution gain is at most (share of test rows in gated cells) × (local gap between experts).
  - Observed rates of 94% FIQ, 82% VIQ and 84% PIQ [project context] put about 6–18% of rows in IQ-missing cells: roughly 13 FIQ-missing and 40 VIQ-missing rows in a 222-row validation set.
  - Realistic in-distribution gains are therefore ≤ ~0.5 %p AUROC. The main payoff is robustness to missingness shift.
- P8. **SBL check.** A missingness-pattern gate can learn SBL's MNAR artifact. Always include the partially pooled site term, and report with and without SBL.

#### Candidate 1 — Mask-augmented hierarchical logit stacking (HLS-M)
1. **Name.** Mask-augmented hierarchical logit stacking, gated by missingness pattern, IQ test type and site, centered on equal weights.
2. **Citations.**
   - Verified: Yuling Yao, Gregor Pirš, Aki Vehtari, Andrew Gelman, "Bayesian Hierarchical Stacking: Some Models Are (Somewhere) Useful," *Bayesian Analysis* 17(4), 2022, doi:10.1214/21-BA1287. [Project Euclid](https://projecteuclid.org/journals/bayesian-analysis/volume-17/issue-4/Bayesian-Hierarchical-Stacking-Some-Models-Are-Somewhere-Useful/10.1214/21-BA1287.short) · [arXiv:2101.08954](https://arxiv.org/abs/2101.08954v2) · [PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf).
   - Not re-verified in this session: Yao, Vehtari, Simpson, Gelman, "Using Stacking to Average Bayesian Predictive Distributions (with Discussion)," *Bayesian Analysis* 13(3), 2018 (the complete-pooling stacking baseline).
3. **Core idea.**
   - Replace the fixed 0.5/0.5 logit average with w(x) = σ(η(x)). η is linear in 2–4 label-free gating indicators plus a partially pooled site intercept; η ≡ 0 is exactly the current model.
   - Fit on genuinely out-of-sample predictions with full Bayes.
   - Naturally IQ-missing rows are scarce (~13 FIQ-missing rows in validation), so add masked copies of IQ-observed rows. Hide IQ and re-predict with both experts. Labels are unchanged, which makes the "IQ missing → more GP" coefficient identifiable.
4. **Why it fits.**
   - The stress test shows performance heterogeneity by missingness, the regime where stacking helps most ([Yao et al.](https://arxiv.org/abs/2101.08954v2)).
   - The failure of global tuned weights signals estimation noise, which partial pooling plus a prior centered at equal weights directly addresses.
   - Missingness is site-structured, so a pooled site term keeps the pattern gate from becoming a site or SBL proxy.
5. **Recipe.**
   - **Expert logits.** z_T(x) = mean over bags of the XGB logit. z_G(x) = probit-adjusted latent mean μ/√(1+πv/8), or the log-odds of G's predictive probability.
   - **Stacking set D.**
     - (a) 222 validation rows, scored by experts trained on full train.
     - (b) Optional: 222 train rows with 5-fold cross-fitted OOF logits.
     - (c) Mask copies of every (a)/(b) row with FIQ observed, in two forms. Copy 1 hides {FIQ, VIQ, PIQ, *_TEST_TYPE}. Copy 2 hides only {VIQ, PIQ}. Recompute z_T through the knowledge-based-imputation path and z_G through the EM-conditional expected kernel.
     - Row weights: ω = 1 for real rows, ω = 0.25 for each copy.
   - **Gating features (label-free, pre-registered, standardized).** f1 = 1[FIQ missing]; f2 = 1[VIQ or PIQ missing]; f3 = 1[FIQ test type ≠ WASI] (0 if missing); optional f4 = 1[HANDEDNESS_SCORES missing]; site index s.
   - **Model.**
     - η_i = µ + Σ_m α_m f_im + β_s(i)
     - w_i = σ(η_i)
     - z_i = w_i z_T,i + (1−w_i) z_G,i
     - log-lik = Σ_i ω_i [y_i log σ(z_i) + (1−y_i) log(1−σ(z_i))]
   - **Priors (non-centered).**
     - µ ~ N(0, 0.5²), which keeps w within (0.27, 0.73) with 95% prior mass.
     - α_m = σ_α ã_m, ã_m ~ N(0, 1), σ_α ~ HalfNormal(0.5).
     - β_s = σ_β b̃_s, b̃_s ~ N(0, 1), σ_β ~ HalfNormal(0.3).
   - **Inference.**
     - numpyro NUTS, 4 chains × 1000 warm-up/1000 draws; seconds to a minute on CPU for about 1–2k weighted rows.
     - Implement the weighted likelihood as `numpyro.factor("ll", jnp.sum(w_obs * dist.Bernoulli(logits=z).log_prob(y)))`.
     - Predict with the posterior mean of σ(z).
     - If MCMC is unwanted, fix σ_α and σ_β and do penalized MAP with optax/L-BFGS. Do not take the MAP of the full hierarchical posterior.
   - **Variants.**
     - V1: Yao's linear pool, p = w p_T + (1−w) p_G.
     - V2: continuous gates using Yao's rectified features (x−median)₊ and (median−x)₊ of age, or of log variance from #2.
     - V3 (LOSO analyses only): add f_novel = 1 for rows scored by leave-site-out cross-fitting inside train, and set f_novel = 1 at LOSO test time.
   - **Label use.** Train labels fit the experts and OOF logits. Validation labels fit the stacker. Test: none. Gates and masks are label-free.
6. **Expected effect and failure modes.**
   - In-distribution: +0 to +0.5 %p AUROC (bound P7), near "no harm" by construction.
   - Under the IQ-removal stress test: a large share of the tree-driven loss should be recovered if the posterior α_f1 < 0 (more weight on G).
   - Masks are missing-completely-at-random (MCAR) inside IQ-observed sites, but natural missingness is site-structured and partly MNAR (SBL). A gate learned on masks may not transfer to naturally missing rows; check the posterior of α on real rows only.
   - Early-stopping bias (P1).
   - Test type is confounded with site and age.
7. **Scores.** Novelty 4 / plausibility 3.
8. **Placement.** On top; replaces only the averaging step.
9. **Packages.** numpyro (pip, JAX backend) or JAX + optax. No Stan or HuggingFace needed. About 120–200 lines.

#### Candidate 2 — Imputation-marginalized trees + between-imputation-variance gate
1. **Name.** Rubin-variance gating: Monte-Carlo-marginalized T, precision-weighted against G.
2. **Citations.**
   - Verified: Yao et al. 2022 (input-dependent weights; continuous gates via rectified features) — [PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf).
   - Not verified in this session (standard references; verify before citing):
     - Rubin (1987), *Multiple Imputation for Nonresponse in Surveys*, Wiley (total-variance rule).
     - Tresp (2000), "A Bayesian committee machine," *Neural Computation* 12(11).
     - Cao & Fleet (2014), "Generalized Product of Experts for Automatic and Principled Fusion of Gaussian Process Predictions," arXiv:1410.7827.
3. **Core idea.**
   - G marginalizes missing inputs analytically (expected kernel over EM conditionals); T uses one knowledge-based imputation.
   - Make T do the same by Monte Carlo: average its logits over M draws from the same EM conditionals.
   - Use each expert's between-imputation variance of its logit as a label-free, per-row measure of how much the prediction depends on unseen values.
   - Gate: w_T(x) = σ(c + γ·log(V_G(x)/V_T(x))); (c, γ) = (0, 0) reproduces the current model.
4. **Why it fits.**
   - IQ carries ~43% of G's signal [project context]. Trees split sharply on IQ, so their logits should swing more across plausible IQ values than an additive smooth GP. That shifts weight to G exactly where IQ is missing, without per-pattern weights.
   - Subtlety: with an expected kernel the prior variance K(P,P) = E k(x,x′) shrinks as input uncertainty grows. G's latent posterior variance therefore does not reliably grow with missingness. Do not gate on it; gate on between-imputation variance for both experts.
5. **Recipe.**
   - **Draws.** The existing label-free EM gives, for each row r, a conditional Gaussian N(µ_r, Σ_r) over missing coordinates. Draw x_r^(m), m = 1..20, clipped to valid ranges (IQ 40–160, etc.).
   - **Tree.** Option A: score the existing bagged T on each draw. Option B: refit T on train rows replicated M times, with drawn values in missing cells, sample_weight = 1/M, and the same monotone constraints.
     - z_T^(m) = mean over bags of the logit; Ū_T = mean_m Var_b(logit); B_T = Var_m z_T^(m).
     - V_T = Ū_T + (1 + 1/M) B_T; z̄_T = mean_m z_T^(m).
   - **GP.**
     - z_G as now.
     - B_G = Var_m μ_G(x_r^(m)), where μ_G(x) = Σ_j a_j E_{x′~P_j} k(x, x′): a point test input against the training distributions, closed form for RBF with Gaussian P_j. By linearity, the mean over draws reproduces the expected-kernel prediction.
     - Ū_G = mean_m posterior latent variance at the point inputs; V_G = Ū_G + (1 + 1/M) B_G.
   - **Combine.**
     - z = w_T z̄_T + (1−w_T) z_G, with w_T clipped to [0.2, 0.8].
     - Fit (c, γ) on the validation log-loss with priors c ~ N(0, 0.5²), γ ~ N⁺(0, 0.5²), or a grid γ ∈ {0, .25, .5, 1} with c = 0.
   - **Label use.** Train labels fit the experts. Validation labels fit two scalars. EM, draws and variances are label-free; use the existing EM gray-zone convention or fit EM on train+validation features for a strict variant.
6. **Expected effect and failure modes.**
   - Option B alone may cut T's stress-test drop, and is independently testable.
   - The gate adds robustness; in-distribution change is +0 to +0.5 %p.
   - Bag variance may dominate, making the gate ≈ constant.
   - The EM conditional is misspecified under MNAR (SBL).
   - Option B can lower T's in-distribution accuracy.
7. **Scores.** Novelty 4 / plausibility 3.
8. **Placement.** Modifies T's missing-value path (Option B) and replaces the averaging step.
9. **Packages.** numpy, xgboost, existing GP code. About 100–150 lines.

#### Candidate 3 — Shared-pattern-submodel stacker (SPSM-stack)
1. **Name.** Pattern-specific logistic stacker with shared parameters.
2. **Citations.**
   - Verified (title and venue): "Sharing Pattern Submodels for Prediction with Missing Values," AAAI 2023 — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/26179) · [arXiv:2206.11161](https://arxiv.org/abs/2206.11161). Authors (Stempfle, Panahi, Johansson) are from memory and were not shown in the results.
   - Not verified: Mercaldo & Blume (2020), "Missing data and prediction: the pattern submodel," *Biostatistics*.
3. **Core idea.**
   - A logistic meta-model on u = [1, z_T, z_G] whose coefficients vary by missingness pattern P but share a common component: θ_P = θ_0 + δ_P, with ridge penalties on both parts.
   - Unlike #1 (weights on the simplex), coefficients are unconstrained. This learns per-pattern recalibration, for example a smaller slope for trees on imputed rows.
   - This applies the pattern-submodel idea where it is affordable: 3 coefficients per pattern instead of a full model per pattern.
4. **Why it fits.** A few patterns dominate. Per-pattern experts are infeasible at n = 222, but per-pattern stackers are feasible.
5. **Recipe.**
   - **Patterns.** P1: all IQ observed. P2: FIQ observed, VIQ/PIQ missing. P3: FIQ missing. Merge any cell with fewer than 15 real rows.
   - **Model.** logit_i = z_eq,i + (d_0 + δ_P(i))ᵀ u_i, with offset z_eq = ½(z_T + z_G). All-zero parameters equal the current model.
   - **Loss.** Σ_i ω_i BCE + λ_0‖d_0‖² + λ_1 Σ_P ‖δ_P‖², with λ_1 = 4λ_0. Choose λ_0 by 10-fold CV log-loss on the stacking set, applying the 1-SE rule toward more shrinkage.
   - **Stacking set.** Same as #1, including mask copies.
   - **Implementation.** About 60 lines in JAX/optax (L-BFGS). Alternatively, scikit-learn L2 logistic regression with interaction columns u ⊗ 1[P] scaled by 1/√(λ_1/λ_0), and the offset handled by reparameterization.
   - **Label use.** Train OOF and validation labels; test: none.
6. **Expected effect and failure modes.** Similar in-distribution effect to #1, with gains showing more in log-loss and calibration than AUROC. Risks: overfit calibration in small patterns; patterns confounded with site (SBL).
7. **Scores.** Novelty 3 / plausibility 3.
8. **Placement.** On top.
9. **Packages.** JAX/optax or scikit-learn.

#### Candidate 4 — PrettYharmonize: label-pretending ComBat-GAM on the QC block
1. **Name.** Leak-free, diagnosis-protecting harmonization of MRI-QC metrics by label pretending plus stacking.
2. **Citations.**
   - Verified: N. Nieto, S. B. Eickhoff, C. Jung, M. Reuter, K. Diers, M. Kelm, A. Lichtenberg, F. Raimondo, K. R. Patil, "Impact of Leakage on Data Harmonization in Machine Learning Pipelines in Class Imbalance Across Sites," arXiv:2410.19643 (v4 2025; no peer-reviewed venue listed). [arXiv](https://arxiv.org/abs/2410.19643v4) · code [github.com/juaml/PrettYharmonize](https://github.com/juaml/PrettYharmonize) (link given in the paper).
   - Verified (title and venue): Pomponio et al., "Harmonization of large MRI datasets for the analysis of brain imaging patterns throughout the lifespan," *NeuroImage*, March 2020 (ComBat-GAM). [PMC6980790](https://pmc.ncbi.nlm.nih.gov/articles/PMC6980790) · [DOAJ](https://doaj.org/article/e3bddd33e69f4e489e5cbd99ac079e1c).
3. **Core idea.**
   - ComBat with diagnosis (DX) in the design protects DX signal but needs labels to transform held-out rows.
   - PrettYharmonize harmonizes each held-out row once per possible label, scores each version with the base model, and lets a stacker trained on OOF score matrices make the final call. No test labels are used ([Nieto et al.](https://arxiv.org/pdf/2410.19643v4)).
4. **Why it fits.**
   - QC metrics (mean FD, DVARS-type, tSNR-type) depend on scanner and protocol, so their site effects are measurement artifacts.
   - ASD:TC ratios differ by site, so label-free ComBat risks the "No Target" collapse that Nieto et al. measured.
   - Their 20-site eICU experiment parallels the 20 ABIDE sites.
5. **Recipe.**
   - **Features.** The 16 QC metrics, transformed (log for FD/DVARS-like; logit for percentages). Batch = SITE_ID. Covariates: AGE (smooth GAM term), SEX, DX.
   - **Train phase.**
     - Run 5-fold inner cross-fitting on train. In each fold, fit neuroHarmonize on the inner-train rows with DX, harmonize them, and fit base model g (e.g., L2-logistic or a small GP on harmonized QC plus non-QC features, or T's feature set).
     - For each inner-held-out row, harmonize twice (DX := 0 and DX := 1), giving s0 = g(h0) and s1 = g(h1).
     - Train stacker S (L2-logistic on [logit s0, logit s1]) on the OOF pairs.
   - **Final phase.** Refit the harmonizer and g on all train rows. For validation and test rows, compute (s0, s1) and pass them through S.
   - **Use.** Feed S(x) as a third expert into #1, or use only the harmonized QC inside G.
   - **API note.** Library calls (neuroHarmonize `harmonizationLearn` / `harmonizationApply`) are from memory; check the docs.
   - **Label use.** Train labels: harmonizer DX coefficient, g, S. Validation: model selection only. Test: none (labels pretended).
6. **Expected effect and failure modes.**
   - Small, ≤ +0.5 %p AUROC. Nieto et al. saw no gain under site–target independence.
   - Per-site training counts are ~11, which risks unstable site estimates (CovBat's paper reports small-site problems).
   - The stacker may amplify noise in the s1 − s0 contrast.
   - Every site must appear in train (almost always true under the random split; check).
7. **Scores.** Novelty 4 / plausibility 2.
8. **Placement.** Extra expert or QC preprocessing.
9. **Packages.** neuroHarmonize (pip, from memory); PrettYharmonize (GitHub, verified via the paper).

#### Candidate 5 — Test-version-aware IQ measurement model
1. **Name.** Test-family equating plus reliability-aware expected kernel for FIQ/VIQ/PIQ.
2. **Citations.**
   - Verified: ComBat-GAM ([PMC6980790](https://pmc.ncbi.nlm.nih.gov/articles/PMC6980790)) — batch can be any categorical factor, here test family.
   - Verified: [Nieto et al. 2024](https://arxiv.org/pdf/2410.19643v4) — the risk when batch and target are dependent.
   - Not verified: psychometric equating (Kolen & Brennan, *Test Equating, Scaling, and Linking*, Springer); the standard-error-of-measurement formula SEM = SD·√(1−r).
3. **Core idea.**
   - (i) Label-free ComBat-GAM with batch = IQ test family and covariates smooth(age) + sex, which removes instrument-specific location and scale.
   - (ii) Preferred, because it moves no means: treat observed IQ from test family T as noisy, true IQ ~ N(x_obs, σ_T²), and propagate this through G's expected RBF kernel.
4. **Why it fits.**
   - Test types are heterogeneous (WASI 551, WISC-IV ~136, WAIS-III 63, DAS-II 56, WST 41, Dutch WISC-III 35 [project context]).
   - IQ is ~43% of G's signal.
   - G already has expected-kernel machinery.
5. **Recipe.**
   - **(ii) Kernel.** For a 1-D RBF with lengthscale ℓ and inputs a, b with noise variances σ_a², σ_b²: E k = ℓ/√(ℓ²+σ_a²+σ_b²) · exp(−(a−b)²/(2(ℓ²+σ_a²+σ_b²))). Keep the existing diagonal convention for the same subject.
   - **(ii) Noise levels.** Learn σ_T by type-II marginal likelihood on train for 2–3 groups (WASI / full Wechsler / other), bounded to [0, 10] IQ points. Label-free alternative: residual SD of FIQ ~ VIQ + PIQ within each family.
   - **(i) Equating.**
     - Fit x = f(age) + γ_T + δ_T ε (ComBat-GAM, batch = family) on train (+validation) features.
     - Map x* = (x − f̂(age) − γ̂_T)/δ̂_T + f̂(age).
     - Only use families present at ≥ 2 sites, or within-site families split by age (child vs adult Wechsler). Otherwise family ≈ site, and equating reproduces site-ComBat with its DX-confounding risk.
   - **Label use.** (i) label-free. (ii) train labels only through the GP marginal likelihood.
6. **Expected effect and failure modes.** Small gains, mostly calibration for non-WASI rows. Failure modes: test family is confounded with site and age; true reliabilities are unknown.
7. **Scores.** Novelty 4 / plausibility 2.
8. **Placement.** Modifies G (and optionally T's inputs).
9. **Packages.** neuroHarmonize; existing GP code.

#### Candidate 6 — Within-site (Mundlak) deviation kernel with shrunk site moments
1. **Name.** Within/between decomposition of motion and IQ for G.
2. **Citations.**
   - Verified (title): FedBN, "Federated Learning on Non-IID Features via Local Batch Normalization," arXiv:2102.07623 — [arXiv](https://arxiv.org/pdf/2102.07623). An analogy: site-local feature normalization for feature shift.
   - Not verified: Mundlak (1978), *Econometrica* (within–between decomposition); Enders & Tofighi (2007), *Psychological Methods* (centering in multilevel models).
3. **Core idea.**
   - Replace raw x with a within-site standardized deviation d = (x − m̃_s)/s̃_s, plus a between-site component m̃_s.
   - G's additive kernel then becomes k_w(d, d′) + k_b(m̃_s, m̃_s′).
   - An additive RBF on raw motion plus separate site-mean features (what was tried) cannot express "more motion than peers on the same scanner", which needs an interaction.
4. **Why it fits.** Motion is ~13% of G's signal. Motion metrics depend on TR and scan length. Site-context features gave +0.34 %p, a hint that relative position matters.
5. **Recipe.**
   - Shrink site means: m̃_s = (n_s m_s + κ m̄)/(n_s + κ), with κ = σ²_within/τ²_between by method of moments. Shrink log-SDs the same way.
   - Fit from label-free features: train+validation for the strict variant, all rows for the transductive variant (report separately).
   - For missing x, push the EM conditional through the affine map.
   - Optionally give T the d features too.
   - **Label use.** Features label-free; GP hyperparameters from the train marginal likelihood.
6. **Expected effect and failure modes.** +0 to +0.5 %p AUROC. The between component encodes site composition, which helps under the random split and may hurt under LOSO. Small sites need κ.
7. **Scores.** Novelty 2 / plausibility 3. Genuine extension of the done site-context features: a structural replacement inside the kernel, plus shrinkage.
8. **Placement.** Modifies G.
9. **Packages.** numpy. About 50–80 lines.

#### Candidate 7 — Selective, train-fitted, label-free QC harmonization
1. **Name.** QC-block-only ComBat-GAM / CovBat / per-site quantile mapping, fit on training features and applied to validation and test.
2. **Citations.**
   - Verified: A. A. Chen, J. C. Beer, N. J. Tustison, P. A. Cook, R. T. Shinohara, H. Shou (ADNI), "Mitigating site effects in covariance for machine learning in neuroimaging data," *Hum Brain Mapp* 43(4):1179–1195 (2022), doi:10.1002/hbm.25688 — [PMC8837590](https://pmc.ncbi.nlm.nih.gov/articles/PMC8837590).
   - Verified: Pomponio et al. 2020 — [PMC6980790](https://pmc.ncbi.nlm.nih.gov/articles/PMC6980790).
   - Verified: Nieto et al. 2024 — [arXiv](https://arxiv.org/pdf/2410.19643v4).
   - Verified (title): Nygaard et al., "Methods that remove batch effects while retaining group differences may lead to exaggerated confidence in downstream analyses" — [PMC4679072](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4679072/).
3. **Core idea.**
   - Harmonize only the measurement-driven QC block, label-free (protect AGE and SEX, not DX), fitted on train features and applied to validation and test.
   - Leave IQ unharmonized: IQ is already age-normed, and its site differences mostly reflect recruitment and DX composition, i.e. signal.
4. **Why it fits.** QC site effects are scanner and protocol driven. Per-site monotone transforms preserve within-site ranks. Harmonization can therefore only change cross-site comparability, which is exactly what pooled trees and the GP need.
5. **Recipe.**
   - **(A) ComBat-GAM.** neuroHarmonize learn on train QC with SITE + smooth(AGE) + SEX; apply to validation and test.
   - **(B) CovBat.** On top of (A), run PCA on residuals and harmonize the top PCs (about 80% variance). Use only if training n per site ≥ 10.
   - **(C) Quantile mapping.** Per site s and metric j: F̃_s = (n_s F_s + κ F_pool)/(n_s + κ), then x* = F_pool⁻¹(F̃_s(x)); optionally residualize on smooth age first.
   - **Pre-check on train labels (diagnostic only).**
     - Chi-square test of DX × SITE.
     - Correlation between site-mean QC and site ASD fraction.
     - If dependence is strong, prefer #4.
   - **Label use.** None, apart from that diagnostic.
6. **Expected effect and failure modes.**
   - Neutral to +0.3 %p.
   - Removing DX-related between-site variance can collapse signal: Nieto et al. measured AUC drops of 0.81 → 0.64 (ADNI) and 0.77 → 0.57 (eICU) for "No Target".
   - In CovBat's simulations, CovBat inflated site detection at small n per site (25) with ≥ 48 features.
7. **Scores.** Novelty 3 / plausibility 2.
8. **Placement.** Preprocessing for both experts.
9. **Packages.** neuroHarmonize (pip; from memory). CovBat code location not verified. numpy for (C).

#### Candidate 8 — Smoothed local-competence weighting / dynamic ensemble selection
1. **Name.** kNN local-competence soft weighting (KNORA-U / DES-P style) in a missingness-aware neighbor space.
2. **Citations.**
   - Verified: "DESlib: A Dynamic ensemble selection library in Python," *JMLR* 21 (2020), paper 18-144 — [JMLR](https://jmlr.org/papers/v21/18-144.html) · [GitHub](https://github.com/scikit-learn-contrib/DESlib) · [PyPI](https://pypi.org/project/DESlib/0.3.6). Authors (Cruz, Hafemann, Sabourin, Cavalcanti) are from memory.
   - Method references, as listed in the DESlib README ([GitHub](https://github.com/scikit-learn-contrib/DESlib)):
     - KNORA-E/U: Ko, Sabourin, Britto, *Pattern Recognition* 41 (2008) 1735–1748.
     - META-DES: Cruz et al., *Pattern Recognition* 48(5) (2015).
     - DES-P/DES-KL: Woloszynski et al., *Information Fusion* 13(3) (2012).
     - OLA/LCA: Woods, Kegelmeyer, Bowyer, *IEEE TPAMI* 19 (1997) 405–410.
     - Review: Britto, Sabourin, Oliveira, *Pattern Recognition* 47(11) (2014) 3665–3680.
3. **Core idea.**
   - For each test row, estimate each expert's competence from its log-loss on the K nearest validation rows in a gating space.
   - Convert to soft weights w_k ∝ exp(β·competence); β = 0 is equal weights.
   - A nonparametric counterpart of #1.
4. **Why it fits.** It directly operationalizes "relative strengths differ by region (pattern, site)".
5. **Recipe.**
   - **Gating space.** g(x) = [3·m_FIQ, 3·m_VIQPIQ, 2·m_hand, z(age), z(FIQ_imputed), z(log mean_fd), 1.5·onehot(test family)].
   - **Neighbors.** K = 40 with Gaussian distance weights a_i.
   - **Competence.** L_k(x) = Σ a_i log p_k(y_i | x_i) / Σ a_i; w = softmax(β L).
   - **Tuning.** Choose β ∈ {0, 2, 5, 10} by leave-one-out within validation, excluding self from the neighbors.
   - **DESlib comparison.**
     - Pool: about 10 bagged XGB members, G, an IQ-blind G and an IQ-blind T.
     - Precompute probabilities for all rows, and wrap each member as a scikit-learn classifier whose `predict_proba` looks them up by a row index.
     - Run KNORA-U and META-DES with DSEL = validation.
     - Simpler alternative: implement the manual version with `sklearn.neighbors.NearestNeighbors` (about 50 lines).
   - **Label use.** Validation labels form the DSEL; train labels fit the experts.
6. **Expected effect and failure modes.** Likely neutral or slightly negative: competence estimates from a 222-row DSEL are noisy; distance in heavily missing data is arbitrary; hard selection (OLA, KNORA-E) is worse than soft.
7. **Scores.** Novelty 3 / plausibility 2.
8. **Placement.** On top.
9. **Packages.** DESlib (pip), scikit-learn.

#### Candidate 9 — Partial-pooling residual model with site-varying slopes
1. **Name.** Hierarchical logistic "residual" model on cross-fitted ensemble logits.
2. **Citations.**
   - Verified: Yao et al. 2022 (partial pooling vs no-pooling) — [PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf).
   - Not verified: Gelman & Hill (2007), *Data Analysis Using Regression and Multilevel/Hierarchical Models*.
3. **Core idea.**
   - logit p = z_ens(x) + a_s + b_s·d_motion(x) [+ c_s·d_FIQ], with a_s ~ N(0, τ_a²), b_s ~ N(0, τ_b²) and τ ~ HalfNormal(0.3).
   - Tests whether motion or IQ slopes differ by protocol beyond what the ensemble captures.
4. **Why it fits.** Motion-metric meaning varies by scanner. The random intercept alone (GP site random effect) was neutral, so slopes are the only untested part.
5. **Recipe.** Use the same stacking set as #1, with no mask copies. numpyro, non-centered. z_ens must be cross-fitted on train rows.
   - **Label use.** Train OOF and validation labels.
6. **Expected effect and failure modes.** Probably neutral; slopes are weakly identified with about 22 rows per site.
7. **Scores.** Novelty 2 / plausibility 2.
8. **Placement.** On top.
9. **Packages.** numpyro.

#### Candidate 10 — Site-robust objectives (GroupDRO / V-REx), LOSO analysis only
1. **Name.** Group-reweighted boosting with sites as groups.
2. **Citations.**
   - Verified evidence: [TableShift](https://arxiv.org/abs/2312.07577) (robustness methods narrow the gap at an in-distribution cost); [Zhang et al. 2021](https://arxiv.org/abs/2103.11163) (DG not consistently better than ERM).
   - Not re-verified in this session:
     - Sagawa et al., "Distributionally Robust Neural Networks for Group Shifts," ICLR 2020 (arXiv:1911.08731).
     - Krueger et al., "Out-of-Distribution Generalization via Risk Extrapolation (REx)," ICML 2021 (arXiv:2003.00688).
     - Gulrajani & Lopez-Paz, "In Search of Lost Domain Generalization," ICLR 2021 (arXiv:2007.01434).
3. **Core idea.**
   - Exponentiated-gradient site weights q_s ← q_s·exp(η·ℓ̂_s), renormalized, where ℓ̂_s is the cross-fitted per-site log-loss. XGB sample_weight = q_s/n_s, run for T rounds.
   - V-REx-style alternative: penalize Var_s(R_s) inside the stacker.
4. **Why it fits.** Only for worst-site LOSO reporting.
5. **Recipe.** η = 0.1, T = 5. Implementation is about 60 lines.
   - **Label use.** Train labels.
6. **Expected effect and failure modes.** Lower in-distribution accuracy, consistent with the negative site-balanced weights already observed. Per-site risks from about 11 rows are noise.
7. **Scores.** Novelty 2 / plausibility 1.
8. **Placement.** Modifies T.
9. **Packages.** xgboost.

#### Candidate 11 — Tabular test-time adaptation, stress test only
1. **Name.** AdapTable-/FTAT-style calibration and label-distribution adjustment at test time.
2. **Citations.**
   - Verified: C. Kim, T. Kim, S. Woo, J. Y. Yang, E. Yang, "AdapTable: Test-Time Adaptation for Tabular Data via Shift-Aware Uncertainty Calibrator and Label Distribution Handler," arXiv:2407.10784 (v4 2025; venue not shown) — [arXiv](https://arxiv.org/abs/2407.10784v4).
   - Verified (content): "Fully Test-time Adaptation for Tabular Data," arXiv:2412.10871 — [arXiv](https://arxiv.org/abs/2412.10871). Authors and venue were not retrieved.
3. **Core idea.**
   - AdapTable has two stages: a shift-aware uncertainty calibrator, then a label-distribution handler, with no source data at adaptation. It reports up to 16% improvement on HELOC ([arXiv](https://arxiv.org/abs/2407.10784v4)).
   - FTAT uses a confident-distribution optimizer, local consistency weighting and a dynamic model ensembler, with neural backbones only ([arXiv](https://arxiv.org/abs/2412.10871)).
4. **Why it fits.** Only for the IQ-removal stress test, which is a genuine test-time covariate shift. The random split has no validation→test shift.
5. **Recipe.** Per test batch, fit a temperature on G and T logits by matching the batch's predicted-positive rate to the training prior, plus a missingness-rate-conditioned temperature. In practice this overlaps with #1/#2.
   - **Label use.** Unlabeled test features only.
6. **Expected effect and failure modes.** Near zero in-distribution. The label-distribution part resembles the project's label-shift EM, which collapsed. Entropy-minimization variants degrade on tabular data (FTAT tables).
7. **Scores.** Novelty 2 / plausibility 1.
8. **Placement.** On top.
9. **Packages.** No official GBDT support was found.

#### Candidate 12 — Sites-as-tasks meta-learning / personalized FL (not recommended)
1. **Name.** MAML/MLDG with sites as tasks; FedProx/FedBN/Ditto-style personalization.
2. **Citations.**
   - Verified: Li X., Gu Y., Dvornek N., Staib L., Ventola P., Duncan J. S., "Multi-site fMRI Analysis Using Privacy-preserving Federated Learning and Domain Adaptation: ABIDE Results," arXiv:2001.05647 — [arXiv](https://arxiv.org/abs/2001.05647).
   - Verified: FedBN — [arXiv](https://arxiv.org/pdf/2102.07623).
   - Not verified: MAML (Finn et al., ICML 2017); MLDG (Li et al., AAAI 2018); FedProx (Li et al., MLSys 2020); Ditto (Li et al., ICML 2021).
3. **Core idea.** Learn a site-adaptable initialization, or personalize per site.
4. **Why it (mostly) does not fit.**
   - There is no new site at test time.
   - About 11 train rows per site is too few for tasks.
   - FL's value is privacy, which centralized data does not need.
   - The useful statistical content reduces to site-local normalization (#6/#7, FedBN analog) and partial pooling (#9).
5. **Recipe.** None recommended.
6. **Expected effect.** Negative or neutral, at high cost.
7. **Scores.** Novelty 1 / plausibility 1.
8. **Placement.** —
9. **Packages.** —

### Gaps
- No published evaluation was found of hierarchical stacking, or any input-dependent combiner, with only 2 experts on about 200 rows. The closest evidence is Yao et al.'s well-switching example (training sizes 100–1200).
- The precision-weighting references (Tresp 2000; Cao & Fleet 2014; Rubin 1987) and complete-pooling stacking (Yao et al. 2018) were not re-verified in this session.
- No literature was found on ComBat-type harmonization of cognitive test scores across instrument versions, and none on harmonization of ABIDE phenotypic/QC tables specifically.
- The neuroHarmonize API details and CovBat code location are from memory.

---

## Q1. Label-free harmonization of tabular phenotypes across sites and test versions

### Takeaway
Label-free ComBat-family harmonization can be made leak-free by fitting on training features only and applying it to held-out rows, or by pretending labels (PrettYharmonize). When site and diagnosis are dependent, dropping diagnosis from the model measurably destroys diagnostic signal, while including it needs test labels. The defensible targets here are the scanner-driven QC metrics, not age-normed IQ scores.

### Cited Findings
- **Mechanism.** ComBat treats variance not shared across sites as site effect. When class proportions differ by site, target signal looks like site effect and is removed. Including the target as a covariate preserves it but needs test labels. Two leaky schemes were named: Whole-Data Harmonization and Test-Target Leakage. — [Nieto et al. 2024](https://arxiv.org/pdf/2410.19643v4)
- **Results under site–target dependence (Nieto et al.).**

  | Task | Unharmonized | No Target | Leaky | PrettYharmonize |
  |---|---|---|---|---|
  | Age (MAE) | 6.20 | 15.93 | 3.82 (WDH) / 4.28 (TTL) | 4.12 |
  | Dementia vs MCI, ADNI (AUC) | 0.813 | 0.638 | 0.839 / 0.838 | 0.843 |
  | Septic discharge, 20 eICU sites (AUC) | 0.766 | 0.572 | 0.800 / 0.790 | 0.859 |

  — [Nieto et al. 2024](https://arxiv.org/pdf/2410.19643v4)
- Under site–target independence all schemes performed similarly and none beat unharmonized pooling. Example: septic AUC 0.72 unharmonized vs 0.69–0.72 across schemes. The authors suggest site-effect removal may not raise signal-to-noise enough. — [Nieto et al. 2024](https://arxiv.org/pdf/2410.19643v4)
- **How PrettYharmonize works.**
  - Fit neuroHarmonize on inner-train folds.
  - Harmonize each held-out sample under every possible label, then score each version.
  - Build OOF score matrices and train a stack model on them.
  - The paper is inconsistent about the stack model: logistic regression in Methods, Random Forest in Results.

  Code: github.com/juaml/PrettYharmonize. — [Nieto et al. 2024](https://arxiv.org/pdf/2410.19643v4)
- **CovBat steps.** ComBat for means and variances; PCA on residuals; per-site harmonization of PC scores; back-projection with covariate effects added back. — [Chen et al. 2022, PMC8837590](https://pmc.ncbi.nlm.nih.gov/articles/PMC8837590)
- **CovBat results (ADNI).**
  - Random-forest detection of Siemens scanners: AUC 0.89 unharmonized, 0.66 after ComBat, 0.46 after CovBat.
  - AD vs control AUC: 0.74 / 0.78 / 0.79. Sex AUC: 0.66 / 0.69 / 0.70.
  - These analyses included age, sex and diagnosis as covariates, i.e. not label-free.

  — [Chen et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8837590)
- **CovBat caveats.**
  - 78 of 142 sites with fewer than 3 subjects were dropped.
  - In simulations CovBat could inflate site detection at small per-site n (25) with many features (p ≥ 48), and did poorly with small samples when diagnosis affected covariance.
  - It did not fully remove covariance site effects.

  — [Chen et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8837590)
- The converse pitfall, from the paper's title: methods that remove batch effects while retaining group differences "may lead to exaggerated confidence in downstream analyses" (Nygaard et al., *Biostatistics*). — [PMC4679072](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4679072/)
- ComBat-GAM (Pomponio et al., "Harmonization of large MRI datasets for the analysis of brain imaging patterns throughout the lifespan," *NeuroImage*, March 2020) is the lifespan extension that PrettYharmonize builds on via neuroHarmonize. — [PMC6980790](https://pmc.ncbi.nlm.nih.gov/articles/PMC6980790); [DOAJ](https://doaj.org/article/e3bddd33e69f4e489e5cbd99ac079e1c); [Nieto et al.](https://arxiv.org/pdf/2410.19643v4)
- Site-local normalization is the federated-learning answer to feature shift across sites: FedBN, "Federated Learning on Non-IID Features via Local Batch Normalization". — [arXiv:2102.07623](https://arxiv.org/pdf/2102.07623)

### Inferences
- **Can it be done without labels and without leakage?** Yes, in three ways:
  - Train-fitted, label-free learn/apply (AGE and SEX protected) — strict.
  - Label-pretending (PrettYharmonize) — uses train labels only.
  - Transductive label-free fitting on all rows' features — a gray zone like the existing kNN graph and EM; report it separately.

  Never fit ComBat with DX on rows whose labels are not training labels.
- **Per-site transforms preserve within-site order.** ComBat with positive scale, or quantile mapping, is monotone within each site. It cannot change any single feature's within-site discrimination; it only changes cross-site comparability. Gains are therefore expected only where pooled thresholds mix sites, e.g. motion metrics measured under different TRs.
- **IQ is a poor harmonization target.**
  - FIQ/VIQ/PIQ are already age-normed standard scores.
  - Their site-level differences mainly reflect recruitment and ASD:TC composition, the "site–target dependent" case where label-free ComBat removes signal.
  - Only instrument (test-family) effects are plausibly nuisance, and test family is largely nested in site and age, which makes equating weakly identified (Candidate 5).
- **Small-n problem.** With ~11 training rows per site, empirical-Bayes shrinkage across features is essential. CovBat's covariance step is likely unstable (simulations show failure at n = 25 per site). Restrict to the top PCs or skip.
- **Recommended diagnostics before any harmonization.**
  - On train: χ² of DX × SITE, and correlation of site feature means with site ASD fraction.
  - Site detectability (multinomial AUROC of SITE from features) before vs after, as in the CovBat paper. Note that reduced site detectability does not imply better DX prediction.

### Gaps
- No study was found applying ComBat, CovBat or optimal transport to ABIDE phenotypic or QC tables, or to IQ scores across test versions.
- *Efficacy of MRI data harmonization in the age of machine learning: a multicenter study across 36 datasets* ([PMC10805868](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10805868/)) was identified but not read.
- Optimal-transport domain-adaptation references (Courty et al., TPAMI 2017; POT library, JMLR 2021) were not verified in this session.
- Pomponio et al.'s methodological details (GAM age terms, out-of-sample apply) were not opened in-session.

---

## Q2. Domain generalization for small tabular/clinical data; hierarchical models; MoE by site

### Takeaway
There is no evidence that GroupDRO, V-REx, IRM, Fishr, CORAL or site-invariant representations help on small tabular clinical data. Large benchmarks show they trade in-distribution accuracy for a smaller ID–OOD gap and do not consistently beat ERM. In a random split with seen sites they target the wrong risk. Partial pooling, hierarchical over sites and patterns, is the appropriate small-n tool.

### Cited Findings
- **TableShift.** 15 binary tabular tasks across finance, education, public policy, healthcare and civic participation. Robustness and DG methods narrow the ID–OOD gap at the cost of ID accuracy. ID and OOD accuracy follow a linear trend, and the gap is strongly related to label shift. Gardner, Popovic, Schmidt; NeurIPS 2023 Datasets & Benchmarks poster. — [arXiv:2312.07577](https://arxiv.org/abs/2312.07577); [NeurIPS page](https://neurips.cc/virtual/2023/poster/73561)
- **Clinical DG.** Eight DG methods were benchmarked on multi-site clinical time series and medical imaging. They "do not consistently achieve significant gains" over ERM on real-world imaging; only a subset of realistic induced-shift scenarios in clinical time series showed limited gains. Zhang, Dullerud, Seyyed-Kalantari, Morris, Joshi, Ghassemi; CHIL 2021. — [arXiv:2103.11163](https://arxiv.org/abs/2103.11163); [CHIL proceedings](https://chilconference.org/2021/proceeding_21P26.html)
- **ABIDE pooling.** Training within single sites gave only about 52% average accuracy versus 70% when pooling 17 sites. The authors credit cross-site variability with helping generalization. — [Heinsfeld et al., PMC5635344](https://pmc.ncbi.nlm.nih.gov/articles/PMC5635344)
- **Partial pooling.** No-pooling (per-cell) stacking overfits; shrinkage is strongest in small cells. — [Yao et al. 2022 PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf)
- **ABIDE federated learning.** Two domain-adaptation methods were added to a privacy-preserving FL scheme on ABIDE; the abstract does not name them. — [Li et al. 2020, arXiv:2001.05647](https://arxiv.org/abs/2001.05647)

### Inferences
- **Why DG objectives fit poorly here.**
  - With about 11 training rows per site, per-site risks (V-REx variance, GroupDRO worst group, IRM gradient penalties) are dominated by sampling noise.
  - Site-invariant representations would discard site priors that are legitimately predictive when test sites are seen.
  - The project's negative site-balanced weights fit TableShift's ID-accuracy cost.
- **MoE by site/protocol.** Per-site experts are infeasible (Heinsfeld's single-site training collapsed to ~52%). The workable analog is a partially pooled gate (Candidate 1's site term) or partially pooled residual slopes (Candidate 9). The neutral GP site random effect suggests little site-specific signal beyond the features.
- **LOSO only.** DG may improve worst-site LOSO numbers (Candidate 10), but mean LOSO accuracy is unlikely to improve.

### Gaps
- No DG study at n ≈ 200 tabular rows was found.
- Primary sources for GroupDRO (ICLR 2020), V-REx (ICML 2021), IRM (arXiv 2019), Fishr (ICML 2022), Deep CORAL (ECCV-W 2016) and DomainBed (ICLR 2021) were not re-verified in this session.
- The DA methods in Li et al. 2020 were not retrieved; from memory a mixture-of-experts and an adversarial alignment, unverified.

---

## Q3. Input-dependent model combination (Bayesian stacking, hierarchical stacking, pattern-gated MoE, DES)

### Takeaway
Hierarchical stacking is the principled way to let T vs G weights depend on missingness pattern or site with only ~222 labelled validation rows. Its partial pooling, small additive gate and posterior averaging are exactly the anti-overfitting devices needed, and its stated sweet spot is heterogeneous performance across inputs. DES/local competence is available off the shelf but needs a larger selection set than 222 rows to be reliable.

### Cited Findings
- **Model form and objective.**
  - Weights: softmax of µ_k + Σ_m α_mk f_m(x), with the reference model fixed.
  - Discrete inputs: indicators with α_jk ~ N(µ_k, σ_k). Continuous inputs: rectified (x − med)₊ and (med − x)₊ features (Eq. 16), or Gaussian-process priors.
  - Objective: Σ log Σ_k w_k(x_i) p_k,i using PSIS-LOO densities. MCMC rather than MAP.

  — [Yao et al. 2022 PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf)
- **Overfitting guidance.** Complete-pooling stacking uses one weight vector everywhere. No-pooling overfits and degenerates to pointwise model selection with flexible features. Keep the feature set small; an additive model without interactions is often adequate. Default τ = 1 after standardization; τ = O(√(1/M)) or a horseshoe with many features. — [Yao et al. 2022 PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf)
- **When it beats complete pooling.**
  - Well-switching: hierarchical stacking best on all metrics across training sizes 100–1200.
  - Elections: most advantageous early, when polls were scarce; complete pooling was close in small states but worse in bigger ones.

  — [Yao et al. 2022 PDF](https://sites.stat.columbia.edu/gelman/research/published/hierarchical_stacking.pdf)
- **Pattern-submodel stacking.** "Sharing Pattern Submodels for Prediction with Missing Values" (AAAI 2023) shares parameters across missingness-pattern-specific submodels. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26179); [arXiv:2206.11161](https://arxiv.org/abs/2206.11161)
- **DESlib.** Accepts any scikit-learn-compatible pool; fit on a DSEL set; static baselines include Oracle, Single Best, Static Selection and Stacked Classifier. Method references are listed under Candidate 8. — [DESlib GitHub](https://github.com/scikit-learn-contrib/DESlib); [JMLR 21, 18-144](https://jmlr.org/papers/v21/18-144.html)

### Inferences
- **Recipes.** Candidate 1 (hierarchical logit stacking), Candidate 2 (variance gate), Candidate 3 (pattern-wise recalibration), Candidate 8 (local competence), with protocol P1–P8.
- **Why tuned global weights failed.** The fitted weight's sampling error on 222 rows is large relative to the true difference, so the estimate chases noise. Equal weights act as a strong prior, which hierarchical stacking with a prior mode at equal weights encodes explicitly. (This is the "forecast-combination puzzle" in econometrics; not verified in-session.)
- **Linear vs logarithmic pooling.** The current model is a log-linear (logit-space) pool. Yao's stacking is a linear mixture of predictive densities. Test both (Candidate 1, V1); logit pooling stays consistent with the incumbent.
- **Mask augmentation.** Masking IQ on rows that have it, then re-scoring both experts, turns the scarce natural IQ-missing cell (~13 validation rows) into hundreds of labelled rows. This is valid because hiding features does not change labels. Its weakness: it simulates MCAR within IQ-observed sites, not the natural, site-structured MNAR missingness.
- **Expected-kernel variance.** The expected-kernel prior variance shrinks with input uncertainty, so G's latent variance should not be used as a missingness-uncertainty gate. Between-imputation variance (Candidate 2) is the consistent quantity for both experts.
- **DES pool.** With 2 experts, DES reduces to switching between T and G. A meaningful DES pool needs more members, e.g. bagged members and IQ-blind variants.

### Gaps
- No small-DSEL (n ≈ 200) evidence for DES was retrieved. The Britto et al. 2014 review's conclusions on DS vs static combination were not read.
- The DESlib README cites DES-RRC and DES-Logarithmic to different papers; check the mapping against the originals before citing.
- No published combination of a tree model and a GP gated by missingness pattern was found.

---

## Q4. Meta-learning / few-shot site adaptation, test-time adaptation (2023–2026), federated learning

### Takeaway
None of these is meaningful under the random-split protocol: every test site is seen, with ~11 labelled training rows per site. Tabular TTA mainly targets label shift (cf. the project's collapsed label-shift EM) or uses entropy minimization, which underperforms no adaptation on tabular shifts. FL's statistical content reduces to site-local normalization and partial pooling.

### Cited Findings
- **AdapTable** (Kim, Kim, Woo, Yang, Yang; arXiv:2407.10784, v4 Feb 2025). Two stages: a shift-aware uncertainty calibrator, then a label-distribution handler. No source data needed at adaptation. Reports up to 16% improvement on HELOC. — [arXiv](https://arxiv.org/abs/2407.10784v4)
- **FTAT** ("Fully Test-time Adaptation for Tabular Data," arXiv:2412.10871).
  - Components: a Confident Distribution Optimizer (label shift), a Local Consistent Weighter, and a Dynamic Model Ensembler.
  - Backbones are neural only: MLP, TabTransformer, FT-Transformer.
  - TENT fell below no-adaptation as shift grew, e.g. Hypertension 41.67 vs 58.76.

  — [arXiv](https://arxiv.org/abs/2412.10871)
- **FedBN** targets non-IID features via local batch normalization. — [arXiv:2102.07623](https://arxiv.org/pdf/2102.07623)
- **ABIDE federated learning** (Li X. et al., arXiv:2001.05647). Privacy-preserving FL with randomized weight sharing plus two DA methods on ABIDE; concludes multi-site data can be used without sharing. — [arXiv](https://arxiv.org/abs/2001.05647)

### Inferences
- **Meta-learning.** Few-shot adaptation to a new site would need labels from that site, which the protocol forbids at test. Under LOSO, the only defensible analog is the site-novelty gate (Candidate 1, V3).
- **TTA.** Relevant only to the IQ-removal stress test, and #1/#2 already address that shift more directly and with labels in validation.
- **FL.** Personalized FL ≈ hierarchical partial pooling (Candidate 9). FedBN ≈ site-local feature standardization (Candidates 6/7).

### Gaps
- FTAT's authors and venue were not retrieved (from memory: AAAI 2025, unverified). AdapTable's venue is not shown on arXiv.
- Whether FedBN's experiments include ABIDE was not verified.
- MAML, MLDG, FedProx and Ditto were not re-verified.

---

## Q5. ABIDE leave-one-site-out evidence: typical drops and what helped

### Takeaway
In connectivity-based ABIDE work, moving from pooled cross-validation to LOSO or external sites typically costs about 3–8 points. Examples: Heinsfeld 70% → 65% accuracy; IMPAC AUC ≈ 0.80 on unseen data with an extra site → 0.72 on an external cohort. Per-site accuracy varies widely and tracks acquisition and cohort age. What helped was more and more diverse training data and representation pretraining, not explicit DG. The project's own LOSO drop (0.652 → 0.637 accuracy; 0.712 → 0.689 AUROC) is comparatively mild.

### Cited Findings
- **Heinsfeld et al.**, NeuroImage: Clinical 17:16–23 (2017/2018).
  - 10-fold CV accuracy: DNN 70% (sensitivity 74%, specificity 63%); SVM 65%; RF 63%.
  - LOSO mean: 65% (sensitivity 69%, specificity 62%), with site range 63–68%.
  - Training within single sites gave ~52%.
  - Unsupervised denoising-autoencoder pretraining helped; head motion did not affect accuracy.
  - The text lists some sites as significantly lower than the global result, which conflicts with its own table.

  — [PMC5635344](https://pmc.ncbi.nlm.nih.gov/articles/PMC5635344)
- **Nielsen et al.**, Front Hum Neurosci 7:599 (2013).
  - Leave-one-out over 964 subjects / 16 sites: best accuracy 60.0% (sensitivity 62%, specificity 58%), versus ~80% in their earlier single-site study.
  - Per-site accuracy was highest for SBL (69.3%), USM (69.1%), Stanford (67.7%) and Pitt (65.4%).
  - BOLD imaging time was associated with site accuracy; sample size was not (r = 0.17).
  - The ASD group had more subjects with < 50% of volumes retained after scrubbing (8.8% vs 5.0%). Excluding them raised accuracy by 0.6–3.1%, not significant.

  — [PMC3782703](https://pmc.ncbi.nlm.nih.gov/articles/PMC3782703)
- **Traut et al.**, "Insights from an autism imaging biomarker challenge: Promises and threats to biomarker discovery" (IMPAC).
  - 146 challengers; preprocessed MRI from > 2,000 individuals.
  - The top 10 algorithms reached AUC ≈ 0.80 on unseen data including an additional acquisition site, but 0.72 on the external EU-AIMS sample.
  - Larger training samples steadily improved prediction.
  - Strong CV did not guarantee generalization; biomarkers are fragile under dataset shift.

  — [DOAJ record](https://doaj.org/article/1fea146ac4c34cb3954bdb6784be4e75); [medRxiv](https://www.medrxiv.org/content/10.1101/2021.11.24.21266768v3.full.txt)
- **EIIC LOSO preprint** (medRxiv 2021.06.07.21258389; title and authors not verified).
  - Sites with younger children did worse (e.g., KKI, OHSU, Stanford); older-cohort sites did better (CALTECH 0.81, SBL 0.84, USM 0.80).
  - It cites Heinsfeld's LOSO average as about 67%, which conflicts with the 65% in Heinsfeld's own table.

  — [medRxiv PDF](https://www.medrxiv.org/content/10.1101/2021.06.07.21258389v2.full.pdf)

### Inferences
- **The project's LOSO drop is small.** Accuracy falls 1.5 points and AUROC 2.3 points, versus about 5 points accuracy in Heinsfeld. This suggests the phenotype + QC models rely less on site-specific signal than connectivity models do, or that site priors play a small role.
- **Report LOSO per site and by age band.** Literature per-site variance is large, and young-child sites are hardest.
- **Expect LOSO-specific variants to move little.** Candidate 1 V3 (site-novelty gate) and Candidate 10 (worst-site) mainly improve worst-site robustness. The interventions that helped in the literature (more data, pretraining, longer scans) do not transfer to a fixed 222-row phenotype-only training set.

### Gaps
- No phenotype-only (no imaging-derived features) ABIDE LOSO benchmark was found.
- Not verified in this session: Abraham et al. 2017, *NeuroImage* (inter-site ~67%, from memory); Ingalhalikar et al. 2021, IEEE TBME (ComBat-harmonized ABIDE connectivity).
- Traut et al.'s journal volume and DOI, and the EIIC preprint's authors, were not retrieved.
