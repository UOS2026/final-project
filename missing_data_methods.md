# Learning with missing values beyond imputation (2019-2026): theory and testable methods for small-n, multi-site clinical tabular data with heavy, site-structured missingness (ABIDE-I phenotypic ASD vs TC)

Research date: 2026-12-04. Scope: missing-data theory and methods only. Graph learning, foundation models and other topics belong to other researchers.

How sources were checked: the sandbox proxy blocked academic APIs (arXiv, DBLP, Semantic Scholar, OpenAlex). Bibliographic facts were therefore checked through proceedings or publisher pages that came up in web search, and through WebFetch of abstracts and full texts. PyPI metadata came straight from the PyPI JSON API on 2026-12-04. Anything not checked is marked [unverified]. Any statement under "Inferences" is my own reasoning or proposal, not a finding of the cited paper.

Notation used throughout:
- Split sizes: n_tr = 222, n_val = 222, n_te = 668.
- Block: a group of related features. DEMO = age, sex. IQ = FIQ, VIQ, PIQ and test types. HAND = handedness score. WISC = 14 WISC-IV scores. BMI. ANATQC = 6 anat_* metrics. FUNCQC = 10 func_* metrics. RATER = 5 QC-rater fields.
- Pattern group g(i): subject i's block-level observed/missing bit string, after merging rare patterns.
- By-design missing: the feature is not collected at the subject's site (site observed rate < ~10%).
- Incidental missing: the feature is collected at the site (observed rate >= ~50%) but missing for this subject.

---

## Q1. What do recent theory results imply about which estimator should help here?

### Takeaway
The theory since 2019 agrees on three points:
1. With a flexible learner, almost any imputation is asymptotically adequate, and gains from more accurate imputation are small. Effort is better spent on how the predictor uses the missingness mask, or on keeping the downstream function simple, than on a better imputer.
2. Pattern-specific (mask-adaptive) predictors are the principled answer to MNAR. At n = 222, only heavily shared or sparse versions are affordable: sharing pattern submodels (SPSM) and the "affine-intercept" form of adaptive regression.
3. No consistency result protects against missingness that differs between training and deployment. In ABIDE the mask is largely a site fingerprint, so "exploiting missingness" mostly means exploiting site.

### Cited Findings
- **Josse, Chen, Prost, Scornet, Varoquaux, "On the consistency of supervised learning with missing values", *Statistical Papers* 65(9), 2024.**
  - Venue: [Springer](https://link.springer.com/article/10.1007/s00362-024-01550-4); [RePEc record v65 i9](https://ideas.repec.org/a/spr/stpapr/v65y2024i9d10.1007_s00362-024-01550-4.html).
  - Constant or mean imputation before learning is consistent when missing values are non-informative. A predictor built for complete data can predict optimally on incomplete data through multiple imputation. For trees, the authors recommend "missing incorporated in attribute" (MIA) because it handles both informative and non-informative missingness — [arXiv abstract](https://arxiv.org/abs/1902.06931v2).
  - Code: [nprost/supervised_missing](https://www.github.com/nprost/supervised_missing).
- **Le Morvan, Josse, Scornet, Varoquaux, "What's a good imputation to predict with missing values?", NeurIPS 2021** — [proceedings](https://proceedings.neurips.cc/paper/2021/hash/5fe8fdc79ce292c39c5f209d734b7206-Abstract.html); [arXiv](https://arxiv.org/abs/2106.00311).
  - For almost all imputation functions, impute-then-regress with a powerful learner is Bayes optimal under all missing-data mechanisms, not only MAR.
  - On perfectly imputed data, the optimal regression function is generally discontinuous and hard to learn.
  - Learning imputation and regression jointly (a NeuMiss adaptation) beat two-step procedures in finite samples.
- **Le Morvan et al., "NeuMiss networks: differentiable programming for supervised learning with missing values", NeurIPS 2020 (oral)** — [proceedings](https://papers.nips.cc/paper/2020/hash/42ae1544956fbe6e09242e6cd752444c-Abstract.html); [oral page](https://neurips.cc/virtual/2020/oral/18893).
  - The 2021 paper describes NeuMiss as a network that captures the conditional relations between observed and unobserved variables for any missingness pattern — [arXiv 2106.00311](https://arxiv.org/abs/2106.00311).
- **Le Morvan & Varoquaux, "Imputation for prediction: beware of diminishing returns", ICLR 2025** — [ICLR poster](https://iclr.cc/virtual/2025/poster/30481); [arXiv](https://arxiv.org/abs/2407.19804v2).
  - Better imputation often brings limited benefit. On real data with powerful models its effect is minor.
  - Across 19 datasets, imputation accuracy mattered less when models were expressive and when missingness indicators were used.
  - The missingness indicator helped prediction even under MCAR.
- **Van Ness, Bosschieter, Halpin-Gregorio, Udell, "The Missing Indicator Method: From Low to High Dimensions", KDD 2023** — [dblp record conf/kdd/NessBHU23](https://dblp.uni-trier.de/rec/conf/kdd/NessBHU23.html).
  - For linear models, the missing indicator method (MIM) does not degrade performance asymptotically when missingness is uninformative.
  - In high dimensions, many uninformative indicators cause overfitting.
  - Selective MIM (SMIM) adds indicators only for features whose missingness passes a significance test. It performs at least as well as MIM and better in high dimensions. Evaluated on MIMIC-III tasks — [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2211.09259).
- **Ayme, Boyer, Dieuleveut, Scornet, "Naive imputation implicitly regularizes high-dimensional linear models", ICML 2023, PMLR 202:1320-1340.**
  - Under MCAR, zero imputation acts as an implicit regularizer closely related to ridge regression.
  - Imputation is "benign" when d >> sqrt(n). Averaged SGD on zero-imputed data comes with a generalization bound — [PMLR](https://proceedings.mlr.press/v202/ayme23a.html).
- **Mercaldo & Blume, "Missing data and prediction: the pattern submodel", *Biostatistics* 21(2):236-252, doi 10.1093/biostatistics/kxy040** — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7868046).
  - The pattern submodel (PS) needs no assumption about the missingness mechanism (valid under MAR and MNAR) and minimizes expected prediction loss within the model class.
  - Complete-case submodels (CCS) need a strong MCAR assumption.
  - Differences between methods were negligible under MCAR and MAR. Under an induced MNAR-Y mechanism, PS cut prediction error by about 50% relative to multiple imputation (MI).
- **Stempfle, Panahi, Johansson, "Sharing pattern submodels for prediction with missing values", AAAI 2023, DOI 10.1609/aaai.v37i8.26179** — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/26179); [arXiv](https://arxiv.org/abs/2206.11161v3).
  - Sparsity-inducing sharing yields consistent estimation.
  - Sharing can be optimal even when both missingness and outcome depend on unobserved variables.
- **Bertsimas, Delarue, Pauphilet, "Adaptive optimization for prediction with missing data", *Machine Learning* 114, article 124 (2025)** — [Springer](https://link.springer.com/article/10.1007/s10994-025-06757-6); [arXiv HTML](https://arxiv.org/html/2402.01543v2).
  - Under MCAR/MAR all methods perform comparably.
  - Under strongly NMAR (censoring) data, adaptive linear regression and joint impute-then-regress improve out-of-sample accuracy by 2-10%. On real data the gains are about 2%.
  - Mean imputation is "a surprisingly strong benchmark".
  - "Finitely adaptive" models overfit at small sample sizes. The affine-intercept variant performs about as well as the fully affine one at much lower cost.
  - A random forest with MIA did poorly under MCAR.
- **Perez-Lebel, Varoquaux, Le Morvan, Josse, Poline, "Benchmarking missing-values approaches for predictive models on health databases", GigaScience 2022** — [arXiv](https://arxiv.org/abs/2202.10580); [PubMed 35426912](https://www.pubmed.gov/35426912/).
  - Eight health datasets, including a population brain-imaging dataset.
  - Gradient-boosted trees with native missing-value support (missingness treated as part of the attribute) predicted better than imputation and were faster.
  - Adding missingness indicators mattered, which the authors read as a sign of MNAR data. Elaborate imputation helped somewhat but cost much more compute.

### Inferences
- **Theory to dataset, item by item** (all my inference):
  1. *Le Morvan 2021, Le Morvan & Varoquaux 2025.* Swapping graph feature propagation (FP) for a "better" imputer should change AUROC very little. The large effects seen so far (knowledge-first imputation plus monotone constraints) fit the finite-sample message of Le Morvan 2021: at n = 222 what matters is how simple and smooth the post-imputation regression function is, not reconstruction accuracy. This motivates jointly learned imputation parameters (rank 3) over new imputers (rank 14).
  2. *Josse 2024, Perez-Lebel 2022.* The current members are impute-then-regress *without* indicators: FP or knowledge-first values go into XGBoost, and EM conditionals go into the GP. For trees, the theory-backed default is native NaN handling (MIA-like). That deserves a paired ablation (rank 12). Bertsimas 2025 is a caution: MIA is not uniformly best (a random forest with MIA was poor under MCAR).
  3. *Van Ness 2023.* With 37 numeric features whose missingness is collinear with 20 sites, raw per-feature indicators are mostly redundant site proxies. Use block-level or selectively tested indicators (ranks 6 and 9), not 37 raw indicators.
  4. *Ayme 2023.* Here d is roughly 37-50 raw features (twice that with [FP(X), A·FP(X)]) against sqrt(222) ≈ 15, so d > sqrt(n) only mildly. MCAR clearly fails because missingness is site-structured, so "naive imputation is benign" is *not* guaranteed. The result does suggest that artificial MCAR masking during training acts as a ridge-like regularizer, which motivates rank 5.
  5. *Mercaldo & Blume, SPSM, Bertsimas.* Pattern-specific models are the MNAR-robust route but need data. At n = 222 with roughly 10-30 block patterns, pure pattern submodels are infeasible. SPSM (L1-sparse deviations), affine-intercept adaptive regression, or a PS/CCS hybrid are feasible (ranks 3, 4, 10).
  6. *NeuMiss.* A NeuMiss network at n = 222 is high-variance. The project's GP with expected kernels and its generative classifier already approximate what NeuMiss targets. Not recommended as a standalone candidate.
- **Main caveat:** the consistency theorems assume train and test share one missingness distribution. That holds under the fixed random split, but the mask then carries site information that carries label prevalence. A consistent learner with MIA or indicators *should* exploit this. Whether that is desirable is a question about the estimand, not about the method (see Q8).

### Gaps
- No verified theory covers cluster- or site-level structured missingness under random-split evaluation.
- Le Morvan et al., AISTATS 2020 (linear predictor with missing values) was not verified in this session.
- The exact SMIM test and threshold were not retrieved; the visible text says only "significance tests".
- The 2104.03158 preprint (now titled "Simple Imputation Rules for Prediction with Missing Data: Contrasting Theoretical Guarantees with Empirical Performance") was located — [arXiv](https://arxiv.org/abs/2104.03158v2) — but its venue and content were not checked.

---

## Q2. Pattern-aware predictors (pattern submodels with shared parameters, pattern mixtures, indicator x value interactions, MIA): exact recipes that work with 222 training rows

### Takeaway
At n = 222 the viable pattern-aware designs share most parameters and allow only a few sparse deviations:
- SPSM's θ + Δ_m with an L1 penalty on Δ.
- Bertsimas et al.'s affine intercept, equivalent to learned imputation constants.
- M-GAM's ℓ0-sparse indicator x shape interactions.
- A PS/CCS hybrid with minimum pattern sizes.

Patterns should be defined at block level, rare patterns merged, and indicators that only encode site dropped.

### Cited Findings
- **SPSM specification** — [arXiv PDF](https://arxiv.org/pdf/2206.11161):
  - Model: f_m(x) = (θ_¬m + Δ_¬m)ᵀ x_¬m. θ is a shared coefficient vector and Δ_¬m a pattern-specific correction, both restricted to observed coordinates. No imputation is used; Δ = 0 gives a single model on zero-imputed data. Intercepts are included in the implementation.
  - Objective: (1/n)Σ loss + (γ/n)‖θ‖ + Σ_m (λ_m/n_m)‖Δ_¬m‖₁. The penalty on θ is ℓ1 or ℓ2. Logistic loss is used for classification. The problem is convex and was solved with SciPy L-BFGS-B.
  - The pattern-submodel baseline (PSM) uses a complete-case model for patterns with fewer than 2d samples. Unseen test patterns are reduced to the closest training pattern by removing variables.
  - On ADNI (1,337 subjects, 37 features, 20 patterns), SPSM regression R² was 0.66, tied with ridge plus mean imputation. PSM reached 0.51 and XGBoost 0.41. SPSM used 37 shared plus 21 pattern-specific nonzero coefficients, against 430 for PSM. Classification performance was similar across methods.
- **Bertsimas et al. 2025, adaptive linear regression** — [arXiv HTML](https://arxiv.org/html/2402.01543v2):
  - Model: f(x, m) = Σ_j w_j(m)(1 − m_j)x_j. The function classes are static (zero-impute + linear), affine (w_j(m) = w_{0,j} + Σ_k W_jk m_k), polynomial, finitely adaptive (pattern partitions found greedily by a tree) and fully adaptive.
  - An affinely adaptive intercept is equivalent to imputing a learned constant μ_j = b_j/w_j and applying a linear model, i.e. joint impute-then-regress.
  - Fitting uses ElasticNet, with each indicator feature's penalty scaled to its missingness frequency.
  - Synthetic experiments used training sizes of 40-1,000.
- **Mercaldo & Blume** — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7868046):
  - CCS fits each pattern's model on all records that have that pattern's predictors.
  - A hybrid uses CCS for patterns with few subjects and PS otherwise.
  - The PS models are the "kernels" of the pattern-mixture model.
- **M-GAM: McTavish, Donnelly, Seltzer, Rudin, "Interpretable Generalized Additive Models for Datasets with Missing Values", NeurIPS 2024** — [NeurIPS poster](https://neurips.cc/virtual/2024/poster/93372); [arXiv HTML](https://arxiv.org/html/2412.02646v3).
  - Shape functions are sums of weights on threshold indicators [x_j ≤ t_jk].
  - Missingness terms β^miss_{j,m} are added, plus interaction terms α_{j,j',k,m} on [mcat(x_j) = m and x_j' ≤ t_j'k], so feature j's missingness can change feature j''s shape.
  - Comparisons against NA are coded 0. The model uses exponential loss with an ℓ0 penalty and the optimization framework of Liu et al. (2022).
  - Accuracy was similar or better than impute-then-predict, with better sparsity. It was faster than multiple-imputation pipelines. Datasets: FICO, Breast Cancer, MIMIC-III, Pharyngitis.
- **Multi-cohort evidence: Neumair et al., "Accommodating heterogeneous missing data patterns for prostate cancer risk prediction"** — [arXiv PDF](https://arxiv.org/pdf/2109.10141); venue [unverified].
  - 10 training cohorts and one held-out external European cohort (n = 5,540).
  - "Available cases" (per-pattern models fit on all complete cases for that pattern; 1,024 pattern-specific models) had the best calibration-in-the-large (−2.9%, AUC 75.7%). MICE imputation was worst (−13.3%). Missing-category (+3.5%) and missing-indicator (+4.2%) methods over-predicted. AUCs were similar (75.4-77.4%).
  - Missingness was confounded with cohort. The authors warned against missing-category methods when pooling cohorts.
- **Josse et al. 2024** recommend MIA for trees ([arXiv](https://arxiv.org/abs/1902.06931v2)). Perez-Lebel et al. 2022 found native GBDT missing handling best on health databases ([arXiv](https://arxiv.org/abs/2202.10580)).

### Inferences
- **Practical rules for n = 222** (my synthesis):
  1. Define patterns on blocks, not on 49 raw features, so the pattern count stays manageable.
  2. Merge pattern groups with fewer than ~15 training subjects into their nearest group by Hamming distance. This is label-free.
  3. Share all slopes by default and allow sparse deviations only (SPSM λ/n_g scaling).
  4. Prefer an adaptive *intercept* (learned imputation offsets) to adaptive slopes. Bertsimas et al. found the affine intercept about as good as fully affine models.
  5. Never fit fully adaptive pattern models.
  6. For trees, compare native NaN handling (MIA-like) against FP-imputed inputs before adding anything else.
- **An indicator x value interaction is exactly an affine-in-mask slope** (w_j(m) = w_0j + W_jk m_k). M-GAM makes it nonparametric and sparse; SPSM makes it pattern-level and sparse. Both answer "does the IQ effect differ when subtests or other blocks are missing?" That question is scientifically relevant because test type (WASI, WISC-IV, DAS-II, ...) and site recruitment co-vary with which blocks are present.
- **Neumair et al. is the closest real-world analogue** to ABIDE's site-confounded missingness: multiple cohorts with protocol-driven missing predictors. Its conclusion — available-case submodels calibrate best, while indicators absorb cohort effects — directly supports ranks 9 and 10 and the framing in Q8.

### Gaps
- No SPSM software package was found on PyPI, and the authors' code release was not verified.
- The M-GAM authors' code release was not verified (see the package note in Q7, rank 6).
- No pattern-aware method has been evaluated on ABIDE phenotypes in the sources found. All expected effects below are inferences.

---

## Q3. Robustness to unknown (possibly MNAR) mechanisms and to train-to-deployment missingness shift

### Takeaway
Recent theory says:
- Under *ignorable* missingness shifts (missingness depends only on observed covariates in both environments), the Bayes predictor is unchanged.
- Under non-ignorable shifts, no method is guaranteed. With indicators observed, missingness shift reduces to covariate shift.

Practical tools are:
- training-time masking (MIRRAMS-style),
- missingness-avoiding models (ICML 2025),
- per-domain imputation plus reweighting (MNAR-DA, 2025),
- set-valued "certain" or credal predictions.

I found no 2019-2026 credal-classifier paper specific to missing features, and no individual-level partial-identification method for classification with MNAR covariates. Both have to be built from older foundations (NCC2/CIR, "certain predictions").

### Cited Findings
- **Rockenschaub, Xian, Zamanian, Piperno, Ciora, Pachl, Ahmidi, "Robust prediction under missingness shifts", arXiv 2406.16484 (June 2024; no peer-reviewed venue listed)** — [arXiv HTML](https://arxiv.org/html/2406.16484v1).
  - Missingness is "ignorable" if its probability depends only on observed covariates in both source and target. Under ignorable shifts the Bayes predictor is unchanged, so consistent estimators are robust in the limit (Theorem 1).
  - Under non-ignorable shifts robustness is not guaranteed. Y-dependent missingness is non-ignorable in the target whenever it differs from the source.
  - Proposes NeuMISE, a NeuMiss modification. Different estimators were robust to different kinds of shift.
- **Zhou, Balakrishnan, Lipton, "Domain Adaptation under Missingness Shift", AISTATS 2023, PMLR 206:9577-9606** — [PMLR](https://proceedings.mlr.press/v206/zhou23b.html).
  - With missingness indicators available, domain adaptation under missingness shift (DAMS) reduces to covariate shift. Without indicators, covariate shift is violated.
  - The optimal linear source predictor can do arbitrarily worse on the target than predicting the mean.
  - The optimal target predictor is identifiable even when missingness rates are not, and a simple analytic adjustment gives consistent linear target parameters.
- **Stokes, Do, Blecker, Chunara, Adhikari, "Domain Adaptation under MNAR Missingness", arXiv 2504.00322 (April 2025, preprint)** — [arXiv HTML](https://arxiv.org/html/2504.00322v1).
  - Setting: MNAR covariates in both domains with different mechanisms; no target outcomes needed.
  - Excess error from the missingness shift is bounded by imputation error weighted by missingness probability.
  - Procedure: impute separately in each domain with an MNAR-capable imputer, fit the outcome model on the source, and reweight with a domain-classifier density ratio when covariates also shift. Applied to eICU hospitals.
- **Lee, Kang, Kim, "MIRRAMS: Learning Robust Tabular Models under Unseen Missingness Shifts", arXiv 2507.08280 (v2 Aug 2025)** — [arXiv HTML](https://arxiv.org/html/2507.08280v2).
  - Each variable is masked independently with Bernoulli ratio r during training. The ratio should be neither too small nor too large.
  - Mutual-information "robustness conditions" are approximated by three terms: cross-entropy on unmasked data, cross-entropy on masked data, and a FixMatch-like consistency term.
  - Architecture: a SAINT-like transformer. Reported to outperform baselines under MCAR, MAR and MNAR.
- **Stempfle, Matsson, Mwai, Johansson, "Prediction models that learn to avoid missing values", ICML 2025 (PMLR v267)** — [PMLR](https://proceedings.mlr.press/v267/stempfle25a.html); [arXiv HTML](https://arxiv.org/html/2505.03393v1).
  - Objective: loss + α·E[ρ(h, X)], where ρ = 1 if computing h(x) needs a feature missing in x.
  - MA-LASSO uses per-feature L1 weight λ_j = λ + α·m̄_j and is solved by feature rescaling. MA-DT, MA-RF and MA-GBT use a regularized splitting criterion.
  - α is chosen as the lowest-reliance setting within 95% of the maximum AUROC (3-fold CV).
  - AUROC confidence intervals overlapped with unregularized models in nearly all cases, while reliance fell by large margins. On ADNI, decision-tree reliance dropped from 11.7% to 0.1% while AUROC went from 72.7 to 74.1. MA-GBT was slightly less accurate than XGBoost.
  - Code: [Healthy-AI/malearn](https://github.com/Healthy-AI/malearn).
- **Credal classification foundations (pre-2019):**
  - Corani & Zaffalon, "Learning Reliable Classifiers From Small or Incomplete Data Sets: The Naive Credal Classifier 2", JMLR 9 (2008) — [JMLR](https://jmlr.org/papers/v9/corani08a.html).
  - A conservative-inference-rule paper surfaced as [arXiv 1401.3471](https://web3.arxiv.org/pdf/1401.3471); title, authors and venue [unverified].
  - "Updating beliefs with incomplete observations" — [arXiv cs/0305044](https://arxiv.org/pdf/cs/0305044); authors and venue [unverified].
- **Certain predictions:** Karlaš et al., "Nearest Neighbor Classifiers over Incomplete Information: From Certain Answers to Certain Predictions", PVLDB 14 (2020), p. 255 — [PVLDB PDF](https://vldb.org/pvldb/vol14/p255-karlas.pdf); [arXiv](https://arxiv.org/abs/2005.05117v2). Technical details [unverified]; only the title and venue were checked.
- **Partial identification (2026):** Chen, Simchi-Levi, Xiong, "AI-Generated Measurements for Identification and Inference with Missing Data: A Weak Shadow Variable Approach", arXiv 2602.16061 — [arXiv](https://arxiv.org/abs/2602.16061).
  - Sharp bounds for *population quantities* under MNAR outcomes, via linear programs, using LLM-derived "weak shadow variables".
  - Not individual-level prediction and not missing covariates, so not directly applicable.
- **Deployment guidance:** Sisk, Sperrin, Peek, van Smeden, Martin, "Imputation and Missing Indicators for handling missing data in the development and implementation of clinical prediction models: a simulation study" — [arXiv](https://arxiv.org/pdf/2206.12295); [PMC10515473](https://pmc.ncbi.nlm.nih.gov/articles/PMC10515473). The journal is *Statistical Methods in Medical Research* 2023, inferred from the SAGE DOI fragment 09622802231165001 in the [PMC table URL](https://pmc.ncbi.nlm.nih.gov/articles/PMC10515473/table/table2-09622802231165001).
  - Indicators gave marginal gains under MAR and MNAR-X. They harmed under MNAR-Y when missingness is not allowed at deployment.
  - Indicators assume the mechanism stays stable across the pipeline.
  - When missingness is allowed at deployment, the outcome should be omitted from the imputation model at all stages.
  - The study did *not* test mechanisms that change between development and deployment.

### Inferences
- **ABIDE's dominant missingness is protocol-driven.** Sites do not collect WISC, BMI, handedness score or some IQ subtests, which makes it plausibly *ignorable given site*. Under the Rockenschaub et al. definition, a predictor conditioning on observed covariates (including site-pattern information) is then robust to shifts in *which sites contribute*.
  - The non-ignorable part is incidental, subject-level missingness: incomplete testing, unusable scans. That is where MNAR sensitivity analysis belongs.
  - This suggests treating by-design and incidental missingness differently (ranks 3, 5 and 9).
- **Training-time masking is the cheapest robustness tool on CPU.** MIRRAMS uses i.i.d. Bernoulli masks with a transformer. For this dataset, "transplanting" other sites' by-design block masks is better matched to structured missingness (rank 5).
- **Partial identification at the subject level can be built cheaply** because model (a) is monotone: exact worst-case logits over a box of completions take two model evaluations (rank 1). This is a novel use of the existing LLM-elicited monotone constraints, not taken from any cited paper.
- **Missingness-avoiding learning** is the most direct published method for "do not rely on site-specific features". Its reported accuracy-neutrality (overlapping CIs) makes it low-risk (rank 7).
- **Under the fixed random-split protocol there is no train-to-test missingness shift.** Shift-robust methods will at best be accuracy-neutral there. Their value shows in the project's existing missingness-shift stress test and in any leave-site-out (LOSO) analysis.

### Gaps
- No 2019-2026 paper was found on credal or imprecise classifiers specifically for *missing features*. The search surfaced general credal-classifier work that I did not check: [PMLR v290 "Credal discrete classifier"](https://proceedings.mlr.press/v290/chen25a.html), [PMLR v215 willot23a](https://proceedings.mlr.press/v215/willot23a/willot23a.pdf), [arXiv 2512.05526](https://arxiv.org/html/2512.05526v1).
- No individual-level partial-identification classifier for MNAR *covariates* (2024-2026) was found.
- Zhou et al.'s exact analytic adjustment and whether it needs target labels were not retrieved.
- The MIRRAMS code link and quantitative results were not retrieved.
- Rockenschaub et al.'s statement that "ignoring missingness was most beneficial when missingness was highly informative" (as relayed by the fetch tool) is ambiguous out of context. Check the paper before citing it.

---

## Q4. Uncertainty quantification with missing covariates: conformal prediction, pattern-conditional coverage, and how to report it

### Takeaway
Marginal conformal coverage does not imply coverage within each missingness pattern. Mask-conditional validity (MCV) is provably hard for rare patterns without structural assumptions.
- CP-MDA-Nested* (Zaffran et al., 2024) gives 1−2α MCV under MCAR and Y ⊥ M | X, and applies to classification.
- A Dec-2025 weighted-conformal method claims MCV under general mechanisms, but only for regression.

For ABIDE: Mondrian calibration over a few merged pattern groups, plus class-conditional calibration, plus "selective accuracy on singleton sets", is the feasible and honest report.

### Cited Findings
- **Zaffran et al., "Conformal Prediction with Missing Values", ICML 2023 (PMLR v202)** — [PMLR](https://proceedings.mlr.press/v202/zaffran23a.html); [ICML poster](https://icml.cc/virtual/2023/poster/23530).
  - Introduces missing-data augmentation (CP-MDA-Exact / CP-MDA-Nested) and mask-conditional validity, as described in the follow-ups below.
  - Per Fan et al. (2025), CP-MDA-Exact can fail with small samples, CP-MDA-Nested is overly conservative, and CP-MDA's guarantees are limited to MCAR — [arXiv 2512.14221](https://arxiv.org/pdf/2512.14221v1).
- **Zaffran, Josse, Romano, Dieuleveut, "Predictive Uncertainty Quantification with Missing Covariates", arXiv 2405.15641 (2024; venue [unverified])** — [arXiv HTML](https://arxiv.org/html/2405.15641v1).
  - A method that is MCV over all distributions often outputs uninformative sets, especially for masks rarely seen in training. The same trade-off holds under MCAR, MAR or Y ⊥ M | X alone, so structural assumptions are needed.
  - More missing values imply more predictive uncertainty under MCAR and Y ⊥ M | X. The mask should be given to the model.
  - CP-MDA-Nested* is marginally valid at 1−2α for exchangeable data and MCV at 1−2α under MCAR and Y ⊥ M | X. It applies to classification and is more flexible for small samples per pattern.
  - Marginal coverage does not imply per-pattern coverage.
- **Fan, Park, Vo, Brunel, "Weighted Conformal Prediction Provides Adaptive and Valid Mask-Conditional Coverage for General Missing Data Mechanisms", arXiv 2512.14221** — [arXiv PDF](https://arxiv.org/pdf/2512.14221v1).
  - "Preimpute-mask-then-correct": the calibration set is imputed with a distributional imputer, masked to the test pattern, then corrected by weighted CP or ARC (accept/reject) CP.
  - Likelihood ratios come from a classifier that tells masked-imputed points from real ones.
  - The authors claim MCV under MCAR, MAR and MNAR, given absolute continuity and a good likelihood-ratio estimate. Experiments use regression with conformalized quantile regression (CQR).
- **Packages (PyPI JSON API, checked 2026-12-04):**
  - crepes v0.9.1 (2026-06-12), "Conformal classifiers, regressors, and predictive systems" — [PyPI JSON](https://pypi.org/pypi/crepes/json).
  - MAPIE v1.6.0 (2026-10-19), with an optional "conditional" extra (cvxpy, torch) — [PyPI JSON](https://pypi.org/pypi/mapie/json).
  - Mondrian/bin-conditional calibration support in either package [unverified from docs].

### Inferences
- **Reporting recipe** (my proposal; details in Q7, rank 2):
  - Report marginal coverage together with coverage per pattern group, per site, and per class (ASD/TC).
  - Report mean set size, the singleton-set rate, and accuracy on singleton sets.
  - Merge pattern groups until each has n_g ≥ ⌈1/α⌉ − 1 calibration points (≥ 9 at α = 0.1; ≥ 19 at α = 0.05). This is the minimum for a non-trivial split-conformal quantile.
  - Class-conditional (Mondrian-by-class) calibration matters here: the error analysis shows asymmetric, stereotype-driven errors (high-IQ ASD missed), and marginal calibration hides that.
- **Exchangeability caveat:** using the validation set as calibration set *after* early stopping on it breaks exchangeability slightly. Cross-conformal on train (out-of-fold scores) avoids this at K-fold refit cost.
- **CP-MDA guarantees assume MCAR.** ABIDE's site-structured missingness violates this, so present CP-MDA coverage as empirical only. The Fan et al. weighted approach would need adaptation from regression to classification (score = 1 − p̂_y) and a likelihood-ratio classifier trained on fewer than 222 points, which is likely unstable.

### Gaps
- No conformal paper verified in this session targets *binary classification* with *site-structured* missingness.
- Venues of Zaffran et al. 2024 and Fan et al. 2025 were not verified.
- The crepes and MAPIE Mondrian APIs were not verified.

---

## Q5. Modern imputers stacked on top of graph FP (HyperImpute, ReMasker, diffusion, OT, Gaussian copula): CPU feasibility, and does imputer choice matter for prediction?

### Takeaway
Theory and benchmarks both predict small returns from better imputation once the learner is expressive or indicators are used. All listed imputers run on CPU at 1,112 x 49, but they add dependencies and time with little expected gain. At most one inexpensive negative-control swap is justified (gcimpute or HyperImpute).

### Cited Findings
- Diminishing returns of imputation accuracy for prediction, especially with expressive models and indicators — [Le Morvan & Varoquaux, ICLR 2025](https://arxiv.org/abs/2407.19804v2).
- Elaborate imputation gave some gain over simple imputation in health databases, but at much higher compute; native GBDT handling was best and fastest — [Perez-Lebel et al. 2022](https://arxiv.org/abs/2202.10580).
- Almost all imputations followed by a powerful learner are Bayes-optimal asymptotically — [Le Morvan et al., NeurIPS 2021](https://arxiv.org/abs/2106.00311).
- **HyperImpute:** Jarrett et al., "HyperImpute: Generalized Iterative Imputation with Automatic Model Selection", ICML 2022 (PMLR v162) — [PMLR](https://proceedings.mlr.press/v162/jarrett22a.html). PyPI hyperimpute v0.1.17 (last upload 2023-02-28) depends on torch, catboost, optuna, lightgbm, xgboost, geomloss, miracle-imputation, redis and others — [PyPI JSON](https://pypi.org/pypi/hyperimpute/json).
- **ReMasker:** Du et al., "ReMasker: Imputing Tabular Data with Masked Autoencoding", ICLR 2024 — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/258d234a229d1612a565f9d9a63e3e80-Abstract-Conference.html). No PyPI package named "remasker" exists (HTTP 404) — [PyPI JSON](https://pypi.org/pypi/remasker/json).
- **OT imputation:** Muzellec et al., "Missing Data Imputation using Optimal Transport", ICML 2020 (PMLR v119) — [PMLR](https://proceedings.mlr.press/v119/muzellec20a.html).
- **gcimpute:** Zhao & Udell, "gcimpute: A Package for Missing Data Imputation", *Journal of Statistical Software* vol. 108, issue 4 — [JSS](https://www.jstatsoft.org/article/view/v108i04); publication year [unverified]. PyPI gcimpute v0.0.4 (2022) — [PyPI](https://pypi.org/project/gcimpute/).
- **Other packages (PyPI JSON API, 2026-12-04):**
  - miceforest v6.0.5 (LightGBM-based MICE) — [PyPI JSON](https://pypi.org/pypi/miceforest/json).
  - MIDASpy v1.4.2 requires Python < 3.11 — [PyPI JSON](https://pypi.org/pypi/MIDASpy/json).
  - No PyPI package named "diffputer" or "neumiss" — [PyPI JSON](https://pypi.org/pypi/diffputer/json).
  - tabpfn v10.3.0 depends on huggingface-hub (weights are served via HuggingFace, which is blocked in the user's environment) — [PyPI JSON](https://pypi.org/pypi/tabpfn/json).
  - torch v2.15.0 is on PyPI and needs Python >= 3.11; current jax v0.12.1 and xgboost v3.4.1 need Python >= 3.12 — [PyPI JSON](https://pypi.org/pypi/torch/json).

### Inferences
- **Feasibility** (my assessment):
  - gcimpute: pure Python/numpy, light, handles ordinal variables. The project already tried copula transforms and EM (neutral), so the expected gain is about zero.
  - HyperImpute: CPU-feasible in minutes, but heavy dependencies (torch from PyPI is a large download).
  - ReMasker and OT imputation: GitHub/PyTorch only; feasible on CPU at this size, but small-n transformers and Sinkhorn imputers are noisy.
  - Diffusion imputers: not worth it at n = 1,112.
  - MIDASpy: may not install on Python >= 3.12.
- **Theory-consistent use:** treat one imputer swap as a *negative control* that tests the diminishing-returns prediction on this dataset (rank 14). Stop if the paired ΔAUROC is within one paired SD.
- **The important imputation question is transductive vs inductive FP, not imputer quality** (rank 12). FP builds the kNN graph from all subjects' features, so any gain may come from unlabeled test-set information rather than imputation accuracy.

### Gaps
- No benchmark verified in this session evaluates these imputers at n ≈ 200-1,000 with site-structured missingness.
- GitHub could not be reached from my sandbox (HTTP 403), so the ReMasker, OT-imputation and NeuMiss repositories were not checked.
- Whether the PyPI package "tabimpute" (v0.0.4, "A Pre-trained Transformer for Missing Data Imputation" — [PyPI JSON](https://pypi.org/pypi/tabimpute/json)) needs HF-hosted weights is [unverified].

---

## Q6. Informative / structured missingness: how to exploit missingness as signal without simply re-learning site identity

### Takeaway
"Structured missingness" (Mitra et al., NMI 2023) is the right frame: missingness here has explicit structure, chiefly site protocol. Real-world multi-cohort evidence shows that missing indicators absorb cohort effects. Missingness can still be used as a signal if:
- by-design and incidental missingness are separated,
- incidental indicators are residualized against site and kept only if a *within-site* test supports them, and
- leakage from diagnosis-dependent protocols is audited.

### Cited Findings
- **Mitra et al., "Learning from data with structured missingness", *Nature Machine Intelligence* 5, 13-23 (2023), doi 10.1038/s42256-022-00596-z** — [Open University record](https://oro.open.ac.uk/87200); [Nature PDF](https://www.nature.com/articles/s42256-022-00596-z.pdf).
  - In larger, heterogeneous data, missing values "exhibit an association or structure", which raises challenges "that have not yet been systematically addressed".
  - The paper proposes "grand challenges".
- **Neumair et al.** — [arXiv](https://arxiv.org/pdf/2109.10141):
  - Missingness was confounded with cohort. The prostate-volume indicator coefficient was near zero, which the authors attributed to a cohort effect.
  - Missing-indicator and missing-category methods over-predicted in external validation.
- MIM helps with informative missingness but overfits with many uninformative indicators; SMIM selects indicators by significance tests — [Van Ness et al.](https://ar5iv.labs.arxiv.org/html/2211.09259).
- Indicators assume a stable missingness mechanism across the pipeline — [Sisk et al.](https://arxiv.org/pdf/2206.12295).
- With indicators, missingness shift reduces to covariate shift — [Zhou et al., AISTATS 2023](https://proceedings.mlr.press/v206/zhou23b.html).
- Indicators helped prediction on real health data, consistent with MNAR — [Perez-Lebel et al.](https://arxiv.org/abs/2202.10580). They help even under MCAR — [Le Morvan & Varoquaux](https://arxiv.org/abs/2407.19804v2).

### Inferences
- **Decomposing the mask** (my proposal). For feature j at site s, let r_js be the observed rate. Then:
  - *By-design* (r_js < 0.1): the indicator is a deterministic function of site. It adds nothing beyond site and acts as a site fingerprint, so drop it or replace it with site-pattern intercepts under strong shrinkage.
  - *Incidental* (r_js ≥ 0.5, x_ij missing): within-site variation that *can* carry patient-level information, e.g. incomplete IQ testing or unusable functional scans in more impaired or more motion-prone subjects.
  - Use the residualized indicator m̃_ij = 1[missing] − (1 − r_{j,s(i)}). It averages zero within each site, so it cannot encode site identity.
- **Test within site, not pooled.** A pooled association between m_j and y is confounded by site prevalence. Use y ~ site + m_j (likelihood-ratio test) or Cochran-Mantel-Haenszel across sites where j is collected.
- **Leakage audit.** If a site gave a test to only one diagnostic group, the within-site indicator is a protocol artifact, not a patient signal. Report it and exclude it from the "clean" model.
- **Missingness-only floor.** Fit a model on site + block-pattern indicators only. Its AUROC is the ceiling of what "re-learning site" can deliver under the random split. Report it next to every model.
- **Overlap with prior work in this project:** the generative classifier with an MNAR term p(m|y, site) already models within-site, label-dependent missingness. If that term was neutral, expect the discriminative version (rank 9) to be neutral too.

### Gaps
- No source verified in this session reports ABIDE-specific within-site missingness-label associations. This must be measured.
- The Mitra et al. grand challenges were not retrieved in detail.

---

## Q7. Ranked candidate methods (objective deliverable)

### Takeaway
14 candidates, ranked by novelty x plausibility (N x P). Scores are my judgement:
- N = how different from what this project has already tried, and how recent or uncommon in the literature.
- P = probability the method delivers a measurable, valid result for its stated purpose at n = 222. For predictive methods that purpose is accuracy/AUROC; for robustness and UQ methods it is an informative, valid robustness or coverage result.

The top two are reporting and robustness layers that sit on top of the current ensemble. Ranks 3-7 are the most plausible new *predictive* members. Ranks 9 and 12 are cheap audits and should be run first.

| Rank | Candidate | N | P | NxP | Type | Effect on protocol acc/AUROC |
|---|---|---|---|---|---|---|
| 1 | Monotone-certified MNAR bounds, "certain predictions", tipping-point curves | 5 | 4 | 20 | robustness / selective prediction | none on point metrics; adds certain-subset metrics |
| 2 | Pattern- and class-conditional conformal classification (Mondrian + CP-MDA-Nested*) | 3 | 5 | 15 | UQ / reporting | none on point metrics; adds coverage and selective accuracy |
| 3 | Joint impute-then-regress: learned MNAR offsets in the GP's missing-entry distributions (+ affine-intercept logistic) | 4 | 3 | 12 | predictive | small + or neutral |
| 4 | SPSM / hierarchical pattern-group slopes (logistic) | 4 | 3 | 12 | predictive + interpretable | small + or neutral |
| 5 | Pattern-transplant mask augmentation (+ consistency) | 4 | 3 | 12 | robustness (+ regularization) | neutral to small +; better stress test |
| 6 | M-GAM sparse GAM with missingness x shape interactions | 4 | 3 | 12 | predictive + interpretable | neutral to small + (as ensemble member) |
| 7 | Missingness-avoiding (MA) learning | 4 | 3 | 12 | robustness | neutral or slight −; less site reliance |
| 8 | Naive credal classifier 2 + conservative inference rule | 5 | 2 | 10 | robustness / reporting | not an AUROC tool |
| 9 | Incidental-missingness indicators (design/incidental typing + within-site SMIM + leakage audit) | 3 | 3 | 9 | predictive + audit | small + or neutral |
| 10 | Available-case / hybrid PS-CCS block-pattern submodels | 3 | 3 | 9 | predictive / calibration | neutral AUROC; better calibration |
| 11 | Pattern-gated sparse stacking of existing members | 3 | 3 | 9 | predictive | small + or neutral |
| 12 | Theory-mandated ablation grid (MIA vs FP vs indicators; inductive vs transductive FP) | 2 | 4 | 8 | diagnostic | clarifies where gains come from |
| 13 | DAMS / MNAR-DA reweighting for leave-site-out evaluation | 4 | 2 | 8 | robustness under site shift | none under the fixed protocol |
| 14 | Modern-imputer swap (gcimpute / HyperImpute) as negative control | 2 | 1 | 2 | diagnostic | ≈ 0 expected |

### Cited Findings
All citations appear inside each card below, with verification status. Common facts are in Q1-Q6.

### Inferences

**Shared preliminaries.** These are label-free unless stated, and used by several cards.
- **P1, blocks and pattern groups:** a block counts as observed if at least half of its entries are observed. g(i) is the bit string over {IQ, HAND, WISC, BMI, ANATQC, FUNCQC, RATER}. Groups with fewer than 15 training subjects are merged into their nearest group by Hamming distance. Pattern groups and masks can be computed on all 1,112 subjects (transductive, but label-free) or on train only (strict).
- **P2, missingness typing:** r_js = observed rate of feature j at site s. By-design if r_js < 0.1; incidental if r_js ≥ 0.5 and x_ij is missing; ambiguous otherwise (treat as incidental and flag).
- **P3, EM-Gaussian conditionals:** μ_{i,mis|obs} and Σ_{i,mis|obs}, already computed for model (b).
- **P4, evaluation:** 20 paired seeds; report mean ± std of acc and AUROC; paired Wilcoxon on Δ against the current best; Holm correction across the candidates actually tried. The test set is never used for selection.

---

#### Rank 1. Monotone-certified MNAR bounds and "certain predictions"

1. **Name:** Subject-level partial identification over missing-value completions: monotone-certified worst-case logit bounds, certain-prediction rate, and δ-tipping-point curves.
2. **Citations:**
   - Concept of predictions certain under all completions: Karlaš et al., PVLDB 14 (2020) — [PDF](https://vldb.org/pvldb/vol14/p255-karlas.pdf); [arXiv](https://arxiv.org/abs/2005.05117v2). Details beyond title and venue [unverified].
   - Conservative classification under incompleteness: Corani & Zaffalon, JMLR 2008 — [JMLR](https://jmlr.org/papers/v9/corani08a.html).
   - More missingness implies more predictive uncertainty: Zaffran et al. 2024 — [arXiv](https://arxiv.org/html/2405.15641v1).
   - The monotone-corner argument and the δ-sensitivity box are standard reasoning and MNAR sensitivity-analysis practice [background knowledge; no single source verified].
3. **Core idea:** treat each missing entry as unknown within a plausible box and compute the range of the trained model's logit over all completions.
   - Model (a) is coordinate-wise monotone in its constrained features, so the min and max over a box sit at two opposite corners: exact, with two evaluations.
   - The additive GP's posterior mean splits into per-block, low-dimensional optimizations.
   - A prediction is "certain" when the whole interval falls on one side of the threshold. Growing the box (k conditional SDs) gives each subject a tipping point.
4. **Why it fits:** missingness is heavy and possibly MNAR, so no point estimate is identifiable without assumptions. The LLM-elicited monotone constraints already exist and make exact bounds nearly free. It also tests whether the persistent errors (high-IQ ASD, low-IQ TC) hinge on *imputed* values rather than observed ones.
5. **Recipe:**
   - **Boxes (label-free).** For subject i and missing raw feature j:
     B_ij(k) = [max(q01_j, μ_ij − kσ_ij), min(q99_j, μ_ij + kσ_ij)], with k ∈ {0, 0.5, 1, 2, 3, ∞}.
     μ, σ are the EM conditional mean and SD. q01/q99 are robust global quantiles. k = ∞ gives a Manski-style range.
     Optionally scale k separately for incidental entries and keep by-design entries at k = 0 (P2).
   - **Knowledge constraint.** If FIQ is observed and VIQ/PIQ are missing, require |FIQ − (0.54·VIQ + 0.56·PIQ − 9.7)| ≤ 2·RMSE_identity, with RMSE fitted on complete training cases. Implement it by sampling 256 points in box ∩ slab and adding them to the corner evaluations; label the result an inner approximation.
   - **Model (a) bounds.** Split the missing features into J⁺ (increasing constraint), J⁻ (decreasing) and J⁰ (unconstrained).
     - x_lo: J⁺ at lower ends, J⁻ at upper ends. x_hi: the reverse.
     - For J⁰, draw S = 64 Latin-hypercube points in their box and combine each with x_lo and x_hi.
     - ℓ_i = min_s f(x_lo^(s)); u_i = max_s f(x_hi^(s)).
     - Recompute knowledge-first derived features (e.g. FIQ from VIQ/PIQ) inside f. Composition with positive-coefficient identities keeps monotonicity, so the corner rule stays exact for J⁺ and J⁻.
     - Keep subject i's graph features A·FP(X) fixed, since they depend on neighbors.
   - **Model (b) bounds.** The latent mean is μ*(x) = Σ_b μ*_b(x_b).
     - For each block with missing coordinates, minimize and maximize μ*_b over those coordinates in the box, with observed coordinates fixed.
     - With ≤ 3 missing coordinates, use an exhaustive grid (11 points per coordinate). Otherwise use 32 random starts plus L-BFGS-B on the box.
     - Sum the per-block extremes; this is exact thanks to additivity.
     - The probit class decision depends only on sign(μ*), so μ* bounds are enough to certify the class.
   - **Ensemble.** The logit-average bound [½(ℓ_a + ℓ_b), ½(u_a + u_b)] is a valid outer bound.
   - **Outputs per k:**
     - certainty rate;
     - accuracy and AUROC (midpoint score) on the certain vs the uncertain subset;
     - each subject's tipping point k*_i, the smallest k at which the interval crosses the threshold;
     - the distribution of k* by pattern group, site, class and error type.
   - **Labels:** none beyond the already-trained models. The threshold is 0.5, or the one chosen earlier on validation. The test set is used only for reporting.
6. **Expected effect and failure modes:**
   - No change to point AUROC.
   - Accuracy on the certain subset should exceed overall accuracy. The fraction certain at k = 1 quantifies MNAR fragility.
   - Manski boxes (k = ∞) will likely make most predictions uncertain. That is uninformative but honest, and itself a finding.
   - Bounds over unconstrained features come from sampling, so they are inner approximations that can overstate certainty. Report them separately.
   - Engineered non-monotone features (e.g. |FIQ − 100|) are unconstrained and need the sampling path.
7. **Novelty 5 / Plausibility 4.**
8. Sits on top of (a), (b) and the ensemble.
9. **Packages:** none needed (numpy, xgboost, JAX). About 150-250 lines.

---

#### Rank 2. Pattern- and class-conditional conformal classification with missing values

1. **Name:** Mondrian (pattern-group and class) split-conformal sets, with a CP-MDA-Nested*-style variant and selective accuracy.
2. **Citations:**
   - Zaffran et al., ICML 2023 — [PMLR](https://proceedings.mlr.press/v202/zaffran23a.html).
   - Zaffran, Josse, Romano, Dieuleveut, arXiv 2405.15641 (2024) — [arXiv](https://arxiv.org/html/2405.15641v1).
   - Fan, Park, Vo, Brunel, arXiv 2512.14221 (2025) — [arXiv](https://arxiv.org/pdf/2512.14221v1).
   - crepes and MAPIE on PyPI — [crepes](https://pypi.org/pypi/crepes/json); [MAPIE](https://pypi.org/pypi/mapie/json).
3. **Core idea:** wrap the current ensemble so it outputs {ASD}, {TC} or {ASD, TC} with 1−α coverage. Calibrate per merged pattern group and per class, and report where coverage fails. Use singleton sets as a selective-prediction rule.
4. **Why it fits:** pattern groups differ greatly in information (WISC-rich vs IQ-poor). Errors are asymmetric by class. Marginal coverage would hide both. MCV hardness results make small-group behavior an expected, reportable phenomenon rather than a bug.
5. **Recipe:**
   - **Score:** s(x, y) = 1 − p̂(y|x), with p̂ = σ(ensemble logit). In the binary case APS is equivalent up to randomization.
   - **Calibration data**, two options:
     - (A, clean) 10-fold cross-conformal on train: refit members on 9/10 of train with the same validation-based early stopping, and score the held-out fold, giving 222 out-of-fold scores.
     - (B, cheap) validation-set scores, with the exchangeability caveat.
   - **Mondrian by pattern group g:** q̂_g = the ⌈(n_g + 1)(1 − α)⌉-th smallest calibration score in g. Merge groups until n_g ≥ ⌈1/α⌉ − 1.
   - **Mondrian by class:** compute a separate threshold per y.
   - **Mondrian by group x class:** only if every cell has at least 9 points at α = 0.1.
   - **CP-MDA-Nested*-style variant:** for a test mask m, additionally mask each calibration point with m. Re-run the label-free imputation (FP or EM conditional) for the newly masked entries, re-score with the fixed model, and apply the Zaffran et al. quantile rule (1−2α guarantee only under MCAR and Y ⊥ M | X). Cost: one re-imputation per distinct test group.
   - **Report:**
     - marginal coverage;
     - coverage per group, per site and per class;
     - mean set size and singleton rate;
     - accuracy on singletons ("selective accuracy");
     - descriptive coverage for post-hoc subgroups (high-IQ ASD, low-IQ TC).
   - **Labels:** calibration labels come from train (A) or validation (B). The test set is used for reporting only.
6. **Expected effect and failure modes:**
   - Marginal coverage near nominal. Under-coverage for high-IQ ASD unless class-conditional calibration is used.
   - Selective accuracy above overall accuracy.
   - Small groups give trivial two-label sets, as predicted by MCV hardness.
   - MCAR fails, so CP-MDA guarantees are void and coverage is empirical only.
7. **Novelty 3 / Plausibility 5.**
8. Sits on top.
9. **Packages:** crepes v0.9.1, MAPIE v1.6.0 (Mondrian APIs [unverified]), or about 60 lines of numpy.

---

#### Rank 3. Joint impute-then-regress: learned MNAR offsets inside the GP's missing-entry distributions (+ affine-intercept logistic)

1. **Name:** δ-shifted expected-kernel GP (pattern-mixture offsets learned by marginal likelihood), with a linear affine-intercept analogue.
2. **Citations:**
   - Bertsimas, Delarue, Pauphilet, *Machine Learning* 114:124 (2025): an affine intercept is equivalent to learned imputation constants; the affine intercept ≈ fully affine; gains appear under NMAR — [Springer](https://link.springer.com/article/10.1007/s10994-025-06757-6); [arXiv](https://arxiv.org/html/2402.01543v2).
   - Le Morvan et al., NeurIPS 2021: joint imputation and regression learning beats two-step — [arXiv](https://arxiv.org/abs/2106.00311).
   - The Gaussian-input expected RBF kernel is a standard closed form [background knowledge]; the project already implements it.
3. **Core idea:** let the classifier's objective learn a few imputation parameters instead of fixing the missing-entry distribution at the EM conditional:
   - a mean shift δ for incidental-missing entries, in conditional-SD units;
   - a variance inflation ν.

   For a linear model this is Bertsimas et al.'s affine intercept. For the GP it is a pattern-mixture MNAR offset.
4. **Why it fits:**
   - It directly upgrades the strongest member, (b), with only 3-8 parameters.
   - If incidental missingness is MNAR (e.g. missing subtests for lower-functioning subjects), δ captures it without indicators that encode site.
   - δ is interpretable: "the classifier behaves as if missing VIQ were 0.6 SD below its conditional mean".
5. **Recipe:**
   - **Missing-entry distribution:** q_i = N(μ_{i,mis|obs} + diag(s_i)·D_i·δ, ν²·Σ_{i,mis|obs}).
     - s_i = conditional SDs.
     - D_i selects incidental-missing entries (P2). By-design entries keep δ = 0, i.e. protocol missingness is treated as ignorable.
     - Parameterize δ per block (IQ, HAND, FUNCQC, ANATQC), so at most 4 values.
   - **Kernel:** recompute the expected-RBF block kernel with the shifted means and inflated covariances:
     k̃(i,j) = σ_f²·|I + Λ⁻¹(S_i + S_j)|^(−1/2)·exp(−½(m_i − m_j)ᵀ(Λ + S_i + S_j)⁻¹(m_i − m_j)),
     where Λ = diag(ℓ²). Keep the implementation's existing diagonal convention.
   - **Fitting:** add δ and log ν to the hyperparameters of the Laplace marginal likelihood (JAX autodiff). Priors: δ ~ N(0, 1), log ν ~ N(0, 0.5²). Use 5 restarts.
   - **Optional LLM-knowledge prior:** an informative prior on sign(δ_IQ), elicited offline and recorded before results.
   - **Linear analogue** (new member or diagnostic):
     logit p_i = b0 + Σ_k c_k·m^inc_ik + Σ_j w_j·(1 − m_ij)·z_ij.
     - m^inc are incidental indicators. z uses train statistics.
     - Use L2 or ElasticNet, with the indicator penalty scaled by missingness frequency (Bertsimas et al.).
     - Report the implied imputation constants μ_j = c_j/w_j.
   - **Labels:** train labels for marginal or penalized likelihood. Validation chooses δ on or off and the prior scale. The EM conditionals and typing are label-free.
6. **Expected effect and failure modes:**
   - A small AUROC or calibration gain if incidental missingness is MNAR. Otherwise δ goes to 0 and the model is unchanged, so it is safe.
   - δ can be confounded with site-level intercepts or be weakly identified, giving a flat likelihood: rely on the prior and restarts.
   - It can overfit if δ is parameterized per feature instead of per block.
7. **Novelty 4 / Plausibility 3.**
8. Modifies member (b). The linear analogue is an optional new member.
9. **Packages:** existing JAX/optax code and scikit-learn. About 80-150 lines of changes.

---

#### Rank 4. SPSM / hierarchical pattern-group slopes

1. **Name:** Sharing pattern submodels (logistic) over block-level pattern groups, with an empirical-Bayes random-slopes variant.
2. **Citations:**
   - Stempfle, Panahi, Johansson, AAAI 2023 — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26179); [arXiv](https://arxiv.org/pdf/2206.11161).
   - Mercaldo & Blume, *Biostatistics* 2020 — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7868046).
   - Bertsimas et al. 2025 — [Springer](https://link.springer.com/article/10.1007/s10994-025-06757-6).
3. **Core idea:** a single logistic model whose coefficients in pattern group g are θ + Δ_g, restricted to observed features. An L1 penalty on Δ_g lets a group deviate only where the data demand it, and the model collapses to one shared model otherwise.
4. **Why it fits:**
   - Block patterns are few and site-structured.
   - Recruitment and test-type heterogeneity (Asperger-heavy samples, WISC children vs WASI adults) predicts *pattern-specific IQ slopes*.
   - SPSM tests that hypothesis with sparse, interpretable deviations, and it directly probes the "stereotype detector" explanation.
5. **Recipe:**
   - **Features (about 15-20), z-scored with train statistics:**
     - FIQ, VIQ, PIQ and |FIQ − 100|;
     - AGE and SEX;
     - log func_mean_fd, func_perc_fd, func_dvars;
     - anat_snr, anat_cnr;
     - HAND score;
     - knowledge-first WISC→VIQ/PIQ mapping;
     - test-type dummies.

     Set x̃_ij = (1 − m_ij)·z_ij, i.e. missing → 0.
   - **Groups:** g(i) from P1. Unseen test patterns map to the nearest training pattern by removing variables (SPSM rule), or fall back to Δ = 0.
   - **Model:** logit p_i = b0 + a_{g(i)} + Σ_{j∈obs(i)} (θ_j + Δ_{g(i),j})·z_ij.
   - **Objective:** (1/n)·Σ CE + γ‖θ‖² + Σ_g (λ/n_g)‖Δ_g‖₁ + γ·Σ_g a_g².
   - **Solver:** split Δ = P − N with P, N ≥ 0, so the L1 term becomes linear. Minimize with scipy L-BFGS-B (bounds [0, ∞)) and JAX gradients; SPSM itself used L-BFGS-B.
   - **Grid:** γ ∈ {1e-3, 1e-2, 1e-1}, λ on a 7-point log grid from 1e-3 to 1. Choose by validation AUROC, which is permitted model selection.
   - **Bayesian variant:** Δ_g ~ N(0, τ²I), a_g ~ N(0, τ_a²); MAP plus Laplace evidence for τ, reusing the project's Laplace code.
   - **Outputs:** a table of nonzero Δ_g (which groups deviate on which features), and the logit as a third ensemble member.
   - **Labels:** train (fit) and validation (λ, γ). Groups are label-free.
6. **Expected effect and failure modes:**
   - With a large λ selected, the model reduces to mean-imputed logistic regression, a useful sanity baseline.
   - Modest gains if pattern-specific slopes are real.
   - Groups close to sites (about 11 training subjects per site) give noisy deviations; bag over 20 bootstrap fits.
   - Under random splits, site-specific slopes are a legitimate in-distribution gain but will not transfer to new sites.
7. **Novelty 4 / Plausibility 3.**
8. New ensemble member. A variant can feed FP-imputed inputs instead of zeros.
9. **Packages:** no SPSM package found on PyPI; about 120 lines of JAX + scipy.

---

#### Rank 5. Pattern-transplant mask augmentation (+ consistency regularization)

1. **Name:** Structured "missingness dropout": augment training subjects with other sites' by-design block masks, re-impute label-free, and optionally add a consistency penalty.
2. **Citations:**
   - Rockenschaub et al., arXiv 2406.16484 (2024): under ignorable shifts the Bayes predictor is unchanged — [arXiv](https://arxiv.org/html/2406.16484v1).
   - Zhou, Balakrishnan, Lipton, AISTATS 2023: with indicators, DAMS reduces to covariate shift — [PMLR](https://proceedings.mlr.press/v206/zhou23b.html).
   - Lee, Kang, Kim, MIRRAMS, arXiv 2507.08280 (2025): Bernoulli masking plus CE and consistency surrogates — [arXiv](https://arxiv.org/html/2507.08280v2).
   - Ayme et al., ICML 2023: zero imputation under MCAR ≈ ridge-like regularization — [PMLR](https://proceedings.mlr.press/v202/ayme23a.html).
   - Mitra et al., NMI 2023: structured missingness — [ORO](https://oro.open.ac.uk/87200).
3. **Core idea:** teach the model what to predict when a subject's site does *not* collect a block. Each training subject gets copies masked with by-design masks borrowed from other sites. This decorrelates site protocol from the label in the training signal and acts as data-dependent regularization.
4. **Why it fits:**
   - Most heavy missingness is protocol-driven and plausibly ignorable given site, so transplanted masks are realistic.
   - Structured masks match the data better than i.i.d. Bernoulli.
   - n = 222 benefits from regularization.
   - The project already has a missingness-shift stress test on which to evaluate it.
5. **Recipe:**
   - **Mask bank (label-free):** D_s = blocks with observed rate < 10% at site s.
   - **Copies:** for each training subject i, draw K = 4 donor sites s' ≠ s_i (probability ∝ site size). Set O_i' = O_i \ D_{s'}, and skip draws that change nothing.
   - **Re-imputation:**
     1. knowledge-first identities: FIQ ↔ VIQ/PIQ, WISC → VIQ/PIQ;
     2. EM conditional mean, or an FP one-step x_ij ← Σ_k Â_ik·FP(X)_kj (the harmonic update with neighbors fixed);
     3. keep A·FP features unchanged.
   - **Training set:** originals with weight 1 and copies with weight η/K, η ∈ {0.25, 0.5, 1}. Bag by subject ID so a subject's copies stay together. Early-stop on the unaugmented validation set; choose η on validation.
   - **JAX members (SPSM, GAM, GP surrogate):** add β·mean_i KL(σ(f(x_i)) ‖ σ(f(x̃_i))), with β ∈ {0.1, 1}.
   - **Evaluate** with the 20-seed protocol *and* the existing missingness-shift stress test.
   - **Labels:** train (fit) and validation (η, β, early stopping). Masks are label-free.
6. **Expected effect and failure modes:**
   - In-distribution AUROC about unchanged (small ±). Less degradation on the stress test.
   - If many copies remove the IQ block, the model shifts weight to motion and QC and in-distribution AUROC can fall; cap each copy at one masked block.
   - If missingness is *not* ignorable given site, the augmentation teaches the wrong conditional.
7. **Novelty 4 / Plausibility 3.**
8. Sits on top of (a) and graph-XGBoost; the consistency term applies to JAX members.
9. **Packages:** none (numpy, xgboost). MIRRAMS code availability [unverified]. About 100-150 lines.

---

#### Rank 6. M-GAM: sparse GAM with missingness indicators and missingness x shape interactions

1. **Name:** M-GAM (ℓ0-sparse additive model with block-missingness terms and interactions).
2. **Citations:**
   - McTavish, Donnelly, Seltzer, Rudin, NeurIPS 2024 — [NeurIPS](https://neurips.cc/virtual/2024/poster/93372); [arXiv](https://arxiv.org/html/2412.02646v3).
   - PyPI fastsparsegams v0.2.0 (2025-05-08), "an efficient framework for solving L0-regularized learning problems", repository github.com/tynanseltzer/L0Learn — [PyPI JSON](https://pypi.org/pypi/fastsparsegams/json). That this is the M-GAM solver is my inference; the paper cites "the optimization framework of Liu et al. (2022)".
3. **Core idea:** step-function shape per feature, a term for each block's missingness, and sparse terms that let one block's missingness reshape another feature's function. The ℓ0 penalty keeps a handful of terms.
4. **Why it fits:** the signal is low-dimensional and near-monotone (IQ, motion), and n = 222 favors sparse models. It answers interpretably whether, for example, FIQ's shape differs when subtests are missing (a test-type effect). It adds diversity to the ensemble.
5. **Recipe:**
   - **Thresholds:** train-quantile thresholds at 10%, 20%, ..., 90% (9 per numeric feature). Columns [x_j ≤ t_jk], with NaN → 0 (M-GAM convention).
   - **Missingness columns:** one per block, optionally incidental-only (rank 9).
   - **Interactions:** [m_b = 1 ∧ x_j' ≤ t_j'k] for b ∈ {IQ subtests, HAND, WISC, BMI, FUNCQC} and j' ∈ {FIQ, AGE, func_mean_fd, anat_snr}, about 180 columns.
   - **Fit:** ℓ0 + small ℓ2 logistic or exponential loss (the paper uses exponential) via fastsparsegams; API [unverified], presumably L0Learn-style fit(X, y, loss, penalty="L0L2", max_support_size). Choose support size between 5 and 40 by validation AUROC.
   - **Fallback:** sklearn LogisticRegression(penalty="l1", solver="saga") path, then refit with L2 on the selected columns. Bag 20 bootstrap fits for stability.
   - **Labels:** train (fit) and validation (support size). Thresholds are label-free (train features).
6. **Expected effect and failure modes:**
   - AUROC near the XGBoost members with about 10-30 terms, plus ensemble diversity.
   - ℓ0 selection is unstable at n = 222.
   - Block-indicator interactions can become site proxies; use incidental-only indicators for a clean version.
7. **Novelty 4 / Plausibility 3.**
8. New ensemble member.
9. **Packages:** fastsparsegams (PyPI) or scikit-learn. The M-GAM authors' code release [unverified]. About 120 lines.

---

#### Rank 7. Missingness-avoiding (MA) learning

1. **Name:** MA-LASSO / MA-GBT: penalize reliance on features missing for the subject at hand.
2. **Citations:** Stempfle, Matsson, Mwai, Johansson, ICML 2025 — [PMLR](https://proceedings.mlr.press/v267/stempfle25a.html); [arXiv](https://arxiv.org/html/2505.03393v1); code at [Healthy-AI/malearn](https://github.com/Healthy-AI/malearn).
3. **Core idea:** minimize loss + α·E[ρ(h, X)], where ρ = 1 if the prediction uses a feature that is missing for that subject. This pushes models onto features that are actually observed.
4. **Why it fits:** by-design missing features (WISC, BMI, handedness score) exist only at a few sites, so relying on their imputed values is relying on site. MA learning favors universally collected features (IQ, age, sex, QC). That should transfer better and make "what drives the prediction" cleaner.
5. **Recipe:**
   - **MA-LASSO:**
     - inputs: mean-imputed z-scores (+ optional incidental indicators);
     - m̄_j = train missingness rate; λ_j = λ + α·m̄_j;
     - scale column j by s_j = λ/λ_j, fit L1-logistic with a uniform λ, and recover β_j = β'_j·s_j (the paper's rescaling trick);
     - grid: α ∈ {0, 0.1, 0.3, 1, 3}·λ.
   - **MA-GBT / MA-RF:** install malearn from GitHub (the user's environment allows GitHub pip). Choose α by the paper's rule: lowest validation reliance among settings within 95% of the maximum validation AUROC.
   - **Reliance on test:** the fraction of subjects whose prediction path or nonzero coefficients use a feature missing for them, at raw-feature level (imputed counts as missing).
   - **Labels:** train (fit) and validation (α).
6. **Expected effect and failure modes:**
   - AUROC similar (the paper's CIs overlapped; MA-GBT was slightly below XGBoost) with sharply lower reliance and better stress-test behavior.
   - malearn will not support XGBoost monotone constraints or the graph features. Use MA-LASSO as the cheap member, or treat MA-GBT as an alternative to (a).
7. **Novelty 4 / Plausibility 3.**
8. MA-GBT is an alternative to (a); MA-LASSO is a cheap new member.
9. **Packages:** malearn (GitHub). MA-LASSO is about 20 lines of scikit-learn.

---

#### Rank 8. Naive credal classifier 2 + conservative inference rule

1. **Name:** NCC2-style imprecise naive Bayes (imprecise Dirichlet model), with CIR treatment of possibly non-MAR missing values.
2. **Citations:**
   - Corani & Zaffalon, JMLR 9 (2008), "Learning Reliable Classifiers From Small or Incomplete Data Sets: The Naive Credal Classifier 2" — [JMLR](https://jmlr.org/papers/v9/corani08a.html).
   - CIR paper [arXiv 1401.3471](https://web3.arxiv.org/pdf/1401.3471): title, authors and venue [unverified].
   - The NCC dominance formula and the u65/u80 utility measures are [background knowledge, not verified in this session].
3. **Core idea:** probabilities become intervals. Missing values whose mechanism may be non-MAR are treated as unknown (every completion considered). The classifier returns a single class only when the data decide; otherwise it returns {ASD, TC}.
4. **Why it fits:** small n, heavy missingness and unknown mechanisms are the setting NCC2 was designed for. It complements rank 1 with a fully assumption-light classifier.
5. **Recipe:**
   - **Discretize about 10 features:**
     - FIQ, VIQ, PIQ into {<85, 85-115, >115};
     - AGE tertiles; SEX; HAND category;
     - tertiles of func_mean_fd, func_perc_fd and anat_snr.

     Exclude SITE from the main version; add a SITE version for comparison.
   - **Train counts:** n(c) and n(a_j = v, c).
   - **IDM bounds (s ∈ {1, 2}):**
     - P(c) ∈ [n(c)/(N + s), (n(c) + s)/(N + s)];
     - P(a_j = v | c) ∈ [n(v, c)/(n(c) + s), (n(v, c) + s)/(n(c) + s)].
   - **Test subject:**
     - observed features use their intervals;
     - by-design missing features (treated as MAR) drop out of the product;
     - incidental missing features (possibly non-MAR) take the minimum over v in the candidate's lower bound and the maximum over v in the competitor's upper bound.
   - **Interval dominance** (conservative outer approximation of NCC's credal dominance): c dominates c' if lower[P(c)·Π_j P(a_j|c)] > upper[P(c')·Π_j P(a_j|c')]. Output {c} if it dominates, otherwise {ASD, TC}.
   - **Metrics:** determinacy; single-accuracy on determinate cases; discounted accuracy (1/|set| when correct). For reference, also compute the AUROC of the precise naive Bayes (s → 0).
   - **Labels:** train only. Validation can pick s.
6. **Expected effect and failure modes:**
   - Low determinacy at n = 222 and high single-accuracy on determinate cases.
   - It identifies subjects whose classification depends on missing-value assumptions. It is not an AUROC improver.
   - Interval dominance can be too conservative; implement the exact NCC test from Corani & Zaffalon if time allows.
7. **Novelty 5 / Plausibility 2.**
8. Standalone comparator and reporting layer.
9. **Packages:** none on PyPI (the names credal, imprecise and pyimprecise do not exist; "ncc" is an unrelated NETCONF client) — [PyPI JSON](https://pypi.org/pypi/ncc/json). JNCC2 (Java) [unverified]. About 120 lines of numpy.

---

#### Rank 9. Incidental-missingness indicators: design/incidental typing, within-site SMIM, leakage audit

1. **Name:** Site-residualized, selectively tested incidental-missingness indicators, with a protocol-leakage audit.
2. **Citations:**
   - Van Ness et al., KDD 2023 (MIM/SMIM) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2211.09259).
   - Le Morvan & Varoquaux, ICLR 2025 — [arXiv](https://arxiv.org/abs/2407.19804v2).
   - Perez-Lebel et al. 2022 — [arXiv](https://arxiv.org/abs/2202.10580).
   - Neumair et al. — [arXiv](https://arxiv.org/pdf/2109.10141).
   - Sisk et al. — [arXiv](https://arxiv.org/pdf/2206.12295).
   - Mitra et al., NMI 2023 — [ORO](https://oro.open.ac.uk/87200).
3. **Core idea:** drop by-design indicators (pure site fingerprints). Keep only incidental indicators that are associated with diagnosis *within* sites, and residualize them against each site's missing rate so they cannot encode site.
4. **Why it fits:** it answers "missingness as signal without re-learning site" directly. It is cheap. It also audits protocol-driven leakage, e.g. a test given to only one group at a site.
5. **Recipe:**
   - **Typing (label-free):** from P2. Residualized indicator m̃_ij = 1[x_ij missing] − (1 − r_{j,s_i}) for incidental-eligible (j, s); 0 otherwise.
   - **Selection (train labels):** for each j, fit y ~ site + m_j by logistic regression and run a likelihood-ratio test, or use Cochran-Mantel-Haenszel over sites with r_js ≥ 0.5. Keep j with p < 0.05 (or BH q < 0.1).
   - If nothing passes (likely, given about 11 training subjects per site), use a single summary feature Σ_j m̃_ij, the incidental-missing count.
   - **Use:** add the selected m̃ to (a) and graph-XGBoost, and as a linear-kernel block in (b).
   - **Leakage audit table:** per site and feature, ASD/TC x missing/observed counts. Flag |log OR| > 2 with at least 10 subjects as possible protocol leakage, and report models with and without the flagged indicators.
6. **Expected effect and failure modes:**
   - Small gains if incidental missingness relates to diagnosis (incomplete testing, unusable scans); otherwise neutral.
   - Low within-site test power at n = 222.
   - Overlaps with the project's generative p(m|y, site) term; if that was neutral, expect neutral.
7. **Novelty 3 / Plausibility 3.**
8. Feature add-on on top of existing members.
9. **Packages:** scipy or statsmodels. About 60-100 lines.

---

#### Rank 10. Available-case / hybrid PS-CCS block-pattern submodels

1. **Name:** Per-pattern reduced-feature models: available cases (CCS) with a PS hybrid.
2. **Citations:**
   - Mercaldo & Blume, *Biostatistics* 2020 — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7868046).
   - Neumair et al. — [arXiv](https://arxiv.org/pdf/2109.10141).
   - Stempfle et al., AAAI 2023 (PSM rule: complete-case model for patterns with < 2d samples) — [arXiv](https://arxiv.org/pdf/2206.11161).
3. **Core idea:** predict each subject with a model trained only on the blocks that subject has, using every training subject who also has those blocks. When an exact pattern is large enough, train on that pattern alone (PS).
4. **Why it fits:** whole blocks (WISC, BMI) are never imputed, so the model cannot learn from artifacts of imputed blocks. In the multi-cohort analogue, available cases were the best-calibrated approach under cohort-confounded missingness.
5. **Recipe:**
   - For each distinct block pattern S among val/test subjects: T_S = {i ∈ train : S ⊆ obs_blocks(i)}.
   - While |T_S| < 40, drop the block with the lowest global importance (e.g. from rank 4's shared θ).
   - Fill within-block holes with knowledge-first rules or the EM conditional.
   - **PS variant:** if the exact-pattern count n_S ≥ 2·p_S, fit on the exact pattern; otherwise use CCS (the Mercaldo hybrid).
   - **Model per S:** L2 logistic on z-scores + |FIQ − 100|, or XGBoost depth 2 with the same monotone constraints. Early-stop on validation subjects whose pattern ⊇ S.
   - Logit-average with the current best. Also report Brier score and calibration-in-the-large.
   - **Labels:** train (fit) and validation (early stopping and inclusion decision).
6. **Expected effect and failure modes:**
   - Better calibration, about equal AUROC, and some ensemble diversity.
   - Too many patterns lead to tiny T_S.
   - Predictions can be inconsistent across neighboring patterns.
7. **Novelty 3 / Plausibility 3.**
8. New ensemble member.
9. **Packages:** none. About 100 lines.

---

#### Rank 11. Pattern-gated sparse stacking

1. **Name:** SPSM-style stacker: z_i = Σ_k (w_k + v_{g(i),k})·ℓ_ik + a_{g(i)}.
2. **Citations:**
   - Stempfle et al., AAAI 2023 (sparse sharing) — [arXiv](https://arxiv.org/pdf/2206.11161).
   - Bertsimas et al. 2025 (affine-in-mask parameters) — [Springer](https://link.springer.com/article/10.1007/s10994-025-06757-6).
   - Applying these ideas to stacking is my extension.
3. **Core idea:** replace the equal-weight logit average with weights that can differ by pattern group, with sparse deviations (L1 on v and a).
4. **Why it fits:** the members use different missing-data treatments (FP vs knowledge-first vs EM distributions), so their relative quality plausibly varies by pattern.
5. **Recipe:**
   - Get out-of-fold train logits for each member by 5-fold cross-fitting.
   - Fit the stacker with L1 on v and a and L2 on w, using the L-BFGS-B splitting from rank 4. Choose λ by validation AUROC.
   - Final predictions: members trained on the full train set per protocol, then the stacker applied.
   - Cheaper but greyer alternative: fit the stacker on validation logits.
   - **Labels:** train out-of-fold (fit) and validation (λ).
6. **Expected effect and failure modes:**
   - A small gain, or collapse to equal weights.
   - Overfitting with 222 out-of-fold points.
   - The GP cross-fitting cost.
7. **Novelty 3 / Plausibility 3.**
8. Sits on top.
9. **Packages:** none. About 80 lines.

---

#### Rank 12. Theory-mandated ablation grid (run first)

1. **Name:** Where does the gain come from? Imputation vs MIA vs indicators vs transductive information.
2. **Citations:**
   - Josse et al., *Statistical Papers* 2024 — [arXiv](https://arxiv.org/abs/1902.06931v2).
   - Perez-Lebel et al. 2022 — [arXiv](https://arxiv.org/abs/2202.10580).
   - Le Morvan & Varoquaux, ICLR 2025 — [arXiv](https://arxiv.org/abs/2407.19804v2).
   - Le Morvan et al., NeurIPS 2021 — [arXiv](https://arxiv.org/abs/2106.00311).
3. **Core idea:** six paired comparisons that theory says should decide whether FP's benefit is imputation quality or transductive information.
4. **Why it fits:** the project flags transductive use of all subjects as a gray zone. Theory predicts imputer quality matters little, so a large FP benefit would point to transduction.
5. **Recipe** (20 paired seeds; paired Wilcoxon on Δacc and ΔAUROC):
   1. raw features with NaN → XGBoost native handling (MIA-like), no FP;
   2. mean imputation + block indicators;
   3. mean imputation + selected incidental indicators (rank 9);
   4. FP on the all-subject graph (current);
   5. FP on an inductive graph: edges only to training subjects; val/test nodes attach to train nodes only; no val-val, val-test or test-test edges;
   6. (4) + indicators.

   Interpretation: (4) >> (5) means the gain comes from transductive information. (1) ≈ (4) means imputation quality is irrelevant.
   **Labels:** train and validation as in the protocol.
6. **Expected effect and failure modes:** no direct gain, but it decides how the report frames FP. The risk is only compute time (about 6 x 20 fits of XGBoost).
7. **Novelty 2 / Plausibility 4.**
8. Replaces parts of the graph pipeline, for diagnosis only.
9. **Packages:** xgboost and numpy.

---

#### Rank 13. Missingness-shift domain adaptation for a leave-site-out (LOSO) analysis

1. **Name:** DAMS-style importance weighting / MNAR-DA for held-out sites.
2. **Citations:**
   - Zhou, Balakrishnan, Lipton, AISTATS 2023 — [PMLR](https://proceedings.mlr.press/v206/zhou23b.html).
   - Stokes et al., arXiv 2504.00322 (2025) — [arXiv](https://arxiv.org/html/2504.00322v1).
   - Rockenschaub et al. 2024 — [arXiv](https://arxiv.org/html/2406.16484v1).
3. **Core idea:** with indicators, a new site's different missingness is a covariate shift. Reweight source subjects by a label-free domain classifier on (x̃, m), or impute per domain first and then reweight (MNAR-DA).
4. **Why it fits:** only relevant if the report adds a site-shift evaluation, which Q8 recommends as secondary.
5. **Recipe** (for each held-out site T):
   - Train a domain classifier h(x̃, m) (L2 logistic) separating source subjects from T subjects. It uses features only, so it is label-free but transductive on T.
   - Weights w_i = clip((h/(1 − h))·(n_S/n_T), 0.1, 10).
   - Retrain (a) with sample_weight = w, and compare LOSO AUROC with and without weights.
   - **Labels:** source train labels only.
6. **Expected effect and failure modes:**
   - Helps only if T's protocol resembles some source sites. No effect under the fixed random split.
   - A site with a unique protocol gives no overlap and extreme weights.
7. **Novelty 4 / Plausibility 2.**
8. Sits on top, for LOSO only.
9. **Packages:** scikit-learn and xgboost. About 60 lines.

---

#### Rank 14. Modern-imputer swap as negative control

1. **Name:** gcimpute (Gaussian copula) or HyperImpute in place of FP or EM.
2. **Citations:**
   - Zhao & Udell, JSS v108i04 — [JSS](https://www.jstatsoft.org/article/view/v108i04).
   - Jarrett et al., ICML 2022 — [PMLR](https://proceedings.mlr.press/v162/jarrett22a.html).
   - Du et al., ICLR 2024 — [ICLR](https://proceedings.iclr.cc/paper_files/paper/2024/hash/258d234a229d1612a565f9d9a63e3e80-Abstract-Conference.html).
   - Muzellec et al., ICML 2020 — [PMLR](https://proceedings.mlr.press/v119/muzellec20a.html).
   - Le Morvan & Varoquaux, ICLR 2025 — [arXiv](https://arxiv.org/abs/2407.19804v2).
3. **Core idea:** test the diminishing-returns prediction on this dataset with one swap.
4. **Why it fits:** it closes the "should we try fancier imputers?" question cheaply.
5. **Recipe:**
   - Fit the imputer label-free (on train-only features for strictness, or all subjects to mirror FP).
   - Keep everything else fixed; run 20 paired seeds.
   - Stop if |ΔAUROC| is below the paired SD.
   - Do not include the outcome in the imputation model (Sisk et al.).
6. **Expected effect and failure modes:** about zero. HyperImpute brings a heavy dependency stack (torch, catboost, lightgbm, optuna).
7. **Novelty 2 / Plausibility 1.**
8. Replaces FP or EM.
9. **Packages:**
   - gcimpute v0.0.4 (PyPI);
   - hyperimpute v0.1.17 (PyPI);
   - ReMasker (no PyPI; GitHub);
   - OT imputation (GitHub; not checked);
   - diffusion imputers (no "diffputer" on PyPI).

---

**Suggested execution order** (my inference, to keep total effort small):
1. Rank 12 (ablation) and the audit part of rank 9. Both are cheap and determine whether missingness carries within-site signal and whether FP's gain is transductive.
2. Ranks 3 and 4, the most plausible predictive gains, both building on existing JAX code.
3. Ranks 6 and 10, additional ensemble members.
4. Ranks 1 and 2, the reporting layers, applied to the final ensemble.
5. Ranks 5 and 7, robustness, evaluated on the existing stress test.
6. Ranks 8, 11, 13 and 14, only if time remains.

### Gaps
- No candidate has published evidence on ABIDE phenotypic data; all expected effects are inferences.
- The exact NCC credal-dominance test, the u65/u80 utility measures, the fastsparsegams API, the crepes and MAPIE Mondrian APIs, and the SPSM and M-GAM code releases were not verified.

---

## Q8. What should change in how the report frames its scientific question and evaluation

### Takeaway
Under random splits, missingness patterns carry site, and site carries recruitment and label prevalence. The reported AUROC therefore mixes patient-level phenotype signal with site-protocol signal. The report should make that decomposition explicit with:
- a missingness-only floor model,
- within-site (site-stratified) AUROC,
- pattern-stratified metrics,
- an inductive-vs-transductive FP ablation,
- assumption-robustness summaries (bounds and conformal) alongside mean ± std accuracy and AUROC.

### Cited Findings
- Missing-indicator methods absorbed cohort effects and over-predicted in external validation when missingness was confounded with cohort. The authors used leave-one-cohort-out CV and recommended caution with missing-category methods for pooled cohorts — [Neumair et al.](https://arxiv.org/pdf/2109.10141).
- Indicators assume the missingness mechanism is stable across development and deployment, and validation should mimic the deployment strategy — [Sisk et al.](https://arxiv.org/pdf/2206.12295).
- Marginal coverage does not imply coverage per missingness pattern, and MCV is hard for rare masks — [Zaffran et al. 2024](https://arxiv.org/html/2405.15641v1).
- Under ignorable shifts the Bayes predictor is unchanged; under non-ignorable shifts robustness is not guaranteed — [Rockenschaub et al. 2024](https://arxiv.org/html/2406.16484v1).
- Gains from adaptive (pattern-aware) methods concentrate in departures from MAR, and real-data gains are small (about 2%) — [Bertsimas et al. 2025](https://link.springer.com/article/10.1007/s10994-025-06757-6).
- Related 2025 preprint on keeping missing-data handling compatible across the stages of clinical prediction-model production (content not checked) — [arXiv 2504.06799](https://arxiv.org/pdf/2504.06799).

### Inferences
1. **State the estimand.** The fixed protocol estimates P(ASD | phenotype, QC, site protocol) *within the ABIDE-I mixture*. That includes recruitment and protocol artifacts; it is not "ASD vs TC from phenotypes" in general. Say so explicitly and keep the random split as the primary protocol, as required.
2. **Report a missingness-only floor.** Fit L2 logistic and XGBoost on site one-hot + block-pattern indicators only, under the same protocol. Every model's AUROC should be read relative to this floor. If the floor is well above 0.5, part of every model's AUROC is site and protocol.
3. **Add site-adjusted (within-site) AUROC.** For each test site, compute AUROC over its ASD/TC pairs and average, weighting by the number of pairs. This estimates the probability that an ASD subject outscores a TC subject *from the same site*, removing between-site base-rate effects. Compute it from existing test predictions; no new model is needed.
4. **Stratify by pattern group.** Report accuracy and AUROC per pattern group (P1) as mean ± std over seeds. Report which groups contain the stereotype-violating errors (high-IQ ASD, low-IQ TC). Rank 4's Δ table can then test whether those errors reflect pattern- or site-specific IQ-ASD slopes, i.e. recruitment heterogeneity.
5. **Resolve the transductive gray zone empirically** (rank 12). If inductive FP is much worse than all-subject FP, frame graph FP as semi-supervised or transductive learning, not as imputation.
6. **Add assumption-robustness summaries:**
   - the fraction of test predictions certain at k = 1 (rank 1);
   - conformal per-pattern and per-class coverage with selective accuracy (rank 2);
   - optionally NCC2 determinacy (rank 8).

   These quantify how much of the classification depends on assumptions about the 33-95%-missing variables.
7. **Secondary evaluation (optional, clearly labeled):** a leave-site-out or missingness-shift stress test, where ranks 5, 7 and 13 can show value even if neutral under the fixed split.
8. **Statistical power** (my calculation with the Hanley-McNeil approximation, background formula): a test set of about 324 ASD and 344 TC at AUROC ≈ 0.71 gives a per-split AUROC SE ≈ 0.02. Single-split differences below about 0.02-0.03 are noise. Rely on the 20-seed *paired* differences and correct for the number of candidates tried (Holm).
9. **Validation-set usage:** conformal calibration (rank 2) and stacking (rank 11) are borderline "model selection" uses of validation. Prefer cross-fitting on train, and document any validation use.

### Gaps
- No published ABIDE phenotypic-only study was checked here for site-adjusted AUROC or missingness-only baselines. Whether prior ABIDE phenotype work reports such floors is unknown from this research.
- The within-site AUROC definition above is standard practice (stratified concordance) but no specific source was verified in this session.
