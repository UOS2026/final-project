# Graph-based methods for phenotype-only ABIDE-I ASD vs TC classification: what to build beyond a label-free kNN graph + feature propagation (FP)

Verification legend used throughout:
- **[verified]**: title, venue and URL were confirmed in this session by search or fetch. Numbers quoted next to it come from fetched text.
- **[mechanism from memory]**: the paper is verified, but the method details were not re-fetched. Check the equations before quoting them.
- **[unverified]**: not confirmed in this session.

Abbreviations:
- n = 1112 subjects; 222 train / 222 validation / 668 test.
- FP = feature propagation; EM = EM-Gaussian imputation; GP = the project's additive construct-wise GP classifier with an expected-RBF kernel; XGB = XGBoost.
- PE = positional encoding (structural node coordinates derived from the graph).
- NFA = neighborhood feature aggregation; PPR = personalized PageRank.

---

## 1. ABIDE population-graph literature: how phenotypes become edges, and what transfers to a phenotype-only setting

### Takeaway
ABIDE population-graph papers turn a few phenotypes (sex, site, sometimes age) into edges, and the node features are always imaging connectomes. There are four styles:
- rule-based agreement (Parisot);
- a learned pairwise encoder (EV-GCN's PAE);
- one graph per phenotype (MGMC);
- a fully learned latent graph (DGM).

The best-controlled re-evaluation (Mueller et al., TMLR 2024) found that a well-tuned random forest or ridge model matches these GNNs on ABIDE, and it named graph construction as the bottleneck. In a phenotype-only setting the edges and the node features come from the same variables, so the GNN machinery itself does not transfer. Four ideas do transfer:
- multiplex per-construct graphs;
- Monte-Carlo edge-dropout uncertainty;
- bootstrapped-graph ensembles;
- cross-site ("category-mismatch") edges, as a confound ablation.

### Cited Findings
- **Parisot et al.**
  - Papers: "Spectral Graph Convolutions for Population-based Disease Prediction" (MICCAI 2017; arXiv 1703.03020) and "Disease prediction using graph convolutional networks: Application to Autism Spectrum Disorder and Alzheimer's disease" (Medical Image Analysis 2018; arXiv 1806.01738). Titles verified; venues from memory.
  - Edge weights combine an imaging-feature similarity with phenotypic agreement terms [mechanism from memory].
  - Mueller et al. confirm that for ABIDE the non-imaging edge features are "Sex and site", following Parisot.
  - Sources: [Parisot 2018 arXiv](https://arxiv.org/pdf/1806.01738); [Parisot 2017 arXiv](https://arxiv.org/pdf/1703.03020); [Mueller et al. TMLR 2024 PDF](https://push-zb.helmholtz-munich.de/deliver.php?id=41306)
- **EV-GCN (Huang & Chung, MICCAI 2020) [verified].**
  - The pairwise association encoder (PAE) takes ABIDE site, gender and age. Inputs are normalized "zero-mean and unit-variance element-wisely". A 1-hidden-layer MLP maps them to 128 dimensions.
  - Edge weight is a rescaled cosine similarity: w_ij = h_iᵀh_j / (2‖h_i‖‖h_j‖) + 0.5.
  - The authors found it better to define the association in latent space than in input space.
  - Monte-Carlo edge dropout (MCED) runs T = 128 stochastic passes and uses mean predictive entropy as uncertainty.
  - ABIDE results use imaging node features: 80.83±4.92% accuracy and 84.98 AUC (EV-GCN); 81.06±4.83% and 84.72 with MCED.
  - Sources: [ar5iv](https://ar5iv.labs.arxiv.org/html/2009.02759); [Springer](https://link.springer.com/doi/10.1007/978-3-030-59728-3_55)
- **Rahman et al. (2026 preprint) [verified].**
  - They reuse the EV-GCN PAE with age, sex and site (z-normalized, 128-d).
  - The phenotypes "were not used as node features or direct inputs to the classifier, thereby avoiding information leakage".
  - ABIDE-I, 871 subjects from 17 sites; multimodal 10-fold AUC 87.3%, accuracy 84.4%.
  - Source: [arXiv 2603.15168](https://arxiv.org/html/2603.15168v1)
- **B2P-GL (Liao et al., arXiv v2, Oct 2025) [verified].**
  - Population edges come from a Gaussian-kernel similarity of learned brain representations, combined with a category-mismatch indicator a^c_ij = 𝟙(c_i ≠ c_j). The stated purpose is "to mitigate phenotype or site-related biases". Edges are the top-k most similar nodes.
  - Phenotypes are fused at the node level through a learned gate.
  - Source: [arXiv 2506.16096](https://arxiv.org/html/2506.16096v2)
- **MGMC (Vivar, Kazi, Burwinkel, Zwergal, Navab, Ahmadi; Artificial Intelligence in Medicine 2021) [verified].**
  - "We construct multiple graphs, one for each meta-feature". An edge exists when |M(i) − M(j)| is within a threshold θ.
  - Each graph has a GCN+LSTM branch, and the branches are fused by self-attention.
  - The loss combines Dirichlet smoothness, reconstruction of observed entries, and cross-entropy on known labels.
  - On TADPOLE (813 subjects, 435 features, about 83% complete), classification was "mostly on a par with baseline ML methods". The gains were mainly in imputation.
  - Sources: [arXiv 2005.06935](https://arxiv.org/pdf/2005.06935); [code](https://www.github.com/pydsgz/MGMC); [AIIM listing](https://www.x-mol.com/paper/1391198853850091520)
- **DGM (Kazi, Cosmo, Ahmadi, Navab, Bronstein).**
  - DGM learns the graph end-to-end: dDGM uses Gumbel-top-k sampling; cDGM uses a continuous adjacency.
  - Sources: [arXiv 2002.04999](https://arxiv.org/abs/2002.04999v4); [TUM portal](https://portal.fis.tum.de/en/publications/differentiable-graph-module-dgm-for-graph-convolutional-networks/). The IEEE TPAMI venue is from memory.
  - In Mueller et al.'s graph-assessment-metric paper, on TADPOLE cDGM scored 0.9333 and dDGM 0.9614, versus a random forest at 94.15%. Source: [arXiv 2307.10112](https://arxiv.org/html/2307.10112v2)
- **Mueller, Starck, Bintsi, Ziller, Braren, Kaissis, Rueckert, "Are Population Graphs Really as Powerful as Believed?" (TMLR 2024) [verified].**
  - ABIDE setup: 871 subjects (609 train / 41 validation / 221 test), 6,105 imaging node features, sex and site as edge features.
  - ABIDE test accuracy:

    | Method | Accuracy |
    |---|---|
    | Random forest | 0.7046±0.01 |
    | Ridge | 0.7014 |
    | Logistic | 0.6290 |
    | GNN kNN (cited from Parisot) | 0.695 |
    | Neural sheaf | 0.5448 |

  - Quotes: "None of the state-of-the-art GNN methods significantly outperform well-tuned baseline methods"; "currently available graph construction methods are the performance bottleneck of GNNs on population graphs".
  - Static control graphs included self-loops only, Erdős–Rényi random graphs, and kNN graphs.
  - The authors note that all features can often be concatenated into node features, so edges add little.
  - Sources: [TUM portal](https://portal.fis.tum.de/en/publications/are-population-graphs-really-as-powerful-as-believed/); [PDF](https://push-zb.helmholtz-munich.de/deliver.php?id=41306)
- **Anirudh & Thiagarajan, ICASSP 2019 [verified].** They bootstrap graph convolutional networks for ASD classification: an ensemble of GCNs over randomly perturbed population graphs [mechanism from memory]. Sources: [arXiv 1704.07487](https://arxiv.org/abs/1704.07487); [DOI record](https://api.crossref.org/works/10.1109%2FICASSP.2019.8683547)
- **Bechler-Speicher, Amos, Gilad-Bachrach, Globerson, ICML 2024 [verified].**
  - GNNs "tend to overfit the given graph-structure". On a synthetic Sum task a GNN reached about 94.5% with the given graph versus about 97.5% on empty graphs.
  - Making graphs more regular (lower degree coefficient of variation) improved robustness and accuracy.
  - They recommend always trying an empty-graph (DeepSets) baseline.
  - Sources: [PMLR](https://proceedings.mlr.press/v235/bechler-speicher24a.html); [arXiv 2309.04332](https://arxiv.org/pdf/2309.04332.pdf)

### Inferences
- **The recipe catalogue assumes a separate imaging modality.** The four ways phenotypes become edges are: (1) Kronecker or threshold agreement on categorical or binned phenotypes (Parisot; MGMC per-phenotype graphs); (2) learned pairwise encoders (PAE); (3) learned latent graphs (DGM); (4) cross-category constraints (B2P-GL). All of them assume node features come from another modality (connectivity).
- **With phenotypes as node features, edges cannot add new information.** The graph can only add three things:
  - transductive smoothing, that is, imputation;
  - nonlinear locality;
  - uncertainty estimates.

  This matches the project's finding that FP imputation, not label homophily (0.574), explains the graph's value.
- **Several literature ideas are already covered by tried methods.** PAE ≈ the NCA-learned metric. Parisot-style agreement ≈ the context graph (neutral). DGM ≈ label-free graph structure learning.
- **Four ideas remain, each mapped to a candidate:**
  - multiplex per-construct graphs with partial-view fusion (MGMC → C4);
  - MC edge-dropout uncertainty (EV-GCN → C5);
  - graph bagging (Anirudh → C8);
  - cross-site edges as a site-confound ablation (B2P-GL → a C4 variant).
- **Published ABIDE accuracies are not comparable.** The ~70–87% figures depend on imaging connectomes, so they should not be quoted as reference points for a phenotype-only ceiling.

### Gaps
- Within the search budget I found no ABIDE population-graph paper that uses only phenotypes and no imaging.
- InceptionGCN (Kazi et al., IPMI 2019) and hypergraph or multi-graph-fusion ABIDE papers were not verified in this session.
- Parisot's exact edge formula (the similarity kernel and the age threshold) was not re-fetched.

---

## 2. Graph feature imputation advances 2023–2026, beyond PCFI and Propagate & Inject

### Takeaway
Work after 2023 moved in three directions:
- **Confidence- and distance-aware propagation:** PCFI (ICLR 2023), and FSD-CAP's fractional transition sharpening plus ring-wise expansion (ICLR 2026).
- **Fixing FP's degenerate low-variance channels:** Propagate & Inject (ICML 2025).
- **Replacing propagation with structure-conditioned probabilistic imputation when missingness clusters on the graph:** PEMix (arXiv, Oct 2026).

PEMix is the most relevant here: ABIDE missingness is clustered by site, and PEMix's whole argument is that FP degrades in exactly that regime.

### Cited Findings
- **FP (Rossi et al., LoG 2022).** arXiv 2111.12128 appeared in search results; title and venue are from memory. Source: [arXiv 2111.12128](https://arxiv.org/pdf/2111.12128.pdf)
- **PCFI, "Confidence-Based Feature Imputation for Graphs with Partially Known Features" (Um et al., ICLR 2023) [verified].**
  - Mechanism [from memory]: a channel-wise pseudo-confidence that decays geometrically with the shortest-path distance to the nearest node where that channel is observed. It drives a channel-wise inter-node diffusion followed by a node-wise inter-channel propagation.
  - Sources: [arXiv 2305.16618](https://arxiv.org/abs/2305.16618v1); [ICLR page](https://iclr.cc/virtual/2023/poster/10725)
- **Propagate and Inject (Um, Kim, Park, Lim, Ahn, Park; ICML 2025, PMLR 267:60530–60560) [verified].**
  - Existing propagation methods "produce channels with nearly identical values within each channel", and "these low-variance channels contribute very little to performance".
  - The fix is a "synthetic feature propagation scheme" that raises variance in those channels. The code link is github.com/daehoum1/fisf. The injection details were not read.
  - Source: [PMLR](https://proceedings.mlr.press/v267/um25a.html)
- **FSD-CAP (Qiao et al., accepted at ICLR 2026) [verified].**
  - Fractional operator A^γ_ij = A_ij^γ / Σ_k A_ik^γ, which "interpolates between uniform averaging and nearest-neighbor routing".
  - Diffusion expands layer by layer from observed nodes, by shortest-path ring, with a retention update.
  - A class-aware propagation step uses GCN pseudo-labels, a neighborhood label-entropy confidence, and class anchors.
  - At a 99.5% missing rate: 80.06% (structural missingness) and 81.01% (uniform) average node-classification accuracy, versus 81.31% with full features. PCFI scored 76.39% under structural missingness.
  - Quote: "Nodes closer to observed features are imputed more accurately".
  - Source: [arXiv 2601.18938](https://arxiv.org/html/2601.18938v1)
- **PEMix: "When Missingness Follows the Graph: Beyond Feature Propagation for Missing Features" (Chialà, Ferrini, Longa, Lepri, Bianchi, Jaeger, Lachi; arXiv 2610.18113) [verified].**
  - Under "Recursive Transmission" (missingness that grows along edges), FP imputes x̂_M = (I − Â_MM)⁻¹ Â_MO x_O, whose rank is at most |∂_O M| (the size of the observed boundary).
  - On TADPOLE, the average macro-F1 AUC of FP, PCFI and FISF is 0.725 under this regime, versus 0.754 under uniform MCAR.
  - PEMix conditions a Gaussian mixture on Laplacian-eigenvector positional encodings: γ_ik ∝ π_k q(p_i | k) ∏_{j∈Ω_i} N(X_ij | μ_kj, σ²_kj). It marginalizes moments through the first GNN layer, is EM-initialized, and is then trained jointly with the GNN.
  - TADPOLE results under recursive transmission: PEMix 0.8243 vs FP 0.7254, PCFI 0.7272, FISF 0.7232.
  - Adding positional encodings to the propagation methods "does not close the gap"; the authors attribute the gains to "using structural information to condition the missing-feature distribution".
  - Stated limitations: diagonal mixture covariances and a fully observed graph.
  - Source: [arXiv 2610.18113](https://arxiv.org/pdf/2610.18113)
- **GCNmf (Taguchi, Liu, Murata; Future Generation Computer Systems 2021) [verified].**
  - Mechanism [from memory]: missing features are represented by a Gaussian mixture, and the expected first-layer activation is computed analytically.
  - PEMix lists GCNmf as a probabilistic baseline; it was best on the PV-US natural-missingness dataset (MAE 11.99).
  - Sources: [arXiv 2007.04583](https://arxiv.org/abs/2007.04583); [PDF at author site](https://staff.aist.go.jp/xin.liu/files/Software/taguchi-gcnmf-fgcs/paper.pdf)
- **GRAFENNE (Gupta et al., ICML 2023) [verified].** It handles heterogeneous and dynamic feature sets, and FSD-CAP uses it as a baseline. Sources: [PMLR](https://proceedings.mlr.press/v202/gupta23b.html); [code](https://github.com/data-iitd/Grafenne)

### Inferences
- **Four things could be layered on FP here:**
  1. Structure-conditioned probabilistic conditionals that also supply variances to the GP's expected kernel (PEMix idea → C2).
  2. A matrix-normal Gaussian Markov random field (GMRF) that combines FP with the EM feature covariance. Its conditional mean has the closed form "EM regression from the subject's own observed features + shrunken graph-average of neighbors' EM residuals" (C1).
  3. Pseudo-confidence features and low-variance-channel handling (PCFI/P&I → C13).
  4. Analytic uncertainty propagation into a simple graph classifier (GCNmf → C11).
- **FSD-CAP's class-aware step is not recommended.** It rewrites features using pseudo-labels. Applied to train nodes it would leak labels into features unless cross-fitted, and with homophily 0.574 it is unlikely to help.
- **ABIDE's site-clustered missingness matches PEMix's recursive-transmission regime.** Imputation benchmarks that mask uniformly at random will overrate FP. Label-free selection of imputers should use site × construct block masking.

### Gaps
- PEMix is a preprint with no stated venue; I did not verify code availability.
- I found no 2023–2026 graph-ML paper on proper multiple imputation (posterior sampling) for FP. C1's Gibbs sampler fills this gap from classical GMRF statistics.
- PCFI's exact equations and P&I's injection mechanism were not re-fetched.

---

## 3. Bipartite subject–feature graphs, hypergraph tabular models, and variables-as-nodes models: are tiny versions feasible for n=1112?

### Takeaway
- **Bipartite models** (GRAPE, IGRM, GRAFENNE, MUSE) represent each observation as an edge of a subject–feature (or patient–modality) bipartite graph. They therefore handle missingness natively and never need a subject graph built from incomplete data.
- **Variables-as-nodes models** (IGNNet, T2G-Former) and **multiplex or hypergraph tabular models** (TabGNN, PET) exist but were designed for larger n.
- **Tiny GRAPE-style models are computationally trivial here:** about 25k observed entries, full-batch in JAX on CPU. With only 222 labels, though, their best role is as a label-free imputer or embedding, not as the classifier.

### Cited Findings
- **GRAPE (You, Ma, Ding, Kochenderfer, Leskovec; NeurIPS 2020) [verified].** Observations and features form a bipartite graph; imputation is edge-level prediction and the downstream label is node-level prediction [mechanism from memory]. Sources: [arXiv 2010.16418](https://arxiv.org/abs/2010.16418); [project page](https://snap.stanford.edu/grape); [NeurIPS](https://neurips.cc/virtual/2020/poster/18012)
- **IGRM, "Data Imputation with Iterative Graph Reconstruction" (Zhong et al., AAAI 2023) [verified].** It adds an iteratively re-estimated sample–sample "friend" graph to the bipartite graph [mechanism from memory]. Sources: [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26348); [arXiv 2212.02810](https://arxiv.org/abs/2212.02810v2)
- **GRAFENNE (ICML 2023) [verified].** Designed for heterogeneous and dynamic feature sets. Sources: [PMLR](https://proceedings.mlr.press/v202/gupta23b.html); [code](https://github.com/data-iitd/Grafenne)
- **MUSE, "Multimodal Patient Representation Learning with Missing Modalities and Labels" (Wu et al., ICLR 2024) [verified].** Mechanism [from memory]: a patient–modality bipartite graph with contrastive learning. Sources: [paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/f49d76cf84df83a611883c621c96d2d9-Paper-Conference.pdf); [mlanthology](https://mlanthology.org/iclr/2024/wu2024iclr-multimodal)
- **M3Care, "Learning with Missing Modalities in Multimodal Healthcare Data" (KDD 2022) [verified].** Mechanism [from memory]: it computes per-modality patient similarity on the available modalities and imputes missing-modality representations from similar patients. Source: [arXiv 2210.17292](https://arxiv.org/abs/2210.17292v1)
- **TabGNN: Multiplex Graph Neural Network for Tabular Data Prediction (arXiv 2021) [verified].** Source: [arXiv 2108.09127](https://arxiv.org/abs/2108.09127); [code](https://www.github.com/AutoML-4Paradigm/TabGNN)
- **PET, "Learning Enhanced Representation for Tabular Data via Neighborhood Propagation" (Du et al., NeurIPS 2022) [verified].** It builds a hypergraph over retrieved neighbor rows [mechanism from memory]. Sources: [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67e79c8e9b11f068a7cafd79505175c0-Abstract.html); [arXiv 2206.06587](https://arxiv.org/pdf/2206.06587)
- **IGNNet, "Interpretable Graph Neural Networks for Tabular Data" (Alkhatib et al., ECAI 2024 / IOS Press FAIA) [verified].** Sources: [arXiv 2308.08945](https://arxiv.org/html/2308.08945v3); [IOS Press](https://ebooks.iospress.nl/pdf/doi/10.3233/FAIA240697)
- **T2G-Former (Yan et al., AAAI 2023) [verified].** Source: [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26272)
- **GNN4TDL survey, "Graph Neural Networks for Tabular Data Learning: A Survey with Taxonomy and Directions" (Li et al., 2024) [verified].** Source: [arXiv 2401.02143](https://arxiv.org/abs/2401.02143)

### Inferences
- **Size is not a constraint.** The graph has 1112 subject nodes and 37 numeric-feature nodes. If about 60% of entries are observed, that is roughly 25k edges (50k directed). With hidden size 32 and 3 layers, 2,000 full-batch epochs should take about 1–2 minutes on CPU in JAX using `jax.ops.segment_sum`.
- **Fit to ABIDE.** Instruments differ by site (WISC-IV only at a few sites; different IQ test types), which is GRAFENNE's "heterogeneous feature set" setting. The bipartite formulation avoids the chicken-and-egg problem of building a kNN graph from imputed data.
- **Variables-as-nodes needs a fixed graph at this n.** Learning a feature graph with 222 labels (T2G-Former) is over-parameterized. The feasible version is a fixed, LLM-elicited construct graph used as a coefficient prior (C9).
- **Hypergraphs are an ablation, not a lead.** Site and test type give natural hyperedges, but the "context graph" was already neutral, so hypergraph smoothing belongs as an ablation within C4.

### Gaps
- I verified no tabular-hypergraph model that handles missing data at small n. Table2Graph (IJCAI 2022) was not verified.
- GRAPE's headline numbers (which I recall as about 20% lower imputation MAE and about 10% lower label-prediction MAE on UCI datasets) were not re-verified.

---

## 4. Graph construction under missingness: expected distances, construct-balanced and Mahalanobis metrics, multiplex graphs, and ensembling over graph hyperparameters

### Takeaway
- **Supported by literature:**
  - computing expected distances under a conditional Gaussian or Gaussian-mixture model of the missing entries (Eirola et al. 2013/2014);
  - per-view affinity normalization averaged over only the views both subjects have (NEMO 2019; M3Care 2022);
  - one graph per meta-feature (MGMC).
- **Not found:**
  - any evaluation of construct-balanced or Mahalanobis metrics for building population graphs;
  - any Bayesian model averaging over (k, metric) in medical population graphs.

  The nearest evidence is the bootstrapped-graph GCN ensemble on ABIDE (2019) and the TMLR 2024 verdict that graph construction is the bottleneck.

### Cited Findings
- **Eirola, Doquire, Verleysen, Lendasse, "Distance estimation in numerical data sets with missing values" (Information Sciences 2013) [verified title/authors/venue via dblp].** It estimates expected (squared) distances using a conditional Gaussian model of the missing values [the formula E‖x_i − x_j‖² = ‖E x_i − E x_j‖² + tr Var(x_i) + tr Var(x_j) is from memory]. Sources: [dblp](https://dblp.uni-trier.de/rec/journals/isci/EirolaDVL13.html); [record](https://www.bohrium.com/paper-details/distance-estimation-in-numerical-data-sets-with-missing-values/813233807908929537-2453)
- **Eirola, Lendasse, Vandewalle, Biernacki, "Mixture of Gaussians for Distance Estimation with Missing Data" [verified title].** The Neurocomputing 2014 venue is from memory. Source: [listing](https://scholarsmine.mst.edu/engman_syseng_facwork/1361)
- **A toolbox exists:** "Toolbox for Distance Estimation and Cluster Validation on Data With Missing Values". I did not check its language or contents. Source: [PDF](https://jyx.jyu.fi/bitstream/123456789/79601/1/Toolbox_for_Distance_Estimation_and_Cluster_Validation_on_Data_With_Missing_Values.pdf)
- **NEMO, "cancer subtyping by integration of partial multi-omic data" (Rappoport & Shamir, Bioinformatics 2019) [verified].** Mechanism [from memory]: per-omic relative kNN affinities are averaged only over the omics measured in both samples. Source: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6748715)
- **Other construction-related findings already cited above:**
  - MGMC uses one graph per meta-feature ([arXiv](https://arxiv.org/pdf/2005.06935)).
  - Mueller et al. say construction is "the performance bottleneck" ([PDF](https://push-zb.helmholtz-munich.de/deliver.php?id=41306)).
  - Bechler-Speicher et al. find regular graphs more robust ([PMLR](https://proceedings.mlr.press/v235/bechler-speicher24a.html)).
  - Anirudh & Thiagarajan use bootstrapped graph ensembles for ASD ([arXiv](https://arxiv.org/abs/1704.07487)).
  - PEMix shows clustered missingness makes FP low-rank ([arXiv](https://arxiv.org/pdf/2610.18113)).

### Inferences
- **The current metric has two defects.** The nan-Euclidean distance (scikit-learn rescales the squared distance over observed coordinates by total/present count; from memory of the docs) ignores imputation uncertainty and lets a few observed coordinates stand for all of them. Because FIQ, VIQ and PIQ are nearly collinear, IQ counts about 3×.
- **The C3 fix.** A block-whitened, construct-balanced expected distance corrects both defects. Its tr(W S_j) term also makes the metric prefer well-observed donors.
- **Partial-data-aware alternative.** Multiplex per-construct graphs with NEMO-style averaging over jointly observed constructs (C4). Leave-one-construct-out graphs also stop a variable's own imputed value from choosing its donors.
- **Ensembling over (k, metric) (C8) is variance reduction plus a diagnostic.** That k=20 beat k=10 suggests smoother graphs help, which fits an imputation-driven mechanism.

### Gaps
- I found no direct evidence for Mahalanobis or construct-balanced kNN in population graphs.
- I found no verified work on Bayesian model averaging over graph hyperparameters for medical population graphs. Evidence-based learning of graph hyperparameters for semi-supervised learning (Kapoor et al., NIPS 2005) is [unverified].

---

## 5. Graph + gradient-boosting hybrids beyond EBBS/BGNN: what TabGraphs found

### Takeaway
TabGraphs (arXiv 2409.14500; NeurIPS 2024 Table Representation Learning workshop) reports four findings:
- Appending simple neighbor-feature aggregation (NFA: mean, max and min for numerical features, mean for binary and one-hot features, plus degree) to GBDT or MLP inputs is a strong baseline.
- The specialized hybrids BGNN and EBBS "failed to produce results competitive with vanilla GNNs or even graph-agnostic tabular models on almost all of our datasets".
- Unsupervised DeepWalk embeddings helped only on road-network datasets.
- PageRank and Laplacian positional encodings were not tested, as far as the text I read shows.

### Cited Findings
- **TabGraphs (Bazhenov, Platonov, Prokhorenkova) [verified].**
  - NFA for numerical features uses mean, max and min; binary features use the mean; categorical features are one-hot then averaged; degree is appended.
  - LightGBM rose from 48.49 to 57.99 AP on tolokers-tab, and MLP-PLR from 71.02 to 81.35 accuracy on hm-categories.
  - DeepWalk gave large gains on city-roads-M and city-roads-L.
  - PLR numerical embeddings "often improve the performance of GNNs" (GCN AP 84.92 → 88.80 on questions-tab).
  - The authors suspect BGNN and EBBS were "over-engineered" for the small, flawed datasets used in earlier work.
  - Sources: [arXiv html v2](https://arxiv.org/html/2409.14500v2); [NeurIPS 2024 TRL workshop listing](https://neurips.cc/virtual/2024/103173)
- **BGNN, "Boost then Convolve" (Ivanov & Prokhorenkova).** The arXiv ID is verified via search; the ICLR 2021 venue is from memory. Source: [arXiv 2101.08543](https://arxiv.org/pdf/2101.08543)

### Inferences
- **The current features are already an NFA-mean variant.** The TabGraphs-consistent extensions of [FP(X), ÂFP(X)] are max, min and std over *observed* neighbors, per-feature observedness counts, and degree (C7).
- **The project's results agree with TabGraphs.** EBBS and Laplacian-regularized boosting were neutral or negative here, as TabGraphs would predict.
- **Use positional encodings inside imputation, not in the classifier.** Label-free PEs are unlikely to help the GBDT directly, because the graph's value here comes from imputation. Their better use is to condition the imputation model (C2), as PEMix does.

### Gaps
- TabGraphs reports trying centrality and substructure-count features, but the text I read gave no results for them.
- I found no study of graph-derived GBDT features on small (n≈1k) medical tabular data.

---

## 6. Graph-based uncertainty for selective prediction

### Takeaway
Graph uncertainty quantification offers three cheap tools that respect the label protocol:
- **Evidence propagation** (GKDE, NeurIPS 2020; Graph Posterior Network, NeurIPS 2021). It separates "no labeled evidence nearby" (vacuity / epistemic uncertainty) from "conflicting evidence" (dissonance / aleatoric uncertainty).
- **Multi-scale graph energy** (GEBM, NeurIPS 2024).
- **Diffusion of conformal nonconformity scores** (DAPS, ICML 2023), which keeps finite-sample coverage under transductive exchangeability.

EV-GCN's Monte-Carlo edge dropout is the ABIDE-specific precedent.

### Cited Findings
- **Graph Posterior Network (Stadler et al., NeurIPS 2021) [verified].** Mechanism [from memory]: per-class normalizing-flow densities in a latent space become pseudo-counts, which are propagated by personalized PageRank (APPNP-style) into Dirichlet posteriors. Sources: [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/95b431e51fc53692913da5263c214162-Abstract.html); [arXiv 2110.14012](https://arxiv.org/abs/2110.14012v1); [project/code page](https://cs.cit.tum.de/daml/graph-postnet)
- **"Uncertainty Aware Semi-Supervised Learning on Graph Data" (GKDE; Zhao et al., NeurIPS 2020) [verified].** Mechanism [from memory]: a Dirichlet prior is built from a graph-distance kernel to labeled nodes, and uncertainty is decomposed into vacuity and dissonance. Sources: [NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/968c9b4f09cbb7d7925f38aea3484111-Abstract.html); [arXiv 2010.12783](https://arxiv.org/abs/2010.12783v2)
- **"Conformal Prediction Sets for Graph Neural Networks" (DAPS; Zargarbashi, Antonelli, Bojchevski, ICML 2023) [verified].** Mechanism [from memory]: nonconformity scores are diffused over the graph before split-conformal calibration. Source: [PMLR](https://proceedings.mlr.press/v202/h-zargarbashi23a.html)
- **Similarity-Navigated Conformal Prediction for GNNs [title verified only].** Source: [arXiv 2405.14303](https://arxiv.org/html/2405.14303v1)
- **"Energy-based Epistemic Uncertainty for Graph Neural Networks" (Fuchsgruber, Wollschläger, Günnemann; NeurIPS 2024) [verified].** Sources: [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3cd50f2922b7adaaa9e5113e35bae095-Abstract.html); [arXiv 2406.04043](https://www.arxiv.org/pdf/2406.04043); [project](https://cs.cit.tum.de/daml/gebm)
- **EV-GCN MCED.** T = 128 edge-dropout passes, with mean predictive entropy as the uncertainty score. Source: [ar5iv](https://ar5iv.labs.arxiv.org/html/2009.02759)
- **Survey: "Uncertainty Quantification on Graph Learning: A Survey" [title only].** Source: [arXiv 2404.14642](https://arxiv.org/pdf/2404.14642)

### Inferences
- **The useful signals are dissonance and vacuity, not graph label evidence.** With homophily 0.574, graph-propagated label evidence is weak. Two signals are worth testing:
  - dissonance, which flags mixed-label neighborhoods (the persistent high-IQ/low-motion ASD vs low-IQ/high-motion TC zones);
  - vacuity or epistemic uncertainty, which flags rare site or test-type pockets.

  Recipe in C5.
- **Calibration consumes validation labels, and the report must say so.** Conformal thresholds calibrated on validation fall under "model selection", but this should be disclosed explicitly.

### Gaps
- I found no study of selective prediction for ABIDE phenotypes.
- A paper on uncertainty for heterophilic graphs ([arXiv 2505.22152](https://ar5iv.labs.arxiv.org/html/2505.22152)) was seen but not read.

---

## 7. Ranked candidate methods (main deliverable): 12 testable graph-based methods with implementation recipes

### Takeaway
The top four candidates use the graph where it has actually shown value — imputation and uncertainty — and feed the existing best models (the construct-wise GP and the monotone XGB) rather than replacing them:
1. Kronecker / matrix-normal GMRF "graph-EM" imputation;
2. an expected, construct-balanced Mahalanobis graph;
3. structure-conditioned Gaussian-mixture imputation with a mixture-expected GP kernel;
4. graph-evidential selective prediction with diffusion conformal sets.

Realistic primary-metric effects are within ±1 percentage point. They are detectable only with paired 20-seed analyses.

### Cited Findings
- All sources are given per candidate below and in sections 1–6. Verification status is marked per citation.

### Inferences

#### Summary ranking (N = novelty 1–5, P = plausibility 1–5; ties broken by cost)

| Rank | Candidate | N | P | N×P | Relation to pipeline | Labels used |
|---|---|---|---|---|---|---|
| 1 | C1 Graph-EM: matrix-normal GMRF imputation (FP ⊗ EM) with Gibbs multiple imputation | 4 | 3 | 12 | On top (replaces FP and EM conditionals) | none (imputation) |
| 2 | C3 Expected, construct-balanced Mahalanobis kNN graph | 3 | 4 | 12 | On top (replaces graph construction) | none |
| 3 | C2 Structure-conditioned GMM (PEMix-style) + mixture expected-RBF GP | 4 | 3 | 12 | On top | none (imputation) |
| 4 | C5 Graph-evidential selective prediction (GKDE/GPN-lite) + DAPS conformal sets | 4 | 3* | 12 | On top | train (evidence), val (calibration) |
| 5 | C4 Multiplex per-construct graphs with partial-view (NEMO) fusion + leave-one-construct-out FP | 3 | 3 | 9 | On top (replaces single graph) | none |
| 6 | C13 Confidence-aware FP variants (PCFI confidence, FSD sharpening, P&I low-variance channel handling) | 3 | 3 | 9 | On top | none |
| 7 | C8 Graph ensembles / BMA over (k, metric) + additive graph-kernel GP block as a "graph evidence" test | 3 | 3 | 9 | On top | train, val (weights) |
| 8 | C6 GRAPE/IGRM-lite bipartite subject–feature GNN in JAX | 4 | 2 | 8 | On top (imputer) or replace | none (pretrain), train (head) |
| 9 | C11 Uncertainty-propagating SGC-probit (GCNmf-style expected activations) | 3 | 2 | 6 | Replace / extra ensemble member | train |
| 10 | C9 LLM-elicited feature (variables-as-nodes) graph → Laplacian-regularized coefficients / IGNNet-lite | 3 | 2 | 6 | Replace / ensemble member | train |
| 11 | C7 TabGraphs-style NFA+ features for XGB | 2 | 3 | 6 | On top | none (features) |
| 12 | C12 Label-aware learned population graph (EV-GCN PAE / DGM), as a negative control | 1 | 1 | 1 | Replace | train |

\*For C5, plausibility refers to selective-prediction endpoints (AURC, accuracy at fixed coverage), not full-coverage accuracy.

Notation for all recipes:
- X: n×d numeric phenotypes. Skewed QC and motion metrics are log1p- or rank-Gauss-transformed, then standardized using all-subject observed means and SDs (label-free).
- O_i / U_i: the observed / missing feature sets of subject i.
- (μ, Σ): the project's EM-Gaussian estimate.
- Per-subject EM conditionals: m_i (observed entries kept), and S_i, which is zero on observed rows and columns and equals Σ_UU − Σ_UO Σ_OO⁻¹ Σ_OU on the missing block.
- A: symmetric label-free kNN adjacency; D = diag(A·1); L = D − A.
- Constructs c: demographics, IQ {FIQ, VIQ, PIQ}, WISC (14), anatomical QC (6), functional QC / motion (10).
- "Block holdout" (label-free model selection used repeatedly below):
  1. Hide about 10% of the observed (site × construct) blocks entirely. Repeat R = 5 times.
  2. Impute and score Gaussian NLL or RMSE on the hidden entries.

  This mimics site-structured missingness; PEMix showed that uniform masks are over-optimistic.

---

#### C1. Graph-EM: matrix-normal GMRF imputation (subject-graph precision ⊗ feature precision) with Gibbs multiple imputation

1. **Name.** Graph-EM / Kronecker GMRF conditional imputation, feeding the GP expected-RBF kernel and XGB.
2. **Citations.**
   - Allen & Tibshirani, "Transposable regularized covariance models with an application to missing data imputation," Annals of Applied Statistics 2010 [verified]: [arXiv 0906.3465](https://arxiv.org/pdf/0906.3465); [DOI](https://dx.doi.org/10.1214/09-AOAS314). Matrix-variate normal with row and column covariances, used for imputation.
   - FP (Rossi et al., LoG 2022): [arXiv 2111.12128](https://arxiv.org/pdf/2111.12128.pdf) (title/venue from memory).
   - MGMC (graph Dirichlet smoothness + reconstruction): [arXiv 2005.06935](https://arxiv.org/pdf/2005.06935) [verified].
   - PEMix's rank bound for FP under clustered missingness: [arXiv 2610.18113](https://arxiv.org/pdf/2610.18113) [verified].
   - PCFI's inter-channel step as motivation: [arXiv 2305.16618](https://arxiv.org/abs/2305.16618v1) [verified].
3. **Core idea.**
   - Model the centered phenotype matrix Z (n×d) as matrix-normal. Its subject precision is the label-free graph Laplacian, Ω_s = τ(D − A) + εI. Its feature precision is the regularized EM inverse covariance, Ω_f = (Σ + λI)⁻¹.
   - The conditional distribution of the missing entries interpolates between the project's two imputation engines:
     - ε → 0 with Ω_f = I recovers FP (harmonic, random-walk average);
     - τ = 0 recovers the current EM-Gaussian conditional.
   - The Gibbs full conditional of subject i's missing block has an interpretable mean: x̂_{i,U} = B_i z_{i,O} + κ_i · Σ_j (A_ij/d_i)(z_{j,U} − B_i z_{j,O}), where B_i = Σ_UO Σ_OO⁻¹ and κ_i = τd_i/(τd_i + ε). In words: the subject's own EM regression prediction, plus a shrunken average of its neighbors' residuals from the same regression. The graph only propagates site- or population-level deviations from the global psychometric regression.
4. **Why it fits.**
   - The graph's value is imputation.
   - IQ carries about 43% of the GP signal, and VIQ/PIQ are missing for about 16–18% of subjects, often site-wise.
   - EM ignores population structure, while FP ignores cross-feature identities such as FIQ ≈ 0.54·VIQ + 0.56·PIQ − 9.7.
   - Under site-clustered missingness FP's information is bounded by the observed boundary (PEMix). The Ω_f term supplies within-subject information that FP lacks.
   - It outputs per-subject Gaussian conditionals (m_i, S_i), which is exactly the GP's current input interface.
5. **Recipe.**
   ```
   # label-free; all 1112 subjects
   Z = X - mu  (observed entries), mask Obs
   A = kNN graph (k=20; ideally C3 metric), symmetric, weights w_ij; d = A.sum(1)
   Omega_s = tau*(diag(d) - A) + eps*I        # sparse n x n
   Omega_f = inv(Sigma_EM + lam*I)             # d x d
   # (a) joint conditional mean by CG (matrix-free; vec is column-major so (Of ⊗ Os)vec(V) = vec(Os V Of))
   def mv(u): V = zeros(n,d); V[U] = u; return (Omega_s @ V @ Omega_f)[U]
   rhs = -(Omega_s @ Z0 @ Omega_f)[U]          # Z0 = Z with zeros at U
   m_U = cg(LinearOperator((|U|,|U|), mv), rhs, M=blockJacobi)   # precond: ((Os)_ii * Of[Ui,Ui])^-1 per subject
   # (b) uncertainty + multiple imputation: block-Gibbs (exact for this GMRF)
   init Z[U] = m_U
   for sweep in 1..S (S=300, burn-in 50, thin 10):
     for i in permutation(n):
       P_i = (tau*d_i + eps) * Omega_f[Ui,Ui]
       r_i = (tau*d_i + eps) * Omega_f[Ui,Oi] @ z_i[Oi] - tau * sum_j A_ij * (Omega_f[Ui,:] @ z_j)
       z_i[Ui] ~ N(-solve(P_i, r_i), inv(P_i))
   per subject: m_i = sample mean, S_i = sample cov of missing block; keep M=20 draws as multiple imputations
   # (c) cheap approximation ("EM + FP-of-residuals", ~40 lines):
   #   e_ja = z_ja - E_EM[z_ja | z_{j, O_j \ a}] for observed (j,a); FP each channel of e over A;
   #   x̂_ia = m^EM_ia + kappa * ê_ia, kappa tuned by block holdout
   # hyperparameters tau/eps, lam, k: block holdout NLL (label-free)
   # downstream
   GP: replace EM (m_i, S_i) with Graph-EM (m_i, S_i) in the expected-RBF kernel; GP hypers by train marginal likelihood
   XGB: train on each of M imputations (train labels; val early stopping), average logits (Rubin-style pooling)
   controls: tau=0 (EM only = current), Omega_f=I (FP only), degree-matched random graph (placebo)
   ```
   Label usage: imputation is label-free. GP and XGB are fit on train labels. Validation is used only for early stopping and for choosing among variants.
6. **Expected effect and failure modes.**
   - Expected:
     - block-holdout imputation NLL at or below the better of EM and FP for VIQ, PIQ and handedness;
     - classification Δ of about 0 to +1 pp AUROC on the GP, concentrated in subjects missing VIQ/PIQ.
   - Failure modes:
     - Gaussian misspecification on skewed QC metrics (transform first);
     - missing-not-at-random by site: sites that never administered an instrument offer nothing to recover;
     - circularity if the graph is built from imputed values (use C3's expected distance);
     - ill-conditioning for tiny ε.
   - The earlier neutral results for stochastic FP multiple imputation and the graph-deformed kernel suggest limited headroom.
7. **N = 4, P = 3.**
8. **On top.** It replaces both FP and the EM conditionals with a single unified conditional.
9. **Packages.** numpy and scipy only (`scipy.sparse`, `scipy.sparse.linalg.cg`, `LinearOperator`). No maintained Python implementation was verified. About 150–250 lines.

---

#### C3. Expected, construct-balanced Mahalanobis kNN graph ("E-CBM graph")

1. **Name.** Expected construct-balanced Mahalanobis graph for FP and NFA.
2. **Citations.**
   - Eirola et al., Information Sciences 2013 [verified]: [dblp](https://dblp.uni-trier.de/rec/journals/isci/EirolaDVL13.html).
   - Eirola et al., "Mixture of Gaussians for Distance Estimation with Missing Data" [verified title]: [listing](https://scholarsmine.mst.edu/engman_syseng_facwork/1361).
   - Mueller et al., TMLR 2024 ("graph construction ... bottleneck") [verified]: [PDF](https://push-zb.helmholtz-munich.de/deliver.php?id=41306).
   - Bechler-Speicher et al., ICML 2024 (regular graphs more robust) [verified]: [PMLR](https://proceedings.mlr.press/v235/bechler-speicher24a.html).
3. **Core idea.** Replace the nan-Euclidean distance with the expected squared distance under the EM conditionals, using a block-diagonal metric. The metric whitens within each construct and gives each construct equal total weight. This removes the 3× IQ weighting and accounts for imputation uncertainty. Its per-candidate trace term makes neighbor selection prefer well-observed donors, which reduces "blind leading the blind" imputation.
4. **Why it fits.**
   - The IQ triple is near-collinear.
   - Missingness is heavy and site-structured. nan-Euclidean picks neighbors of IQ-missing subjects from a few rescaled coordinates.
   - k=20 > k=10 suggests that graph quality and smoothness matter.
5. **Recipe.**
   ```
   EM (all subjects, label-free) -> m_i, S_i
   W = blockdiag_c( (1/|c|) * inv(Sigma_cc + lam_c I) )          # construct-balanced Mahalanobis
       # alt: W_c = (1/|c|) diag(1/sigma_a^2)                    # construct-balanced Euclidean
   t_i = trace(W @ S_i)
   D_ij = (m_i - m_j)^T W (m_i - m_j) + t_i + t_j               # E[(x_i-x_j)^T W (x_i-x_j)], x_i ⟂ x_j
   kNN on D (k in {10,20,40}); A = max(A, A^T)
   weights: w_ij = exp(-D_ij / (s_i s_j)), s_i = sqrt(D to 7th neighbour)   # or binary
   hubness control: cap in-degree (e.g., <= 3k) or mutual-kNN ∪ 1-NN (keeps connectivity, lowers degree CV)
   downstream identical to baseline: FP -> [FP(X), Â FP(X)] -> XGB depth 3 (train labels, val early stop)
   variants: {nan-euclid, CB-Euclid, CB-Mahal, CB-Mahal+trace} x k; select by block-holdout imputation NLL
            (label-free) and confirm on val AUROC
   diagnostics: same-site neighbour rate, degree CV / max in-degree, label homophily on train–train edges only
   ```
   Note: t_i is constant within row i, so it does not change i's own neighbor ranking. t_j does change it, favoring well-observed donors.

   Label usage: the graph is label-free. Downstream XGB uses train labels, with validation for early stopping and selection.
6. **Expected effect and failure modes.**
   - Expected: +0 to +1.5 pp AUROC on graph-XGB (baseline 0.670), and better FP features for the ensemble. The net effect on the 0.712 ensemble is uncertain.
   - Failure modes:
     - heavy-tailed QC metrics dominating the Mahalanobis distance (transform first);
     - well-observed subjects becoming hubs because of the t_j term (cap in-degree);
     - IQ-heavy neighbors may actually have been *good* donors for IQ imputation. C4's leave-one-construct-out graphs address this trade-off.
   - Whitening the IQ block makes the VIQ−PIQ discrepancy axis count as much as general IQ. Whether that helps is empirical.
7. **N = 3, P = 4.**
8. **On top.** It replaces only the graph-construction step, so it can be paired directly against the baseline.
9. **Packages.** numpy/scipy, about 80 lines. Eirola's toolbox exists (link above; language not checked).

---

#### C2. Structure-conditioned Gaussian-mixture imputation (PEMix-style) + mixture expected-RBF GP kernel

1. **Name.** Positional-encoding-conditioned GMM conditionals ("PE-GMM") for the GP and XGB.
2. **Citations.**
   - PEMix, Chialà et al., arXiv 2610.18113 (2026) [verified]: [arXiv](https://arxiv.org/pdf/2610.18113).
   - GCNmf, Taguchi, Liu, Murata, FGCS 2021 [verified]: [arXiv 2007.04583](https://arxiv.org/abs/2007.04583).
   - Eirola et al., MoG distance with missing data [verified title]: [listing](https://scholarsmine.mst.edu/engman_syseng_facwork/1361).
3. **Core idea.**
   - Fit a Gaussian mixture over [phenotypes, p_i], where p_i are the first m Laplacian eigenvectors of the label-free graph. The p_i are always observed.
   - Responsibilities therefore combine "where the subject sits in the population graph" with its observed phenotypes. Missing entries receive a mixture conditional.
   - The mixture plugs into the GP's expected-RBF kernel in closed form (K² Gaussian–Gaussian terms). The responsibilities γ_ik become label-free XGB features.
   - PEMix showed this beats FP, PCFI and FISF when missingness clusters on the graph, and that adding PEs to FP does not close the gap.
4. **Why it fits.** ABIDE missingness is site-clustered (handedness 33% observed, VIQ/PIQ, WISC at a few sites), which is PEMix's recursive-transmission regime. Mixture components can capture site and test-type regimes, such as WISC-IV pediatric sites versus WASI adult sites. The full or block covariances proposed here go beyond PEMix's stated diagonal-covariance limitation and keep the IQ identity.
5. **Recipe.**
   ```
   P = first m=6..10 nontrivial eigvecs of L_sym of label-free kNN graph (k=20), standardized; y_i = [x_i, p_i]
   EM for GMM with missing data, K in {1,2,3,4}; covariance = full with shrinkage toward diag, or construct-block-diagonal
     E: gamma_ik ∝ pi_k N(y_iO | mu_kO, Sigma_kOO)
        m_ik = mu_kU + Sigma_kUO Sigma_kOO^-1 (y_iO - mu_kO);  S_ik = Sigma_kUU - Sigma_kUO Sigma_kOO^-1 Sigma_kOU
     M: pi_k = mean_i gamma_ik; mu_k = sum_i gamma_ik ŷ_ik / sum_i gamma_ik
        Sigma_k = sum_i gamma_ik [(ŷ_ik - mu_k)(ŷ_ik - mu_k)^T + S̃_ik] / sum_i gamma_ik
   select K, shrinkage by block-holdout NLL (label-free) or BIC
   controls: K=1 (= current EM); "site-conditioned EM" (gamma fixed by site one-hot) to test whether graph PEs add
             anything beyond site
   GP, per construct c (RBF with lengthscales Lambda_c, variance s_c^2):
     E[k_c(x_i, x_j)] = sum_k sum_l gamma_ik gamma_jl * s_c^2 * |I + Lambda_c^-1 C|^-1/2 * exp(-0.5 Δ^T (Lambda_c + C)^-1 Δ)
        with Δ = m_ik,c - m_jl,c, C = S_ik,c + S_jl,c ; diagonal entries i=j: s_c^2 ; hypers by train marginal likelihood
   XGB: features [mixture conditional mean, gamma_i·]
   ```
   Label usage: the mixture is label-free. The GP and XGB use train labels; validation is for selection and early stopping.
6. **Expected effect and failure modes.**
   - Expected: an imputation gain where missingness is site-clustered; a classification Δ of about 0 to +1 pp.
   - Failure modes:
     - EM instability with K > 1 on 37 dimensions under heavy missingness (fall back to construct-wise mixtures);
     - components that simply equal sites, making the method equivalent to the site-conditioned control;
     - the expected kernel costs K² times more (trivial at n = 1112).
7. **N = 4, P = 3.**
8. **On top.** The graph enters only through the PEs; this could replace FP.
9. **Packages.** PEMix code availability was not verified. scikit-learn's `GaussianMixture` does not accept NaNs, so a custom numpy EM is needed (about 150 lines).

---

#### C5. Graph-evidential selective prediction + diffusion conformal sets

1. **Name.** GKDE/GPN-lite evidence plus DAPS conformal abstention on the label-free graph.
2. **Citations.**
   - GPN, Stadler et al., NeurIPS 2021 [verified]: [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/95b431e51fc53692913da5263c214162-Abstract.html).
   - GKDE, Zhao et al., NeurIPS 2020 [verified]: [NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/968c9b4f09cbb7d7925f38aea3484111-Abstract.html).
   - DAPS, Zargarbashi et al., ICML 2023 [verified]: [PMLR](https://proceedings.mlr.press/v202/h-zargarbashi23a.html).
   - GEBM, Fuchsgruber et al., NeurIPS 2024 [verified]: [arXiv](https://www.arxiv.org/pdf/2406.04043).
   - EV-GCN MCED [verified]: [ar5iv](https://ar5iv.labs.arxiv.org/html/2009.02759).
   - Mechanisms for GPN, GKDE and DAPS are from memory.
3. **Core idea.**
   - Use the graph to measure *how much labeled evidence supports each prediction*, not to classify.
   - Propagate class-wise pseudo-counts from train nodes to get a Dirichlet per node:
     - vacuity flags "no labeled evidence nearby";
     - dissonance flags "conflicting neighbors".
   - Diffuse conformal scores to form calibrated prediction sets.
   - Abstain when the set is not a singleton, or when evidence is low or conflicting. This is evaluated with risk–coverage curves.
4. **Why it fits.** The persistent errors (high-IQ/low-motion ASD; low-IQ/high-motion TC) live in mixed-label regions where dissonance should be high. Rare site or test-type pockets have low vacuity-evidence. Random splits make validation and test nodes exchangeable, which is what DAPS's coverage guarantee needs.
5. **Recipe.**
   ```
   base p_i = sigmoid(current-best ensemble logit) for all nodes (models trained on train only)
   (a) GKDE evidence: d_ij = BFS hop distance on label-free graph
       e_ic = sum_{j in train, y_j=c, j != i} exp(-d_ij^2 / (2 sigma^2))      # sigma ~ 1 hop
       alpha_i = 1 + e_i + kappa * [p_i, 1-p_i]                               # kappa >= 0 tuned on val
       S_i = sum_c alpha_ic; b_ic = (alpha_ic - 1)/S_i; vacuity v_i = 2/S_i; dissonance (binary) = 2*min(b_i0, b_i1)
   (b) GPN-lite: z_i = label-free PCA-8 embedding of standardized FP/C1 features
       Gaussian density p(z|c) on train nodes (shrinkage cov); beta_ic = N_c * p(z_i | c)
       Bbar = a * inv(I - (1-a) Â) @ B  (PPR, a = 0.1–0.2; dense solve OK at n=1112); alpha_i = 1 + Bbar_i;
       epistemic_i = 2 / sum_c alpha_ic
       (GEBM-style variant: energy E_i = -logsumexp(logit_i), diffused at several scales)
   (c) DAPS: s_i(y) = 1 - p_i(y); ŝ(y) = (1 - lam) s(y) + lam * D^-1 A s(y)
       qhat = ceil((n_val+1)(1-alpha))-th smallest of { ŝ_j(y_j) : j in val };  C_i = { y : ŝ_i(y) <= qhat }
   (d) MC graph dropout (EV-GCN-style, cheap): T=50 FP runs on 20%-edge-dropped graphs -> fixed trained XGB ->
       predictive entropy
   selective rule: predict iff |C_i| == 1, or iff g_i = |p_i - 0.5| * (1 - v_i) * (1 - diss_i) >= thr(val, target coverage)
   report on test: risk–coverage curve, AURC, accuracy @ 50/70/90% coverage, empirical coverage and singleton rate;
                   paired over 20 seeds vs the |p - 0.5| baseline score
   ```
   Label usage:
   - Train labels: evidence and densities.
   - Validation labels: λ, κ, thresholds and the conformal quantile.
   - Test: reporting only.
6. **Expected effect and failure modes.**
   - Expected: full-coverage accuracy is unchanged, with modest AURC and coverage-accuracy gains if dissonance or vacuity add information beyond |p − 0.5|.
   - Failure modes:
     - homophily 0.574 makes label evidence noisy;
     - the base probability may already dominate;
     - conformal coverage is marginal, not per subgroup (report subgroup coverage by sex, site and IQ band).
7. **N = 4, P = 3** (for selective endpoints).
8. **On top.**
9. **Packages.** numpy/scipy (about 150 lines). The GPN PyTorch code is linked from the [TUM DAML page](https://cs.cit.tum.de/daml/graph-postnet). DAPS and GKDE code was not verified; a reimplementation is easy.

---

#### C4. Multiplex per-construct graphs with partial-view (NEMO-style) fusion + leave-one-construct-out FP

1. **Name.** Partial-view multiplex graph ("NEMO graph") for imputation and multiplex NFA.
2. **Citations.**
   - NEMO, Rappoport & Shamir, Bioinformatics 2019 [verified; mechanism from memory]: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6748715).
   - M3Care, KDD 2022 [verified]: [arXiv](https://arxiv.org/abs/2210.17292v1).
   - MGMC, AIIM 2021 [verified]: [arXiv](https://arxiv.org/pdf/2005.06935).
   - TabGNN multiplex graph [verified]: [arXiv](https://arxiv.org/abs/2108.09127).
   - B2P-GL cross-category edges [verified]: [arXiv](https://arxiv.org/html/2506.16096v2).
3. **Core idea.**
   - Build one kNN affinity per construct, computed only among subjects who have that construct observed.
   - Fuse by averaging over the constructs that both subjects share (NEMO's partial-data rule).
   - To impute construct c, use the fusion of all *other* constructs. Donors are then chosen by evidence that is actually observed and is not the variable being imputed.
4. **Why it fits.**
   - Constructs have very different availability: WISC 5%, handedness 33%, BMI 8%, QC nearly complete.
   - A single graph is dominated by whichever block is observed and highest-dimensional.
   - MGMC, the closest medical precedent (one graph per meta-feature), found its gains mainly in imputation, which matches this project's finding.
5. **Recipe.**
   ```
   for construct c: O_c = {i : >= 50% of c's features observed (or >= 1)}
     D^c_ij on observed coordinates of c (block-whitened as in C3), i,j in O_c
     local scale eps_ij = (mean_{r in kNN_c(i)} D^c_ir + mean_{r in kNN_c(j)} D^c_jr + D^c_ij) / 3
     W^c_ij = exp(-(D^c_ij)^2 / (mu * eps_ij)), mu ~ 0.5
     S^c_ij = W^c_ij / sum_{r in kNN_c(i)} W^c_ir  if j in kNN_c(i) else 0 ;  S^c = (S^c + S^c^T)/2
   fusion: S_ij = sum_c S^c_ij / max(1, #{c : i,j in O_c})
   leave-one-construct-out: S^(-c) = fusion over constructs != c ; FP for c's channels on S^(-c)
   optional layers as ablations: context (Kronecker agreement on site/test type/eye; Parisot-style),
                                 cross-site layer (only edges between different sites; B2P-GL) for de-confounding
   outputs: imputed X̂ (label-free) + per-layer neighbour means [S^c X̂_IQ, S^c X̂_motion] for XGB
   select mu, k, layer set by block-holdout NLL (label-free); confirm on val AUROC
   ```
   Label usage: the graphs and imputation are label-free; downstream follows the usual protocol.
6. **Expected effect and failure modes.**
   - Expected: better imputation of motion/QC and handedness from non-IQ evidence; a small classification Δ; extra diversity for the ensemble.
   - Failure modes:
     - low-dimensional constructs (2–4 demographic variables) give near-tied, noisy kNN;
     - the fused graph may re-concentrate on site;
     - the cross-site layer hurts imputation of site-specific instruments, so use it only for de-confounding analyses.
7. **N = 3, P = 3.**
8. **On top.** It replaces the single graph.
9. **Packages.** numpy, about 80–120 lines. The NEMO R package and Python SNF implementations were not verified; reimplementing is simpler.

---

#### C13. Confidence-aware modern FP variants: PCFI pseudo-confidence + FSD fractional sharpening + P&I low-variance-channel handling

1. **Name.** "FP-2025" layer: confidence-weighted, sharpened FP with confidence features and low-information-channel pruning.
2. **Citations.**
   - PCFI, ICLR 2023 [verified; equations from memory]: [arXiv 2305.16618](https://arxiv.org/abs/2305.16618v1).
   - Propagate and Inject, ICML 2025 [verified]: [PMLR](https://proceedings.mlr.press/v267/um25a.html).
   - FSD-CAP, ICLR 2026 [verified]: [arXiv 2601.18938](https://arxiv.org/html/2601.18938v1).
3. **Core idea.**
   1. PCFI-style channel-wise pseudo-confidence ξ_ia = ρ^{h_ia}, where h_ia is the hop distance from i to the nearest subject observing channel a. ξ weights the propagation and is also exposed as a feature.
   2. FSD-style fractional transition A^γ, which moves between uniform averaging and nearest-donor routing, with ring-wise expansion from observed nodes.
   3. P&I's diagnosis: FP creates near-constant "low-variance channels". Detect them and leave them missing (NaN for XGB, marginalized in the GP) instead of feeding constant imputations.
4. **Why it fits.**
   - WISC subtests (about 5% observed, few sites) and BMI (8%) are exactly the channels FP flattens.
   - XGB handles NaN natively, so pruning low-information imputations is cheap.
   - Confidence features let trees discount imputations made far from any observed donor.
5. **Recipe.**
   ```
   for channel a: h_ia = BFS hops to O_a (0 if observed); xi_ia = rho^h_ia (rho ~ 0.8)
   P^gamma_ij = A_ij^gamma / sum_r A_ir^gamma, gamma in {0,1,2,4}  (gamma = 0 on a binary graph = uniform)
   confidence-weighted transition for channel a: P^a_ij ∝ P^gamma_ij * xi_ja (row-normalized); harmonic solve, O_a clamped
   ring expansion (FSD-style): solve ring-1 nodes first (excluding rings >= 2), then ring 2 using ring-1 estimates
                               with retention lam_r, ...
   inter-channel refinement (PCFI-style): H_i = {a : xi_ia >= t}; for low-confidence channels L_i
       x̂_{i,L} <- (1 - beta) x̂_{i,L} + beta * E_EM[x_L | x̂_{i,H}]
   low-variance check (P&I): r_a = Var_{i not in O_a}(x̂_ia) / Var_{i in O_a}(x_ia); if r_a < 0.05 -> leave channel
       missing (NaN + indicator)
   XGB features: [x̂, xi for IQ/handedness channels, Â x̂]
   select (rho, gamma, beta, t) by block holdout (label-free), then val AUROC
   ```
   Label usage: none in the imputation layer; downstream as usual.
6. **Expected effect and failure modes.** Small effects: mostly regularization that stops XGB splitting on near-constant imputations. Gains may be nil because XGB's NaN routing already does part of this.
7. **N = 3, P = 3.**
8. **On top.**
9. **Packages.** The FISF repository github.com/daehoum1/fisf is linked from the PMLR page (PyTorch). PCFI code was not verified. A numpy reimplementation is about 120 lines.

---

#### C8. Graph ensembles / Bayesian model averaging over (k, metric) + additive graph-kernel GP block as an explicit "graph evidence" test

1. **Name.** Graph bagging (stacking) and a marginal-likelihood graph test.
2. **Citations.**
   - Anirudh & Thiagarajan, ICASSP 2019 [verified]: [arXiv 1704.07487](https://arxiv.org/abs/1704.07487).
   - Mueller et al., TMLR 2024 [verified]: [PDF](https://push-zb.helmholtz-munich.de/deliver.php?id=41306).
   - Bechler-Speicher et al., ICML 2024 [verified]: [PMLR](https://proceedings.mlr.press/v235/bechler-speicher24a.html).
   - Regularized-Laplacian and diffusion graph kernels (Smola & Kondor 2003; Zhu et al. 2004) are [unverified].
3. **Core idea.** Treat the graph as an uncertain hyperparameter, in two parts:
   - **(a)** Average graph-XGB predictions over a small family of graphs: k ∈ {10, 20, 40} × metric ∈ {nan-Euclidean, C3, C4}. This is the ABIDE "bootstrapped GCN" idea applied to FP + XGB.
   - **(b)** Add a transductive regularized-Laplacian kernel K_G = (I + βL)⁻¹ as an extra additive block in the construct-wise GP, with its variance learned by marginal likelihood. Compare Laplace evidences across graphs. A learned σ_G² near zero is direct evidence that the graph carries no label signal beyond the features.
4. **Why it fits.** k mattered (20 > 10). (a) reduces variance. (b) turns the scientific question "is there label smoothness beyond imputation?" into a measurable quantity.
5. **Recipe.**
   ```
   (a) for m in graphs: FP_m -> XGB_m (train labels; val early stopping) -> logits on val/test
       combine: equal weights (default), or w_m ∝ exp(-T * NLL_val,m) with T chosen so weights are not one-hot,
                or the average of the top-3 by val NLL
   (b) K = sum_c K_c^{expRBF} + sigma_G^2 * K_G[idx, idx],  K_G = inv(I_n + beta * L_m) over all 1112 nodes (label-free)
       optimise (sigma_G^2, beta) jointly with the other GP hypers by Laplace marginal likelihood on train
       BMA over m: weights ∝ exp(log Z_m); report sigma_G^2 and Δ log Z vs the no-graph GP
   ```
   Label usage: train labels for XGB, GP and marginal likelihood; validation for weights and early stopping; graphs are label-free.
6. **Expected effect and failure modes.**
   - (a): about 0 to +0.5 pp from variance reduction.
   - (b): σ_G² likely shrinks toward 0. Its main value is diagnostic.
   - Failure modes: (b) is close to the already-neutral graph-deformed kernel; with many graphs, (a) can overfit the validation weights.
7. **N = 3, P = 3** for (a); P = 2 for gains from (b).
8. **On top.**
9. **Packages.** numpy/scipy plus the existing GP code; about 60–100 lines.

---

#### C6. GRAPE/IGRM-lite: bipartite subject–feature GNN (JAX)

1. **Name.** Tiny GRAPE with an optional IGRM friend graph, used mainly as a label-free imputer and embedder.
2. **Citations.**
   - GRAPE, NeurIPS 2020 [verified]: [arXiv 2010.16418](https://arxiv.org/abs/2010.16418); [project](https://snap.stanford.edu/grape).
   - IGRM, AAAI 2023 [verified]: [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26348).
   - GRAFENNE, ICML 2023 [verified]: [PMLR](https://proceedings.mlr.press/v202/gupta23b.html).
   - MUSE, ICLR 2024 [verified]: [paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/f49d76cf84df83a611883c621c96d2d9-Paper-Conference.pdf).
   - Architectural details are from memory.
3. **Core idea.**
   - Subjects and features are the two node types. Each observed value is an edge attribute.
   - Message passing learns subject and feature embeddings.
   - Missing values are predicted as edge values; labels are predicted at subject nodes.
   - No subject–subject graph has to be built from incomplete data. IGRM optionally adds a friend graph rebuilt from the learned embeddings.
4. **Why it fits.** Site-specific instrument availability (heterogeneous feature sets) and heavy missingness. Feature nodes can carry LLM-elicited construct tags (IQ / WISC / motion / QC / demographics).
5. **Recipe.**
   ```
   nodes: 1112 subjects (init: one-hot of site/sex/test types/eye status, or constant) + 37 feature nodes
          (init: one-hot id ⊕ construct tag)
   edges: (i, a) for observed x_ia, attribute e_ia = standardized value; both directions
   layer l (EGraphSAGE-style): msg_{v<-u} = relu(P_l [h_u || e_uv]); h_v = relu(Q_l [h_v || mean_u msg_{v<-u}]);
                               e_uv = relu(W_l [e_uv || h_u || h_v])
   L = 3, hidden 32, input-edge dropout 30%
   heads: impute x̂_ia = MLP([h_i || h_a]) (MSE on held-out observed edges; label-free, all subjects)
          label ŷ_i = MLP(h_i) (BCE on train labels only)
   stage 1 (label-free): 2,000 epochs Adam 3e-3 imputation pretraining; 5 seeds averaged
   stage 2a (on top): export x̂ and h_i -> XGB / GP
   stage 2b (replace): fine-tune label head on train, val early stopping
   IGRM option: every 100 epochs set friend graph = top-k cosine(h_i, h_j); add one subject–subject mean-aggregation layer
   ```
   Label usage: stage 1 is label-free. Stage 2b uses train labels with validation for early stopping.
6. **Expected effect and failure modes.**
   - Expected: imputation roughly on par with EM; a label head below XGB with 222 labels. The most plausible gain is ensemble diversity.
   - Failure modes: overfitting; seed variance; much more tuning surface than gradient-boosted trees.
7. **N = 4, P = 2.**
8. **Both.** On top (as an imputer) or as a replacement (as a classifier).
9. **Packages.** GRAPE uses PyTorch Geometric (repository not verified). torch from PyPI may install, but a JAX reimplementation is recommended (`jax.ops.segment_sum`, optax; about 250 lines). GRAFENNE code is at [github.com/data-iitd/Grafenne](https://github.com/data-iitd/Grafenne).

---

#### C11. Uncertainty-propagating SGC-probit (GCNmf-style expected activations)

1. **Name.** Expected-input SGC probit classifier.
2. **Citations.**
   - GCNmf, FGCS 2021 [verified; mechanism from memory]: [arXiv 2007.04583](https://arxiv.org/abs/2007.04583).
   - PEMix, which marginalizes moments through the first GNN layer [verified]: [arXiv 2610.18113](https://arxiv.org/pdf/2610.18113).
   - Śmieja et al., "Processing of missing data by neural networks," NeurIPS 2018 [unverified].
3. **Core idea.** A low-variance graph classifier whose inputs are distributions (m_i, S_i) rather than point imputations. Means and covariances pass through an SGC-style linear filter and a probit link, so subjects whose key features are uncertain are automatically shrunk toward 0.5.
4. **Why it fits.** With 222 labels, linear and probit models are competitive. The model reuses the C1/EM conditionals and brings a different inductive bias to the ensemble.
5. **Recipe.**
   ```
   inputs (m_i, S_i) from EM or C1
   filter F = Â^K (K in {0,1,2}) or PPR;  mu~ = F m ;  S~_i = sum_j F_ij^2 S_j   (independence across subjects)
   p(y_i = 1) = Phi( (w^T mu~_i + b) / sqrt(1 + w^T S~_i w) )
   fit w, b by L-BFGS on train with L2 (or construct-group ARD); K and lambda chosen on val
   variant: hidden layer h = E[relu(W^T x + b)] = mu_a Phi(mu_a/sd_a) + sd_a phi(mu_a/sd_a),
            mu_a = W^T m + b, sd_a^2 = diag(W^T S W); then Â h -> logistic
   ```
   Label usage: train labels for fitting; validation for K and λ.
6. **Expected effect and failure modes.** On its own it is likely at or below the GP. As a third ensemble member it might add about 0 to +0.5 pp. Being linear, it misses age × IQ interactions.
7. **N = 3, P = 2.**
8. **Replace.** Or an additional ensemble member.
9. **Packages.** JAX/scipy, about 60 lines. The GCNmf paper is at the [author site](https://staff.aist.go.jp/xin.liu/files/Software/taguchi-gcnmf-fgcs/paper.pdf); its code was not verified.

---

#### C9. LLM-elicited variables-as-nodes feature graph → Laplacian-regularized coefficients / IGNNet-lite

1. **Name.** Knowledge feature-graph prior.
2. **Citations.**
   - GNN4TDL survey [verified]: [arXiv 2401.02143](https://arxiv.org/abs/2401.02143).
   - IGNNet, ECAI 2024 [verified]: [arXiv 2308.08945](https://arxiv.org/html/2308.08945v3).
   - T2G-Former, AAAI 2023 [verified]: [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26272).
   - PLATO (knowledge-graph-regularized tabular model, NeurIPS 2023) and network-constrained regularization (Li & Li 2008) are [unverified].
3. **Core idea.** Use a feature–feature graph as a prior on the *model*, not on the subjects. Its edges are psychometric and QC relations supplied as offline LLM knowledge, signed by EM correlations. A Laplacian penalty on standardized coefficients makes related variables share effects, which stabilizes estimates with 222 labels. The IGNNet-lite variant passes messages among feature nodes and yields per-feature contributions.
4. **Why it fits.** The IQ triple is near-collinear, WISC has index–subtest structure, and the QC/motion metrics form families. The project already uses LLM knowledge (monotone constraints, psychometric identities).
5. **Recipe.**
   ```
   G_F on 37 nodes:
     FIQ–VIQ, FIQ–PIQ, VIQ–VCI, PIQ–PRI
     subtests -> index (VCI: Similarities, Vocabulary, Comprehension; PRI: Block Design, Picture Concepts,
                        Matrix Reasoning; WMI: Digit Span, Letter-Number; PSI: Coding, Symbol Search)
     motion family: func_mean_fd–func_perc_fd–func_num_fd–func_dvars–func_outlier
     anat QC family; AGE_AT_SCAN–AGE_AT_MPRAGE
     sign s_ab = sign of the EM correlation
   penalty: lam1 ||beta||^2 + lam2 * sum_{(a,b) in E_F} w_ab (beta_a - s_ab beta_b)^2
   logistic or probit (C11 inputs) on train; lam1, lam2 on val (or nested CV within train)
   IGNNet-lite: node a input = x_ia * e_a; two rounds h_a <- relu(W_s h_a + W_n sum_b Ã_ab h_b);
                logit = sum_a v^T h_a + b -> per-feature contribution v^T h_a
   ```
   Label usage: train labels for fitting; validation for λ selection.
6. **Expected effect and failure modes.** Neutral to small; adds interpretability and diversity. Failure modes: a mis-specified knowledge graph; and trees already handle collinearity.
7. **N = 3, P = 2.**
8. **Replace.** Or an additional ensemble member.
9. **Packages.** JAX/scipy, about 80 lines. IGNNet and T2G-Former code repositories were not verified.

---

#### C7. TabGraphs-style NFA+ features for XGB

1. **Name.** Observed-neighbor aggregation plus structure features.
2. **Citations.**
   - TabGraphs, arXiv 2409.14500 / NeurIPS 2024 TRL workshop [verified]: [arXiv](https://arxiv.org/html/2409.14500v2).
   - BGNN [arXiv verified]: [arXiv 2101.08543](https://arxiv.org/pdf/2101.08543).
   - PET, NeurIPS 2022 [verified]: [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67e79c8e9b11f068a7cafd79505175c0-Abstract.html).
3. **Core idea.** Extend the current [FP(X), ÂFP(X)] with what TabGraphs found strongest: neighbor mean, max and min (plus std) computed over *observed* neighbors only, per-feature observedness counts, and degree. Add multi-scale neighborhoods, an InceptionGCN-like receptive-field idea.
4. **Why it fits.** TabGraphs found NFA to be the most reliable graph → GBDT bridge, and found hybrid models (BGNN, EBBS) uncompetitive — consistent with this project's EBBS result.
5. **Recipe.**
   ```
   graph: k = 20, C3 metric
   for a in {IQ, motion, age, handedness} features:
     NFA_mean/max/min/std_a(i) over {j in N(i) : x_ja observed};  n_obs_a(i) = #{j in N(i) : x_ja observed}
   categorical: neighbour fraction same site; neighbour distribution of FIQ_TEST_TYPE (one-hot mean)
   structure: degree, in-degree, PPR-smoothed FP features (alpha = 0.15), 8 Laplacian eigenvectors (sign-fixed)
   multi-scale: NFA_mean at k in {10, 40}
   XGB depth 3, colsample 0.5; monotone constraints only on raw features; train labels; val early stopping
   ablations: (i) NFA only; (ii) structure features only (expected ~useless if the graph's value is imputation)
   ```
   Label usage: the features are label-free; the model follows the usual protocol.
6. **Expected effect and failure modes.** Small effects; extra columns risk overfitting with 222 labels; redundant with FP.
7. **N = 2, P = 3.**
8. **On top.**
9. **Packages.** numpy, about 60 lines. TabGraphs code was not verified.

---

#### C12. Label-aware learned population graph (EV-GCN PAE / DGM): literature-anchored negative control

1. **Name.** PAE-GCN with context phenotypes as edges.
2. **Citations.**
   - EV-GCN, MICCAI 2020 [verified]: [ar5iv](https://ar5iv.labs.arxiv.org/html/2009.02759).
   - DGM [arXiv verified]: [arXiv 2002.04999](https://arxiv.org/abs/2002.04999v4).
   - Mueller et al., TMLR 2024 [verified]: [PDF](https://push-zb.helmholtz-munich.de/deliver.php?id=41306).
   - Rahman et al., 2026 [verified]: [arXiv](https://arxiv.org/html/2603.15168v1).
3. **Core idea.** Edges are learned from context phenotypes (site, sex, test types, eye status, age) with w_ij = cos(h_i, h_j)/2 + 0.5. Optionally DGM top-k sampling is added. A 2-layer GCN runs on content phenotypes (IQ, motion, QC). MC edge dropout supplies uncertainty.
4. **Why it fits.** Only to connect the report to the population-graph literature. Its close relatives — the NCA metric, the context graph and label-free graph structure learning — were all neutral.
5. **Recipe.** In JAX:
   - restrict to the C3 kNN candidate set (k = 40);
   - PAE MLP with one 128-d hidden layer;
   - GCN with 2 layers, width 32;
   - BCE on train, validation early stopping;
   - T = 50 MC edge-dropout passes at inference.
6. **Expected effect and failure modes.** Neutral or negative, from overfitting 222 labels and learning site shortcuts. Mueller et al. found tuned RF and ridge on par with GNNs on ABIDE.
7. **N = 1, P = 1.**
8. **Replace.**
9. **Packages.** EV-GCN and DGM repositories were not verified; JAX implementation is about 150 lines.

### Gaps
- None of the candidates has been tested on ABIDE phenotypes; all expected effects are reasoned, not measured.
- Equation-level details of GPN, GKDE, DAPS, PCFI, GRAPE, NEMO and M3Care are from memory. Re-check the papers before quoting them in the report.
- PEMix (the basis of C2) is a very recent preprint with no stated venue. C1's matrix-normal GMRF for population-graph imputation has no direct precedent that I found; its components (Allen & Tibshirani; FP) are verified.

---

## 8. Implications for framing the scientific question and the evaluation

### Takeaway
- **Frame the graph as an imputation and uncertainty device, not a population-graph classifier.** Present it as a label-free, transductive imputation prior and uncertainty device. The question should be whether population structure improves imputation of site-structured missing phenotypes, and whether that changes diagnosis prediction. This is supported by:
  - the low homophily (0.574);
  - the TMLR 2024 finding that tuned non-graph baselines match population-graph GNNs on ABIDE;
  - the 2026 evidence that propagation imputation degrades under clustered missingness.
- **Evaluate with controls, structured masking and graph diagnostics:**
  - empty-graph and degree-matched placebo controls;
  - imputation tests with structured (site-block) masking;
  - graph diagnostics computed on train-only edges;
  - selective prediction as a secondary endpoint.

### Cited Findings
- On ABIDE, RF 0.7046 and ridge 0.7014 versus GCN 0.695, and "None of the state-of-the-art GNN methods significantly outperform well-tuned baseline methods". Static controls included self-loops only and Erdős–Rényi graphs. — [Mueller et al. TMLR 2024](https://push-zb.helmholtz-munich.de/deliver.php?id=41306)
- GNNs overfit the given graph structure; an empty-graph baseline is recommended; regular graphs are more robust. — [Bechler-Speicher et al. ICML 2024](https://proceedings.mlr.press/v235/bechler-speicher24a.html)
- Uniform-random masking is over-optimistic for propagation imputation (TADPOLE: 0.725 under recursive transmission vs 0.754 under uniform MCAR). — [PEMix](https://arxiv.org/pdf/2610.18113)
- Graph assessment metrics such as homophily should be evaluated separately on train, validation and test, because a train–test gap can indicate overfitting. — [Mueller et al., Extended GAMs](https://arxiv.org/html/2307.10112v2)
- An ABIDE precedent reports MC-edge-dropout uncertainty and argues it can flag uncertain diagnoses. — [EV-GCN](https://ar5iv.labs.arxiv.org/html/2009.02759)

### Inferences
1. **Restate the hypothesis around imputation.** "The graph helps through population-informed imputation, not label smoothness." Test it with C1's controls (τ = 0 vs Ω_f = I vs both), C2's site-conditioned control, and C8(b)'s σ_G² / Δlog Z, plus a degree-matched random-graph placebo.
2. **Select imputers by block holdout.** Use site × construct block masking (label-free). Report imputation NLL or RMSE alongside classification. This removes validation-label use from imputer selection.
3. **Report graph diagnostics.** Same-site neighbor rate, degree coefficient of variation and maximum in-degree (hubness), and label homophily computed only on train–train edges. Computing homophily on test labels is a diagnostic leak.
4. **Add selective prediction as a pre-registered secondary endpoint.** Report risk–coverage curves, AURC, and accuracy at 70/80/90% coverage, with conformal coverage per subgroup (sex, site, IQ band). State explicitly that validation labels are used for calibration and thresholds.
5. **Run an inductive sensitivity analysis on the transductive gray zone.** Rebuild the graph and EM on train + validation only, attach test nodes at inference (kNN to the existing nodes, FP with test entries as unknowns), and report the gap.
6. **Correct the statistics for overlapping test sets.** The 20 seeds draw overlapping test sets from the same 1112 subjects, so naive paired t-tests are over-confident. Report the paired mean Δ with a corrected resampled t-test (Nadeau & Bengio 2003 [unverified]) or a subject-level bootstrap, and win/loss counts. Pre-specify the primary comparison, for example the current best ensemble vs ensemble + C1 conditionals.
7. **Do not benchmark against imaging-based ABIDE numbers.** Published ABIDE population-graph accuracies of 70–87% use imaging connectomes and are not a reference for phenotype-only performance.

### Gaps
- I did not verify a reference for the corrected resampled t-test, or for site-block masking as a standard practice outside PEMix's graph setting.
- I found no prior work on selective prediction for phenotype-only autism classification to benchmark against.
