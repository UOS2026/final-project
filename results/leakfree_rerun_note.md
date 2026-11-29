# Leak-free rerun of every model family (validation only)

Written 2026-11-28. All numbers are **validation** AUROC, mean ± sd over seeds 0–4, inductive. **No test numbers.**

**Inputs.** Every run uses the leak-free inputs of `leakage_note.md`:
- Per seed, a rule on the 222 training rows blanks each site × column whose missingness or IQ-test name belongs to one diagnosis only.
- All three IQ test-type columns are dropped.
- Code: `scripts/leakfree.py`; `ABIDE_LEAKFREE=1` switches the runners to these inputs.

**Runs.**

| what | where | code |
|---|---|---|
| stage-3 grid, kNN/mean, GRAPE- and diffusion-imputer grids, stage-9 families, HGNN | UBAI CPU | `ubai/leakfree_cpu.sbatch` → `run_val_improve.py` |
| TabPFN v2, TabICL v2 | UBAI GPU | `ubai/leakfree_gpu.sbatch` |
| GRAPE classifier g3 | UBAI GPU | `ubai/leakfree_grape.sbatch` → `run_grape_leakfree.py` |
| pytabkit models | UBAI CPU | `ubai/leakfree_new.sbatch` |
| classical statistics | PC | `run_stats.py`, `run_stats2.py`, `run_stats3.py` |

- Summaries come from `run_posthoc.py` and `scripts/summarize_leakfree.py`.
- Raw outputs are in `results/leakfree/*`; the tables below are in `results/leakfree/summary/`.

## 1. Headline (leak-free)

| model | val AUROC | seeds above baseline | vs baseline p | vs final RF | per seed |
|---|---|---|---|---|---|
| notebook baseline (zero fill + MLP) | .564 ± .033 | — | — | −.095 (p = .017) | .619 / .548 / .570 / .532 / .551 |
| final RF recipe (F3 + IQ deviation, MissForest) | .659 ± .028 | 5/5 | .017 | — | .642 / .630 / .651 / .700 / .672 |
| quadratic-IQ GLM, plain average of its 12 variants (no selection) | .670 ± .041 | 5/5 | .029 | +.011 (p = .56) | .629 / .703 / .626 / .715 / .676 |
| **rank average: GLM average + final RF** (weight .5, fixed beforehand) | **.675 ± .034** | 5/5 | .018 | +.016 (p = .16) | .642 / .678 / .646 / .725 / .686 |
| pattern submodels of the quadratic GLM (no imputation) | .676 ± .043 | 5/5 | .025 | +.017 (p = .45) | .629 / .722 / .661 / .720 / .647 |
| stage-3 grand ensemble (plain average of the 2,001 configurations) | .641 ± .013 | 5/5 | .009 | −.019 (p = .15) | .635 / .622 / .656 / .645 / .643 |
| rank average: GLM average + stage-3 grand | .669 ± .024 | 5/5 | .014 | +.010 (p = .35) | |
| best by validation (optimistic): ensemble of the top-3 families + TabPFN | .670 ± .018 | 5/5 | | | |
| best single by validation (optimistic): LightGBM, F3 + MICE | .660 ± .030 | 5/5 | | | |

- Nothing differs significantly from the final RF (p ≥ .15).
- Every row beats the leak-free baseline on 5/5 seeds (p ≤ .03).

## 2. Every family: original inputs vs leak-free

The table has three columns per condition:
- **mean**: mean over configurations, no selection.
- **avg ens**: AUROC of the plain average of the family's configurations, no selection.
- **best**: the configuration chosen on validation, so optimistic.

Rows are taken from `summary/family_summary.csv`.

| family | n | mean, original → leak-free | avg ens, original → leak-free | best, original → leak-free |
|---|---|---|---|---|
| CatBoost (stage-3 grid) | 351 | .660 → .619 | .697 → .659 | .687 → .654 |
| LightGBM | 288 | .647 → .630 | .684 → .663 | .682 → .660 |
| XGBoost | 468 | .646 → .631 | .683 → .663 | .673 → .658 |
| RandomForest | 426 | .653 → .620 | .677 → .641 | .673 → .648 |
| ExtraTrees | 228 | .646 → .591 | .658 → .600 | .666 → .629 |
| TabPFN v2 | 18 | .653 → .618 | .669 → .633 | .669 → .643 |
| MLP | 195 | .633 → .577 | .653 → .593 | .657 → .606 |
| logistic regression | 135 | .615 → .576 | .642 → .592 | .651 → .624 |
| TabICL v2 | 18 | .660 → .620 | .676 → .634 | .673 → .641 |
| GRAPE classifier (g3) | 48 | .658 → .601 | .671 → .617 | .680 → .627 |
| SVM / GP / kNN / LDA / TabM-lite | 6–24 | .624–.643 → .586–.610 | .640–.656 → .598–.624 | .641–.660 → .605–.631 |
| boosters with kNN / mean imputers | 96–144 | .638–.660 → .624–.632 | .665–.689 → .656–.658 | .658–.683 → .651–.657 |
| boosters with GRAPE / diffusion imputers | 96–168 | .647–.655 → .617–.626 | .682–.690 → .657–.660 | .669–.679 → .650–.652 |
| **pooled grand ensemble, all families** | 3,831 / 3,831 | | **.683 → .639** | |

### New models (first run here)

| model | configs | mean, original → leak-free | avg ens, original → leak-free | best, original → leak-free |
|---|---|---|---|---|
| TabM, official (pytabkit `TabM_D`, ICLR 2025) | 6 | .676 → .633 | .691 → .645 | **.692** → .653 |
| FT-Transformer (pytabkit) | 6 | .659 → .627 | .676 → .643 | .678 → .648 |
| MLP-PLR (pytabkit) | 6 | .654 → .627 | .674 → .646 | .675 → .654 |
| RealTabR (pytabkit) | 6 | .642 → .610 | .660 → .630 | .659 → .632 |
| RealMLP (pytabkit `RealMLP_TD`, NeurIPS 2024) | 6 | .646 → .612 | .672 → .632 | .658 → .618 |
| xRFM (pytabkit) | 6 | .643 → .596 | .653 → .606 | .649 → .611 |
| HGNN, inductive (`scripts/hgnn_lite.py`, after Feng et al. AAAI 2019) | 48 | .598 → .564 | .637 → .592 | .661 → .614 |

- **Setup.**
  - Each pytabkit model runs with its tuned defaults on 3 feature sets × 2 imputers.
  - HGNN covers kNN or kNN + attribute hyperedges, k 5 / 10, hidden 32 / 64.
  - The original-input runs are in `results/newmodels`.
- **Original inputs.** The official TabM is the best single model ever seen here: its best configuration reaches .692, above CatBoost's .687.
- **Leak-free.** TabM loses .039 and ends at .653, below the boosters. The deep tabular models gain most from the leaked test-type and missingness patterns. All of them lose .03–.05.

## 3. Further statistical methods (`run_stats3.py`, original → leak-free)

Every internal choice is made on the training rows: fractional-polynomial powers, shrinkage, weights.

| method | original | leak-free | note |
|---|---|---|---|
| quadratic-IQ GLM, F1 + median (best of 12 variants by validation) | .679 | .675 | stats2 reference, reproduced exactly |
| plain average of the 12 GLM variants | .671 | .670 | no selection |
| BIC-weighted average / variant chosen by training OOF AUROC | .670 / .644 | .664 / .651 | training-based weighting does not beat equal weights |
| pattern submodels (Mercaldo & Blume 2020), no imputation | .680 | .676 | 7 patterns, no fallback needed |
| regularised discriminant analysis (Friedman 1989), median, 4 key variables | .680 | .675 | chooses separate class covariances (λ = 0, γ = .3) |
| multivariable fractional polynomials, median, 6 / 4 variables | .665 / .646 | .664 / .660 | mostly picks linear terms, so it misses the IQ curvature |
| Gaussian generative model, missing values integrated out (EM), 4 / 6 variables | .665 / .657 | .664 / .654 | chooses separate class covariances (λ = 0) |
| rank average: GLM average + final RF | .685 | .675 | |
| final RF recipe (same run) | .680 | .659 | |

With MICE-clip in place of median imputation, every GLM-type model is .02–.04 lower, on both inputs.

## 3b. Statistics and RF combined (`combine_stats_rf.py`, rank averages, weights fixed beforehand)

| combination | original | leak-free | leak-free vs final RF | leak-free per seed |
|---|---|---|---|---|
| final RF | .680 | .659 ± .028 | — | .642 / .630 / .651 / .700 / .672 |
| GLM average + RF (.5 / .5) | .685 | .675 ± .034 | +.016 (p = .16, 4/5) | .642 / .678 / .646 / .725 / .686 |
| pattern submodels + RF (.5 / .5) | .690 | .680 ± .033 | +.021 (p = .13, 4/5) | .639 / .689 / .665 / .728 / .677 |
| **GLM average + pattern submodels + RF (1/3 each)** | .688 | **.680 ± .035** | +.021 (p = .17, 4/5) | .638 / .697 / .655 / .727 / .683 |
| statistics block (GLM average and pattern, .5 / .5) + RF (.5 / .5) | .689 | .678 ± .032 | +.019 (p = .12, 4/5) | .640 / .684 / .656 / .725 / .686 |
| sensitivity: statistics block weight .25 / .75 | .687 / .687 | .671 / .680 | | |

- Adding the pattern submodels to the GLM + RF average gains another +.004–.005 on both inputs.
- The weight hardly matters (.671–.680), so there is nothing to tune.
- With equal thirds, the combination is the best leak-free number without validation selection (.680). It is still not significantly above the final RF.
- On the original inputs the same combinations give .688–.690, above the grand ensemble (.685). The earlier finding that GLM + trees beats trees alone holds on both inputs.

## 3c. Does adding more families help? (`combine_families.py`)

Each family gives one vote: the plain average of all its configurations, with no selection. The votes are
rank-averaged with equal weights. The sets were fixed beforehand:
- S: statistics, i.e. the GLM average and the pattern submodels
- T: the final RF
- B: the boosters CatBoost, LightGBM and XGBoost
- O: TabPFN, TabICL, the RF grid and ExtraTrees
- W: the weaker families: MLP, LR, GRAPE, the stage-9 families, pytabkit and HGNN

| set | members (orig / leak-free) | original | leak-free | leak-free vs S + T |
|---|---|---|---|---|
| S + T | 3 | .688 | **.680** | — |
| B | 3 | .691 | .664 | −.016 |
| T + B | 4 | .693 | .667 | −.014 |
| S + T + B | 6 | **.699** | **.681** | +.001 (p = .92) |
| S + T + B + O | 10 | .697 | .664 | −.016 |
| all families | 25 / 25 | .687 | .647 | −.033 |
| all families minus statistics | 23 / 23 | .683 | .639 | −.041 |

- **More is not better.** Leak-free, the average over all 25 families (.647) is well below the 3-member S + T (.680). Weak, correlated families dilute the strong ones.
- **The statistics are the members that add information.** Every set is better with S than without it. With all families: +.008 leak-free, +.004 original. The quadratic-IQ GLM captures the unequal IQ spread, which the trees use only indirectly.
- **The boosters add something only on the original inputs.** There S + T + B gives .699. Leak-free they add nothing: .681 vs .680. Part of their contribution was the leak.
- These sets are compared on validation, so naming the best of the seven is mildly optimistic. The conclusion that adding more is not better holds on both inputs.

## 3d. Weights by missingness pattern (`run_pattern_ensemble.py`, leak-free)

The members are the GLM (F1 + median), the pattern submodels and the RF. Subjects fall into three IQ patterns:
- A: VIQ and PIQ observed (about 186 of the 222 validation subjects)
- B: VIQ or PIQ missing, FIQ observed (about 31)
- C: no FIQ (5–11)

Rank-average weights come from 5-fold OOF predictions on the training rows, either one weight vector for everybody
or one per pattern. Validation labels are not used.

| combination | val AUROC | pattern A | pattern B |
|---|---|---|---|
| **equal weights, 1/3 each** | **.681 ± .038** | .679 | .692 |
| weights from training OOF, one vector | .672 ± .039 | .671 | .683 |
| weights from training OOF, one vector per pattern | .671 ± .037 | .673 | .676 |
| GLM / pattern submodels / RF alone | .675 / .676 / .659 | .676 / .676 / .653 | .677 / **.701** / .659 |

- **Learned weights are worse than equal weights.**
  - The chosen weights jump between seeds. For pattern B they range from "RF only" (seed 0) to "pattern submodels only" (seeds 3–4).
  - With 22–40 training subjects per pattern, the OOF AUROC used to pick them is noise.
- **Correction of an earlier reading.** The RF is not better when VIQ/PIQ are missing.
  - In pattern B, FIQ is still observed, and the pattern submodels (.701) and the GLM (.677) beat the RF (.659).
  - The gap seen earlier (GLM .604 vs RF .650 on "VIQ/PIQ missing") had three causes:
    - the averaged GLM variants that use MICE or ComBat;
    - subjects with no FIQ mixed into that group;
    - about 36 subjects per seed.
  - Only in pattern C (no IQ at all) does the GLM lose its IQ terms, and C is too small to evaluate.

## 3e. Site-hierarchical generative model (`run_hier_gen.py`, new model, 11-28)

A model built for the structure found above. Variables: VIQ, FIQ, PIQ, log mean FD, standardised on the training rows.

    x | group k, site s  ~  N(mu_k + b_s, Sigma_k),    b_s ~ N(0, T)

- **b_s**: a site offset shared by both groups (IQ test version, scanner, recruitment).
  - It is partially pooled: with about 11 training subjects per site, small sites are pulled towards 0.
  - The training labels are known, so the offset is not confused with the site's ASD share. A site one-hot in a tree model mixes the two.
- **Sigma_k**: separate group covariances (the unequal IQ spread), shrunk towards the pooled one by lam (5-fold OOF on the training rows).
- **Missing values** are integrated out (marginal of the normal), so there is no imputation.
- **Fit**: ECM, 40 rounds: group means and covariances, then the site posteriors, then T.
- **Score**: log N(x_o; mu_1 + b_s, Sigma_1 + V_s) − log N(x_o; mu_0 + b_s, Sigma_0 + V_s) + log prior odds, where V_s is the posterior covariance of b_s.
- Training rows only. Validation rows never update b_s.
- **Development note.** A diagonal T was tried first. With the strongly correlated IQ scores, its EM pushed the IQ site variances to 0. A simulation with a known shared IQ offset showed the same collapse, so T became a full covariance, which recovers the simulated site SDs. The change came after a one-seed smoke test; the reason was the simulation, not that seed's score.

| variant (validation AUROC) | original | leak-free |
|---|---|---|
| no site offset (the Gaussian model of §3; ablation) | .677 | .661 ± .022 |
| a site offset per site, no pooling | .605 | .597 ± .042 |
| **site offset with partial pooling** (main, fixed beforehand) | .685 | **.678 ± .024** |
| … + log age and sex | .663 | .666 ± .029 |
| … + the site's ASD share as prior (20 pseudo-subjects) | .675 | .668 ± .024 |
| normative score: distance from the site-corrected TC distribution | .668 | .666 ± .019 |

Rank averages, weights fixed beforehand (H = main variant, S + T = GLM average + pattern submodels + RF):

| combination | original | leak-free | vs S + T, leak-free | per seed, leak-free |
|---|---|---|---|---|
| S + T, 1/3 each (reference, §3b) | .688 | .680 ± .035 | — | .638 / .697 / .655 / .727 / .683 |
| **S + T + H, 1/4 each** | .694 | **.685 ± .034** | +.005 (p = .049, 4/5) | .644 / .707 / .658 / .726 / .691 |
| H + pattern submodels + RF, 1/3 each | .698 | .687 ± .030 | +.007 (p = .09, 4/5) | .647 / .704 / .669 / .723 / .692 |
| H + RF, .5 / .5 | .698 | .684 ± .026 | +.004 (p = .65, 3/5) | .651 / .682 / .669 / .712 / .706 |

- **Pooling is what helps.**
  - Without an offset, the model scores .661.
  - With a free offset per site it scores .597: each offset rests on about 11 subjects and soaks up the group signal.
  - With partial pooling it scores .678. That is +.017 over the same model without an offset.
- **The largest site effect is head motion.**
  - Mean site SD over seeds, leak-free, in training-SD units: log FD .40, then VIQ .17, FIQ .20, PIQ .22.
  - The three IQ offsets move together (r = .6–.96 in seed 0).
- **Alone, H is the best leak-free single model obtained without validation selection.**
  - It scores .678, level with the pattern submodels (.676) and the GLM (.670 averaged).
  - Like them, it is not significantly above the others.
- **As a fourth member it adds a little.**
  - S + T + H is +.005 over S + T, higher in 4 of 5 seeds.
  - That is within noise:
    - the per-seed SE is about .036;
    - the five seeds share subjects;
    - four combinations were compared, so naming the best one is mildly optimistic.
  - The direction is consistent. H brings a site correction that does not use the site's ASD share, which the other members lack.
- **The other variants do not help.**
  - Age and sex: −.012.
  - The site's ASD share as prior: −.010.
  - The direction-free normative score (.666) is weaker than the two-group ratio, because ASD also differs in direction: lower IQ and more motion.

## 4. Reading

- **Every family loses .02–.06 once the process leakage is gone.**
  - The boosters lose least (XGBoost / LightGBM about −.02).
  - MLP, logistic regression, ExtraTrees, SVM, GRAPE and TabICL lose most (−.04 to −.06).
  - Those models leaned on the IQ test-type one-hots and the site-specific missingness. The baseline (−.074) is the extreme case.
- **The selection-free grand ensembles fall furthest**: .685 → .641 for stage 3, .683 → .639 pooled. Averaging thousands of configurations now averages in many weak, leak-dependent ones. Per family, the plain averages of the boosters (.659–.663) stay above the grand ensemble.
- **Without the leak, the simple statistical model is as good as anything.**
  - The quadratic-IQ GLM barely moves (.671 → .670 averaged). It uses only VIQ, FIQ, PIQ and head motion.
  - Its rank average with the final RF (.675 ± .034) and the pattern submodels (.676) are the best leak-free numbers obtained without validation selection.
  - None of them is significantly above the final RF (.659).
- **The structure agrees with the unequal-variance view.** RDA and the Gaussian generative model both choose separate class covariances, which is the quadratic log-likelihood ratio of two normals with different spreads. Neither beats the 7-slope GLM.
- **A site-hierarchical generative model (§3e) is the best leak-free single model without selection (.678)**, and adding it to S + T gives .685 (+.005, within noise). Partial pooling of the site offsets is what makes it work.
- **An LLM teacher adds nothing either** (`llm_distill_note.md`): zero-shot .649 without labels, distilled student .671, +.001 in the rank average.
- **New deep tabular models and HGNN stay below the boosters.** The graph structure hurts here, as it did with GRAPE and GNNmim.
- **Gain over the baseline, like for like:**
  - leak-free: +.095 (final RF) to +.11 (GLM + RF rank average)
  - original inputs: +.042

## 5. Open (team decision)

Which model takes the single test run on 12/7? Some options:
- (a) Keep the final RF as decided on 11-27, and report it next to its leak-free number.
- (b) Make the leak-free rank average of GLM + RF the main model, with the leak-free baseline as its comparator.
- (c) Test both as compared models, each once.

- (d) Since 11-28: S + T + the site-hierarchical model (.685, §3e), the same rank average with one more member fixed beforehand.

This note does not choose.
