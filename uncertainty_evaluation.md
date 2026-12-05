# Uncertainty quantification, selective prediction, accuracy ceilings and rigorous evaluation for an ABIDE-I phenotype-only ASD classifier

Context assumed throughout: ABIDE-I phenotypic CSV, N = 1112 (539 ASD / 573 TC, so pi_ABIDE = 0.4847), 20 sites. Protocol: train 222 / validation 222 / test 668, 20 seeds. Best ensemble: acc 0.652 / AUROC 0.712. Baseline graph-XGBoost: 0.623 / 0.670 (+2.15%p acc with 16/20 wins; +3.40%p AUROC with 20/20 wins). 115 subjects are misclassified by every model.

Conventions:
- Numbers marked "(computed here)" were calculated for these notes with numpy/scipy; they are not taken from a source. Scripts: `/home/claude/work/calc/abide_stats_calc.py`, `ece_floor.py`, and `snippets_test.py` (the last tests every code snippet below on synthetic data).
- Citation tags: **[V]** means the source's existence and the quoted content were checked in this session. **[U]** means it is cited from memory and was not re-checked in this session, so verify it before citing.

---

## Key question 6 (answered first): which methods give a crisp scientific question? Ranked shortlist of 10 items

### Takeaway
The sharpest question for a course report is: **"How much of ASD status is identifiable from (pre-scan) phenotype alone, for whom, and is the ensemble's gain real?"** Five items answer it, in order:
1. Paired tests corrected for split overlap, replacing "wins out of 20".
2. Class-conditional split-conformal sets calibrated on the validation set. The singleton rate means "identifiable with class-wise ≥90% coverage".
3. Risk–coverage curves with a finite-sample guarantee.
4. A Bayes-error bracket, plus plug-in baselines that use only site or only the missingness pattern.
5. A prevalence-shift and decision-curve translation showing what the ceiling means outside ABIDE.

### Cited Findings
- Split conformal gives a distribution-free marginal guarantee 1−α ≤ P(Y_test ∈ C(X_test)) ≤ 1−α+1/(n+1) from n calibration points — [Angelopoulos & Bates, arXiv 2107.07511](https://arxiv.org/html/2107.07511v6) [V]
- crepes supports class-conditional (Mondrian) calibration directly: "if class_cond=True, the method fits a Mondrian ConformalClassifier using the class labels as categories" — [crepes 0.9.1 docs](https://crepes.readthedocs.io/en/latest/crepes.html) [V]
- AUGRC "can be directly interpreted as the average risk of undetected failures" — [Traub et al., arXiv 2407.01032](https://arxiv.org/abs/2407.01032) [V]
- US ASD prevalence among 8-year-olds in 2022 was 32.2 per 1,000 (about 1 in 31): 49.2 per 1,000 for boys and 14.3 per 1,000 for girls, with a male:female ratio of 3.4 — [Shaw et al., MMWR Surveill Summ 2025;74(2)](https://www.cdc.gov/mmwr/volumes/74/ss/ss7402a1.htm) [V]
- The standard paired t-test "inflates Type I error when used in conjunction with random subsampling" — [correctR vignette](https://search.r-project.org/CRAN/packages/correctR/vignettes/correctR.html) [V]
- TRIPOD+AI is the current reporting guideline for clinical prediction models built with regression or machine learning (Collins et al., BMJ 2024) — [PMC11025451](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11025451/) [V]. The volume/article number 385:e078378 is [U]; it is consistent with the [BMJ PDF filename](https://epub.ub.uni-muenchen.de/116670/1/bmj-2023-078378.full.pdf).

### Inferences
**Ranked list.** Novelty and plausibility are scored 1–5 by me.

| Rank | Item | Question it answers in the report | Novelty | Plausibility | Details |
|---|---|---|---|---|---|
| 1 | Nadeau–Bengio corrected resampled t-test + Bayesian correlated t-test with ROPE (replaces "wins/20") | Is +2.15%p acc / +3.40%p AUROC real once split overlap is accounted for? | 2 | 5 | KQ4 |
| 2 | Class-conditional (Mondrian) split conformal on validation, with singleton-rate maps by subgroup | For whom does phenotype alone give a single label with ≥90% coverage inside each class? | 3–4 | 5 | KQ2 |
| 3 | Selective classification: accuracy/risk–coverage, AURC / E-AURC / AUGRC, plus a Clopper–Pearson / Learn-then-Test guarantee | If abstention is allowed, what accuracy can be guaranteed on the most confident X%? | 3 | 5 | KQ3 |
| 4 | Accuracy-ceiling bracket: kNN Cover–Hart + Friedman–Rafsky/Henze–Penrose bounds + site-only and mask-only plug-in BER + FeeBee label-noise check | How far is 0.652 from the achievable ceiling for these features, and how much of it is site or missingness artefact? | 4–5 | 3 | KQ1 |
| 5 | Prevalence-shift translation (Bayes logit shift; PPV/NPV at 1 in 31) + prevalence-weighted decision curves | What would the output mean in a population setting? | 3 | 5 | KQ5 |
| 6 | Cost-aware staged acquisition ("conformal cascade": demographics → IQ testing → MRI-QC) + simulated deferral (learning-to-defer framing) | Who needs costly measurements, and what does each stage buy? | 4 | 3–4 | KQ3 |
| 7 | Calibration measurement done right: ECE noise floor, CORP/PAV diagrams, Brier decomposition, slope/intercept | Are the already-computed ECE/Brier differences beyond sampling noise? | 2 | 5 | KQ5 |
| 8 | Venn–Abers probability intervals | How uncertain is each individual probability, given only 222 calibration points? | 3 | 4 | KQ2 |
| 9 | Missingness-aware (mask-conditional) conformal | Does coverage hold for subjects missing IQ/WISC, or with site-specific missingness patterns? | 4 | 3 | KQ2 |
| 10 | Single-split DeLong (fast midrank) + exact McNemar | Per-seed significance of the AUROC / accuracy difference | 1 | 5 | KQ4 |

**Suggested storyline, written as pre-registered hypotheses** (fix α, the ROPE and the thresholds before looking at test results):
- **H1 (the gain is real).** P(ΔAUROC > 0.01 | data) ≥ 0.95 under the Bayesian correlated t-test with ρ/(1−ρ) = n_test/n_train. The same is run for accuracy with a ROPE of 1%p.
- **H2 (ceiling).** The kNN (Cover–Hart) and HP lower bounds on BER both exceed 0.25, i.e. the phenotype-only accuracy ceiling is below 0.75 for this representation. The site-only plug-in BER measures how much accuracy recruitment ratios alone can explain.
- **H3 (for whom).** At α = 0.1 with class-conditional calibration, singleton rates differ across FIQ and head-motion strata. Each of the 115 always-misclassified subjects falls into one of two groups:
  - an ambiguous {ASD, TC} set: honestly unidentifiable;
  - a confidently wrong singleton: phenotypically TC-like ASD or ASD-like TC, i.e. aleatoric error under this feature set.
- **H4 (so what).** After a prior shift to about 1 in 31, PPV is about 0.03–0.10 and net benefit is close to 0 except at very low thresholds.
- **Key figure: a "phenotype identifiability map".** Plot FIQ against mean head motion and colour each point by its conformal set type ({ASD}, {TC}, {ASD, TC}). This answers "for whom" in one picture.
- **Expected singleton rate (computed here).** One synthetic draw with a logistic model at AUROC ≈ 0.71 and α = 0.1 gave 46% singletons. Coverage was 0.888 overall (ASD 0.918, TC 0.860). That is a single draw, so treat it as an order of magnitude only.

### Gaps
- I found no published application of conformal prediction, BER bounds or selective classification to ABIDE phenotype-only classification. I did not search for this exhaustively.
- The novelty and plausibility scores are my own judgement, not taken from a source.

---

## Key question 4: rigorous comparison over 20 overlapping random splits (items 1 and 10)

### Takeaway
"Wins out of 20" and naive paired tests across seeds are invalid, because training and test sets overlap from seed to seed.

- **Correction size.** The Nadeau–Bengio correction with n_test/n_train = 668/222 ≈ 3.01 inflates the variance of the mean difference about 61× over the naive 1/J (the SE about 7.8×). A difference is therefore significant only if it exceeds about 3.66 standard deviations of the per-seed differences.
- **Accuracy.** The +2.15%p gain (16/20 wins) is almost certainly not significant once corrected.
- **AUROC.** The +3.40%p gain is significant only if the per-seed SD of the AUROC difference is ≤ 0.93%p (≤ 1.30%p if n_train is taken as 444).
- **What to report.** The Bayesian correlated t-test posterior with a ROPE.
- **Single split.** Use DeLong (AUROC) and McNemar (accuracy) on one pre-specified seed. These ignore training variability.

### Cited Findings
- **Nadeau–Bengio corrected resampled t-test (random subsampling):** t = ( (1/n) Σ_j x_j ) / sqrt( (1/n + n2/n1)·σ² ). Here n is the number of resamples, n1 the training-set size, n2 the test-set size, and σ² the variance estimate of the standard paired t-test — [correctR vignette](https://search.r-project.org/CRAN/packages/correctR/vignettes/correctR.html) [V]. Original source: Nadeau, C. & Bengio, Y., "Inference for the Generalization Error", *Machine Learning* 52:239–281 (2003) [V as cited by correctR].
- No unbiased estimator of the correlation between resamples exists, so it has to be approximated — [correctR vignette](https://search.r-project.org/CRAN/packages/correctR/vignettes/correctR.html) [V]
- **Corrected repeated k-fold CV (Bouckaert & Frank):** t = ( (1/(k·r)) Σ_i Σ_j x_ij ) / sqrt( (1/(k·r) + n2/n1)·σ² ). Source: Bouckaert, R.R. & Frank, E., "Evaluating the Replicability of Significance Tests for Comparing Learning Algorithms", PAKDD 2004, LNCS 3056 — [correctR vignette](https://search.r-project.org/CRAN/packages/correctR/vignettes/correctR.html) [V]
- **k-fold version:** ρ = 1/k, with variance factor 1/n + ρ/(1−ρ). Dietterich (1998, *Neural Computation* 10(7)) is cited for the variance-underestimation problem — [correctR vignette](https://search.r-project.org/CRAN/packages/correctR/vignettes/correctR.html) [V]
- correctR has a Python port, `correctipy` — [GitHub](https://github.com/hendersontrent/correctipy) [V]
- **Bayesian correlated t-test as implemented in baycomp** — [baycomp source](https://baycomp.readthedocs.io/en/latest/_modules/baycomp/single.html) [V]:
  - The variance is `var = np.var(diff, ddof=1); var *= 1/n + 1/(nfolds-1)  # Nadeau-Bengio's correction`, with `nfolds = n/runs` and df = n−1.
  - The posterior is Student-t with (df, mean, sqrt(var)).
  - With a ROPE: `pl = t.cdf(-rope)`, `pr = 1 - t.cdf(rope)`, and P(rope) = 1−pl−pr.
  - The user cannot pass ρ directly; only `runs` and `rope` are exposed.
- Corani, G. & Benavoli, A., "A Bayesian approach for comparing cross-validated algorithms on multiple data sets", *Machine Learning* (2015) — [RERO open-access record](https://doc.rero.ch/record/332061), [dblp](https://dblp1.uni-trier.de/rec/journals/ml/CoraniB15.html) [V]. Volume and pages (100:285–304) are [U].
- Benavoli, Corani, Demšar & Zaffalon, "Time for a change: a tutorial for comparing multiple classifiers through Bayesian analysis" — [arXiv 1606.04316](https://arxiv.org/pdf/1606.04316) [V]. The venue (JMLR 18, 2017) is [U].
- DeLong, E.R., DeLong, D.M. & Clarke-Pearson, D.L., "Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach" (*Biometrics*, 1988) — [reference record](https://insight.jci.org/references/scholar/76/B30) [V title]. Sun & Xu's fast O(N log N) implementation is in *IEEE Signal Processing Letters* (2014) — [IEEE Xplore 6851192](https://ieeexplore.ieee.org/document/6851192) [V link; exact title U]. Open implementations: [agartland delong_auc.py](https://github.com/agartland/utils/blob/master/delong_auc.py) [V link].

### Inferences

#### Item 1: Nadeau–Bengio corrected resampled t-test + Bayesian correlated t-test with a ROPE
1. **Name.** Corrected resampled t-test (Nadeau & Bengio 2003) and Bayesian correlated t-test (Corani & Benavoli 2015), reported with a region of practical equivalence (ROPE).
2. **Citations.** As listed in Cited Findings above. All are [V] except the JMLR venue and the Corani & Benavoli volume/pages.
3. **Question.** Does the ensemble beat the baseline by more than a practically relevant margin, once the correlation from overlapping training and test sets across the 20 seeds is accounted for?
4. **Formula and recipe.**
   - **Per-seed differences.** d_j = metric_ens,j − metric_base,j for j = 1..J (J = 20). Let d̄ be their mean and s² their sample variance (ddof = 1).
   - **Frequentist test.** t = d̄ / sqrt((1/J + n2/n1)·s²) with df = J−1. The 95% CI is d̄ ± t_{0.975,J−1}·sqrt((1/J + n2/n1)·s²).
   - **Bayesian test.** μ | d ~ Student-t(df = J−1, loc = d̄, scale = sqrt((1/J + ρ/(1−ρ))·s²)). Taking ρ = n2/(n1+n2) gives ρ/(1−ρ) = n2/n1. Report P(μ < −r), P(|μ| ≤ r) and P(μ > r), with ROPE r = 0.01 (1%p for accuracy; 0.01 for AUROC).
   - **Choice of n1.** This is ambiguous in the protocol, so report both values:
     - 222, if "training" means the train split only (conservative);
     - 444, if the validation set counts as part of fitting because it drives early stopping.
   - **Variance inflation (computed here).**
     - n1 = 222: n2/n1 = 3.009, so the variance factor is 3.059 against a naive 0.05. That is ×61.2 on the variance and ×7.82 on the SE. Significance at p < 0.05 needs d̄/s > 3.66 (t_crit,19 = 2.093).
     - n1 = 444: the factor is 1.554 (×31.1 variance, ×5.58 SE), and significance needs d̄/s > 2.61.
   - **More seeds help little (computed here).** As J → ∞ the factor only falls from 3.059 to 3.009; with J = 5 it is 3.209. Extra seeds mainly stabilise s² and raise the degrees of freedom (t_crit 2.776 at J = 5 versus 2.093 at J = 20). They barely shrink the corrected SE.
   - **Applied to the current numbers (computed here; illustrative, because the actual per-seed SDs were not provided).**
     - **Accuracy.** A 16/20 win rate implies, under normality, d̄/s ≈ 0.84, so s ≈ 2.55%p.
       - Naive t = 3.76 (p = 0.0013). Corrected t = 0.48 (p = 0.64); with n1 = 444, t = 0.68 (p = 0.51).
       - Bayesian (ROPE ±1%p): P(ensemble better) ≈ 0.60, P(ROPE) ≈ 0.16, P(baseline better) ≈ 0.25. The comparison is inconclusive.
     - **AUROC (+3.40%p), by per-seed SD of the difference (n1 = 222 unless noted):**

       | Per-seed SD | Corrected p | P(ensemble better by > 0.01) |
       |---|---|---|
       | 0.5%p | 0.001 | 0.994 |
       | 0.75%p | 0.018 | — |
       | 0.93%p | 0.050 | — |
       | 1.0%p | 0.067 (n1 = 444: 0.013) | 0.907 (n1 = 444: 0.965) |
       | 1.5%p | 0.21 | 0.81 |
       | 2.0%p | 0.34 | 0.75 |
     - **Sign tests.** Their p-values (16/20: 0.0118; 20/20: 1.9×10⁻⁶) assume independent seeds, so they are invalid here.
   - **baycomp workaround.** Calling `baycomp.CorrelatedTTest(x, y, rope=0.01, runs=15)` with 20 values gives 1/(nfolds−1) = 3.0 ≈ n2/n1 (computed here). That is a hack; the direct implementation below is cleaner.
   ```python
   from scipy import stats; import numpy as np
   def corrected_tests(d, n_train, n_test, rope=0.01):
       d = np.asarray(d, float); J = d.size; m, s2 = d.mean(), d.var(ddof=1)
       scale = np.sqrt((1/J + n_test/n_train) * s2)            # Nadeau-Bengio variance
       t = m/scale; p = 2*stats.t.sf(abs(t), J-1)
       post = stats.t(J-1, loc=m, scale=scale)                 # Bayesian correlated t posterior
       pl, pr = post.cdf(-rope), post.sf(rope)
       return dict(t=t, p=p, ci95=post.interval(.95), P_base=pl, P_rope=1-pl-pr, P_new=pr)
   ```
5. **Data used.** Only the per-seed test metrics, which already exist. No retraining is needed.
6. **Output and presentation.**
   - One table per metric (accuracy, AUROC, Brier, AURC) with: d̄, s, naive p, corrected p (n1 = 222 and 444), corrected 95% CI, and (P_base, P_ROPE, P_new).
   - A posterior density plot with the ROPE shaded.
   - Replace "16/20 wins" with a statement like "P(ensemble − baseline > 1%p) = 0.60".
7. **Pitfalls.**
   - The correction is a heuristic: no unbiased estimator of ρ exists (correctR). n2/n1 ≈ 3 is an unusual regime, and I found no study of the test's size or power there, so present both n1 conventions as a sensitivity analysis.
   - Do not combine per-seed p-values with Fisher's or Stouffer's method; they are dependent.
   - If many candidate models were screened, "best vs baseline" is a post-selection comparison. Apply Holm across the pre-specified comparisons, or label the result exploratory.
   - Fix the ROPE before looking at the results.
   - The same test should accompany any claim about a subgroup metric.
8. **Novelty 2, plausibility 5.**

#### Item 10: DeLong test (AUROC) and exact McNemar test (accuracy) on a single split
1. **Name.** DeLong nonparametric test for correlated AUROCs (Sun–Xu midrank algorithm) and exact McNemar test.
2. **Citations.**
   - DeLong et al. 1988 [V title].
   - Sun & Xu 2014 [V link; title U].
   - Dietterich 1998 [V via correctR]. The claim that Dietterich recommends McNemar for a single split is [U].
3. **Question.** On one pre-specified seed's 668 test subjects, do the two fitted models differ in AUROC or accuracy, given that their predictions are paired?
4. **Formula and recipe.** These are the standard DeLong/Sun–Xu formulas written from memory [U]; the code below reproduces sklearn's AUC exactly (checked here).
   - **Setup.** Let m be the number of ASD and n the number of TC subjects in the test set. For model r, θ̂_r = (1/(mn)) Σ_i Σ_j ψ(X_i^r, Y_j^r), where ψ(a, b) = 1 if a > b, ½ if a = b, and 0 otherwise.
   - **Structural components.** V10_i^r = (1/n) Σ_j ψ(X_i^r, Y_j^r) and V01_j^r = (1/m) Σ_i ψ(X_i^r, Y_j^r).
   - **Covariance.** S = Cov(V10)/m + Cov(V01)/n, using 2×2 sample covariances with ddof = 1.
   - **Test statistic.** z = (θ̂_1 − θ̂_2) / sqrt(S11 + S22 − 2·S12), compared with N(0, 1).
   - **Midrank (fast) form.** V10_i = (T_z(X_i) − T_x(X_i))/n and V01_j = 1 − (T_z(Y_j) − T_y(Y_j))/m, where T_z, T_x and T_y are midranks in the pooled sample, among the ASD subjects and among the TC subjects respectively.
   - **McNemar.** Let b = #(ensemble correct, baseline wrong) and c = #(ensemble wrong, baseline correct). The exact p-value is the two-sided Binomial(b+c, 0.5) test of min(b, c).
   ```python
   def delong(y, s1, s2):
       pos, neg = y==1, y==0; m, n = pos.sum(), neg.sum(); V10, V01, auc = [], [], []
       for s in (s1, s2):
           tz, tx, ty = stats.rankdata(s), stats.rankdata(s[pos]), stats.rankdata(s[neg])
           auc.append((tz[pos].sum() - m*(m+1)/2)/(m*n))
           V10.append((tz[pos]-tx)/n); V01.append(1-(tz[neg]-ty)/m)
       S = np.cov(np.vstack(V10))/m + np.cov(np.vstack(V01))/n
       z = (auc[0]-auc[1])/np.sqrt(S[0,0]+S[1,1]-2*S[0,1]); return auc, z, 2*stats.norm.sf(abs(z))
   def mcnemar(y, yh1, yh2):
       b = int(np.sum((yh1==y)&(yh2!=y))); c = int(np.sum((yh1!=y)&(yh2==y)))
       return b, c, stats.binomtest(min(b,c), b+c, 0.5).pvalue
   ```
   - **Scale of the uncertainty (computed here, Hanley–McNeil approximation [U]).** The SE of a single AUROC at n_test = 668 (324 ASD / 344 TC, AUC 0.71) is about 0.020. The SE of ΔAUROC depends on the correlation r between the two models' AUC estimates:

     | r | SE(ΔAUROC) | z for Δ = 0.034 |
     |---|---|---|
     | 0.5 | 0.020 | 1.70 |
     | 0.8 | 0.0126 | 2.69 |
     | 0.9 | 0.0089 | 3.81 |
5. **Data used.** One seed's test predictions.
6. **Output and presentation.**
   - Primary inference: a pre-registered single seed (e.g. seed 0), with ΔAUROC, its DeLong 95% CI and p, and McNemar b, c and p.
   - Show the 20-seed distribution of ΔAUROC and of p descriptively only.
7. **Pitfalls.**
   - DeLong conditions on the two fitted models, so it ignores training-set variability. It answers "do these two fitted models differ on this sample", not "is algorithm A better than algorithm B"; the latter is item 1's job.
   - Counting "significant seeds" is invalid.
   - McNemar ignores the scores and depends on the 0.5 threshold.
8. **Novelty 1, plausibility 5.**

### Gaps
- I found no simulation study of the Nadeau–Bengio correction's size or power at n2/n1 ≈ 3 with N ≈ 1000.
- Bouckaert & Frank's detailed replicability findings were not re-read; only the formula was checked, via correctR.
- The Hanley–McNeil SE formula and the exact DeLong/Sun–Xu notation are from memory, although the code reproduces sklearn's AUC.
- The actual per-seed SDs of the ACC and AUROC differences were not provided, so the p-values and posteriors above are illustrative.

---

## Key question 2: conformal prediction for small medical tabular data (items 2, 8 and 9)

### Takeaway
- **Variant.** Use split (inductive) conformal with the validation set (n = 222) as the calibration set. It is the only variant consistent with the fixed protocol.
- **Mondrian cells.** Class-conditional calibration (≈108 ASD / 114 TC) is feasible. Sex-conditional is marginal (female cells ≈ 30). Site-conditional is infeasible (≈11 per site gives a highly variable or trivial threshold).
- **What to report.** Coverage alongside its theoretical spread (Beta(201,22): SD ≈ 2.0%p at α = 0.1), the set-size distribution, singleton rate and singleton accuracy, size-stratified coverage, and subgroup singleton rates.
- **Caveat.** If the validation set also drives early stopping, the guarantee is only approximate.
- **Extensions.** Venn–Abers gives per-subject probability intervals. Mask-conditional conformal handles ABIDE's site-structured missingness.

### Cited Findings
- The split-conformal threshold is the ⌈(n+1)(1−α)⌉/n empirical quantile of the calibration scores. Coverage satisfies 1−α ≤ P ≤ 1−α+1/(n+1) — [Angelopoulos & Bates](https://arxiv.org/html/2107.07511v6) [V]
- **Coverage depends on the calibration draw.** Conditional on the calibration set it is Beta-distributed with parameters n+1−l and l, where l = ⌊(n+1)α⌋ ("first introduced by Vladimir Vovk"). About 1000 calibration points give coverage "typically between .88 and .92". Their Table 1 (α = 0.1, δ = 0.1) gives the n needed for coverage within ±ε: 22 for ε = 0.1, 102 for ε = 0.05, 2491 for ε = 0.01 — [Angelopoulos & Bates §3.2](https://arxiv.org/html/2107.07511v6) [V]
- **Size-stratified coverage (SSC):** bin points by set size and take the minimum observed coverage across bins. For classification, use the bins {1}, {2} and {>2}. Coverage should be checked over R repeated calibration/validation splits — [Angelopoulos & Bates §3.1, §3.3](https://arxiv.org/html/2107.07511v6) [V]
- **Classification scores:** one minus the softmax of the true class (LAC), and APS (cumulative mass up to the true label) — [Angelopoulos & Bates](https://arxiv.org/html/2107.07511v6) [V]. The published version is listed by now publishers as [MAL-101](https://nowpublishers.com/article/DownloadSummary/MAL-101); the venue *Foundations and Trends in ML* 2023 is [U].
- **crepes 0.9.1 API** — [crepes docs](https://crepes.readthedocs.io/en/latest/crepes.html) [V]:
  - `WrapClassifier.calibrate(X, y, oob=False, class_cond=False, nc=hinge, mc=None, seed=None)`, where `mc` takes a "function or MondrianCategorizer for computing Mondrian categories";
  - `predict_set(X, ..., confidence=0.95, smoothing=True, ...)` and `predict_p(...)`;
  - the low-level `ConformalClassifier.fit(alphas, bins=...)` takes `bins` = "Mondrian categories";
  - no Venn-ABERS option appeared in the fetched docs.

  Package paper: Boström, "Conformal Prediction in Python with crepes", PMLR v230 (COPA 2024) — [PMLR](https://proceedings.mlr.press/v230/bostrom24a.html) [V]
- MAPIE v1 provides `SplitConformalClassifier` — [MAPIE docs](https://mapie.readthedocs.io/en/stable/generated/mapie.classification.SplitConformalClassifier.html) [V existence; API details not checked]
- **Jackknife+.** Barber, Candès, Ramdas & Tibshirani, "Predictive inference with the jackknife+", *Ann. Statist.* 49(1), 2021 — [DOI 10.1214/20-AOS1965](https://www.doi.org/10.1214/20-AOS1965), [arXiv 1905.02928](https://arxiv.org/abs/1905.02928) [V]. The worst-case 1−2α guarantee of jackknife+/CV+, stated in the regression setting, is [U].
- **Cross-conformal.** Vovk, "Cross-conformal predictors", *Ann. Math. Artif. Intell.* — [Springer DOI 10.1007/s10472-013-9368-4](https://link.springer.com/doi/10.1007/s10472-013-9368-4), [arXiv 1208.0806](https://arxiv.org/pdf/1208.0806) [V]. The statement that cross-conformal validity is only approximate is [U].
- **Zaffran, Dieuleveut, Josse & Romano, "Conformal Prediction with Missing Values" (ICML 2023, PMLR v202)** — [PMLR PDF](https://proceedings.mlr.press/v202/zaffran23a/zaffran23a.pdf), [ar5iv](https://ar5iv.labs.arxiv.org/html/2306.02732) [V]:
  - Impute-then-predict + split conformal stays marginally valid for MCAR, MAR and MNAR missingness, given exchangeability (A1) and a symmetric imputation function (A2).
  - Mask-conditional validity (MCV), P(Y ∈ Ĉ(X, m) | M = m) ≥ 1−α, can fail.
  - "the loss of coverage worsens when additional features are missing", and is most severe when the most important variable is missing.
  - The authors recommend "providing the mask information to the model".
  - MDA-Exact and MDA-Nested augment the calibration set by applying the test point's mask to calibration points. MCV is proven under MCAR.
  - The work is framed for regression but "even classification" is covered.
- **Fan, Park, Vo & Brunel, "Mask-Conditional Conformal Prediction: Valid Uncertainty For All Missing Data Mechanisms" (AISTATS 2026, PMLR 300:3034–3042):**
  - a "preimpute-mask-then-correct" framework;
  - a reweighted conformal procedure after distributional (multiple) imputation;
  - claimed marginal coverage plus MCV "for general missing data mechanisms";
  - narrower intervals than standard MCV methods.

  [PMLR](https://proceedings.mlr.press/v300/fan26a.html) [V; whether it applies to classification was not stated in the abstract]
- A further missing-covariates paper exists — [arXiv 2405.15641](https://pdf.arxiv.org/pdf/2405.15641) [V link; title and authors not read]
- **Venn–Abers sources:**
  - "Venn-Abers predictors" — [arXiv 1211.0025](https://ar5iv.arxiv.org/html/1211.0025) [V link; Vovk & Petej, UAI 2014 venue U];
  - large-scale (cross) Venn–Abers predictors — [arXiv 1511.00213](https://arxiv.org/pdf/1511.00213) [V link; title and NeurIPS 2015 venue U];
  - PyPI package `venn-abers` — [PyPI](https://pypi.org/project/venn-abers/) [V];
  - reference implementation — [ptocca/VennABERS](https://github.com/ptocca/VennABERS/) [V link].

### Inferences

#### Item 2: Class-conditional split conformal on the validation set, with identifiability maps
1. **Name.** Inductive (split) conformal classification with Mondrian class-conditional (label-conditional) calibration, using the LAC score.
2. **Citations.**
   - Angelopoulos & Bates [V].
   - crepes and Boström COPA 2024 [V].
   - MAPIE [V existence].
   - Vovk's original Beta result (ACML 2012, "Conditional validity of inductive conformal predictors") [U].
   - Sadinle, Lei & Wasserman, JASA 2019 (origin of the LAC score) [U].
3. **Question.** For which subjects does the phenotype model commit to a single label while keeping ≥ 1−α coverage separately among ASD and among TC subjects? Clinically, this is rule-in/rule-out with abstention.
4. **Recipe and formulas.**
   - Fit the model on train as now. Let p̂(x) = P̂(ASD | x).
   - **Calibration scores on the validation set.** For ASD points, s = 1 − p̂. For TC points, s = p̂.
   - **Class thresholds.** For each class k, q̂_k is the ⌈(n_k+1)(1−α)⌉-th smallest score among validation points of class k. If that rank exceeds n_k, then q̂_k = +∞ and the set is trivial.
   - **Prediction set on the test set.** ASD ∈ C(x) iff 1 − p̂ ≤ q̂_ASD; TC ∈ C(x) iff p̂ ≤ q̂_TC. Equivalently:
     - {ASD, TC} iff 1 − q̂_ASD ≤ p̂ ≤ q̂_TC;
     - {ASD} iff p̂ > q̂_TC;
     - {TC} iff p̂ < 1 − q̂_ASD;
     - ∅ iff q̂_TC < p̂ < 1 − q̂_ASD, which is possible only when q̂_ASD + q̂_TC < 1 (large α).
   - **Binary-case insight.** In binary classification, conformal prediction is selective classification with a calibrated, asymmetric abstention band.
   - **Guarantee.** P(ASD ∈ C | Y = ASD) ≥ 1−α and P(TC ∈ C | Y = TC) ≥ 1−α. Both hold marginally over calibration draws and over subjects within the class.
   - **Per-seed test metrics:**
     - marginal and class-wise coverage;
     - set-size distribution (∅, singleton, both);
     - singleton rate and singleton accuracy;
     - SSC;
     - singleton rate by sex, age band, FIQ tertile, motion tertile, site and missingness pattern;
     - overlap with the 115 hard subjects.
   - **α grid.** 0.1 and 0.2. Add 0.3 to show where empty sets appear.
   - **How to report with n_cal = 222 (computed here from the Beta law).**

     | Calibration cell | n | Coverage distribution at α = 0.1 | SD | 90% range |
     |---|---|---|---|---|
     | Marginal | 222 | Beta(201, 22) | 0.020 | [0.867, 0.932] |
     | Class-wise | ≈108 / 114 | Beta(99, 10) / Beta(104, 11) | ≈0.027 | ≈[0.856, 0.949] |
     | Marginal, cross-conformal on 444 points | 444 | — | 0.014 | — |

     - The marginal coverage is guaranteed to stay below 1−α+1/(n+1) = 0.9045.
     - At α = 0.2 with n = 222, coverage follows Beta(179, 44): SD 0.027, 90% range [0.757, 0.845].
     - Seed-to-seed SD of observed test coverage ≈ sqrt(0.020² + 0.012²) ≈ 0.023, adding test-sampling noise sqrt(0.09/668). So a class-wise coverage of 0.86 in one seed is not a violation.
   - **Subgroup feasibility (computed here).**
     - A non-trivial set at α = 0.1 needs n ≥ 9 in the cell; at α = 0.05 it needs n ≥ 19.
     - Females: if they are about 15% of the sample (an assumption to check against the CSV), n_cal ≈ 33 and the coverage SD is 0.048.
     - Sites: with about 11 validation subjects per site, coverage follows Beta(11, 1) with SD 0.077, and q̂ is simply the maximum score.
     - **Conclusion:** use sex and site as evaluation strata (report coverage and singleton rate per stratum with CIs), not as Mondrian calibration cells.
   - **Tools.**
     - crepes: `WrapClassifier(model).calibrate(X_val, y_val, class_cond=True)`, then `predict_set(X_test, confidence=0.9, smoothing=False)`. For other categories, use `mc=` with a MondrianCategorizer.
     - Or numpy, tested here:
   ```python
   def mondrian_thresholds(p_cal, y_cal, alpha):          # p_cal = P(ASD) on validation
       q = {}
       for k in (0, 1):
           s = np.sort(((1 - p_cal) if k == 1 else p_cal)[y_cal == k]); n = s.size
           r = int(np.ceil((n + 1) * (1 - alpha))); q[k] = np.inf if r > n else s[r - 1]
       return q
   def predict_sets(p_test, q):                           # -> (TC in set, ASD in set)
       return p_test <= q[0], (1 - p_test) <= q[1]
   ```
5. **Data used.** Train fits the model. Validation (n = 222) is the calibration set. Test is used for evaluation only.
6. **Output and presentation.**
   - **Table:** for each α, coverage (marginal / ASD / TC) as mean ± SD over 20 seeds next to the Beta-predicted SD; set-size distribution; singleton accuracy; SSC.
   - **Figure:** singleton rate against α, one line per subgroup.
   - **Identifiability map:** FIQ against mean head motion, coloured by set type.
   - **115-subject breakdown:** {ASD, TC} sets vs confidently wrong singletons.
7. **Pitfalls.**
   - **Validation is used twice.** If XGBoost early stopping or model selection uses the validation set, calibration scores are not exchangeable with test scores, and the guarantee becomes approximate. Remedies:
     - split validation 111/111 (early stopping / calibration);
     - fix the number of trees by inner CV on train;
     - or keep the double use, but document it and check coverage empirically on test.
   - **Coverage is not accuracy.** The error rate among singletons is not controlled, so report singleton accuracy separately. Use Learn-then-Test (item 3) if it needs controlling.
   - **No subgroup guarantee.** Coverage is not guaranteed within sex, site or IQ subgroups.
   - **Site shift breaks exchangeability.** Use the existing leave-one-site-out runs as a stress test: report coverage per held-out site and expect violations.
   - **crepes randomises by default.** `smoothing=True` produces randomised (exact) p-values; state which setting was used.
   - **Never tune α on test.**
   - **Split vs cross-conformal / jackknife+.**
     - Cross-conformal over train+validation (444) or CV+/jackknife+ would cut the coverage SD from about 0.020 to about 0.014 (computed here).
     - But these variants refit K models, which violates "final model trained on train only", so treat them as a sensitivity analysis.
     - Jackknife+/CV+ carry only the worst-case 1−2α guarantee [U]; cross-conformal validity is only approximate [U].
8. **Novelty 3–4 for ABIDE phenotypes; plausibility 5.**

#### Item 8: Venn–Abers calibrated probability intervals
1. **Name.** Inductive Venn–Abers predictor (IVAP), with the cross Venn–Abers predictor (CVAP) as a variant.
2. **Citations.** Vovk & Petej (arXiv 1211.0025) [V link; venue U]; Vovk, Petej & Fedorova (arXiv 1511.00213) [V link; title U]; `venn-abers` on PyPI [V].
3. **Question.** How uncertain is each subject's predicted probability, given that only 222 points calibrate it?
4. **Formula and recipe** [U as to the exact formulas; the code is tested here].
   - For a test score s, fit isotonic regression on the validation pairs plus the extra point (s, 0); its fitted value at s is p0.
   - Repeat with the extra point (s, 1) to get p1. Output the interval [p0, p1].
   - The log-loss-motivated merged probability is p = p1 / (1 − p0 + p1).
   - The width p1 − p0 measures local calibration uncertainty.
   - CVAP combines K folds via geometric means [U].
   ```python
   from sklearn.isotonic import IsotonicRegression
   def ivap(s_cal, y_cal, s):
       ps = [IsotonicRegression(out_of_bounds="clip").fit(np.append(s_cal, s), np.append(y_cal, lab)).predict([s])[0]
             for lab in (0, 1)]
       return ps[0], ps[1], ps[1] / (1 - ps[0] + ps[1])
   ```
5. **Data used.** Validation calibrates; test evaluates.
6. **Output and presentation.**
   - A histogram of interval widths, and width plotted against score.
   - Brier / log-loss of raw vs Platt vs isotonic vs Venn–Abers probabilities on test, with item-1 tests across seeds.
   - The merged probabilities can feed items 5 and 7.
7. **Pitfalls.**
   - Isotonic regression on 222 points is step-like.
   - Widths are largest in the sparse tails, which is exactly where decisions are made.
   - Validity is in the Venn sense (one of p0 and p1 is calibrated). It is not a coverage guarantee.
   - The validation double-use caveat from item 2 applies.
8. **Novelty 3, plausibility 4.**

#### Item 9: Missingness-aware (mask-conditional) conformal
1. **Name.** Pattern-Mondrian and MDA-style calibration augmentation (Zaffran et al. 2023), plus reweighted MCV (Fan et al. 2026).
2. **Citations.** Zaffran et al. ICML 2023 [V]; Fan et al. AISTATS 2026 [V]; arXiv 2405.15641 [V link only].
3. **Question.** Do coverage and identifiability hold for subjects with missing FIQ/VIQ/PIQ or WISC scores, or with site-specific missingness patterns?
4. **Recipe.** This adapts the cited methods and is my inference.
   - **(A) Baseline evaluation.** Define coarse masks, e.g. {FIQ observed / missing} × {WISC observed / missing}. Report test coverage, set size and singleton rate per mask, using the item-2 thresholds.
   - **(B) Mondrian by class × coarse mask.** Use only cells with at least about 20 validation points.
   - **(C) MDA-Exact-style calibration.**
     1. For each test mask m, copy the validation set.
     2. Additionally mask the features in m that are observed.
     3. Re-impute with the imputer fitted on train, or rely on XGBoost's native missing-value handling.
     4. Re-score with the fixed model and compute class-conditional q̂ on these scores.

     This is valid under MCAR only, so for ABIDE it is approximate.
   - Include missingness indicators as model features, as Zaffran et al. recommend.
5. **Data used.** Train fits the model and imputer. Validation is the (augmented) calibration set. Test evaluates each mask.
6. **Output and presentation.** A table and bar chart of coverage and set size per mask pattern, with and without augmentation. The expectation is larger sets or under-coverage when FIQ is missing.
7. **Pitfalls.**
   - ABIDE missingness is structured by site, so it is not MCAR. The mask acts as a proxy for site, which brings back small-cell problems.
   - MCV guarantees from Zaffran et al. assume MCAR; Fan et al. claim general mechanisms, but whether their method covers classification was not verified.
   - "Symmetric imputation" requires that the imputer treat calibration and test points alike; fitting it on train only satisfies this (my inference).
8. **Novelty 4, plausibility 3.**

### Gaps
- No ABIDE-specific conformal studies were found.
- Not re-read in this session: the exact jackknife+/CV+ guarantee and the cross-conformal validity statement.
- The Venn–Abers merge formula and CVAP aggregation are from memory.
- MAPIE v1 argument names were not checked.
- The exact number of females in ABIDE-I and per-site validation counts were not verified; compute them from the CSV.
- Whether Fan et al. 2026 covers classification is not stated in its abstract.

---

## Key question 3: selective classification, learning to defer, and cost-aware feature acquisition (items 3 and 6)

### Takeaway
- **Curves.** Accuracy/risk–coverage curves, summarised by AURC, E-AURC and especially AUGRC (Traub et al., NeurIPS 2024), quantify "accuracy if allowed to abstain".
- **Guarantee.** A validation-chosen threshold with a Clopper–Pearson / Learn-then-Test bound gives a finite-sample guarantee. With 222 calibration points it is loose: an observed 74.8% at 50% coverage gives only a ≥67.1% guarantee.
- **Learning to defer.** Mozannar & Sontag (ICML 2020) need expert predictions on the training data, which ABIDE does not provide for both classes, so deferral must be simulated.
- **Feature acquisition.** The 2025/2026 AFA survey formalises cost-aware acquisition. At n = 222 a rule-based "conformal cascade" over feature groups is feasible and informative.

### Cited Findings
- **Selective risk** = Σ_i ℓ(m(x_i), y_i)·𝟙(g(x_i) ≥ τ) / Σ_i 𝟙(g(x_i) ≥ τ). **Coverage** = P(g(x) ≥ τ), estimated by (1/N) Σ_i 𝟙(g(x_i) ≥ τ). AURC = ∫₀¹ P(Y_f = 1 | g(x) ≥ τ) dP(g(x) ≥ τ). **Generalized risk** = (1/N) Σ_i ℓ·𝟙[g(x_i) ≥ τ]. AUGRC = ∫₀¹ P(Y_f = 1, g(x) ≥ τ) dP(g(x) ≥ τ). AURC causes "excessive over-weighting of high-confidence failures" — [Traub, Bungert, Lüth, Baumgartner, Maier-Hein, Maier-Hein & Jaeger, "Overcoming Common Flaws in the Evaluation of Selective Classification Systems", NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/047c84ec50bd8ea29349b996fc64af4b-Abstract.html), [arXiv html](https://arxiv.org/html/2407.01032v2) [V]
- Geifman & El-Yaniv, "Selective Classification for Deep Neural Networks", NeurIPS 2017 — [NeurIPS PDF](https://papers.NeurIPS.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf), [arXiv 1705.08500](https://arxiv.org/abs/1705.08500) [V]. The selection-with-guaranteed-risk (SGR) procedure, a binomial tail bound with a union bound over a binary search of thresholds, is [U].
- "Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers" introduces E-AURC — [arXiv 1805.08206](https://arxiv.org/pdf/1805.08206) [V link]. The ICLR 2019 venue and the optimal-AURC formula AURC* = r + (1−r)·ln(1−r) are [U].
- Survey: Hendrickx et al., "Machine Learning with a Reject Option: A Survey", *Machine Learning* 2024 — [mlanthology](https://mlanthology.org/mlj/2024/hendrickx2024mlj-machine), [arXiv 2107.11277](https://arxiv.org/abs/2107.11277) [V]
- AURC estimator theory: "A Novel Characterization of the Population Area Under the Risk Coverage Curve (AURC) and Rates of Finite Sample Estimators" — [arXiv 2410.15361](https://arxiv.org/pdf/2410.15361) [V title; content not read]
- Angelopoulos, Bates, Candès, Jordan & Lei, "Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control" — [arXiv 2110.01052](https://arxiv.org/abs/2110.01052v4) [V]. The fixed-sequence / multiple-testing details are [U].
- Mozannar & Sontag, "Consistent Estimators for Learning to Defer to an Expert", ICML 2020 (PMLR v119) — [PMLR](https://proceedings.mlr.press/v119/mozannar20b.html), [arXiv 2006.01862](https://arxiv.org/abs/2006.01862v3) [V]. The surrogate loss L_CE = −log g_y(x) − 𝟙[m = y]·log g_⊥(x) (⊥ = defer; m = expert prediction) is [U].
- **Aronsson, Rahbar & Haghir Chehreghani, "A Survey on Active Feature Acquisition Strategies"** — [IJCAI 2026 proceedings](https://www.ijcai.org/proceedings/2026/860), [arXiv 2502.11067](https://arxiv.org/html/2502.11067v2) [V]:
  - **Formulation.** AFA acquires features one at a time per instance, paying a cost for each, and decides when to stop and predict. The objective trades prediction loss against acquisition cost, via a soft per-cost penalty α or a hard per-instance budget B. It is modelled as an episodic POMDP with a STOP action.
  - **Taxonomy.** Embedded cost-aware predictors; model-based methods; model-free methods; hybrid methods. Myopic conditional mutual information (CMI) is the common baseline.
  - **Representative methods.** Under log loss, Covert et al. (2023) learn a policy matching the myopic CMI rule. Gadgil et al. (2024) approximate CMI with a threshold-based stopping rule. Valancius et al. (2024) is non-myopic, uses costs and a k-NN approximation.
  - **Applications.** Medical decision support and batch acquisition in healthcare are named application settings.
- Erion et al., Nature Biomedical Engineering 2022 — [Nature BME](https://www.nature.com/articles/s41551-022-00872-8.pdf) [V link; published title U]; preprint "CoAI: Cost-Aware Artificial Intelligence for Health Care" — [medRxiv](https://medrxiv.org/content/10.1101/2021.01.19.21249356v1.article-metrics) [V]

### Inferences

#### Item 3: Risk–coverage analysis with a finite-sample selective-accuracy guarantee
1. **Name.** Accuracy–coverage and risk–coverage curves; AURC, E-AURC and AUGRC; validation-calibrated abstention threshold with an SGR / Learn-then-Test / Clopper–Pearson guarantee.
2. **Citations.** Traub et al. 2024 [V]; Geifman & El-Yaniv 2017 [V]; Geifman et al. (arXiv 1805.08206) [V link; venue/formula U]; Hendrickx et al. 2024 [V]; Learn-then-Test [V].
3. **Question.**
   - If the classifier may abstain on the least confident subjects, what accuracy is achieved and guaranteed on the rest?
   - Does the ensemble rank its own errors better than the baseline does?
   - Who gets abstained on?
4. **Formulas and recipe.**
   - **Confidence score.** g(x) = max(p̂, 1−p̂). Alternatives: conformal p-values, or negative Venn–Abers width.
   - **Curve.** Sort the test set by g in decreasing order. For k = 1..N:
     - selective risk R_k = (errors in the top k)/k;
     - generalized risk G_k = (errors in the top k)/N;
     - coverage c_k = k/N.
   - **Summary metrics.** AURC ≈ mean_k R_k. AUGRC ≈ mean_k G_k. E-AURC = AURC − [r + (1−r)·ln(1−r)], where r is the overall error rate.
   - **Reference values for r = 0.348 (computed here).** The optimal-AURC term ≈ 0.069 [U formula]; a random ranking gives AURC ≈ r = 0.348. AUGRC is r²/2 ≈ 0.061 under a perfect ranking and r/2 ≈ 0.174 under a random one (my derivation).
   - **Guarantee recipe on validation.**
     1. Pre-specify a decreasing sequence of confidence thresholds τ_1 > τ_2 > ….
     2. At each threshold, with e errors among k accepted points, compute the one-sided (1−δ) Clopper–Pearson upper bound on selective error: UB = Beta.ppf(1−δ, e+1, k−e).
     3. Keep relaxing the threshold while UB ≤ r*, and stop at the first failure. This is fixed-sequence testing in the Learn-then-Test spirit and controls family-wise error at δ [U details].
     4. Report the realised test selective accuracy at the chosen τ.
   - **Guarantee width at n_val = 222 (computed here, illustrative accuracies).** The bound sits about 8–10%p below the observed accuracy.

     | Coverage | Accepted | Observed accuracy | One-sided 95% lower bound |
     |---|---|---|---|
     | 30% | 67 | 0.806 | 0.709 |
     | 50% | 111 | 0.748 | 0.671 |
     | 70% | 155 | 0.697 | 0.630 |
     | 100% | 222 | 0.653 | 0.597 |
   ```python
   def risk_coverage(conf, correct):
       o = np.argsort(-conf); err = 1 - correct[o].astype(float)
       k = np.arange(1, err.size + 1); cum = np.cumsum(err); r = err.mean()
       sel, gen = cum / k, cum / err.size
       return dict(AURC=sel.mean(), EAURC=sel.mean() - (r + (1-r)*np.log(1-r)), AUGRC=gen.mean())
   ```
5. **Data used.** Train fits the model. Validation chooses τ and carries the guarantee. Test gives the curves, AURC/AUGRC and the realised selective accuracy.
6. **Output and presentation.**
   - Accuracy–coverage curves for both models with seed bands.
   - A table of accuracy at 30/50/70/100% coverage, plus AURC, E-AURC and AUGRC (mean ± SD), with model differences tested as in item 1.
   - The composition of the accepted and rejected sets by subgroup, and where the 115 hard subjects land.
7. **Pitfalls.**
   - AURC confounds base accuracy with ranking quality; compare models with E-AURC or AUGRC.
   - AURC over-weights high-confidence failures (Traub et al.).
   - Confidently wrong subgroups (high-IQ/low-motion ASD) cannot be rescued by abstention. Selective prediction only helps with errors that are already uncertain.
   - Choose τ on validation, never on test.
   - The guarantee is marginal over subjects, not per subgroup.
   - Ties in tree-ensemble scores make the curve step-like.
8. **Novelty 3, plausibility 5.**

#### Item 6: Cost-aware staged acquisition ("conformal cascade") with a learning-to-defer framing
1. **Name.** A conformal cascade over feature groups, with simulated expert deferral.
2. **Citations.** AFA survey (IJCAI 2026) [V]; Mozannar & Sontag 2020 [V; loss U]; Erion et al. 2022 [V link]; Covert / Gadgil / Valancius as summarised in the survey [V via survey].
3. **Question.**
   - Which subjects can be classified from cheap demographics, which need IQ testing, and which need MRI or an expert assessment?
   - What accuracy does each unit of cost buy?
   - Does a "phenotype-only" model silently rely on scan-derived features?
4. **Recipe.** This is my design, built on the cited framing.
   - **Feature groups:**
     - G0 = {age, sex, handedness};
     - G1 = G0 + {FIQ/VIQ/PIQ, IQ test type, sparse WISC-IV};
     - G2 = G1 + {MRI QC metrics, head motion, eye status}.
   - **Models and thresholds.** Train f0, f1 and f2 on train. Compute class-conditional conformal thresholds for each stage on validation.
   - **Policy.**
     1. At stage s, stop and predict if the set is a singleton; otherwise acquire the next group.
     2. If the set is still {ASD, TC} after G2, "defer to an expert" with simulated accuracy a_E ∈ {0.80, 0.90, 0.95}. This is a sensitivity sweep; no literature value is asserted.
   - **Costs.** User-chosen units, e.g. c0 = 0, c1 = 1, c2 ∈ {5, 10}.
   - **Comparators:** static f0, f1 and f2; and a myopic rule of the survey's CMI type, "acquire the next group if the expected entropy reduction exceeds λ·cost", estimated with f_{s+1} on train.
5. **Data used.** Train fits the stage models. Validation sets the stage thresholds. Test evaluates the cascade.
6. **Output and presentation.**
   - An accuracy vs mean-cost Pareto plot (cascade vs static models).
   - Stage occupancy by subgroup, i.e. who needs the MRI-derived stage.
   - System accuracy vs deferral rate for each a_E.
7. **Pitfalls.**
   - **Head-motion and QC metrics are MRI by-products.** A "phenotype-only" model that uses them presupposes a scan; the cascade makes this explicit. Head motion is also an ASD-associated confound.
   - **ADOS/ADI-R likely leak the label (inference).** These fields are probably recorded mostly for ASD participants. Check missingness by DX_GROUP: if so, acquiring ADOS leaks the label, so do not use it as a feature. Simulate the expert instead.
   - **True learning to defer is not possible here.** It needs expert predictions for both classes in the training data.
   - **Coverage is stage-wise.** End-to-end coverage of the cascade must be checked empirically, because sequential look-ups create multiplicity.
   - **Learned policies will overfit.** With 222 training subjects, RL or other learned AFA policies (the survey's model-free class) would overfit; keep the policy group-level and rule-based.
8. **Novelty 4, plausibility 3–4.**

### Gaps
- ADOS availability by diagnosis in the ABIDE-I CSV was not checked.
- ADOS-2 sensitivity and specificity values were not researched, so the expert accuracy is left as a sweep parameter.
- The Mozannar–Sontag loss, the SGR algorithm, the Learn-then-Test procedure details and the E-AURC optimal formula are from memory.
- AFA evaluation metrics: the survey does not describe a standard accuracy-vs-cost curve protocol (per the fetched text).

---

## Key question 1: Bayes error and accuracy-ceiling estimation (item 4)

### Takeaway
At N = 1112 with about 15–25 mixed-type, partly missing features, no estimator gives a trustworthy point value for the Bayes error rate (BER). The defensible deliverable is a **bracket**:
- **Lower bounds on BER:** kNN/Cover–Hart and Friedman–Rafsky/Henze–Penrose, each on a fixed, documented representation and compared against a permutation null.
- **Upper bound on BER:** the best classifier's held-out error, 0.348.
- **Exact plug-in BERs for nuisance-only predictors:** site alone and missingness pattern alone. These measure the artefact component.
- **Validation:** a FeeBee-style label-noise check.

The direct estimators of Ishida et al. (ICLR 2023) and Ushio et al. (2025/2026) need soft labels or several labels per subject, so they do not apply to ABIDE.

### Cited Findings
- **FeeBee** — Renggli, Rimanic, Hollenstein & Zhang, "Evaluating Bayes Error Estimators on Real-World Datasets with FeeBee" — [arXiv 2108.13034](https://arxiv.org/abs/2108.13034), [NeurIPS 2021 listing](https://neurips.cc/virtual/2021/29872), [code](https://github.com/ds3lab/feebee) [V]. The Datasets & Benchmarks track is [U]. Content from [ar5iv](https://ar5iv.labs.arxiv.org/html/2108.13034) [V]:
  - **Label-noise injection.** With uniform label noise ρ, the noisy BER is R*(X, Y_ρ) = R*(X, Y) + ρ(1 − 1/C − R*(X, Y)). It must lie between ρ(1−1/C) and s + ρ(1−1/C−s), where s is the state-of-the-art error.
  - **1NN lower bound:** R̂ = (R_X)_{n,1} / (1 + sqrt(1 − C·(R_X)_{n,1}/(C−1))). For C = 2 the kNN versions are (R_X)_{n,k}/(1+√(2/k)) for k = 2 and (R_X)_{n,k}/(1+√(1/k)) for k > 2.
  - **Estimators evaluated:** DE-kNN, KDE, GHP, 1NN-kNN, 1NN, kNN, kNN-LOO and kNN-Extrapolate.
  - **Results.** For lower bounds, 1NN, kNN, kNN-LOO and GHP consistently do best. No single estimator consistently wins on upper bounds.
  - **Practical findings.** Feature transformations are necessary. kNN-Extrapolate needs samples that grow exponentially with dimension. A weak state-of-the-art reference increases uncertainty.
- **Ishida, Yamane, Charoenphakdee, Niu & Sugiyama**, "Is the Performance of My Deep Network Too Good to Be True? A Direct Approach to Estimating the Bayes Error in Binary Classification", ICLR 2023 (oral) — [ICLR](https://iclr.cc/virtual/2023/oral/12692), [arXiv 2202.00395](https://arxiv.org/abs/2202.00395v2) [V]:
  - **Estimator.** β̂ = (1/n) Σ min{c_i, 1−c_i}, with soft labels c_i = p(y = +1 | x_i). It is instance-free.
  - **Hard labels.** With m hard labels per instance, the naive estimator is biased, with bias bounded by 1/(2√m) + sqrt(log(2n√m)/(2m)). The bound is vacuous at m = 1.
  - **Other variants:** a Pconf variant and a sign-label variant — [ar5iv](https://ar5iv.arxiv.org/html/2202.00395) [V]
- **Ushio, Ishida & Sugiyama (2025)**, "Practical estimation of the optimal classification error with soft labels and calibration": "even perfectly calibrated soft labels can result in a substantially inaccurate estimate"; isotonic calibration of soft labels gives a statistically consistent estimator under a weaker assumption — [arXiv 2505.20761](https://arxiv.org/abs/2505.20761) [V]
- **Ushio, Ishida & Sugiyama (2026)**, "Bayes-Optimal BER and AUC: Estimation and Evaluation of Estimators": soft-label estimators of the optimal balanced error rate and AUC, isotonic recovery of corrupted soft labels, and a FeeBee-style evaluation extended to BER/AUC — [arXiv 2609.02304](https://arxiv.org/abs/2609.02304) [V; abstract only, so no formulas]
- **Henze–Penrose divergence and Friedman–Rafsky estimator** (Sekeh, Noshad, Moon & Hero, "Convergence Rates for Empirical Estimation of Binary Classification Bounds", *Entropy* 21(12):1144, 2019) — [PMC7514489](https://pmc.ncbi.nlm.nih.gov/articles/PMC7514489/) [V]:
  - **Divergence.** D_p(f0, f1) = (1/(4pq))·[∫ (p·f0 − q·f1)² / (p·f0 + q·f1) dx − (p−q)²]. Equivalently, D_p = u_p/(4pq) − (p−q)²/(4pq), so **u_p = 4pq·D_p + (p−q)²**.
  - **Estimator.** Build a Euclidean MST on the pooled sample and let R_{m,n} be the number of edges joining different classes. Then 1 − R_{m,n}·(m+n)/(2mn) → D_p almost surely.
  - **Bayes error.** ε = ∫ min{p·f0, q·f1} dx.
  - **Rates.** Bias O((m+n)^(−η²/(d(η+1)))) and variance O((m+n)^(−1)). For fixed N the MSE rate worsens with dimension.
- **Berisha, Wisler, Hero & Spanias**, "Empirically Estimable Classification Bounds Based on a Nonparametric Divergence Measure", *IEEE Trans. Signal Process.* 64(3):580–591, 2016, DOI 10.1109/TSP.2015.2477805 — [author PDF](https://sensip.engineering.asu.edu/wp-content/uploads/sites/68/2020/03/Empirically-Estimable-Classification-Bounds-Based-on-a-Nonparametric-Divergence-Measure.pdf) [V]:
  - The bounds are tighter than the Bhattacharyya bounds for equiprobable classes but "may not be tighter ... for non-equiprobable classes".
  - Empirically estimated bounds can cross the Bhattacharyya bound at small separations because of finite-sample bias and variance.
  - For disjoint supports, both bounds equal 0.
  - **The inequality itself could not be extracted from the fetched text:** ½ − ½·sqrt(u_p) ≤ ε ≤ ½ − ½·u_p is [U]. It is consistent with the disjoint-support statement and with ε = min(p, q) when D_p = 0.
- **Multi-class extension.** Sekeh, Oselio & Hero, "Learning to Bound the Multi-class Bayes Error" — [arXiv 1811.06419](https://arxiv.org/abs/1811.06419v1) [V; IEEE TSP 2020 venue U]
- **Ensemble estimator.** Noshad, Xu & Hero, "Learning to Benchmark: Determining Best Achievable Misclassification Error from Training Data" (arXiv 2019) uses "an ensemble of ε-ball estimators and Chebyshev approximation" and reaches "an optimal (parametric) mean squared error (MSE) rate of O(N^−1)" under smoothness — [arXiv 1909.07192](https://arxiv.org/abs/1909.07192v1) [V]. A Julia implementation exists — [LearnBenchmark.jl](https://github.com/Helmuthn/LearnBenchmark.jl) [V link].
- **Classic source.** Cover, T. & Hart, P., "Nearest neighbor pattern classification", *IEEE Trans. Inf. Theory* 13(1):21–27, 1967 [U]. For two classes the asymptotic inequality is R* ≤ R_1NN ≤ 2R*(1−R*), and FeeBee's 1NN formula is its inversion.

### Inferences

#### Item 4: Bayes-error (accuracy-ceiling) bracket for phenotype-only ASD classification
1. **Name.** A BER bracket made of:
   - kNN / Cover–Hart lower bound;
   - Friedman–Rafsky / Henze–Penrose lower and upper bounds;
   - exact plug-in BER for nuisance-only predictors;
   - FeeBee-style noise validation;
   - learning-curve asymptote (optional; reference not verified).

   Direct soft-label estimators are not applicable.
2. **Citations.** FeeBee [V]; Ishida 2023 [V]; Ushio 2025/2026 [V]; Sekeh 2019 [V]; Berisha 2016 [V; inequality U]; Noshad 2019 [V]; Cover–Hart [U].
3. **Question.** With these phenotype features and their missingness:
   - what accuracy is achievable at best;
   - how far is the 0.652 ensemble from that ceiling;
   - how much of the achievable accuracy is explained by site recruitment ratios or missingness patterns alone?
4. **Formulas and recipe.**
   - **(a) Fix and document a representation Z.** Standardise numeric fields, one-hot encode categoricals, use train-fitted imputation plus missingness indicators, and optionally reduce to ≤ 10 dimensions with PCA (FeeBee: transformations help). Run at least two variants: with/without missingness indicators, and with/without MRI-QC features. The BER is a property of Y given Z, so quote it as a ceiling for that feature set.
   - **(b) kNN / Cover–Hart.** Compute the leave-one-out 1NN error R̂1. The lower bound is LB = R̂1 / (1 + sqrt(1 − 2R̂1)); for k > 2 use LB_k = R̂_k / (1 + sqrt(1/k)) (FeeBee).
   - **(c) Friedman–Rafsky / Henze–Penrose.**
     1. Build the MST on Z (a 1112² distance matrix is trivial in size).
     2. R = the number of cross-class edges.
     3. D̂ = max(0, 1 − R(m+n)/(2mn)), with m = 539 and n = 573.
     4. u = 4pq·D̂ + (p−q)².
     5. BER ∈ [½ − ½·√u, ½ − ½·u].
     6. Repeat with shuffled labels (≥ 200 permutations) to get the null distribution of D̂, and bootstrap over subjects for a CI.
     - Under the null, E[R] = 2mn/(m+n) = 555.5 of the 1111 MST edges (computed here).
   - **(d) Upper bound on BER.** The best model's held-out error, 0.348, for the same information set.
   - **(e) Plug-in BER for discrete nuisance predictors** (exact for discrete X; my inference). BER(Y | S) = Σ_s P(s)·min(P(ASD | s), P(TC | s)), with S = site; do the same for the missingness pattern M and for (site, sex). Estimate on the non-test data and also evaluate the implied majority rule on test, to avoid optimism.
   - **(f) FeeBee check on ABIDE.** Flip labels uniformly with probability ρ ∈ {0, 0.1, …, 0.5} and recompute each estimator. With C = 2 and s = 0.348, the valid region is [0.5ρ, 0.348 + 0.152ρ] (computed here). Estimators that leave it are unreliable on this data.
   - **(g) Why Ishida-type estimators fail here.** ABIDE has one hard label per subject (m = 1), so their bound is vacuous. Plugging the model's own calibrated probabilities in as soft labels estimates E[min(p̂, 1−p̂)]. That is the Bayes error of the score, which is ≥ BER(X), so it just restates the model's error (my inference). Ushio et al. warn that calibration alone is insufficient.
   - **Reference values (computed here).**
     - Cover–Hart: 1NN error 0.40 → BER ≥ 0.276 (ceiling ≤ 0.724); 0.42 → ≥ 0.300 (≤ 0.700); 0.45 → ≥ 0.342 (≤ 0.658, barely above the achieved 0.652, a warning sign that the finite-sample bound is unreliable).
     - HP at p = 0.4847: D_p = 0.1 → BER ∈ [0.341, 0.450]; 0.2 → [0.276, 0.400]; 0.3 → [0.226, 0.350].
     - Chance accuracy = max(p, q) = 0.515.
   - **Synthetic sanity check (computed here; one draw).** 8 features, 2 of them informative, N = 1112, true BER ≈ 0.33.
     - Results: 1NN error 0.437 gave LB 0.323; the HP bracket was [0.320, 0.435]; logistic regression error was 0.353.
     - But with shuffled labels, HP gave D̂ = 0.032, so a BER lower bound of 0.410: an apparent ceiling of 0.59 with zero signal. **A permutation null is mandatory.**
   ```python
   from scipy.sparse.csgraph import minimum_spanning_tree
   from scipy.spatial.distance import pdist, squareform
   def hp_bounds(Z, y):
       D = squareform(pdist(Z)); D[D == 0] = 1e-12; np.fill_diagonal(D, 0)   # keep duplicate points connected
       T = minimum_spanning_tree(D).tocoo(); R = int(np.sum(y[T.row] != y[T.col]))
       m, n = int((y == 1).sum()), int((y == 0).sum()); p = m/(m+n); q = 1-p
       Dp = max(0.0, 1 - R*(m+n)/(2*m*n)); u = 4*p*q*Dp + (p-q)**2
       return Dp, 0.5 - 0.5*np.sqrt(u), 0.5 - 0.5*u      # D_p, BER lower, BER upper
   def cover_hart_lb(Z, y):
       D = squareform(pdist(Z)); np.fill_diagonal(D, np.inf); R = np.mean(y[D.argmin(1)] != y)
       return R, R / (1 + np.sqrt(max(1 - 2*R, 0)))
   ```
5. **Data used.** Treat this as a descriptive dataset analysis run on all 1112 subjects after every modelling decision is frozen, since it selects nothing. For strict adherence to the protocol, repeat it on the 444 non-test subjects per seed. The upper bound uses the existing test errors.
6. **Output and presentation.** A "ceiling chart" with:
   - horizontal reference lines: chance 0.515, site-only accuracy, mask-only accuracy, baseline 0.623, ensemble 0.652;
   - intervals for the kNN and HP bounds with bootstrap and permutation-null bands;
   - optionally, the learning-curve asymptote;
   - a table of estimates per representation.

   Example headline: "phenotype-only ceiling plausibly in [x, y]; site alone explains z".
7. **Pitfalls.**
   - The bounds are asymptotic. The finite-sample 1NN error is biased upward, so the "lower bound" can overshoot.
   - Distance metric, scaling and one-hot encoding change kNN and MST results; report the sensitivity.
   - Informative, site-structured missingness can make BER(X_obs, M) smaller than the complete-data BER, so the ceiling includes artefact signal.
   - Ties in discrete features distort the MST; jitter, or use the ε trick in the code above.
   - Convergence slows with dimension.
   - HP bounds beat Bhattacharyya only for near-equiprobable classes, which holds here (p ≈ 0.485).
   - Never present a single point estimate as "the" Bayes error.
8. **Novelty 4–5, plausibility 3.**

### Gaps
- The exact Berisha et al. Theorem 2 inequality could not be text-extracted; the equations were stripped in the fetched text.
- I found no evaluation of BER estimators on small, mixed-type, partially missing clinical tabular data. FeeBee used computer-vision and NLP datasets.
- Ushio et al. 2026 was read at abstract level only, so the Bayes-optimal AUC formulas are unknown.
- References for learning-curve extrapolation (e.g. inverse power law) were not verified in this session.

---

## Key question 5: clinical utility — decision curves, prevalence shift and calibration pitfalls (items 5 and 7)

### Takeaway
- **Prevalence gap.** ABIDE's 48.5% ASD is about 15× the population prevalence (32.2/1000 = 1 in 31 in CDC 2022 data; boys 49.2, girls 14.3).
- **PPV collapses.** With sensitivity = specificity ≈ 0.65 (LR+ ≈ 1.86), PPV falls from 0.64 in ABIDE to about 0.06 at population prevalence (≈16 false positives per true positive). A prediction of 0.9 in ABIDE corresponds to about 0.24 after a Bayes prior shift.
- **Decision curves** must use the prevalence-weighted net benefit NB = se·π − (1−sp)(1−π)·pt/(1−pt).
- **Calibration noise floor.** On 668 test points, even a perfectly calibrated model shows ECE ≈ 0.04–0.05, so already-computed ECE differences may be noise. Prefer CORP reliability diagrams, Brier skill relative to the uncertainty term (0.2498), and calibration slope/intercept.

### Cited Findings
- **Population prevalence (CDC, 2022 data).** 32.2 per 1,000 (≈1 in 31); boys 49.2 and girls 14.3 per 1,000; site range 9.7 to 53.1 per 1,000 — [Shaw et al., MMWR 2025;74(2):1–22, DOI 10.15585/mmwr.ss7402a1](https://www.cdc.gov/mmwr/volumes/74/ss/ss7402a1.htm) [V]
- **Net benefit.** "net benefit = sensitivity × prevalence – (1 – specificity) × (1 – prevalence) × w", where w is the odds at the threshold probability. A 10% threshold (odds 1:9) means missing disease is judged 9× worse than an unnecessary intervention. Investigators "should first work out a clinically reasonable range of threshold probabilities", and the plausible range "depends critically on context". A model is recommended if it has the highest net benefit across a range of clinically reasonable preferences — [Vickers, van Calster & Steyerberg, "A simple, step-by-step guide to interpreting decision curve analysis", Diagn Progn Res 2019;3:18](https://pmc.ncbi.nlm.nih.gov/articles/PMC6777022/) [V]
- Vickers, Van Calster & Steyerberg, BMJ 2016;352:i6 — [BMJ PDF](https://www.bmj.com/content/352/bmj.i6.full.pdf) [V link; title "Net benefit approaches to the evaluation of prediction models, molecular markers, and diagnostic tests" U]. The original DCA paper (Vickers & Elkin, *Med Decis Making* 2006) is [U].
- Van Calster et al., "Calibration: the Achilles heel of predictive analytics", BMC Medicine 2019 — [PubMed 31842878](https://pubmed.ncbi.nlm.nih.gov/31842878/), [PMC6912996](https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996) [V]. Its exact recommendations on slope and intercept were not re-read [U].
- Dimitriadis, Gneiting & Jordan, "Stable reliability diagrams for probabilistic classifiers" (CORP), PNAS 2021 — [PMC7923594](https://pmc.ncbi.nlm.nih.gov/articles/PMC7923594), [arXiv 2008.03033](https://arxiv.org/abs/2008.03033v1) [V]. The decomposition S̄ = MCB − DSC + UNC via PAV is [U].
- Kumar, Liang & Ma, "Verified Uncertainty Calibration", NeurIPS 2019 — [NeurIPS](https://papers.nips.cc/paper/8635-verified-uncertainty-calibration), [arXiv 1909.10155](https://arxiv.org/abs/1909.10155v2) [V]. The claim that binned estimates underestimate the calibration error of scaling methods, and the proposed debiased estimator, are [U].
- Roelofs, Cain, Shlens & Mozer, "Mitigating Bias in Calibration Error Estimation", AISTATS 2022 (PMLR 151) — [PMLR](https://proceedings.mlr.press/v151/roelofs22a.html), [arXiv 2012.08668](https://arxiv.org/abs/2012.08668v3) [V]. The full author list and the ECE_sweep details (equal-mass bins, largest monotone bin count) are [U].
- TRIPOD+AI statement (Collins et al., BMJ 2024) — [PMC11025451](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11025451/) [V]
- Classic sources [U]: Murphy 1973 for the Brier decomposition BS = REL − RES + UNC; Saerens et al. 2002 (*Neural Computation*) for prior-shift adjustment of classifier outputs.

### Inferences

#### Item 5: Prevalence-shift translation and prevalence-weighted decision curve analysis
1. **Name.** Bayes prior-shift recalibration; PPV/NPV at population prevalence; decision curves with prevalence-weighted net benefit.
2. **Citations.** Shaw et al. 2025 [V]; Vickers et al. 2019 [V]; Vickers et al. BMJ 2016 [V link]; TRIPOD+AI [V]; Saerens 2002 [U]; Vickers & Elkin 2006 [U].
3. **Question.** What would the phenotype classifier's output mean at about 3% prevalence, and does it beat "refer all" or "refer none" anywhere in a reasonable threshold range?
4. **Formulas and recipe.**
   - **Prior shift.** logit p′ = logit p̂ + ln(π′/(1−π′)) − ln(π/(1−π)), with π = 539/1112. This is Bayes' rule under the label-shift assumption.
   - **Predictive values.** PPV = se·π′ / (se·π′ + (1−sp)(1−π′)); NPV = sp(1−π′) / (sp(1−π′) + (1−se)π′); LR+ = se/(1−sp).
   - **Net benefit.** NB(pt) = se(pt)·π′ − (1 − sp(pt))(1 − π′)·pt/(1−pt), with se and sp recomputed at each threshold on the test set. "Treat all" is the special case se = 1, sp = 0: NB = π′ − (1−π′)·pt/(1−pt).
   ```python
   def prior_shift(p, pi_old=539/1112, pi_new=0.0322):
       lo = np.log(p/(1-p)) + np.log(pi_new/(1-pi_new)) - np.log(pi_old/(1-pi_old)); return 1/(1+np.exp(-lo))
   def net_benefit(y, p_new, pt, prev):     # sens/spec from the sample; prevalence re-weighted
       pos = p_new >= pt; se = pos[y==1].mean(); sp = 1 - pos[y==0].mean()
       return se*prev - (1-sp)*(1-prev)*pt/(1-pt)
   ```
   - **Probability translation (computed here).** At π′ = 0.0322 the logit shift is −3.34. ABIDE probabilities translate as 0.5 → 0.034, 0.7 → 0.076, 0.8 → 0.124, 0.9 → 0.241, 0.95 → 0.402, 0.99 → 0.778. For girls (π′ = 0.0143) 0.9 → 0.122; for boys (π′ = 0.0492) 0.9 → 0.331.
   - **PPV under prevalence shift (computed here; se = sp = 0.65, LR+ 1.86, LR− 0.54).**

     | Setting | Prevalence | PPV | False positives per true positive |
     |---|---|---|---|
     | ABIDE | 0.485 | 0.636 | — |
     | Boys (CDC 2022) | 0.0492 | 0.088 | — |
     | All (CDC 2022) | 0.0322 | 0.058 | 16.2 |
     | Girls (CDC 2022) | 0.0143 | 0.026 | 37 |
     | Illustrative | 0.01 | 0.018 | — |

     NPV at population prevalence is ≥ 0.97 in every case, but that is mostly the base rate.
   - **Net-benefit illustration (computed here; fixed operating point, so illustrative only).** At π′ = 0.0322:
     - pt = 0.05: NB = +0.003 vs treat-all −0.019, i.e. about 3 net true positives per 1,000 screened;
     - pt = 0.10: NB = −0.017.
   - **Synthetic check (computed here).** With a recalibrated synthetic model at AUROC ≈ 0.71, NB(pt = 0.05) = +0.006.
5. **Data used.** Test predictions, after any validation-fitted calibration. No retraining.
6. **Output and presentation.**
   - A PPV/NPV table across prevalences (ABIDE, boys, all, girls).
   - Decision curves at ABIDE prevalence and at population prevalence, with seed bands, against treat-all and treat-none.
   - The probability-translation table.
   - One sentence for the report: "a 0.9 in ABIDE is ≈0.24 in a 1-in-31 population".
7. **Pitfalls.**
   - **Label shift may not hold.** The prior shift assumes p(x | y) transports, which is doubtful. ABIDE controls are research volunteers, ASD participants are already diagnosed, and some sites matched on IQ (spectrum bias). Present the analysis as hypothetical.
   - **Decision curves at 48% prevalence are not clinically meaningful.**
   - **Thresholds.** Pre-specify a clinically reasonable range; it "depends critically on context".
   - **Recompute se and sp at every threshold.** The fixed-operating-point numbers above are for illustration only.
   - **Calibrate first.** The model must be calibrated before running decision curves.
8. **Novelty 3, plausibility 5.**

#### Item 7: Calibration measurement for small test sets
1. **Name.** ECE with a resampling noise floor and equal-mass bins; CORP (PAV) reliability diagrams and score decomposition; Brier skill; calibration slope and intercept.
2. **Citations.** Kumar et al. 2019 [V; claims U]; Roelofs et al. 2022 [V; method details U]; Dimitriadis et al. 2021 [V; decomposition U]; Van Calster et al. 2019 [V]; Murphy 1973 [U].
3. **Question.** Is the ensemble really better calibrated than the baseline, or are the already-computed ECE and Brier differences within sampling noise at n_test = 668?
4. **Formulas and recipe.**
   - ECE_bin = Σ_b (n_b/N)·|ȳ_b − p̄_b|.
   - **Noise floor (computed here).** I simulated perfectly calibrated synthetic scores with AUROC ≈ 0.67 (4000 replications). Mean ECE and 5–95% range:

     | N | Binning | Mean ECE | 5–95% |
     |---|---|---|---|
     | 668 | 10 equal-width | 0.038 | 0.021–0.057 |
     | 668 | 15 equal-width | 0.046 | — |
     | 668 | 10 equal-mass | 0.047 | — |
     | 668 | 5 equal-mass | 0.033 | — |
     | 222 | 10 equal-width | 0.065 | 0.036–0.099 |

     **Rule:** an ECE ≲ 0.05 on 668 test subjects cannot be distinguished from perfect calibration. For your own scores, draw y* ~ Bernoulli(p̂), recompute ECE many times, and report where the observed ECE falls in that null distribution.
   - **Brier decomposition.** BS = REL − RES + UNC with UNC = ȳ(1−ȳ) ≈ 0.2498 at ABIDE prevalence (computed here). Brier skill score BSS = 1 − BS/UNC.
   - **CORP.** Fit PAV (isotonic) recalibration p̃. Then MCB = S(p̂) − S(p̃), DSC = S(ȳ) − S(p̃), UNC = S(ȳ), and S̄ = MCB − DSC + UNC [U].
   - **Logistic recalibration.** Fit logit P(Y=1) = a + b·logit p̂. A slope b < 1 means predictions are too extreme. The intercept with b fixed at 1 measures calibration-in-the-large.
5. **Data used.** Calibrators are fit on validation; all metrics are computed on test.
6. **Output and presentation.**
   - A CORP reliability diagram with consistency bands.
   - A table of BS, BSS, MCB/REL, DSC/RES, equal-mass ECE with its null 95th percentile, slope and intercept, with model differences tested as in item 1.
7. **Pitfalls.**
   - The ECE value depends on the number and type of bins.
   - Equal-width bins are sparse in the tails.
   - At small N, ECE is biased upward.
   - ECE values are not comparable across different N.
   - ECE measured on the same validation data used to fit the calibrator is optimistic.
   - Calibration must be redone after any prevalence shift (item 5).
8. **Novelty 2, plausibility 5.**

### Gaps
- Not verified this session: DCA methodology specific to case-control sampling (beyond the prevalence-weighted NB formula), the Murphy and CORP decomposition formulas, and the ECE_sweep details.
- The exact TRIPOD+AI item numbers covering calibration and uncertainty reporting were not checked.
- How transportable ABIDE's p(x | y) is to population settings is unknown; no study of this was found.
