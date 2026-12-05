# Clinical and psychometric knowledge for classifying ASD vs TC from ABIDE-I phenotypes alone (focus: the high-IQ / low-motion ASD blind spot)

Conventions used throughout:
- **Effect sizes.** d = Cohen's d, with positive meaning ASD is higher unless stated otherwise. I convert AUROC to d with d = sqrt(2)·Φ⁻¹(AUROC), which assumes equal-variance binormal distributions. I convert OR to d with d = ln(OR)·sqrt(3)/π. I computed these conversions myself; they are standard formulas, not values reported by the cited papers.
- **"Local label-free check".** These are descriptive statistics I computed on `/home/claude/untrusted/zip1/abide.csv`. DX_GROUP was dropped before any computation, so there is no label leakage and no test labels were seen. The scripts are in `/home/claude/research_scratch/`.
- **"Expected ΔAUROC".** This is a rough heuristic, not a result. It assumes a base phenotype model with AUROC 0.65–0.70 (d0 ≈ 0.54–0.74) and a new cue roughly independent of it. Under that assumption the combined effect is d = sqrt(d0² + d_new²), and the gain applies only to the fraction of subjects where the cue is observed. Examples: d_new 0.2 at full coverage gives ≈ +0.6–0.9 pp; d_new 0.3 at full coverage gives ≈ +1.4–2.0 pp; d_new 0.8 at 14% coverage gives ≈ +1.1–1.4 pp.
- **Novelty and plausibility** are rated 1–5. Novelty is judged against the "already done" list in the brief.

## 1. Cognitive-profile SHAPE (not level): VIQ–PIQ discrepancy, the WISC-IV index profile, and subtest scatter

### Takeaway
The best-supported shape signal in ASD is a processing-speed (PSI) and, to a lesser degree, working-memory (WMI) trough relative to reasoning and verbal indices. The trough is about 10 points (about 0.7 SD) within-person, and it holds in a meta-analysis and in high-functioning samples. VIQ–PIQ direction is inconsistent: HFA tends toward PIQ ≥ VIQ and Asperger toward VIQ > PIQ, so only a **two-sided**, test-type-standardized and IQ-level-conditioned discrepancy is safe to use.

In ABIDE the most usable shape feature is not the sparse WISC subtests. It is the **FIQ residual left after predicting FIQ from VIQ/PIQ within test type**. For WISC-IV-tested subjects (KKI, UCLA) that residual carries WMI/PSI information, and for DAS-II-tested subjects (Yale) it carries the extra GCA cluster.

### Cited Findings
- **Asperger vs HFA meta-analysis (52 studies).** Individuals with Asperger's disorder (AspD) had significantly higher FIQ, VIQ and PIQ than HFA. Within AspD, VIQ > PIQ; "VIQ was similar to PIQ in individuals with HFA". The authors read this as evidence of two subtypes. The accessible abstract gives no numeric effect sizes, so the magnitude is unverified. — [Chiang HM, Tsai LY, Cheung YK, Brown A, Li H. "A meta-analysis of differences in IQ profiles between individuals with Asperger's disorder and high-functioning autism." J Autism Dev Disord 2014;44(7). doi:10.1007/s10803-013-2025-2](https://mijn.bsl.nl/a-meta-analysis-of-differences-in-iq-profiles-between-individual/557594)
- **Wechsler index meta-analysis.** Scope: 18 data sources, 24 samples, 1,842 individuals; WAIS-IV for adults and WISC-V for children.
  - Pooled index means for autistic children: VCI 95.7, VSI 96.6, FRI 96.5, WMI 89.1, PSI 86.6, FSIQ 91.8.
  - Pooled index means for autistic adults: VCI 97.3, PRI 96.9, WMI 92.9, PSI 86.7, FSIQ 92.7.
  - Against the norm: in children, WMI was 10.9 points below (medium effect) and PSI 13.4 points below (large effect). In adults, PSI was 13.3 points below (large effect).
  - Within-person, children: WMI 7.6 and PSI 10.4 points below FRI.
  - Within-person, adults: WMI 5.84 points below PRI (p = .010) and PSI 9.2 points below PRI (p < .001).
  - VCI did not differ from the reasoning indices. The authors call this a "spiky" profile, and Coding was the lowest subtest.
  - Heterogeneity was very high (I² 92–98%) but fell after adjusting for nonverbal ability.
  - Autism vs ADHD showed no significant index differences. PSI trended lower in autism (adults −9.6, p = .059; children −5.9, p = .062).
  - FSIQ inclusion cutoffs of roughly 60–80 were common, which the author notes may bias profiles.
  — [Wilson AC. "Cognitive Profile in Autism and ADHD: A Meta-Analysis of Performance on the WAIS-IV and WISC-V." Arch Clin Neuropsychol 2024;39(4):498–515 (online 2023), doi:10.1093/arclin/acad073](https://pmc.ncbi.nlm.nih.gov/articles/PMC11110614/)
- **WISC-IV in high-functioning ASD.** Sample: n = 56 (22 HFA, 22 Asperger, 12 PDD-NOS), ages 6–15, inclusion IQ ≥ 70 on VCI or PRI.
  - Index means (SD): FSIQ 97.55 (19.80), VCI 99.02 (21.08), PRI 104.23 (18.17), WMI 95.61 (18.23), PSI 87.68 (16.36).
  - PSI was the only index significantly below 100. 55.4% scored ≥ 1 SD below the mean on PSI.
  - Subtest means: Similarities 11.75 (the peak), Matrix Reasoning 11.04 (above 10, p = .03), Block Design 10.46 (n.s.), Coding 7.34, Symbol Search 8.23, Comprehension 7.86 (all p < .001 below 10).
  - PSI correlated with ADOS Communication (r = −.36) and Vineland Communication (r = .38).
  — [Oliveras-Rentas RE, Kenworthy L, Roberson RB, Martin A, Wallace GL. "WISC-IV Profile in High-Functioning Autism Spectrum Disorders: Impaired Processing Speed is Associated with Increased Autism Communication Symptoms and Decreased Adaptive Communication Abilities." J Autism Dev Disord 2012;42(5):655–664](https://pmc.ncbi.nlm.nih.gov/articles/PMC3448485)
- **Population-derived SNAP cohort.** Sample: n = 156; the WISC-III subgroup (n = 127) had FSIQ 75.5, PIQ 79.7, VIQ 75.9.
  - A clinically significant discrepancy was defined as ≥ 12 points. Weighted rates were PIQ > VIQ 28.3%, equal 58.8%, PIQ < VIQ 12.9%.
  - By subgroup: childhood autism 26.9 / 52.7 / 20.4%; other ASD 28.9 / 61.3 / 9.8%.
  - PIQ > VIQ was more common than PIQ < VIQ (t = 2.10, p = .04). The authors conclude there is only "weak support" for a distinctive profile.
  - There was no Block Design peak, and a Comprehension trough even in the IQ > 70 subgroup.
  - Girls had lower IQ (61.8 vs 71.7, p = .05), but only about 16 girls were included.
  — [Charman T, Pickles A, Simonoff E, Chandler S, Loucas T, Baird G. "IQ in children with autism spectrum disorders: data from the Special Needs and Autism Project (SNAP)." Psychol Med 2011;41(3):619–627](https://discovery-pp.ucl.ac.uk/id/eprint/10010939/1/Charman2011IQ619.pdf)
- **Normative discrepancy grows with IQ.** In the WAIS-R normative sample, VIQ–PIQ differences "tend to increase with an increase in full scale IQs". Typical and abnormal discrepancy curves were modelled as quadratic in FSIQ, while the conventional reliable-difference thresholds do not depend on FSIQ. The fetched page did not display the authors, and the numeric base rates appear only in the paper's figures. — ["Relation of Statistically Significant, Abnormal, and Typical WAIS-R VIQ-PIQ Discrepancies to Full Scale IQs." Eur J Psychol Assess 2000;16(2):107 (doi:10.1027//1015-5759.16.2.107)](https://econtent.hogrefe.com/doi/10.1027//1015-5759.16.2.107)
- **Raven's vs Wechsler.** Dawson et al. (2007), as reported by Soulières 2011, found that autistic children and adults with FSIQ 40–125 "score an average 30 percentile points higher on RPM than on Wechsler scales".
  - Asperger adults (n = 32): FSIQ 47th vs RPM 74th percentile (text; table means 46.6 vs 67.7). Non-Asperger adults (n = 39): 69th vs 81st. The gap was larger in Asperger adults (U = 366.5, p < .01).
  - Asperger children (n = 25): 52nd vs 59th, compared with 69th vs 72nd in controls (n.s., p = .58).
  - The RPM–FSIQ gap was larger in autistic than in Asperger children (p < .01).
  — [Soulières I, Dawson M, Gernsbacher MA, Mottron L. "The Level and Nature of Autistic Intelligence II: What about Asperger Syndrome?" PLoS ONE 2011;6(9):e25372](https://pmc.ncbi.nlm.nih.gov/articles/PMC3182210)
- **Twice-exceptional (high-ability) ASD.** In 59 students with ASD and ability ≥ 120 (91st percentile), WISC-IV WMI and PSI were both positively correlated with achievement, and PRI uniquely predicted oral language. VCI and ASD diagnosis were unrelated. Index means are not in the accessible abstract. — [Assouline SG, Foley Nicpon M, Dockery L. "Predicting the Academic Achievement of Gifted Students with Autism Spectrum Disorder." J Autism Dev Disord 2012;42(9):1781–1789](https://link.springer.com/article/10.1007/s10803-011-1403-x)
- **Raw GAI–CPI gaps scale with IQ.** Gifted ADHD children (n = 82) had GAI 130.24, WMI 97.37, PSI 95.88 and FSIQ 118.26. Gifted SLD children (n = 129) had GAI 130.60, WMI 98.60 and PSI 98.84. Average-IQ ADHD children had GAI 100.63, WMI 85.19 and PSI 88.19. The GAI vs WM/PS imbalance was "approximately double (i.e., 1.7 SDs)" in gifted vs average ADHD. Gifted typically developing children were only simulated and shown graphically, with no table. — [Cornoldi C, Giofrè D, Toffalini E. "Cognitive characteristics of intellectually gifted children with a diagnosis of ADHD." Intelligence 2023;97:101736](https://research.unipd.it/retrieve/f6085434-754e-4a8b-ba51-b8f3d38a1005/1-s2.0-S016028962300017X-main.pdf)
- **ABIDE VIQ−PIQ by FIQ test type** (local label-free check; ASD and TC pooled):

  | Test type | n | Mean V−P | SD | Mean \|V−P\| |
  |---|---|---|---|---|
  | WASI | 549 | −1.09 | 15.23 | 12.08 |
  | DAS-II (Yale) | 56 | +4.86 | 13.87 | 11.64 |
  | WAIS-III | 43 | +4.93 | 16.40 | 12.65 |
  | Dutch WISC-III (Leuven_2) | 35 | −0.40 | 18.60 | 14.57 |
  | WISC-IV full (UCLA) | 48 | +2.02 | 14.38 | 11.81 |
  | UM sites (FIQ test "NA"; VIQ = PPVT, PIQ = Raven's) | 144 | +7.60 | 18.35 | 15.38 |

  For reference, a typical population with SD 15 per scale and r(V,P) = 0.6–0.7 would have SD(V−P) of 11.6–13.4 and E|V−P| of 9.3–10.7. This is my calculation, and the WASI V–P correlation is an assumption I did not verify. (local label-free check)
- **The FIQ residual carries extra information only for some test types** (local label-free check). The residual is FIQ − (0.54·VIQ + 0.56·PIQ − 9.7), using the project's formula.
  - Its SD is 1.45 for WASI (n = 549), 1.89 for WAIS-III, 0.55 for "WISC" (CMU) and 1.40 for the UM "NA" group, where FIQ appears to be computed from PPVT and Raven's.
  - Its SD is much larger for WISC-IV full (3.65, n = 47, UCLA) and DAS-II (5.76, n = 56, Yale).
  - So for WISC-IV, FIQ contains WMI/PSI variance that VIQ/PIQ (VCI/PRI) lack, and for DAS-II it contains the cluster that is not in the VIQ/PIQ fields.
- **WISC-IV indices exist only for KKI** (n = 55, ASD and TC pooled): VCI 112.1, PRI 106.6, WMI 100.7, PSI 96.7, FIQ 106.7. KKI's VIQ and PIQ fields are empty. The ~15-point VCI−PSI gap in the pooled sample means KKI's TCs are high-VCI volunteers, so CPI deficits must be judged against TC-conditional expectations, not against 100. (local label-free check)
- **Project findings (brief):** classic autism vs TC VIQ AUROC is 0.333 (d ≈ −0.61), and Asperger PIQ > TC (AUROC 0.593, d ≈ +0.33). This conflicts with the literature direction for Asperger (VIQ > PIQ) and suggests ABIDE Asperger participants are high on both scales.

### Inferences
- **P-COG-1. CPI-deficit proxy from the FIQ residual, by test type.** This is the most promising shape feature.
  - *Recipe.* For subject i with test type tt in {WISC-IV full, WISC-IV short form, DAS-II}, compute r_i = FIQ_i − ĥ_tt(VIQ_i, PIQ_i). Fit ĥ_tt on TCs in the training split only, as a linear fit per test type with slope < 1 allowed. This makes r_i a deviation from the TC expectation and removes the composite-stretching and regression-to-the-mean component.
  - *KKI.* Use the actual indices: r_i = FSIQ − ĥ(VCI, PRI), and optionally z_PSI_res = PSI − ĝ_TC(GAI) with GAI ≈ (VCI + PRI)/2.
  - *Other test types.* For WASI, WAIS-III and UM, set the feature to NaN rather than 0, because their FIQ carries no extra information.
  - *Direction.* For WISC-IV, a negative r (FIQ below what VIQ/PIQ predict, i.e., a WMI/PSI trough) points to ASD; use a monotone +1 on −r. For DAS-II, the extra cluster's ASD direction is unknown (the Block Design peak is contested; Charman 2011 found none), so use |r| two-sided.
  - *Expected magnitude.* ASD within-person PSI/WMI deficits are about 7–16 points (Wilson 2023; Oliveras-Rentas 2012). WMI+PSI make up about 40% of the WISC-IV FSIQ subtests, so FSIQ − GAI ≈ −3 to −6 points in ASD vs about 0 in TC, against a residual SD of about 3. That gives d_within ≈ 0.6–1.2 on roughly 9–14% of subjects (KKI 55 + UCLA 47, plus Yale 56 if DAS-II is included), and ≈ +0.5–1.2 pp overall AUROC.
  - *Who it helps.* High-IQ ASD at KKI and UCLA, whose FIQ is "too low" relative to VCI/PRI.
  - *Ratings.* Novelty 4, Plausibility 4 within the subset.
- **P-COG-2. Two-sided, test-type-standardized, IQ-conditioned V–P discrepancy (shape and level decomposition).**
  - *Recipe.* Compute D_i = VIQ_i − PIQ_i. Standardize u_i = |D_i − m_tt| / s_tt(FIQ_i), where m_tt is the TC-train (or label-free) median of D within test family. s_tt(FIQ) = a_tt + b·(FIQ − 100) + c·(FIQ − 100)² is fitted to |D| on TC-train, following the normative pattern that V–P spread grows with FSIQ. Also keep the signed z_D = (D − m_tt)/s_tt as a separate, unconstrained input.
  - *Monotone constraint.* Put +1 monotone on u (shape) and keep the existing −1 monotone only on level (FIQ).
  - *Missingness.* When VIQ/PIQ were imputed from FIQ (sites with FIQ only: OHSU, MAX_MUN, OLIN, and VIQ at LEUVEN_2), set u = NaN with a missing indicator. Imputed V/P are flat by construction, which mimics a TC-like profile and pushes those ASD subjects toward TC.
  - *Expected magnitude.* ASD has 41.2% with a ≥ 12-point discrepancy (Charman 2011) vs about 30–37% under a normal approximation for a typical population. That is an OR of about 1.2–1.6, d ≈ 0.10–0.27, single-feature AUROC about 0.53–0.58, and incremental ≈ +0.3–1.5 pp.
  - *Who it helps.* HFA with PIQ > VIQ and Asperger with VIQ > PIQ, i.e., uneven high-IQ profiles. IQ-conditioning stops it from flagging high-IQ TCs with naturally larger discrepancies.
  - *Ratings.* Novelty 3, Plausibility 3. *Test:* Levene/Brown–Forsythe test of Var(D | ASD) vs Var(D | TC) within WASI on the training split.
- **P-COG-3. KKI subtest processing-speed deficit and scatter** (fold into P-COG-1 as a second measurement of the same latent variable).
  - *Recipe.* ps_def = mean(CODING, SYM) − mean(SIM, VOCAB, MATRIX, BLK_DSN). Scatter = SD of the 10 subtests minus its TC-train expectation given GAI.
  - *Direction and magnitude.* ps_def is lower in ASD. Oliveras-Rentas reported PS subtests ≈ 7.8 vs reasoning/verbal ≈ 10.5–11.8, a gap of about 3 scaled points. The TC SD of the difference is about 2.4 scaled points (my estimate), so d_within ≈ 1.0. Coverage is 5%, giving ≈ +0.1–0.3 pp overall.
  - *Ratings.* Novelty 3, Plausibility 3. Best combined into a single "CPI-deficit z" column filled from whichever source exists (KKI subtests or indices, UCLA FIQ residual) to raise coverage.
- **P-COG-4. Raven–PPVT gap at the UM sites** (test-family-specific shape).
  - *Recipe.* g_i = PIQ_Raven − VIQ_PPVT, standardized within UM_1+UM_2 (label-free: mean +7.6, SD 18.4 for the "NA" group).
  - *Direction.* ASD subjects are expected to score relatively higher on Raven's than on other tests, so g_i is higher in ASD (+). Expected d_within ≈ 0.2–0.5: smaller than the 30-percentile autism gap because UM required VIQ or NVIQ ≥ 85, and Asperger children's Raven gap was not significant.
  - *Coverage and gain.* 140 subjects (12.6%), ≈ +0.2–0.5 pp.
  - *Who it helps.* High-functioning ASD at UM. *Ratings.* Novelty 4, Plausibility 3.
- **Design note.** Shape features should enter with their own monotone direction (+1 on unevenness). They must not be multiplied with level, because raw discrepancies scale with IQ in typical people too (WAIS-R normative paper; Cornoldi 2023 gifted data).

### Gaps
- I found no meta-analytic ASD-vs-TD d for |VIQ−PIQ|; only proportions (Charman 2011) and directions (Chiang 2014) are available. Chiang 2014's numeric effect sizes are behind a paywall.
- The WISC-IV technical-manual clinical groups (Asperger and autistic disorder index means) were not verified in this session, so no numbers are given.
- The WASI-specific normative V–P SD and base rates were not verified. The r = 0.6–0.7 assumption should be replaced by the ABIDE TC-train SD.
- The DAS-II (Yale) ASD profile, and what the Yale VIQ/PIQ fields map to (Verbal vs Nonverbal Reasoning vs Spatial cluster), were not researched. The ASD direction of the DAS-II residual is unknown.
- I found no study testing whether shape features add predictive value beyond level in a classification setting.

## 2. Head motion in ASD: effect size, moderators, ABIDE-specific evidence, phenotype vs confound, and age-normed encoding

### Takeaway
ASD shows more in-scanner motion, with d of about 0.3–0.6 depending on threshold. The excess tracks severity, motor control and ADHD-like traits, younger age and lower ability. It is concentrated in **low-verbal / low-cognitive ASD**: high-functioning ASD move almost like typical participants (mean FD 0.15 vs 0.13).

Motion is therefore a legitimate, phenotype-linked predictor, but it is largely blind to high-IQ ASD. It is also partly redundant with IQ and age, and partly truncated by site-level motion exclusions. The useful encoding is a TC-normative residual: log mean FD relative to what is expected for age, IQ and site. This mainly cuts false positives among young or low-IQ TCs who move a lot.

### Cited Findings
- **ABIDE motion and morphometry.** Motion here is the RMS of successive-volume rigid-body displacement on an 80 mm sphere.
  - Motion was higher in autism by an estimated **0.16 mm (p = 0.0012)**. No group SDs are given, so d cannot be computed.
  - Motion decreased with age by about **0.014 mm/year** (p = 0.00135) and rose again after about age 40.
  - Motion biased morphometry: ABIDE cortical thickness changed by −0.01 mm per mm of motion (p = .0013).
  - Numbers are from the PeerJ preprint version. — [Pardoe HR, Kucharsky Hiess R, Kuzniecky R. "Motion and morphometry in clinical and nonclinical populations." NeuroImage 2016 (preprint: PeerJ Preprints 1363)](https://peerj.com/preprints/1363.pdf); [publication record](https://research.monash.edu/en/publications/motion-and-morphometry-in-clinical-and-nonclinical-populations/)
- **Motion exclusion in children with ASD.** Sample: 173 ASD and 372 TD, ages 8–13.
  - Lenient QC excluded **28.5% of ASD vs 16.1% of TD** (χ² = 8.8, p = .003; OR ≈ 2.08, d ≈ 0.40 by my conversion).
  - Strict QC (mean FD > 0.2 mm, or < 5 min with FD ≤ 0.25) excluded **81.0% vs 60.1%** (OR ≈ 2.83, d ≈ 0.57).
  - Higher ADOS, SRS, inattention, hyperactivity/impulsivity and motor overflow were associated with higher exclusion probability. **Older age and higher GAI were associated with lower exclusion probability** (FDR p < .01).
  - Excluded vs included ASD: motor overflow p = .01, SRS p = .05, ADOS p = .07, GAI lower p = .07, younger p = .08. Effect sizes were r = 0.08–0.27.
  - Boys moved slightly more than girls (r = 0.10, uncorrected p = .03).
  - Conclusion: "motion exclusion changes the distribution of behavioral and sociodemographic traits".
  — [Nebel MB, et al. "Accounting for motion in resting-state fMRI: What part of the spectrum are we characterizing in autism spectrum disorder?" NeuroImage 2022;257:119296](https://pmc.ncbi.nlm.nih.gov/articles/PMC9233079/)
- **Motion by ability level within ASD.** Mean FD before censoring was **0.31 in low verbal/cognitive ASD, 0.15 in high verbal/cognitive ASD, and 0.13 in neurotypical** participants (low-ability group vs others p = 0.00002). The excess motion sits in the low-ability ASD group, and high-functioning ASD are close to NT. — [Gabrielsen TP, Anderson JS, Stephenson KG, et al. "Functional MRI connectivity of children with autism and low verbal and cognitive performance." Molecular Autism 2018;9:67](https://link.springer.com/article/10.1186/s13229-018-0248-y)
- **Motion-matched ABIDE subsets erase the difference.** In a low-motion matched ABIDE subset (76 ASD vs 76 TD), RMS motion was 0.044 ± 0.015 vs 0.043 ± 0.012 (p = 0.7). Many ABIDE connectivity papers use such subsets, so the reported ASD–TC motion gap depends on the design. — [Falahpour M, et al. "Underconnected, But Not Broken? Dynamic Functional Connectivity MRI Shows Underconnectivity in Autism Is Linked to Increased Intra-Individual Variability Across Time." Brain Connectivity 2016;6(5):403–414](https://pmc.ncbi.nlm.nih.gov/articles/PMC4913487)
- **Site-level motion exclusion before sharing.** ABIDE's Yale documentation states "Following motion exclusion, 28 TC and 28 ASD participants remained", so Yale's motion distribution was truncated before release. — [ABIDE I site documentation](http://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html)
- **Local label-free check.**
  - func_mean_fd is mostly individual-level: site η² = 0.104, compared with 0.5–0.86 for most other QC metrics.
  - Spearman correlations: mean FD with age ρ = −0.10 (n = 1,099); mean FD with FIQ ρ = −0.118 (n = 1,029). Both are pooled over groups and therefore partly carry the diagnosis effect.
- **Project findings (brief).**
  - Motion alone separates every subtype from TC (AUROC ≈ 0.59–0.63, d ≈ 0.32–0.47), consistent with Nebel 2022's d ≈ 0.40–0.57.
  - The always-misclassified ASD have mean motion 0.06, and the always-misclassified TC have 0.20.

### Inferences
- **Phenotype or confound?** For a diagnosis-only phenotype classifier, motion is a legitimate trait-linked predictor (Nebel 2022 links it to severity, motor overflow and attention). It is a "confound" only for brain-based inference. Three things limit its usefulness:
  - It is redundant with IQ and age; higher GAI and older age both mean less motion.
  - Its effect is near zero exactly in high-functioning ASD (Gabrielsen: 0.15 vs 0.13).
  - Its distribution is truncated at some sites (Yale's documented motion exclusion).
  
  So **no motion encoding can rescue the 0.06-motion, FIQ-116 ASD**. The realistic gain from motion re-encoding is **fewer false positives among high-motion TCs** (FIQ 90, motion 0.20), who are probably young.
- **P-MOT-1. TC-normative age × IQ × site motion residual.**
  - *Recipe.* m = log(func_mean_fd + 0.01). On training TCs only, fit m = α_site + f(age) + β·FIQ_harm + ε. Use a natural spline in age with 3–4 knots, which can bend after 40 per Pardoe. Use random or shrunken site intercepts, and a robust (Huber) loss.
  - Feature: r_mot = (m − m̂) / σ̂_TC,site, using a pooled σ when a site has fewer than 10 TCs.
  - *Why TC-only.* A pooled fit would absorb the diagnostic part of the IQ–motion association. Fitting on training TCs uses training labels only, which the protocol allows.
  - *Direction.* + (more motion than a typical person of that age, IQ and site points to ASD).
  - *Expected magnitude.* d ≈ 0.25–0.4, similar to raw motion's d ≈ 0.3–0.5 minus the part explained by IQ and age. The value is in reranking: a young, low-IQ TC with motion 0.20 gets a near-zero residual.
  - *Gain and ratings.* ≈ +0.3–1.0 pp AUROC; helps TC false positives. Novelty 3, Plausibility 3. Deprioritize if the earlier negative normative-modelling attempt already used motion residuals.
- **P-MOT-2. IQ-gated motion slope (structure).** Let the motion weight shrink with IQ: add r_mot × 1[FIQ < 100] and r_mot × 1[FIQ ≥ 100], or use a GP product kernel on (r_mot, FIQ). The evidence is the 0.31 vs 0.15 vs 0.13 mean FD by ability level. The expected effect is better calibration rather than more recall for high-IQ ASD. Novelty 3, Plausibility 3.
- **P-MOT-3. Site motion-design flag.** Flag sites with documented pre-release motion exclusion (Yale) and down-weight motion there. Novelty 3, Plausibility 2. Small n.
- **Encoding details.**
  - Use log or rank transforms, since FD is right-skewed.
  - Prefer mean FD over perc_fd/num_fd, because the latter are more site-dependent (η² 0.21–0.31 vs 0.10).
  - Clip residuals at ±4.

### Gaps
- I found no ABIDE-wide published mean FD by group with SDs; Di Martino 2014's motion numbers were not accessible. Pardoe's 0.16 mm comes without SD, so no ABIDE-wide d is verified. The project's AUROC of 0.59–0.63 is the best available ABIDE estimate.
- No meta-analysis of motion in ASD vs TD was found. Heritability and trait stability of head motion (twin studies) were not verified in this session.
- Whether QAP func_mean_fd uses Jenkinson or Power FD was not verified; the PCP site was unreachable because of a robots.txt error.
- Medication effects on motion (e.g., stimulants) were not verified.

## 3. Demographics and other phenotypes as priors: handedness, sex ratio and the female phenotype, BMI, eye status at scan, medication

### Takeaway
Handedness is the strongest non-IQ, non-motion prior. Non-right-handedness is about 3.5× more likely in ASD (d ≈ 0.7 if the figure is an OR), and it is orthogonal to IQ and motion, so it can reach high-IQ / low-motion ASD.

A label-free harmonization alone raises handedness coverage in ABIDE from 71% to 98%: 309 subjects have an Edinburgh score but no category. Sex is a strong prior (male-to-female ratio about 3–4.2, higher in high-IQ samples), but it carries no information at five all-male sites. BMI (OR 1.7 for obesity) is effectively an NYU-only variable. Eye status is a site proxy, and medication is a near-label leak that should stay excluded.

### Cited Findings
- **Handedness meta-analysis.** 1,199 participants (723 ASD, 476 TD).
  - ASD participants were **3.48× more likely to be non-right-handed, 2.49× left-handed and 2.34× mixed-handed**. The abstract says "times more likely" without labelling these as ORs; read as ORs they give d ≈ 0.69, 0.50 and 0.47.
  - Prevalence within ASD: non-right 45.4%, left 18.3%, mixed 36.1%.
  - Results were moderated by how handedness was classified and measured. There was a trend toward weaker handedness.
  — [Markou P, Ahtam B, Papadatou-Pastou M. "Elevated Levels of Atypical Handedness in Autism: Meta-Analyses." Neuropsychol Rev 2017;27(3):258–283](https://link.springer.com/10.1007/s11065-017-9354-4)
- **Design restriction at Trinity.** Trinity TCs were required to be "Right handed male adolescents, age and IQ matched to the ASD sample". At Trinity, non-right-handedness therefore implies ASD by design. — [ABIDE I site documentation](http://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html)
- **Local label-free check (handedness).**
  - HANDEDNESS_CATEGORY is observed for 786 subjects, HANDEDNESS_SCORES for 364, either for **1,095 (98.5%)**, and both for 55.
  - **309 subjects have a score but no category** (NYU 179, USM 101, SBL 29). Their Edinburgh LQ: < 0 for 32, 0–39 for 30, ≥ 40 for 247.
  - Category values: R 693, L 71, Ambi 15, Mixed 6, "L->R" 1, plus 11 coded "-9999".
- **Sex-ratio meta-analysis.**
  - Overall pooled male-to-female odds ratio **4.20 (95% CI 3.84–4.60)**.
  - Low-risk-of-bias studies: 3.32 (2.88–3.84). Active case ascertainment: 3.25 (2.93–3.62).
  - Studies where < 50% of ASD participants had ID: **4.25 (3.33–5.43)**. Studies where ≥ 50% had ID: **3.10 (2.50–3.85)**. Meta-regression: more ID, lower ratio. Only 24 of 54 studies reported IQ.
  — [Loomes R, Hull L, Mandy WPL. "What is the Male-to-Female Ratio in Autism Spectrum Disorder? A Systematic Review and Meta-Analysis." J Am Acad Child Adolesc Psychiatry 2017; doi:10.1016/j.jaac.2017.03.013](https://discovery-pp.ucl.ac.uk/1558343/1/Loomes.pdf)
- **ABIDE sample.** ABIDE-I shares 1,112 R-fMRI datasets (539 ASD, 573 TC, ages 7–64). The flagship analyses used only "360 male subjects with ASDs and 403 male age-matched TCs". — [Di Martino A, et al. "The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism." Mol Psychiatry 2014](https://www.nature.com/articles/mp201378)
- **Local label-free check (sex).**
  - All-male sites: **LEUVEN_1, OHSU, SBL, TRINITY, USM** (0 females).
  - Female counts elsewhere: NYU 37, UM_1 26, YALE 16, KKI 13, UCLA_1 11, CALTECH 8, LEUVEN_2 8, PITT 8, STANFORD 8, MAX_MUN 7, SDSU 7, CMU 6, OLIN 5, UCLA_2 2, UM_2 2.
- **Obesity meta-analysis (14 studies).**
  - Pooled **OR 1.70 (95% CI 1.44–1.99)** for obesity in children with ASD vs controls (d ≈ 0.29); RR 1.58. Pooled prevalence was 17%.
  - Prevalence was higher with age. About 35% of children with ASD were medicated, and 5 studies linked ASD medication to obesity. The three European studies found no difference.
  — [Sammels O, Karjalainen L, Dahlgren J, Wentz E. "Autism Spectrum Disorder and Obesity in Children: A Systematic Review and Meta-Analysis." Obes Facts 2022;15(3):305–320](https://karger.com/ofa/article/15/3/305/825721/Autism-Spectrum-Disorder-and-Obesity-in-Children-A)
- **BMI coverage (local label-free check).** BMI is observed only at **NYU (86/184) and SBL (8/30)**.
- **Eye status.** Documentation: PITT eyes closed ("instructed to close their eyes"); UM_1, UM_2, USM and Yale eyes open. — [ABIDE I site documentation](http://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html)
- **Eye-status coding (local label-free check).** Code 2 = closed (PITT is all 2). EYE_STATUS_AT_SCAN is constant within every site except **NYU (157 code 1 / 27 code 2)** and **MAX_MUN (13 / 44)**.
- **Medication.** UM_1/UM_2: "patients were not asked to stop medication for the scan day". PITT: "We did not ask participants to withhold any medication use prior to scan". Yale: "We did not ask participants to alter their medication regimen". — [ABIDE I site documentation](http://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html)

### Inferences
- **P-DEM-1. Handedness harmonization and laterality strength** (cheap, label-free, orthogonal to the blind spot).
  - *Recipe.* nonright = 1 if category ∈ {L, Ambi, Mixed, L->R} or LQ < +40, else 0, with NaN only when both are missing. The ±40 Edinburgh convention is common but was not verified here; tune the threshold on validation in {+20, +40, +60}.
  - Optional extras: weak_lat = 1 − |LQ|/100 at score sites (two-sided, since ASD trends toward weaker handedness), and a site design flag for Trinity (TCs right-handed by design).
  - *Direction.* + (non-right and weak lateralization point to ASD).
  - *Expected magnitude.* d ≈ 0.5–0.7 where observed. Coverage rises by 28 percentage points (NYU and USM, which together contribute 285 subjects). Expected ≈ +0.3–1.0 pp AUROC.
  - *Who it helps.* High-IQ / low-motion ASD who are non-right-handed, independent of IQ and motion.
  - *Ratings.* Novelty 2, Plausibility 4.
- **P-DEM-2. Sex gating and a female × high-IQ interaction.**
  - *Recipe.* Use sex_eff = SEX only at sites with both sexes (set it to 0 or NaN at the five all-male sites). Add female × 1[FIQ ≥ 110].
  - *Direction.* Female points to TC, and more so at high IQ (ratio 4.25 vs 3.10).
  - *Gain and ratings.* ≈ +0.1–0.3 pp. Novelty 2, Plausibility 3.
  - *Caveat.* A higher ratio in high-IQ samples makes high-IQ females look even more TC-like, which harms the rare high-IQ female ASD. Accept the trade-off only if validation AUROC rises.
- **P-DEM-3. BMI (low priority).** Use a BMI z-score within NYU, regressed on age and sex using NYU TC-train. Before using it, check on train whether BMI missingness at NYU depends on DX; if it does, it is a collection-protocol shortcut. Expected d ≈ 0.2–0.3 within about 8% of subjects, so ≈ +0–0.2 pp. Novelty 2, Plausibility 2.
- **Eye status.** Treat it as a site attribute. Within NYU and MAX_MUN only, check on training labels whether eye status differs by group, which could reflect recruitment waves; do not otherwise use it. Novelty 1, Plausibility 1–2.
- **Medication.** Keep CURRENT_MED_STATUS / MEDICATION_NAME excluded. TCs are rarely medicated and ASD participants were not asked to stop, so medication status is close to a label proxy.

### Gaps
- The female ASD phenotype (camouflaging, later diagnosis, sex × IQ interactions within ASD) was not researched in this session, so no verified effect size is available.
- The general-population left-handedness rate (Papadatou-Pastou 2020 meta-analysis) was found but not opened; use the ABIDE TC-train rate instead.
- I found no study on eye-status effects on ASD vs TC phenotype distributions.
- I found no verified figure for medication prevalence in ABIDE.

## 4. ABIDE-I site heterogeneity and IQ-test harmonization: inclusion criteria, IQ cutoffs, test types, Flynn effect, truncation

### Takeaway
IQ in ABIDE is a patchwork:
- 11+ instruments, including Wechsler full and short forms, DAS-II, GIT, HAWIK-IV, WST, and PPVT/Raven's.
- Site-specific cutoffs between 70 and 85, sometimes applied to VIQ or PIQ rather than FIQ.
- At least two sites (PITT and Trinity) that **matched TCs to ASD on IQ**, which makes IQ uninformative there by design.

Flynn-type norm differences are real (≈ 2.3–2.9 points per decade) but small, a few points between instruments, and mostly absorbed by site features. The two harmonization issues that matter more are test-specific ASD biases (Raven's favours autistic people by about 30 percentile points vs Wechsler) and design-induced informativeness of IQ (matching and cutoffs). Both can be encoded from documentation without labels.

### Cited Findings
- **Per-site design, from the ABIDE I site documentation (quotes or close paraphrases).**

  | Site | Group sizes and ages | IQ test(s) | IQ cutoff / matching | Other notes |
  |---|---|---|---|---|
  | CALTECH | 19/19, 17–56 y | WASI | "excluded participants with full-scale IQ < 80" | |
  | CMU | 14/13, 19–40 y | WASI per docs (CSV says "WISC"; inconsistency) | none stated | |
  | KKI | 22/33, 8–12.8 y | WISC-IV | TC "> 80 on the FSIQ"; ASD > 80 on FSIQ, VCI or PRI | ASD must meet ADI-R and ADOS-G cutoffs |
  | MAX_MUN | 24/33, 7–58 y | HAWIK-IV (children); SPM/WST (adults) | none stated | |
  | NYU | 79/105, 6.5–39 y | WASI | none stated | |
  | OLIN | 20/16, 10–24 y | WAIS-III / WISC-III | "full IQ > 70" | |
  | OHSU | 13/15, 8–15 y | WISC-IV 3-subtest short form | "excluded for an IQ < 80" | |
  | SDSU | 14/22, 8.7–17 y | WASI | none stated | |
  | SBL | 15/15, 20–64 y | GIT or WAIS-III | "IQ in the normal range" | |
  | STANFORD | 20/20, 7.5–12.9 y | WASI | FSIQ < 70 excluded | |
  | TRINITY | 24/25, 12–26 y | WASI or WISC-IV | IQ < 70 excluded | **TCs "age and IQ matched", right-handed males** |
  | UCLA_1 | 49/33, 8.4–17.9 y | WASI or WISC-IV | none stated | |
  | UCLA_2 | 13/14, 9.8–16.5 y | WASI and WISC-IV | none stated | |
  | LEUVEN_1 | 14/15, 18–32 y | Ward 7-subtest WAIS-III short form | none stated | |
  | LEUVEN_2 | 15/20, 12–17 y | abbreviated WISC-III | none stated | |
  | UM_1 | — | PPVT + Raven's SPM | "Either verbal or non-verbal IQ was required to be ≥ 85" (both groups) | |
  | UM_2 | 13/22 | PPVT/Raven's/WASI | VIQ ≥ 80 (both groups) | age ≥ 13 |
  | PITT | 30/27, 9–35 y | WASI | ASD FIQ < 80 excluded | ASD with **PDD-NOS or Asperger's excluded**; **TC matched to ASD on age, FIQ (within 12 points) and gender** |
  | USM | 58/43, 8.8–50 y | WASI (and Wechsler adult scale) | PIQ > 70 (both groups) | |
  | YALE | 28/28, 7–17.8 y | DAS | none stated | motion exclusion applied before release |

  — [ABIDE I site documentation](http://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html)
- **Test-type codes by site (local label-free check).**
  - **FIQ_TEST_TYPE:** WASI (CALTECH 36, NYU 184, PITT 57, SDSU 36, STANFORD 40, TRINITY 43, UCLA_1 43, UCLA_2 17, USM 90); WISC (CMU 27); WISC_IV_FULL (KKI 55, UCLA_1 37, UCLA_2 10, TRINITY 1); WISC_IV_4_SUBTESTS (OHSU 28, TRINITY 5); WAIS_III (LEUVEN_1 29, OLIN 20, SBL 4, USM 10); WISC_III (OLIN 14, USM 1); WISC_III_DUTCH (LEUVEN_2 35); DAS_II_SA (YALE 56); HAWIK_IV (MAX_MUN 14); WST (MAX_MUN 41); GIT (SBL 1); NA (UM_1 110, UM_2 30, SBL 25).
  - **VIQ_TEST_TYPE** at UM is mostly PPVT (with case variants "PPVT"/"ppvt"). **PIQ_TEST_TYPE** at UM is mostly Raven's (case variants "RAVENS"/"Ravens"/"ravens"). Normalize case before one-hot encoding.
- **Observed IQ minima show cutoffs are soft or measure-specific** (local label-free check).
  - Minimum FIQ by site: KKI 69, OHSU 69.6, USM 65, UCLA_1 64, Yale 41 (no cutoff), NYU 76, Stanford 78, MAX_MUN 79, PITT 81, CALTECH 93, CMU 95, SBL 95.
  - FIQ ≥ 130: 71 subjects; ≥ 135: 30; < 80: 41; < 70: 6.
- **Flynn effect, meta-analysis 1.** 285 studies from 1951 onward gave **2.31 IQ points per decade (95% CI 1.99–2.64)**. For modern (post-1972) Wechsler and Stanford-Binet tests the figure was **2.93 per decade (2.3–3.5)**, which is "not consistent with the hypothesis that the Flynn effect is diminishing". Age and ability level were not significant moderators. — [Trahan LH, Stuebing KK, Fletcher JM, Hiscock M. "The Flynn effect: a meta-analysis." Psychol Bull 2014;140(5):1332–1360](https://pmc.ncbi.nlm.nih.gov/articles/PMC4152423)
- **Flynn effect, meta-analysis 2.** 271 samples, about 4 million participants, 1909–2013. Annual gains: **full-scale 0.28, fluid 0.41, spatial 0.30, crystallized 0.21 IQ points per year**. Gains "have decreased in more recent decades". The fetched page did not display the authors; the attribution to Pietschnig & Voracek is from memory. — ["One Century of Global IQ Gains: A Formal Meta-Analysis of the Flynn Effect (1909–2013)." Perspect Psychol Sci 2015](https://www.psychologicalscience.org/journals/perspectives/1745691615577701/)
- **Raven's and PPVT/Raven-based IQ.** Autistic people score about 30 percentile points higher on Raven's than on Wechsler scales; Asperger adults about 21–27 points vs about 12 in controls (see Section 1). — [Soulières et al. 2011, PLoS ONE](https://pmc.ncbi.nlm.nih.gov/articles/PMC3182210)
- **Cutoffs bias profiles.** FSIQ inclusion cutoffs of roughly 60–80 are common in the autism Wechsler literature and may bias the profiles reported. — [Wilson 2024, Arch Clin Neuropsychol](https://pmc.ncbi.nlm.nih.gov/articles/PMC11110614/)
- **Illustrative IQ likelihood ratios (local computation, illustrative parameters only).**
  - Setup: heteroscedastic class-conditional IQ with ASD N(105, 17) and TC N(112, 12.5). These parameters are illustrative and must be re-estimated on training data.
  - The log-likelihood ratio (ASD:TC) is +3.22 at IQ 70, +0.11 at 100, −0.39 at 112, −0.46 at 125, −0.17 at 135 and +0.41 at 145. It crosses back to favouring ASD at about 139.
  - Truncating both groups at 80 changes the LLR at IQ 85 only from +1.33 to +1.40.

### Inferences
- **P-SITE-1. Design-aware gating of IQ weight** (the most important harmonization idea for the blind spot).
  - *Recipe.* Build label-free site-design covariates from the documentation:
    - iq_matched_site: 1 for PITT and TRINITY.
    - iq_cutoff_site (value and the measure it applies to: FIQ, VIQ or PIQ, or "VIQ or NVIQ" at UM_1).
    - asd_subtype_restricted: PITT (no Asperger or PDD-NOS).
    - tc_handedness_restricted: TRINITY.
    - all_male_site.
    - motion_excluded_site: YALE.
  - Then let IQ enter as IQ × (1 − iq_matched_site). Alternatively, use hierarchical site-specific IQ slopes shrunk toward the global slope, with a prior mean of 0 at matched sites.
  - *Direction.* At matched sites, IQ should carry about zero weight. PITT TCs were matched within 12 FIQ points, so a low-IQ TC there is not evidence of ASD.
  - *Coverage and gain.* PITT + TRINITY = 106 subjects (9.5%). Gain ≈ +0.3–1.5 pp accuracy, depending on how many errors fall at those sites; check the validation confusion by site.
  - *Who it helps.* Low-IQ TCs and high-IQ ASD at matched sites.
  - *Ratings.* Novelty 4, Plausibility 3–4.
- **P-SITE-2. Test-family-specific IQ inputs** instead of a single harmonized IQ.
  - *Recipe.* Split VIQ/PIQ into columns by family: Wechsler/WASI, PPVT/Raven's, DAS-II, short forms, German/Dutch tests. Share strength through hierarchical shrinkage (e.g., GP ARD with a shared plus family-specific additive kernel).
  - *Why.* The ASD–TC gap differs by test (Raven's favours ASD), and short forms add noise (Dutch WISC-III SD(V−P) 18.6 vs WASI 15.2).
  - *Ratings.* Novelty 2–3, Plausibility 3. Gain ≈ +0–0.5 pp.
- **P-SITE-3. Flynn/norm-year constants** (no fitting).
  - *Recipe.* IQ_adj = IQ − 0.29 × (assessment_year − norm_year).
  - Approximate norming years, from memory and unverified: WISC-III US ≈ 1989, WAIS-III ≈ 1995, WASI ≈ 1998, PPVT-III ≈ 1997, WISC-IV ≈ 2002, DAS-II ≈ 2005. For an assessment around 2008 these imply inflations of about 5.6, 3.8, 2.9, 3.2, 1.8 and 0.9 points. Fluid (Raven-like) tests drift faster (0.41/year) than crystallized ones (0.21/year).
  - *Direction.* The adjustment lowers scores from older-normed tests, which partly explains low-IQ TCs on new-normed tests (DAS-II at Yale, WISC-IV at KKI/UCLA) relative to WASI sites.
  - *Ratings.* Novelty 2, Plausibility 2 (mostly absorbed by site). Gain ≈ 0–0.3 pp. Assessment years per site are not in the CSV, so use site-level approximations.
- **P-SITE-4. Truncation-aware class-conditional IQ log-likelihood ratio** (an extension of the existing two-sided level feature).
  - *Recipe.* Use LLR_s(x) = log[φ((x−μA)/σA) / σA / (1 − Φ((c_s − μA)/σA))] − log[the same expression for TC], with μ and σ per class from training data and c_s the site cutoff on the relevant measure.
  - *Expected effect.* Truncation per se has a tiny effect (LLR shift of about 0.07). The heteroscedastic tail only matters above about 135–140 IQ, where there are 30 subjects. Gain ≈ 0–0.3 pp.
  - *Ratings.* Novelty 2, Plausibility 2. This also shows why a hard −1 monotone constraint on IQ is slightly mis-specified at the extreme top.
- **Imputation caution.** Where only FIQ exists (OHSU, MAX_MUN, OLIN, and Leuven_2 VIQ), any imputed VIQ/PIQ should carry an "imputed" flag. Shape features must be NaN for those subjects, because imputation creates artificially flat, TC-like profiles.

### Gaps
- Exact norm years and the test-specific Flynn drift for WASI, DAS-II, PPVT, Raven's, GIT, WST and HAWIK-IV were not verified. Per-site data-collection years are not in the CSV.
- Ceiling and floor ranges (for example the FSIQ range of WASI or PPVT, and the Raven's SPM ceiling in adults) were not verified.
- I found no published crosswalk or linking table between WASI, WISC-IV, DAS-II and PPVT/Raven's for ASD samples.
- UM_1 group sizes and ages were not visible in the fetched part of the page.
- NYU's ASD inclusion text was extracted as "a clinician's DSM-IV-TR diagnosis of Autistic Disorder", which may be truncated; verify before treating NYU as subtype-restricted.

## 5. Prior work on phenotype-only classification (ABIDE and ADHD-200) and shortcut/confound concerns

### Takeaway
Published ABIDE phenotype-only classifiers (age, sex, handedness, FIQ/VIQ/PIQ and site, complete cases) reach **AUROC ≈ 0.62–0.65 and accuracy ≈ 59–62%**. The three IQ scores alone give 0.641. None of these used motion or QC metrics, so the project's motion and QC inputs are a genuine extension beyond them.

In ADHD-200, phenotypes alone beat every imaging entry. Population-graph GCN papers use phenotypes only to build edges and report no phenotype-only ablation. Papers that automatically select phenotypic measures for the graph report implausible ABIDE accuracies (93–98%), which is a red flag for label proxies. Any phenotype-only result well above about 0.70 AUROC should be audited for design leaks: handedness restriction at Trinity, IQ matching, BMI and eye-status missingness, and QC fields.

### Cited Findings
- **ABIDE phenotype-only classifiers.** Data: ABIDE I preprocessed, complete cases, n = 851 (421 ASD, 430 TC). Features: age, sex, handedness (harmonized to categories), FIQ, VIQ, PIQ, plus site. Validation: nested CV repeated 30 times.

  | Model | AUC | Accuracy |
  |---|---|---|
  | Neural network (best) | 0.646 ± 0.005 | 62.0 ± 0.9% |
  | kNN | 0.641 | 61.8% |
  | Logistic regression | 0.635 | 59.1% |
  | Linear SVM | 0.622 | — |
  | Random forest | 0.615 | 57.2% |
  | Neural network, **three IQ scores only** | 0.641 | — |
  | Neural network, males only | 0.645 | — |

  FIQ was the most predictive feature, followed by VIQ and then PIQ. Ghiassian et al. 2016, as reported here, reached 59.6% accuracy with the six phenotypes plus eye status (non-linear SVM). — [Parikh MN, Li H, He L. "Enhancing Diagnosis of Autism With Optimized Machine Learning Models and Personal Characteristic Data." Front Comput Neurosci 2019;13:9](https://www.frontiersin.org/articles/10.3389/fncom.2019.00009/full)
- **ADHD-200 (three-class).** A logistic model using site, gender, age, handedness, VIQ, PIQ and FIQ scored **62.52%** on the hold-out set, best of 21 teams. The best imaging entry scored 60.51%. A post-competition hold-out gave 63.7% vs a 55.0% chance level.
  - Sex and IQ imbalances drove the result: the ADHD-C group was 82.3% male vs 52.4% of controls, and PIQ was 103.3 vs 110.7.
  - The authors cite Poldrack's concern that imaging decoders "could have been relying upon correlates of those variables".
  — [Brown MRG, Sidhu GS, Greiner R, et al. "ADHD-200 Global Competition: diagnosing ADHD using personal characteristic data can outperform resting state fMRI measurements." Front Syst Neurosci 2012;6:69](https://www.frontiersin.org/articles/10.3389/fnsys.2012.00069/full)
- **Population-graph GCN (Parisot).** The ABIDE graph used only sex and site. Age lowered performance, and handedness was dropped because of missingness. GCN accuracy was 70.4% (AUC 0.75) vs ridge 65.3% (0.69). **No phenotype-only baseline** was reported. — [Parisot S, et al. "Disease Prediction using Graph Convolutional Networks: Application to Autism Spectrum Disorder and Alzheimer's Disease" (arXiv 1806.01738; Medical Image Analysis 2018)](https://arxiv.org/pdf/1806.01738.pdf)
- **Population-graph GCN with automatically selected phenotypes (AMA-GCN).** ABIDE results:
  - EV-GCN with a gender + site graph: 82.9% (AUC 0.876).
  - The same with automatically selected phenotypic measures: 93.6% (0.949).
  - AMA-GCN: **98.4% (0.983)**.
  - Baseline measures: 72.4% (0.747).
  
  The text does not name which measures were selected, and there is no phenotype-only table. — [AMA-GCN: Adaptive Multi-layer Aggregation Graph Convolutional Network for Disease Prediction (arXiv 2106.08732)](https://arxiv.org/pdf/2106.08732v1)
- **IMPAC challenge.** 2,117 subjects (947 ASD, 1,170 controls). The best private-set AUC was 0.80: functional MRI 0.79, anatomical 0.66.
  - "Incorporating age and sex information only had a small influence on prediction accuracy."
  - Expert QC scores were provided to participants but not analysed.
  - Replication on EU-AIMS gave AUC 0.721; the authors speculate this reflects IQ differences.
  — [Traut N, Heuer K, Lemaître G, et al. "Insights from an autism imaging biomarker challenge: Promises and threats to biomarker discovery." NeuroImage 2022;255:119171](https://www.medrxiv.org/content/10.1101/2021.11.24.21266768v3.full.txt)
- **Motion exclusion distorts phenotype distributions.** Motion exclusion "changes the distribution of behavioral and sociodemographic traits". Analyses conditioned on usable scans are therefore biased toward older, higher-GAI, less severe ASD, which is exactly the blind-spot profile. — [Nebel et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9233079/)

### Inferences
- **Benchmark expectations.** IQ alone gives an AUROC of about 0.64, and published age/sex/handedness/site additions add almost nothing (0.646). The project's motion-augmented phenotype model should therefore sit above 0.65. Each new theory-driven feature can be expected to add roughly +0.3–1.5 pp, not +5 pp.
- **Leakage audit before reporting** (all checks on training/validation only):
  1. Trinity handedness, since TCs were right-handed by design.
  2. PITT and Trinity IQ matching.
  3. BMI missingness at NYU.
  4. Eye status within NYU and MAX_MUN.
  5. QC-rater fields, since raters may have seen diagnosis (unknown).
  6. AGE_AT_MPRAGE vs AGE_AT_SCAN gaps. These exist only at UCLA_1 (15) and UCLA_2 (7) per the local label-free check; separate structural sessions could be a process artifact.
- **Graph papers.** Treat any population-graph paper above about 90% on ABIDE as likely exploiting label-correlated phenotypes or leakage. Do not use them as targets.

### Gaps
- I found no paper reporting ASD-vs-TC classification from MRI QC metrics or motion alone in ABIDE, and no published phenotype-only ablation inside the population-graph papers checked (Parisot, AMA-GCN).
- Ghiassian et al. 2016 (PLoS ONE) was not opened directly; its number comes via Parikh 2019.

## 6. MRI QC metrics (QAP): definitions, direction, site dependence, use as predictors

### Takeaway
Most QAP image-quality metrics in ABIDE are **site fingerprints**: site explains 49–86% of the variance in anat_fwhm, anat_qi1, anat_cnr, func_efc, func_gsr, func_fwhm and func_fber. Mean FD is the main exception, at about 10%. QC metrics should therefore be within-site robust-z-scored, as MRIQC does, before any use.

The only theoretically motivated QC predictors are motion-sensitive ones:
- functional mean FD and related measures (Section 2);
- anatomical metrics that index motion during the T1 scan (EFC, Qi1, FWHM, CJV/CNR), which give a second, partly independent motion measurement;
- the QC-rater fail count.

Expected gains are small. The main benefit is robustness: reducing the site-shortcut capacity of the model.

### Cited Findings
- **T1w metric definitions (MRIQC).**
  - CNR: GM/WM separation; "Higher values indicate better quality".
  - CJV: higher values relate to "heavy head motion and large INU".
  - EFC: "Shannon entropy of voxel intensities as an indication of ghosting and blurring induced by head motion"; lower is better (Atkinson 1997).
  - FBER: "mean energy of image values within the head relative to outside the head"; higher is better (Shehzad 2015).
  - FWHM: "Lower values are better, higher values indicate a blurrier image".
  - QI1 (Mortamet 2009): proportion of artifact-corrupted background voxels; lower is better.
  - SNR: foreground mean / SD; the page states no direction.
  — [MRIQC documentation, T1w IQMs](https://mriqc.readthedocs.io/en/latest/iqms/t1w.html)
- **BOLD metric definitions (MRIQC).**
  - DVARS: RMS of the temporal derivative over voxels (Power 2012).
  - FD mean: average framewise displacement, with rotations on a 50 mm sphere (Jenkinson 2002; Power 2012).
  - FD num and FD perc: count and percentage of frames with FD > 0.20 mm.
  - GSR: ghost-to-signal ratio.
  - AOR: mean fraction of outlier voxels per volume (3dToutcount).
  - AQI (3dTqual): 1 − Spearman correlation with the median volume; "Lower values are better".
  - GCOR: global correlation.
  - tSNR: "Higher values are better".
  
  QAP's own definitions for ABIDE could not be fetched, because preprocessed-connectomes-project.org was unreachable (robots.txt error). — [MRIQC documentation, BOLD IQMs](https://mriqc.readthedocs.io/en/latest/iqms/bold.html)
- **Site batch effects in QC metrics (MRIQC paper).** Training data: ABIDE, 1,102 T1w images from 17 sites.
  - "Inter-site variability renders as a *batch effect* problem in our derived IQMs." Raw IQMs cluster by site.
  - The first preprocessing step is **site-wise normalization** (median centring, IQR scaling).
  - A leave-one-site-out classifier of manual QC ratings reached AUC 0.73 ± 0.15 (accuracy 76 ± 13%); held-out AUC was 0.707.
  - The authors call the generalization claim "only weakly confirmed at best".
  — [Esteban O, et al. "MRIQC: Advancing the automatic prediction of image quality in MRI from unseen sites." PLoS ONE 2017;12(9):e0184661](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0184661)
- **Motion contaminates morphometry.** Motion during scanning reduces cortical thickness and volume estimates (ABIDE thickness −0.01 mm per mm of motion), so T1-derived metrics carry motion information. — [Pardoe et al. 2016 (preprint)](https://peerj.com/preprints/1363.pdf)
- **Site η² for each QC metric** (local label-free check):

  | Metric | Site η² |
  |---|---|
  | func_efc | 0.864 |
  | anat_fwhm | 0.861 |
  | func_gsr | 0.807 |
  | func_fwhm | 0.798 |
  | anat_qi1 | 0.759 |
  | func_fber | 0.746 |
  | anat_cnr | 0.585 |
  | func_dvars | 0.530 |
  | anat_efc | 0.485 |
  | anat_fber | 0.320 |
  | anat_snr | 0.315 |
  | func_num_fd | 0.305 |
  | func_outlier | 0.234 |
  | func_perc_fd | 0.212 |
  | func_quality | 0.193 |
  | func_mean_fd | 0.104 |

- **QC-rater counts** (local label-free check): qc_rater_1 OK 997 / fail 111 / maybe 4; qc_anat_rater_2 OK 866 / maybe 194 / fail 40; qc_func_rater_2 OK 842 / maybe 207 / fail 51; qc_anat_rater_3 fail 108; qc_func_rater_3 fail 76.

### Inferences
- **P-QC-1. Within-site robust z for every QC metric, and drop the pure site fingerprints.**
  - *Recipe.* z_site(x) = (x − median_site) / IQR_site. Compute it label-free on all available subjects, or on train only to be conservative. Consider dropping raw func_efc, func_gsr, func_fwhm and anat_fwhm.
  - *Rationale.* Site is already an input, so these raw metrics add mostly site-shortcut capacity and overfitting risk at n_train = 222.
  - *Gain and ratings.* ≈ +0–0.8 pp, with lower variance across seeds. Novelty 2, Plausibility 3.
- **P-QC-2. T1 motion composite as a second motion measurement.**
  - *Recipe.* t1mot = mean(z_site(anat_efc), z_site(anat_qi1), z_site(anat_fwhm), −z_site(anat_cnr)). Optionally residualize it on z_site(log mean FD) to get the T1-specific part.
  - *Direction.* + (a worse T1 points to ASD).
  - *Expected magnitude.* d ≈ 0.1–0.3. This is unverified, since I found no ASD-specific T1 metric study. Gain ≈ +0–0.5 pp.
  - *Who it helps.* Subjects who held still during rs-fMRI but not during the T1, which could include some high-IQ ASD (speculative).
  - *Ratings.* Novelty 3, Plausibility 2–3.
- **P-QC-3. QC burden ordinal.**
  - *Recipe.* qcb = 1[rater_1 fail] + 1[anat_3 fail] + 1[func_3 fail] + 0.5·1[anat_2 maybe] + 1[anat_2 fail] + 0.5·1[func_2 maybe] + 1[func_2 fail].
  - Use a monotone +1 constraint, consistent with the existing "QC fail +1" prior. Better still, within-site centre it, because raters' fail rates likely vary by site.
  - *Ratings.* Novelty 2, Plausibility 3. Gain ≈ +0–0.3 pp over separate one-hot fields.
- **P-QC-4. Non-FD functional artifact composite.**
  - *Recipe.* z_site(func_outlier) + z_site(func_quality) + z_site(func_dvars), each residualized on z_site(log mean FD).
  - This captures arousal or physiological noise beyond head motion; its direction for ASD is unknown, so treat it as two-sided.
  - *Ratings.* Novelty 3, Plausibility 2.

### Gaps
- QAP-specific definitions and thresholds for ABIDE (FD type, FD threshold, the GSR axis) were not verified because the PCP site was unreachable.
- I found no study testing whether QC metrics predict ASD diagnosis in ABIDE, or whether QC raters were blind to diagnosis.

## 7. Ranked list of the best testable proposals (expected direction and magnitude)

### Takeaway
The highest-value additions for the high-IQ / low-motion blind spot are cues orthogonal to IQ level and motion:
- handedness, after harmonization to 98% coverage;
- cognitive-profile shape, especially the CPI-deficit proxy from the FIQ residual at WISC-IV sites and an IQ-conditioned two-sided V–P discrepancy;
- design-aware gating of IQ weight at IQ-matched sites.

Motion re-encoding mainly cuts TC false positives. Realistic total gain if the effects stack is about +1–3 pp AUROC. Single features should give about +0.3–1.5 pp each.

### Cited Findings
- The effect sizes behind each proposal are cited in Sections 1–6:
  - PSI/WMI trough: [Wilson 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11110614/); [Oliveras-Rentas 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3448485).
  - V–P discrepancy rates: [Charman 2011](https://discovery-pp.ucl.ac.uk/id/eprint/10010939/1/Charman2011IQ619.pdf); [Chiang 2014](https://mijn.bsl.nl/a-meta-analysis-of-differences-in-iq-profiles-between-individual/557594).
  - Handedness ORs: [Markou 2017](https://link.springer.com/10.1007/s11065-017-9354-4).
  - Motion: [Nebel 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9233079/); [Gabrielsen 2018](https://link.springer.com/article/10.1186/s13229-018-0248-y); [Pardoe 2016](https://peerj.com/preprints/1363.pdf).
  - Site design: [ABIDE I documentation](http://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html).
  - Raven's gap: [Soulières 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3182210).
  - Sex ratio: [Loomes 2017](https://discovery-pp.ucl.ac.uk/1558343/1/Loomes.pdf).
  - QC site effects: [Esteban 2017](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0184661).
  - Flynn: [Trahan 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4152423).
  - Phenotype-only ceiling: [Parikh 2019](https://www.frontiersin.org/articles/10.3389/fncom.2019.00009/full).

### Inferences
Ranked by expected gain × plausibility × relevance to the blind spot ÷ cost. Expected ΔAUROC figures are heuristic (see Conventions).

1. **Handedness harmonization and laterality strength (P-DEM-1).** nonright = category ∈ {L, Ambi, Mixed} OR LQ < +40; weak_lat = 1 − |LQ|/100; Trinity design flag. Direction +. d ≈ 0.5–0.7 where observed; coverage 71% → 98%. **ΔAUROC +0.3–1.0 pp.** Helps high-IQ / low-motion ASD (independent of IQ and motion). Novelty 2, Plausibility 4.
2. **CPI-deficit proxy from the FIQ residual within test type, plus KKI PSI/WMI and subtest PS deficit (P-COG-1 + P-COG-3).** r = FIQ − ĥ_TC,tt(VIQ, PIQ); for KKI, PSI/WMI residual on GAI from TC-train; one shared "cpi_def_z" column; NaN elsewhere. Direction: lower residual → ASD (DAS-II two-sided). d_within ≈ 0.6–1.2 on 9–14% of subjects. **ΔAUROC +0.5–1.2 pp.** Helps high-IQ ASD at KKI, UCLA and Yale. Novelty 4, Plausibility 4.
3. **Design-aware IQ gating (P-SITE-1).** IQ × (1 − iq_matched_site) for PITT and Trinity, or hierarchical site-specific IQ slopes with a prior of 0 at matched sites; add cutoff covariates. Direction: zero IQ weight at matched sites. **ΔAUROC/accuracy +0.3–1.5 pp**, depending on how many errors occur at those sites. Helps low-IQ TCs and high-IQ ASD at matched sites. Novelty 4, Plausibility 3–4.
4. **Two-sided, IQ-conditioned V–P unevenness (P-COG-2).** u = |D − m_tt| / s_tt(FIQ) with s_tt quadratic in FIQ fitted on TC-train; signed z as a separate input; NaN when V/P are imputed; monotone +1 on u. d ≈ 0.1–0.3. **ΔAUROC +0.3–1.5 pp.** Helps uneven HFA and Asperger profiles. Novelty 3, Plausibility 3.
5. **TC-normative age × IQ × site motion residual with IQ-gated slope (P-MOT-1 + P-MOT-2).** r_mot = (log FD − f_TC(age spline, FIQ, site)) / σ_TC; separate slopes for FIQ < 100 and ≥ 100. Direction +. d ≈ 0.25–0.4. **ΔAUROC +0.3–1.0 pp.** Helps young, high-motion TCs (false positives), with small help for high-IQ ASD. Novelty 3, Plausibility 3. Deprioritize if the earlier normative-modelling attempt already covered motion.
6. **Imputation hygiene for shape features.** Set shape = NaN plus an "imputed V/P" flag wherever VIQ/PIQ were imputed from FIQ (OHSU, MAX_MUN, OLIN, LEUVEN_2 VIQ). Avoids artificially flat, TC-like profiles for ASD at those sites. **ΔAUROC +0–0.5 pp.** Novelty 3, Plausibility 3.
7. **UM Raven–PPVT gap (P-COG-4).** g = PIQ_Raven − VIQ_PPVT, z-scored within UM. Direction +. d ≈ 0.2–0.5 on 12.6% of subjects. **ΔAUROC +0.2–0.5 pp.** Helps high-functioning ASD at UM. Novelty 4, Plausibility 3.
8. **Within-site robust z for QC metrics and removal of site-fingerprint metrics (P-QC-1).** **ΔAUROC +0–0.8 pp** and lower seed variance; a robustness gain. Novelty 2, Plausibility 3.
9. **Sex gating and female × high-IQ interaction (P-DEM-2).** Sex used only at mixed-sex sites; female × FIQ ≥ 110 points toward TC. **+0.1–0.3 pp.** Novelty 2, Plausibility 3.
10. **T1 motion composite and QC burden (P-QC-2 + P-QC-3).** Direction +. d ≈ 0.1–0.3 (unverified). **+0–0.5 pp.** Novelty 3, Plausibility 2–3.
11. **Test-family-specific IQ columns with shrinkage, plus Flynn constants (P-SITE-2 + P-SITE-3).** **+0–0.5 pp.** Novelty 2–3, Plausibility 2–3.
12. **Truncation-aware heteroscedastic IQ LLR (P-SITE-4).** An extension of the existing two-sided level feature. **+0–0.3 pp**, since only 30 subjects have FIQ ≥ 135. Novelty 2, Plausibility 2.
13. **Leakage audits, not features:** BMI missingness at NYU; eye status within NYU and MAX_MUN; AGE_AT_MPRAGE gaps at UCLA; Trinity handedness; QC-rater blinding. Run on train/val only before final reporting.

**Suggested validation (protocol-compliant).**
- For each proposal, compare validation AUROC and accuracy over seeds 0–4.
- Also report recall in a label-free-defined blind-spot stratum: FIQ ≥ 110 and mean FD ≤ site median, evaluated on validation.
- Report specificity in the mirror stratum: FIQ ≤ 95 and mean FD ≥ site median.
- Fit every TC-normative quantity (ĥ_TC, s_tt, f_TC) on the training split only, per seed. Use the test set once, at the end.

### Gaps
- Every magnitude above is an extrapolation from literature effect sizes plus heuristic stacking. None has been checked on ABIDE labels, deliberately, to avoid touching labels outside the protocol.
- The largest uncertainties are:
  - how many always-misclassified subjects sit at IQ-matched sites (P-SITE-1);
  - whether ABIDE TCs and ASD differ in Var(V−P) within WASI (P-COG-2);
  - whether KKI/UCLA TCs show the expected near-zero FIQ residual (P-COG-1).
  
  All three can be checked cheaply on the training split.
