# 참고문헌 — 일반화 분석·Fightin' Words 노트북 (조명희, branch `myeonghee`)

최종 보고서 취합용 목록입니다. BibTeX는 같은 폴더의 `references.bib`에 있습니다 (Overleaf에 그대로 올리면 됩니다).
- 2026-12-05에 DOI와 서지 정보를 출판사, PubMed, PMC, 기관 저장소 페이지에서 다시 확인했습니다.
- PDF 파일은 저장하지 않았습니다. 작업 환경에서 학술지 사이트로 직접 내려받을 수 없고, 대부분 저작권이 걸려 있습니다. 대신 무료로 읽을 수 있는 곳(OA)을 링크했습니다.
- "쓴 곳"은 노트북·노트에서 그 문헌을 근거로 쓴 부분입니다. v1 = `generalization_study.ipynb`, `phenotype_fightin_words.ipynb`, v2 = `*_sth.ipynb`.

## A. 데이터

| 키 | 문헌 | DOI / 링크 | 쓴 곳 |
|---|---|---|---|
| `dimartino2014abide` | Di Martino A, Yan C-G, Li Q, et al. The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism. *Mol Psychiatry* 2014;19(6):659–667. | [10.1038/mp.2013.78](https://doi.org/10.1038/mp.2013.78) · OA: [PMC4162310](https://pmc.ncbi.nlm.nih.gov/articles/PMC4162310) | ABIDE I (539 ASD, 573 TC, 사이트 17곳) 데이터 출처 |

## B. 연구 설계와 일반화 (파트 1)

| 키 | 문헌 | DOI / 링크 | 쓴 곳 |
|---|---|---|---|
| `lijmer1999` | Lijmer JG, Mol BW, Heisterkamp S, et al. Empirical evidence of design-related bias in studies of diagnostic tests. *JAMA* 1999;282(11):1061–1066. | [10.1001/jama.282.11.1061](https://doi.org/10.1001/jama.282.11.1061) · [PubMed 10493205](https://pubmed.ncbi.nlm.nih.gov/10493205/) | 환자군과 별도 대조군을 쓰는 설계는 진단 정확도를 과대추정함 (대조군 대비 RDOR 3.0). 파트 1의 출발점 |
| `rutjes2006` | Rutjes AWS, Reitsma JB, Di Nisio M, et al. Evidence of bias and variation in diagnostic accuracy studies. *CMAJ* 2006;174(4):469–476. | [10.1503/cmaj.050090](https://doi.org/10.1503/cmaj.050090) · OA: [PMC1373751](https://pmc.ncbi.nlm.nih.gov/articles/PMC1373751) | 연속 모집이 아니거나 후향적으로 모은 설계에서도 정확도가 부풀려짐. 파트 1 |
| `traut2022` | Traut N, Heuer K, Lemaître G, et al. Insights from an autism imaging biomarker challenge: promises and threats to biomarker discovery. *NeuroImage* 2022;255:119171. | [10.1016/j.neuroimage.2022.119171](https://doi.org/10.1016/j.neuroimage.2022.119171) · OA: [CORE PDF](https://core.ac.uk/download/516203691.pdf) | 대규모 다기관 데이터로 만든 바이오마커도 외부 표본에서 성능이 떨어짐 (dataset shift). 파트 1, 1-d |

## C. 하위군과 공정성 (파트 2)

| 키 | 문헌 | DOI / 링크 | 쓴 곳 |
|---|---|---|---|
| `hull2020` | Hull L, Petrides KV, Mandy W. The female autism phenotype and camouflaging: a narrative review. *Rev J Autism Dev Disord* 2020;7:306–317. | [10.1007/s40489-020-00197-9](https://doi.org/10.1007/s40489-020-00197-9) · OA: [UCL Discovery](https://discovery-pp.ucl.ac.uk/id/eprint/10091194) | 여성 자폐 표현형과 위장(camouflaging). 성별 하위군 분석의 근거 |
| `cruz2025` | Cruz S, et al. Is there a bias towards males in the diagnosis of autism? A systematic review and meta-analysis. *Neuropsychol Rev* 2025;35(1):153–176. | [10.1007/s11065-023-09630-2](https://doi.org/10.1007/s11065-023-09630-2) · [PubMed 38285291](https://pubmed.ncbi.nlm.nih.gov/38285291/) | 진단 절차가 남성 쪽으로 편향됨, 여성 표현형을 고려해야 함 (메타분석). 파트 2 |
| `collins2024tripodai` | Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ* 2024;385:e078378. | [10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378) · OA: [PMC11019967](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11019967/) | 예측모형 보고 지침 (공정성, 보정 보고). 파트 2·3 |
| `sagawa2020groupdro` | Sagawa S, Koh PW, Hashimoto TB, Liang P. Distributionally robust neural networks for group shifts: on the importance of regularization for worst-case generalization. *ICLR* 2020. | [arXiv:1911.08731](https://arxiv.org/abs/1911.08731) | Group DRO와 강한 정규화. v1 파트 2-b |

## D. 임상 유용성 (파트 3)

| 키 | 문헌 | DOI / 링크 | 쓴 곳 |
|---|---|---|---|
| `shaw2025addm` | Shaw KA, Williams S, Patrick ME, et al. Prevalence and early identification of autism spectrum disorder among children aged 4 and 8 years — ADDM Network, 16 sites, United States, 2022. *MMWR Surveill Summ* 2025;74(No. SS-2):1–22. | [10.15585/mmwr.ss7402a1](https://doi.org/10.15585/mmwr.ss7402a1) · [CDC 원문](https://www.cdc.gov/mmwr/volumes/74/ss/ss7402a1.htm) | 8세 아동 유병률 32.2/1,000 (31명 중 1명) → `TARGET_PREVALENCE = 0.032` |
| `vickers2006dca` | Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Med Decis Making* 2006;26(6):565–574. | [10.1177/0272989X06295361](https://doi.org/10.1177/0272989X06295361) · OA: [PMC2577036](https://pmc.ncbi.nlm.nih.gov/articles/PMC2577036) | 순이익(net benefit)과 decision curve. 파트 3-c |
| `saerens2002prior` | Saerens M, Latinne P, Decaestecker C. Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure. *Neural Comput* 2002;14(1):21–41. | [10.1162/089976602753284446](https://doi.org/10.1162/089976602753284446) · OA: [ULB PDF](https://dipot.ulb.ac.be/dspace/bitstream/2013/68391/1/Decaestecker_NeuralComp02.pdf) | case-control 표본에서 학습한 확률을 실제 사전확률로 옮기는 식 (prior shift). 파트 3-b |
| `vancalster2019calib` | Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. *BMC Med* 2019;17:230. | [10.1186/s12916-019-1466-7](https://doi.org/10.1186/s12916-019-1466-7) · OA: [PMC6912996](https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996) | 보정(Brier, slope, calibration-in-the-large)을 보고해야 하는 이유. 파트 3-a |
| `platt1999` | Platt JC. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In: Smola AJ, et al., eds. *Advances in Large Margin Classifiers*. MIT Press; 2000:61–74. | (DOI 없음, 책 챕터) | v2의 학습 행 OOF 기반 Platt 보정 |

## E. 임상 서술어 토큰과 해석 (아이디어 5)

| 키 | 문헌 | DOI / 링크 | 쓴 곳 |
|---|---|---|---|
| `monroe2008fightin` | Monroe BL, Colaresi MP, Quinn KM. Fightin' words: lexical feature selection and evaluation for identifying the content of political conflict. *Polit Anal* 2008;16(4):372–403. | [10.1093/pan/mpn018](https://doi.org/10.1093/pan/mpn018) · OA: [PDF](https://languagelog.ldc.upenn.edu/myl/Monroe.pdf) | informative Dirichlet prior를 둔 가중 log-odds z-점수 (워드클라우드 크기) |
| `joseph2002` | Joseph RM, Tager-Flusberg H, Lord C. Cognitive profiles and social-communicative functioning in children with autism spectrum disorder. *J Child Psychol Psychiatry* 2002;43(6):807–821. | [10.1111/1469-7610.00092](https://doi.org/10.1111/1469-7610.00092) · OA: [PMC1201493](https://pmc.ncbi.nlm.nih.gov/articles/PMC1201493) | ASD에서 언어·비언어 IQ 차이가 흔함 (규준 표본 30% vs ASD 56–62%) → `V<P(15+)` 토큰 |
| `mayes2003` | Mayes SD, Calhoun SL. Analysis of WISC-III, Stanford-Binet:IV, and academic achievement test scores in children with autism. *J Autism Dev Disord* 2003;33(3). | [10.1023/A:1024462719081](https://doi.org/10.1023/A:1024462719081) | 어린 아동은 비언어 > 언어 IQ, 나이가 들면 비슷해짐 → 연령별 IQ 신호 차이의 해석 |
| `markou2017handedness` | Markou P, Ahtam B, Papadatou-Pastou M. Elevated levels of atypical handedness in autism: meta-analyses. *Neuropsychol Rev* 2017;27(3):258–283. | [10.1007/s11065-017-9354-4](https://doi.org/10.1007/s11065-017-9354-4) | ASD의 비오른손잡이 비율 상승 (메타분석) → `left-handed` 토큰의 근거 |
| `oldfield1971` | Oldfield RC. The assessment and analysis of handedness: the Edinburgh inventory. *Neuropsychologia* 1971;9(1):97–113. | [10.1016/0028-3932(71)90067-4](https://doi.org/10.1016/0028-3932(71)90067-4) | `HANDEDNESS_SCORES`(Edinburgh 점수), ±40 구분 |
| `power2012motion` | Power JD, Barnes KA, Snyder AZ, Schlaggar BL, Petersen SE. Spurious but systematic correlations in functional connectivity MRI networks arise from subject motion. *NeuroImage* 2012;59(3):2142–2154. | [10.1016/j.neuroimage.2011.10.018](https://doi.org/10.1016/j.neuroimage.2011.10.018) · OA: [PMC3254728](https://pmc.ncbi.nlm.nih.gov/articles/PMC3254728) | framewise displacement(FD) 정의. `motion:high` 토큰의 측정 근거. 0.25 mm는 관례값일 뿐 검증된 임상 기준이 아님 |
| `goncalves2026motion` | Gonçalves R, Ribeiro L, Reis J. Autistic vs. control differences in MRI scan quality across ABIDE-II sites. *Diagnostics* 2026;16(10):1478. | [10.3390/diagnostics16101478](https://doi.org/10.3390/diagnostics16101478) · OA: [MDPI](https://www.mdpi.com/2075-4418/16/10/1478/htm) | ABIDE-II에서 ASD의 머리 움직임이 더 큼. QC로 ASD가 더 많이 제외됨 → 머리 움직임이 진단 신호이자 품질 혼란변수라는 해석 |

## F. 팀 모델(소연 방식, S + T + H)의 방법 근거

| 키 | 문헌 | DOI / 링크 | 쓴 곳 |
|---|---|---|---|
| `mercaldo2020pattern` | Fletcher Mercaldo S, Blume JD. Missing data and prediction: the pattern submodel. *Biostatistics* 2020;21(2):236–252. | [10.1093/biostatistics/kxy040](https://doi.org/10.1093/biostatistics/kxy040) · OA: [PMC7868046](https://pmc.ncbi.nlm.nih.gov/articles/PMC7868046) | T 멤버 (결측 패턴별 GLM) |
| `johnson2007combat` | Johnson WE, Li C, Rabinovic A. Adjusting batch effects in microarray expression data using empirical Bayes methods. *Biostatistics* 2007;8(1):118–127. | 10.1093/biostatistics/kxj037 (이번에 DOI는 다시 확인하지 못함) · [저자 페이지](https://www.bu.edu/jlab/wp-assets/ComBat/Abstract.html) | S 멤버의 ComBat 사이트 보정 변형 |
| `stekhoven2012missforest` | Stekhoven DJ, Bühlmann P. MissForest—non-parametric missing value imputation for mixed-type data. *Bioinformatics* 2012;28(1):112–118. | [10.1093/bioinformatics/btr597](https://doi.org/10.1093/bioinformatics/btr597) · OA: [arXiv:1105.0828](https://arxiv.org/abs/1105.0828) | final-RF 멤버의 MissForest 대치 |

## 원문을 다시 확인하지 못한 것 (보고서에 쓰기 전에 확인하세요)

v1 탐색 단계에서 아래 문헌을 언급했습니다. 노트북 코드에는 쓰이지 않았고, 이번에 서지 정보를 다시 확인하지 않았습니다.
- Dawson et al. 2007 (Raven 검사에서 자폐인의 점수가 Wechsler보다 높게 나온다는 연구)
- Bölte et al. 2009 (위 결과의 반박·축소)
- Trahan et al. 2014 (Flynn 효과 메타분석)
