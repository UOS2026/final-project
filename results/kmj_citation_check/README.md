# kmj 브랜치 문헌 노트 인용 확인 (2026-12-07)

## 무엇을 확인했나

- 대상은 `kmj` 브랜치(김명준, 커밋 8df7f82)의 노트 3개다. 함께 올라온 PDF가 "인용 검증 전"이라고 적은 노트들이다.
  - `missing_data_methods.md`
  - `graph_methods.md`
  - `foundation_llm_methods.md`
- 나머지 3개(`clinical_psychometric_knowledge.md`, `multisite_combination.md`, `uncertainty_evaluation.md`)는 PDF가 이미 확인했다고 적었으므로 다시 보지 않았다.
- 인용마다 두 가지를 봤다.
  - 문헌이 실제로 있는가. 제목, 저자, 연도, 학회·저널, ID를 원 페이지(arXiv, 학회 프로시딩, 출판사, PMC, Crossref, PyPI, GitHub)와 맞췄다.
  - 노트가 그 문헌에 붙인 주장과 숫자가 원문과 같은가. 초록은 다 봤고, 공개된 본문은 숫자까지 맞췄다.
- 노트 작성자 자신의 추론과 레시피는 확인 대상이 아니다. 거기 나온 문헌 이름만 확인했다.
- 서브에이전트 3개가 노트를 하나씩 맡았다. 결과 중 5건은 따로 다시 확인했고, 모두 같았다.
  - TabGraphs 제목 변경
  - Niemelä 서지
  - Josse 저자 순서
  - Fan 제목 변경
  - LLM-FE 게재처
- 노트의 줄 번호는 커밋 8df7f82 기준이다.

## 결과 요약

| 노트 | 항목 | 확인 | 서지 오류 | 주장 불일치 | 존재만 확인 | 찾을 수 없음 |
|---|---|---|---|---|---|---|
| missing_data_methods | 51 | 47 | 3 | 1 | 0 | 0 |
| graph_methods | 54 | 49 | 2 | 1 | 2 | 0 |
| foundation_llm_methods | 67 | 54 | 2 | 6 | 5 | 0 |
| 합계 | 172 | 150 | 7 | 8 | 7 | 0 |

- 지어낸 문헌은 없다. 노트가 [unverified]로 표시한 문헌도 모두 실제로 있다.
- 틀린 것은 대부분 서지 세부와 소프트웨어 사실이다. 논문 내용을 잘못 옮긴 것은 3건이다(CAAFE, CLLM, PEMix 인용 문구).
- 상태의 뜻:
  - 확인: 서지와 주장이 원문과 맞다.
  - 서지 오류: 문헌은 있지만 제목·저자·게재처·버전 같은 세부가 틀렸다.
  - 주장 불일치: 문헌은 있지만 노트가 옮긴 주장이나 숫자가 원문과 다르다.
  - 존재만 확인: 문헌은 있지만 본문이 유료이거나 비공개라 주장을 확인하지 못했다.

## 고쳐야 할 항목

### missing_data_methods.md

| 항목 | 상태 | 바른 정보 |
|---|---|---|
| Josse et al., *Statistical Papers* 2024 | 서지 오류 | 저자 순서는 Josse, Chen, Prost, Varoquaux, Scornet. 65(9):5447–5479 |
| Sisk et al., SMMR 2023 | 서지 오류 | 출판본 제목은 "...development and deployment of clinical prediction models: A simulation study". 32(8):1461–1477, doi 10.1177/09622802231165001 |
| Fan, Park, Vo, Brunel, arXiv 2512.14221 | 서지 오류 | 제목이 "Mask-Conditional Conformal Prediction: Valid Uncertainty For All Missing Data Mechanisms"로 바뀌었다. AISTATS 2026, PMLR 300:3034–3042 |
| "PyPI에 credal 패키지가 없다" (650줄) | 주장 불일치 | `credal`은 PyPI에 있다(v1.1.0). 다만 Credal.ai API SDK라 credal 분류와는 무관하다 |

노트가 미확인으로 둔 문헌의 바른 서지:
- Neumair et al.: *BMC Med Res Methodol* 22:200 (2022)
- Zaffalon & Miranda: *JAIR* 34:757–821 (2009)
- de Cooman & Zaffalon: *Artif Intell* 159:75–125 (2004)
- gcimpute: *JSS* 108(4) (2024)
- arXiv 2104.03158: TMLR 2024
- Le Morvan et al. AISTATS 2020: PMLR 108:3165–3174
- JNCC2: JMLR 9:2695–2698

### graph_methods.md

| 항목 | 상태 | 바른 정보 |
|---|---|---|
| TabGraphs, arXiv 2409.14500 | 서지 오류 | v3부터 제목이 "GraphLand: Evaluating Graph Machine Learning Models on Diverse Industrial Data"로 바뀌었다. NeurIPS 2025 Datasets & Benchmarks. 옛 제목으로 인용하려면 v2로 적어야 한다. 258줄은 centrality 특징을 "시도했다"고 쓰지만, 논문은 가능한 확장으로만 언급한다 |
| Distance-estimation Toolbox (212줄) | 서지 오류 | Niemelä, Äyrämö, Kärkkäinen, *IEEE Access* 10:352–367 (2022), doi 10.1109/ACCESS.2021.3136435. 노트의 PDF 링크는 404다 |
| PEMix, arXiv 2610.18113 (140줄) | 주장 불일치 | 따옴표 인용 "does not close the gap"은 원문에 없다. 원문은 "leaves a substantial gap"이다. 숫자는 맞다 |
| Eirola et al., *Inf Sci* 2013 | 존재만 확인 | 서지는 맞다(240:115–128). 기대 거리 식은 본문이 유료라 확인하지 못했다 |
| "Zhu et al. 2004" (640줄) | 존재만 확인 | 저자·연도만 있어 논문을 특정할 수 없다. 유력한 후보는 Zhu, Kandola, Ghahramani, Lafferty, NIPS 17 (2004) |

### foundation_llm_methods.md

| 항목 | 상태 | 바른 정보 |
|---|---|---|
| CAAFE 채택 규칙 (192줄) | 주장 불일치 | AUC와 정확도가 둘 다 올라야 채택하는 것이 아니다. 10개 검증 분할에서 (AUC 변화 + 정확도 변화) > 0이면 채택한다 |
| LLM-FE 게재처 (190, 490줄) | 서지 오류 | TMLR 게재다(arXiv v3 Comments). 노트가 링크한 ICLR 2026 페이지는 본 학회가 아니라 워크숍 포스터다 |
| CLLM 큐레이션 (258, 534줄) | 주장 불일치 | 신뢰도가 낮고 불확실성도 낮은 샘플만 버리고 나머지는 남긴다. 노트의 "신뢰도 높고 불확실성 낮은 샘플만 남긴다"는 틀렸다. 그래서 후보 6의 레시피는 CLLM과 다르다 |
| TabPFN v2는 HuggingFace에서만 받을 수 있다 | 주장 불일치 | tabpfn 10.3.0은 v2 가중치를 Google Cloud Storage에서도 받는다. 라이선스 동의도 필요 없다. 2.5 이상만 HuggingFace 전용이다 |
| tabpfn 라이선스와 torch 범위 | 서지 오류 | Apache-2.0과 torch>=2.5는 10.3.0만 해당한다. 2.0.9는 Prior Labs License 1.0, torch>=2.1,<3 |
| TabICL·TabDPT·Mitra·LimiX가 HF 게이트 모델이라는 주장 | 주장 불일치 | 네 모델 모두 게이트가 없다(gated=false). HuggingFace에서만 받을 수 있을 뿐이다 |
| LimiX가 PyPI에 없다는 주장 | 주장 불일치 | `ldm-limix` 2.0.0이 2026-11-24에 PyPI에 올라왔다. 가중치는 여전히 HF나 ModelScope에 있다 |
| torch PyPI 휠은 CUDA 전용 | 주장 불일치 | Linux x86_64만 해당한다. Windows·macOS·aarch64 휠도 있다 |
| GPML §2.7 | 존재만 확인 | 공식 목차의 2.7은 "History and Related Work"다. 인용 전에 절 번호를 확인해야 한다 |
| TabPFN v1 sdist 안의 체크포인트, LICENSE 문구, v1 결측 처리, 노트 작성자의 샌드박스 실행값 | 존재만 확인 | 반대 증거는 없지만 열어 보지 못했다. 세부는 `foundation_check.md` |

## PDF 참고문헌 (커밋 4e610ca, "ABIDE-I 표현형 진단 상관관계 문헌조사.pdf")

김명준이 "레퍼런스를 달았다"고 한 것은 이 PDF의 "핵심 참고 문헌 목록"과 본문 인용이다. 12/7 확인 시점에 kmj 브랜치에 이후 커밋은 없다. 16건을 확인했다.

| 인용 (PDF 표기) | 상태 | 문제와 바른 정보 |
|---|---|---|
| Di Martino et al. 2014, *Mol Psychiatry* 19(6):659–667 | 주장 불일치 (경미) | "20개 기관"이 틀렸다. 원문은 17개 기관이 20개 데이터셋을 냈다고 쓴다. FIQ 108 ± 15, 남성 90 %, FIQ·VIQ p < .0001, PIQ p = .067, 결측 FIQ 추정 방식은 맞다 |
| Parikh, Li, He 2019, *Front Comput Neurosci* 13:9 | 확인 | 851명(ASD 421, TC 430), 최고 AUC .646 ± .005 |
| Chiang et al. 2014, *JADD* 44(7):1577–1596 | 확인 | 52편, 아스퍼거 안 VIQ > PIQ g = .51, 집단 간 PIQ g = .18 |
| Oliveras-Rentas et al. 2012 (PMC3448485) | 확인 | 서지를 채우면 *JADD* 42(5):655–664, doi 10.1007/s10803-011-1289-7 |
| "SNAP 연구", *Psychol Med* | 서지 불완전, 주장 미확인 | 저자·연도가 없다. Charman et al. 2011, *Psychol Med* 41(3):619–627로 보인다. "레이븐(SPM)이 WISC 전체 IQ보다 평균 20점 높다"는 이 논문에서 찾지 못했다. 레이븐과 웩슬러 비교는 Dawson et al. 2007 등 다른 연구다 |
| Loomes, Hull, Mandy 2017, *JAACAP* 56(6):466–474 | 확인 | 합산 OR은 4.20이지만 저자 결론은 "3:1에 가깝다"이다 |
| Markou, Ahtam, Papadatou-Pastou 2017, *Neuropsychol Rev* 27(3):258–283 | 확인 | 3.48 / 2.49 / 2.34 |
| Shehzad et al. 2015, *Front Neurosci* 9 | 서지 오류 | 정식 논문이 아니라 학회 초록이다. Front. Neurosci. Conference Abstract: Neuroinformatics 2015, doi 10.3389/conf.fnins.2015.91.00047 |
| Esteban et al. 2017, *PLOS ONE* 12(9):e0184661 | 확인 | 1,102장, 17개 기관, 337/352/412, 사이트 제외 정확도 76 % ± 13 %, 외부 AUC .707. 세 수의 합은 1,101이다(원문이 1장을 제외했다) |
| Makowski et al. 2019 (PMC6306289) | 확인 | Makowski, Lepage, Evans, "Head motion: the dirty little secret of neuroimaging in psychiatry", *J Psychiatry Neurosci* 44(1):62–68. 원저가 아니라 commentary다 |
| "ABIDE-II QC 연구", MDPI 2075-4418/16/10/1478 | 서지 불완전 | 저자가 없다. Pinheiro et al., "Autistic vs. Control Differences in MRI Scan Quality Across ABIDE-II Sites", *Diagnostics* 16(10):1478 (2026). 1,277명·14개 기관은 맞다. 혼합효과 모형 1,120명은 확인하지 않았다 |
| Caballero et al. (PMC7311771) | 확인 | Caballero, Mistry, Torres, *Front Integr Neurosci* 14:23 (2020). ABIDE I·II의 TD 1,127명, ASD 1,017명 |
| 연령 행 "Caballero et al.; Psychol. Med. (N = 859)" | 저자 오류 | N = 859, 6–27세, IQ 70–130 연구는 Caballero가 아니라 Zhang et al. 2018, *Psychol Med* 48:654–668이다. 주효과 없음·진단 × 나이 × 성별 상호작용이라는 내용은 맞다 |
| Spisak 2022, *GigaScience* 11:giac082 | 확인 | ABIDE(N = 866)에서 ComBat 뒤 움직임 편향은 사라지고(p = .59) 기관 편향은 남았다(p = .009). 이 내용은 초록이 아니라 본문 Table 2에 있다 |
| Dinga et al. 2020, bioRxiv 10.1101/2020.08.17.255034 | 부분 확인 | 비선형 모델의 잔여 교란 학습, 예측 수준 사후 보정 권고는 맞다. "전체 데이터로 보정하면 테스트가 편향된다"는 본문이 봇 차단으로 막혀 확인하지 못했다. 저널판은 없다(bioRxiv v1만 있음) |
| arXiv 2604.12294 | 확인 | Soliman, 2026-04-14, 단독 저자 프리프린트. 아래 참조 |

arXiv 2604.12294의 제목은 "The IQ–Motion Confound in Multi-Site Autism fMRI May Be Inflated by Site-Correlated Measurement Uncertainty"다.
- PDF가 옮긴 "ABIDE I 935명, 19개 기관"은 원문과 같다.
- "mean FD 사이트 내 표준편차 Caltech 0.029 mm ~ NYU 0.265 mm, 평균 0.129 mm"도 원문과 같다.
- "약 9배"는 PDF가 직접 나눈 값이다.
- "널리 추정 대상"이라는 표현은 원문에 없다. 원문은 이런 측정오차 보정 회귀가 드물게 쓰인다고 말한다.

PDF가 언급한 교수 관련 논문:
- PCFI와 Propagate & Inject의 서지는 맞다.
  - PCFI: Um, Park, Park, Choi, ICLR 2023, arXiv 2305.16618.
  - Propagate & Inject: Um 외, ICML 2025, PMLR 267:60530–60560.
  - 서울시립대에 엄대호 교수가 있다는 것은 기사로 확인된다. 그러나 이 두 논문의 Um과 같은 사람인지, 이 수업 담당 교수인지는 웹에서 확인하지 않았다.

## 파일

| 파일 | 내용 |
|---|---|
| `missing_data_check.md` | missing_data_methods.md 51개 항목의 전체 표 |
| `graph_check.md` | graph_methods.md 54개 항목의 전체 표 |
| `foundation_check.md` | foundation_llm_methods.md 67개 항목의 전체 표 |

각 표 끝에는 상태는 "확인"이지만 인용 전에 손볼 만한 세부가 정리돼 있다. 예를 들어 Bertsimas의 2%는 평균이 아니라 상한이고, Parisot 2018은 ABIDE에서 나이를 빼면 성능이 더 낫다고 보고한다.
