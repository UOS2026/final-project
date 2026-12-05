# AI Lab Final Project — Option 3 (Medical AI): ABIDE ASD 분류

- 과목: AI Lab (40180-01). 팀: 김명준 · 김동윤 · 조명희 · 박소연
- 주제: Proposal 이후 **Option 3 (ABIDE, ASD vs TC 분류)** 로 변경
- 일정:
  - Progress report: **11/26 14:00** (CVPR 형식, 최대 2쪽, PDF)
  - Final report: 12/10 14:00
  - 발표: 12/10, 12/17

## 브랜치
| 브랜치 | 내용 |
|---|---|
| `main` | 교수님 자료 원본만 (슬라이드 PDF, `Option_3.zip`, 압축 푼 `data_option3/`) |
| `soyeon` | 분석 코드·결과·그림·노트북·보고서 초안 전부 |
| `dongyun` | `soyeon` + `myeonghee`(leak-free S+T+H, v2 노트북) 병합 + 거부 옵션(stage 14), 등각 예측, 교란변수 분리 평가, 3단계 트리아지, 반사실 매개 분석, 예측 다중성, 정수 점수표, 새 학습 방법(병원 내 쌍 비교 · 반사실 움직임 증강 · 애매한 아이 전용 모델) |

## 규칙 (Medical_Classification.ipynb §4)
1. 분할은 `random_split(len(y), seed)`, seed 0–4 (학습 20 / 검증 20 / 테스트 60). 결과는 5 seed 평균 ± sd로 보고합니다.
2. 하이퍼파라미터와 모델 선택은 **검증 세트로만** 합니다. 테스트는 최종 보고 때 비교 모델마다 1회만 씁니다.
3. 학습+검증 재학습은 금지입니다. 최종 모델은 학습 세트로만 학습합니다.

→ 지금 우리 모델 숫자는 **전부 validation**입니다. 테스트 숫자는 교수님 baseline 하나뿐입니다.

## 지금까지 결과 (validation, 5 seed 평균 ± sd)
| 설정 | Acc | AUROC |
|---|---|---|
| Baseline: zero-fill + MLP (노트북 그대로) | .622 ± .027 | .638 ± .028 |
| Best MLP: F4 + MICE-clip† (α=0.1) | .646 ± .030 | .663 ± .034 |
| Best inductive: F3 + MICE-clip + RF | .631 ± .030 | .673 ± .027 |
| Best transductive: F4 + MICE-clip† + RF | .626 ± .018 | .687 ± .021 |

† 대치기를 모든 피험자의 **피처**(레이블 없음)로 fit한 경우입니다. 규칙 3에 해당하는지 TA 확인이 필요합니다.
Baseline 테스트 값: acc .585 ± .027, AUROC .632 ± .035.

핵심 발견:
- **결측은 진단 정보가 아닙니다.** 결측은 사이트 프로토콜을 따라 블록 단위로 생깁니다. 결측 지시자만으로 학습하면 AUROC .49입니다.
- **0 채우기가 문제입니다.** min-max 스케일 뒤의 0은 "최저 IQ"를 뜻하므로 IQ 오차가 ~68점입니다.
- **MICE의 성격:** MICE는 정확하지만(IQ 중앙값 오차 ~4점) 가끔 극단적으로 외삽합니다. 그래서 트리 모델에는 좋고 MLP·LR에는 나쁩니다.
- **신호의 출처:** 신호는 대부분 IQ에서 옵니다(IQ만 .646). 머리 움직임(FD) 같은 MRI 품질 지표도 교란변수로 작용합니다(이것만 .564).

## dongyun 브랜치 ① 거부 옵션 (stage 14, 원래 입력, validation only)
> leak-free 기준으로 다시 계산한 결과는 아래 ②에 있습니다. ②가 이 절을 대체합니다.
모델이 확신하는 피험자만 판정하고 나머지는 보류(정밀 평가로 의뢰)했을 때의 정확도를 봤습니다. 새로 학습한 모델은 없고, stage 3에서 저장한 예측(`results/{improve,subsets,improve3c}/*_preds.pkl`)을 그대로 씁니다. baseline만 다시 학습합니다.

| 커버리지 (판정 비율) | Baseline (zero-fill + MLP) | Grand ensemble (2,001 configs) |
|---|---|---|
| 100% (전원 판정) | .622 ± .027 | .622 ± .021 |
| 70% | .617 ± .029 | .670 ± .010 |
| 50% | .647 ± .032 | **.714 ± .027** |
| 30% | .669 ± .074 | .764 ± .059 |

- 전원 판정에서는 정확도가 같습니다. 애매한 피험자를 보류하면 앙상블이 앞섭니다. 커버리지 50%에서 +.067이고, 5 seed 모두 앞섰습니다(paired t, p = .021).
- **test에 쓸 규칙:** 보류 기준값을 학습 세트의 OOF 예측으로만 정합니다. 이 규칙을 validation에 적용하면 목표 50%에서 실제 커버리지 .53, 정확도 .709입니다.
- 선택적 정확도는 전체 정확도와 직접 비교하면 안 됩니다. 항상 커버리지와 함께 보고합니다.
- 코드 `scripts/run_selective.py` · 결과 `results/selective/` · 노트 `results/stage14_selective_note.md` · 그림 `figures/fig9_selective.png`
- 재현 (UBAI, 약 5초): `.venv/bin/python -I scripts/run_selective.py data_option3/abide.csv results results/selective figures`

## dongyun 브랜치 ② leak-free test 후보의 등각 예측 · 교란변수 분석 (validation only)
`myeonghee` 브랜치의 leak-free test 후보 (a) S+T, (b) RF, (c) S+T+H를 `scripts/nb_builders/sth_lib.py` 그대로 다시 학습해 예측을 캐시했습니다. 아래는 그 캐시로 계산했습니다. 재현 확인: (c) validation AUROC .683 ± .034 (v2 노트와 같음).

**등각 예측과 거부 옵션** (노트 `results/dongyun_conformal_note.md`, 그림 `figures/dongyun/fig_dy_conformal.png`)
- 학습 행 OOF 확률을 보정 집합으로 쓰는 split conformal입니다. 기준값이 학습 행으로만 정해지므로 test 전에 규칙을 고정할 수 있습니다.
- (c), 클래스별(Mondrian) 방식, α = .10: 커버리지 .930 (ASD .945, TC .915). 피험자의 28.5%를 판정하고, 판정한 사람의 정확도는 .755입니다. 나머지는 "판정 보류"입니다.
- 클래스를 나누지 않는 방식은 여성 ASD를 덜 보장합니다(α = .20에서 .736 < .80). 그래서 클래스별 방식을 제안합니다.
- leak-free 거부 옵션: 커버리지 50%에서 (c) .714 vs leak-free baseline .555 (+.159, 5/5 seed, p = .012).

**교란변수 분리 평가 · FD 제거 · 순열 중요도** (노트 `results/dongyun_confound_note.md`, 그림 `figures/dongyun/fig_dy_confound.png`)
- 교란변수 구간마다 ASD와 TC를 같은 수로 뽑아 평가했습니다(Chyzhyk et al. 2022).
  - (c) AUROC: 전체 .683 → FD 매칭 .628 → FIQ 매칭 .612 → FD × FIQ 매칭 .582 → 사이트 매칭 .680
  - 머리 움직임과 FIQ 구간을 맞춰도 우연보다 높습니다. 사이트 지름길은 없습니다. (갱신: 아래 반사실 분석처럼 IQ를 더 정밀하게 맞추면 거의 남지 않습니다.)
- FD 열을 빼고 다시 학습한 (c): 전체 −.012 (유의하지 않음). FD 매칭 평가에서는 .654로 오히려 낫습니다. 점수와 FD의 진단 그룹 내 상관이 .44–.50에서 .13으로 줄었습니다.
- 묶음 순열 중요도 (AUROC 감소): IQ .133, 머리 움직임 .052, 나머지 묶음 ≤ .004.
- 제안: test에서 (c)의 매칭 AUROC를 보조 결과로 보고합니다(같은 test 예측으로 계산하므로 test 추가 사용 없음). "(c) FD 제거"를 후보로 추가할지는 팀 결정이 필요합니다.

코드 `scripts/dongyun_*.py` · 결과 `results/dongyun/` · 재현 (UBAI 4코어):
```bash
.venv/bin/python -I scripts/dongyun_sth_cache.py data_option3/abide.csv results/dongyun 4 3   # 예측 캐시, 약 20분
.venv/bin/python -I scripts/dongyun_conformal.py data_option3/abide.csv results/dongyun/sth_cache.pkl results/dongyun figures/dongyun
.venv/bin/python -I scripts/dongyun_confound.py data_option3/abide.csv results/dongyun/sth_cache.pkl results/dongyun figures/dongyun 500
```
**3단계 트리아지: 배제 / 정밀 평가 의뢰 / 고위험** (노트 `results/dongyun_triage_note.md`, 그림 `figures/dongyun/fig_dy_triage.png`)
- 실제 유병률 3.2%에서 기준값 하나 대신 세 구간으로 나눴습니다. 두 기준값은 학습 행 OOF로만 정합니다(클래스별 등각 예측 기준값).
- (c), 보통 설정(ASD 배제 ≤ 10%, TC 고위험 ≤ 10%), 아동 1,000명당:
  - 배제 147명, 그중 ASD 1.8명. 무작위로 147명을 고르면 4.7명이므로 위험비 .38 (5/5 seed).
  - 고위험 91명, PPV .100 (엄격 설정에서는 .165). v2의 단일 기준값 PPV .044보다 높습니다.
  - 나머지 76%는 의뢰입니다. 정밀 평가 부담은 15% 정도만 줄어듭니다.
- ABIDE는 선별 대상 집단이 아니므로(진단받은 ASD vs 건강한 자원자) 낙관적인 상한입니다.
- 재현: `.venv/bin/python -I scripts/dongyun_triage.py data_option3/abide.csv results/dongyun/sth_cache.pkl results/dongyun figures/dongyun`

**반사실 매개 분석: 머리 움직임은 교란인가, 자폐의 일부인가** (노트 `results/dongyun_mediation_note.md`, 그림 `figures/dongyun/fig_dy_mediation.png`)
- 학습된 (c)는 그대로 두고, validation ASD의 FD나 IQ를 "같은 사이트·나이·성별의 TC였다면 같은 순위에서 가졌을 값"으로 바꿔 다시 예측했습니다(순위 보존 분위수 매핑).
- (c) AUROC: 실제 .683 → FD만 바꾸면 .650 (판별력의 약 20%) → IQ만 바꾸면 **.513** (94%) → 둘 다 .465. 위약 매핑은 .681, .678로 그대로입니다.
  - IQ는 평균 3–5점만 바뀌는데 ASD의 31%가 판정이 뒤집힙니다. (c)는 사실상 "같은 사이트 TC보다 IQ가 몇 점 낮은가"를 읽습니다.
- ASD 안에서 FD는 ADOS 증상 심각도와 상관이 없습니다(ρ ≈ .02, 반복행동만 .13). FD를 자폐의 일부로 보고 남길 근거는 약합니다.
- 재현 (UBAI 4코어 약 7분): `.venv/bin/python -I scripts/dongyun_mediation.py data_option3/abide.csv results/dongyun/sth_cache.pkl results/dongyun figures/dongyun 4`

**예측 다중성: 성능이 거의 같은 모델들은 같은 아이에게 같은 판정을 내리나** (노트 `results/dongyun_multiplicity_note.md`, 그림 `figures/dongyun/fig_dy_multiplicity.png`)
- 모델 28개(같은 (c)를 모델 seed만 바꿔 20번, 팀 후보와 구성원, 단순 모델)에서 판정(학습 OOF 민감도 .80 기준값)이 갈리는 validation 아이의 비율을 셌습니다(Marx et al. 2020).
- **seed만 바꿔도 11%**의 판정이 갈립니다. (c) AUROC는 seed만 바꿔도 .007–.021 움직여, 후보 간 차이((c) − (a) = .005)보다 큽니다.
- 성능이 (c)와 .02 이내인 모델로 넓히면 **25%**, 팀 후보와 구성원끼리만 봐도 36%가 갈립니다.
- 흔들리는 아이는 IQ가 같은 사이트 TC와 비슷하거나 높고 덜 움직이는, 즉 (c)가 기대는 신호가 없는 아이들입니다(P ≈ .3–.5).
- FIQ + 사이트 로지스틱은 .545에 그칩니다. (c)의 IQ 신호는 직선 하나가 아니라 VIQ·PIQ와 비선형 모양까지 씁니다.
- 재현 (UBAI 4코어 약 37분): `.venv/bin/python -I scripts/dongyun_multiplicity.py data_option3/abide.csv results/dongyun/sth_cache.pkl results/dongyun figures/dongyun 4 20`

**정수 점수표: 다섯 줄로 (c)를 얼마나 흉내 낼 수 있나** (노트 `results/dongyun_pointscore_note.md`, 그림 `figures/dongyun/fig_dy_pointscore.png`)
- 예/아니오 문항에 −3 ~ +3점을 붙여 더하는 점수표를 학습 행 안 CV로만 만들었습니다(Ustun & Rudin 2019의 greedy 근사).
- 임상 변수 + 머리 움직임 다섯 줄: validation **.642** ((c) .683의 판별력 중 78%, 차이 p = .099). MRI 정보 없는 임상 변수만: .618. 정수로 반올림해도 거의 잃지 않습니다.
- 5개 seed 모두 첫 문항으로 **사이트 상대 FIQ**(FIQ − 같은 사이트 TC 중앙값)를 골랐습니다. IQ가 사이트 TC보다 훨씬 높을 때도 점수를 주는 U자 모양이 나타납니다.
- 후보 문항이 많으면(218개) 과적합합니다(학습 CV .724 → validation .598). 문항 구성은 seed마다 달라 점수표 자체는 불안정합니다. test 후보가 아니라 해석용입니다.
- 재현 (약 1분): `.venv/bin/python -I scripts/dongyun_pointscore.py data_option3/abide.csv results/dongyun/sth_cache.pkl results/dongyun figures/dongyun 4`

**새 학습 방법 세 가지: (c)의 약점을 학습 단계에서 고칠 수 있나** (노트 `results/dongyun_newmethods_note.md`, 그림 `figures/dongyun/fig_dy_pairboost.png`)
- ① **같은 병원 안 쌍 비교:** 같은 병원의 ASD–TC 쌍만 비교하는 손실(조건부 로지스틱의 부스팅판, 직접 구현). 로지스틱 손실 대비 +.008 (p = .54). (c)는 원래 같은 병원 쌍(.698)을 다른 병원 쌍(.682)보다 잘 맞춰, 막을 병원 지름길이 없었습니다.
- ② **반사실 움직임 증강:** 머리 움직임만 반대 그룹 값으로 바꾼 복사본으로 학습(Kaushik et al. 2020 방식). 점수와 움직임의 그룹 내 상관은 .47 → .12로 사라지지만, (c)에 적용하면 .659로 FD 열 제거(.673)보다 낮습니다.
- ③ **애매한 아이 전용 모델:** (c)의 확률이 기준값 근처인 아이만으로 학습(구간은 학습 OOF로만 정함). IQ·움직임 외 열로는 .46–.51로 우연 수준이고, (c)와 합치면 나빠집니다.
- 결론: 학습 방법을 바꿔도 (c)를 넘는 신호는 나오지 않았습니다. 새 test 후보는 없습니다.
- 재현: `scripts/dongyun_pairboost.py` (약 5분), `scripts/dongyun_cfaug_sth.py` (약 16분), `scripts/dongyun_specialist.py` (약 30초), 인자는 노트 참고

참고: soyeon의 `RESULTS_SUMMARY`에서 "stage 14"는 특성 선택 실험을 가리킵니다. 위 ①의 stage 14와는 다른 내용입니다.

## 폴더
| 경로 | 내용 |
|---|---|
| `ABIDE_progress_analysis.ipynb` | 실행된 분석 노트북. 그래프마다 한국어 해석 |
| `progress_report/` | CVPR 진행보고서 초안 (`main.tex`, `main.bib`, `figures/`) |
| `progress_report_overleaf.zip` | Overleaf에 바로 올릴 묶음 |
| `figures/` | 그림 8장 (png + pdf) |
| `results/` | 검증 그리드 CSV (1,410 설정 × 5 seed), 그룹 분석, 대치 정확도 |
| `scripts/abide_lab.py` | 전처리·분할·대치·모델 공통 코드. baseline 코드를 그대로 포함 |
| `scripts/run_*.py`, `make_*.py` | 실험 실행 / 그림 생성 |

## 재현
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -I scripts\check_baseline.py data_option3\abide.csv
.venv\Scripts\python -I scripts\run_val_grid.py data_option3\abide.csv results\val_grid.csv
.venv\Scripts\python -I scripts\run_val_grid.py data_option3\abide.csv results\val_grid_miceclip.csv "{\"features\": [\"F0 baseline\", \"F2 clean+ind\", \"F3 clean+ind+derived\", \"F4 F3+site_norm\"], \"imputers\": [[\"miceclip\", \"train\"], [\"miceclip\", \"all\"]]}"
.venv\Scripts\python -I scripts\run_val_groups.py data_option3\abide.csv results\val_groups_rf_inductive.csv "{\"feat\": {\"clean_cats\": true, \"derived\": true, \"indicators\": true}, \"imp\": \"mice\", \"fit_on\": \"train\", \"model\": \"rf\", \"hp\": {\"leaf\": 1, \"mf\": \"sqrt\"}}"
.venv\Scripts\python -I scripts\run_imputation_quality.py data_option3\abide.csv results\imputation_quality.csv
.venv\Scripts\python -I scripts\make_eda_figs.py data_option3\abide.csv figures
.venv\Scripts\python -I scripts\make_result_figs.py results figures
.venv\Scripts\python -I scripts\build_notebook.py
.venv\Scripts\python -m nbconvert --to notebook --execute --inplace ABIDE_progress_analysis.ipynb
```
검증 그리드는 16코어 CPU에서 약 12분 걸립니다.

## 보고서 컴파일
Overleaf → New Project → Templates → **CVPR 2025 Submission Template**을 엽니다. 그다음 `progress_report_overleaf.zip`의 `main.tex`, `main.bib`, `figures/`로 교체합니다. 한글 이름 때문에 `kotex`를 씁니다. 2쪽 제한은 아직 확인하지 못했습니다.

## 다음 단계 (12/10까지)
- **E1** GRAPE 대치+분류 (9주차 코드 재사용): 레이블 없는 피험자를 쓴 경우와 안 쓴 경우를 비교
- **E2** 범위를 지키는 대치 (MICE-clip, MissForest)
- **E3** 움직임 교란 통제 (FD 제거 / 회귀 제거)
- **E4** 임계값·보정, 앙상블
- 위 비교 모델마다 테스트 1회
