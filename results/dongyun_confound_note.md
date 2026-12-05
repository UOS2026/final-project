# 교란변수 분리 평가와 중요도 분석 (E4): (c) S+T+H는 머리 움직임과 IQ에 얼마나 기대나 (validation only)

작성 2026-12-05, branch `dongyun` (김동윤). **모든 수치는 validation이고, seed 0–4 평균 ± sd입니다.** test 행은 예측하지도 읽지도 않았습니다.
- 코드: `scripts/dongyun_sth_cache.py` (예측 캐시) → `scripts/dongyun_confound.py` (이 노트)
- 결과: `results/dongyun/confound_isolation_*.csv`, `nofd_per_seed.csv`, `permutation_importance_*.csv`, `confound_stdout.txt`
- 그림: `figures/dongyun/fig_dy_confound.{png,pdf}`

## 0. 왜 하나

- 진행보고서에서 MRI 품질 지표만으로 AUROC .564가 나왔습니다. validation에서 **mean FD 값 하나만으로도 AUROC .620**입니다. FD는 진단 그 자체가 아니라 "ASD 참가자가 스캐너에서 더 움직인다"는 교란변수입니다.
- IQ도 비슷합니다. ABIDE는 사이트마다 모집 기준이 달라서, ASD와 TC의 IQ 차이 일부는 모집 방식에서 올 수 있습니다.
- 질문: **(c)의 AUROC .683 중 얼마가 이 두 변수의 분포 차이에서 오는가?**

## 1. 교란변수 분리 평가 (confound-isolated evaluation)

- **방법:** Chyzhyk et al. 2022 (*GigaScience*, "How to remove or control confounds in predictive models, with applications to brain biomarkers")의 confound-isolating 부표본 방식입니다.
  - 모델은 그대로 둡니다. **평가할 validation 행만 바꿉니다.**
  - 교란변수의 구간(bin)마다 ASD와 TC를 같은 수만큼 뽑습니다(적은 쪽 수). 그러면 부표본 안에서는 교란변수 분포가 두 그룹에서 같아집니다. 따라서 교란변수만으로는 레이블을 맞힐 수 없습니다.
  - 구간: mean FD 5분위, FIQ 5분위, FD × FIQ 3 × 3분위, 사이트. 결측은 따로 한 구간입니다.
  - 구간은 각 seed의 validation 행에서 정합니다. seed마다 500번 뽑아 평균합니다.
  - **대조군 "random":** 매칭 없이 같은 수만 뽑습니다. 표본이 줄어드는 효과만 봅니다.
- **매칭이 됐는지 확인:** 교란변수 자체의 AUROC를 봅니다.
  - FD 단독 AUROC: 전체 .620 → FD 매칭 .503, FD × FIQ 매칭 .515
  - FIQ 단독 AUROC: 전체 .599 → FIQ 매칭 .501, FD × FIQ 매칭 .503

| 평가 행 | n (seed 평균) | baseline (leak-free) | RF (b) | S+T (a) | **S+T+H (c)** | (c) − 전체 | (c) FD 제거 |
|---|---|---|---|---|---|---|---|
| 전체 validation | 222 | .564 | .659 | .678 | **.683 ± .034** | — | .673 |
| random 부표본 | 172 | .563 | .659 | .678 | .683 | +.000 | .673 |
| FD 매칭 | 172 | .535 | .617 | .624 | .628 ± .059 | **−.055** (p = .04) | **.654** |
| FIQ 매칭 | 174 | .539 | .585 | .605 | .612 ± .036 | **−.071** (p < .01) | .597 |
| FD × FIQ 매칭 | 158 | .519 | .566 | .579 | .582 ± .050 | **−.101** (p < .01) | .599 |
| 사이트 매칭 | 165 | .559 | .656 | .677 | .680 | −.002 (p = .40) | .663 |

p는 seed 5개의 paired t입니다. (a)·(b)·(c)는 개인 단위 보정 확률, "(c) FD 제거"는 팀 방식 점수(validation 안 순위 평균)입니다. (c)를 팀 방식으로 계산하면 전체 .685, FD 매칭 .630, FIQ 매칭 .614, FD × FIQ 매칭 .585, 사이트 매칭 .683입니다.

- **표본 크기는 원인이 아닙니다.** random 부표본은 전체와 같습니다(.683).
- **FD 분포 차이를 없애면 (c)는 .055 떨어집니다.** FIQ는 .071, 둘 다 없애면 .101 떨어집니다.
- **그래도 .582로 우연(.5)보다 높습니다.** FD와 FIQ로 설명되지 않는 신호가 남아 있습니다. 순서 (c) > (a) > (b) > baseline도 모든 설계에서 유지됩니다.
  - **(갱신)** 이 매칭은 FIQ 구간만 맞추고 VIQ·PIQ와 구간 안의 차이는 남깁니다. 반사실 분석(`dongyun_mediation_note.md`)에서 같은 사이트·나이·성별 안의 FIQ·VIQ·PIQ 분포를 TC와 같게 만들면 (c)는 .513으로 떨어집니다. 남은 .582도 대부분 IQ에서 오는 것으로 보입니다.
- **사이트는 문제가 아닙니다.** 사이트 매칭에서 거의 변하지 않습니다(−.002). leak-free 처리가 사이트 지름길을 잘 막았다는 뜻입니다.
- **해석 주의:** IQ 차이의 일부는 ASD의 실제 특성입니다. 그래서 FIQ 매칭에서 떨어진 .071이 전부 "가짜 신호"는 아닙니다. 이 수치는 "IQ 분포 차이 없이도 남는 성능"의 하한으로 읽어야 합니다.

## 2. FD 없이 다시 학습한 (c)

- (c)의 네 멤버를 FD 열 3개(`func_mean_fd`, `func_num_fd`, `func_perc_fd`)만 빼고 같은 설정으로 다시 학습했습니다. 점수는 팀 방식(validation 안 순위 평균)입니다.
- **전체 성능은 거의 그대로입니다:** .685 → .673. 차이 −.012, 5 seed 중 2개에서 더 높고, p = .40입니다.
  - 멤버별: glm .670 → .656, pat .676 → .652, rf .659 → .644, H .678 → .673
- **FD 매칭 평가에서는 FD 없는 모델이 더 좋습니다:** .654 vs (c) .630 (둘 다 팀 방식 점수). FD 매칭으로 떨어지는 폭도 −.019(p = .06)로 (c)의 −.055보다 작습니다.
- **점수가 FD를 따라가는 정도:** 같은 진단 그룹 안에서 점수와 FD의 Spearman 상관입니다.
  - (c): TC .495, ASD .439
  - FD 제거: TC .137, ASD .131
  - 같은 진단이면 많이 움직인 사람을 더 ASD 쪽으로 점수 매기는 경향이 크게 줄었습니다.
- IQ 상관은 오히려 조금 커집니다(FIQ, ASD 안: −.573 → −.600). FD 대신 IQ에 더 기댑니다. FIQ와 FD × FIQ 매칭 결과(.597, .599)는 (c)와 비슷합니다.

## 3. 묶음 순열 중요도 (grouped permutation importance)

- **방법:** 학습은 그대로 두고, validation 행에서 한 열 묶음을 함께 섞은 뒤 (c)의 AUROC가 얼마나 떨어지는지 봅니다. 묶음마다 3번 섞어 평균합니다.
  - 상관 높은 열(예: VIQ·PIQ·FIQ)은 하나만 섞으면 다른 열이 대신하므로 묶음 단위로 섞습니다.
  - 원래 계획은 SHAP이었습니다. 그러나 (c)는 GLM·패턴 모델·RF·사이트 계층 모델 4개의 **순위 평균**이라 SHAP을 하나로 합칠 방법이 마땅하지 않습니다. 모델과 무관하게 계산되는 순열 중요도로 바꿨습니다.

| 열 묶음 | AUROC 감소 (평균 ± sd) | seed별 범위 |
|---|---|---|
| IQ (FIQ·VIQ·PIQ·WISC_IV_*) | **.133 ± .034** | .083 – .163 |
| 머리 움직임 (FD 3개) | **.052 ± .039** | .014 – .116 |
| 기타 MRI QC (anat_*·func_*·qc_*) | .004 ± .009 | |
| 인구통계 (나이·성별·손잡이·BMI·눈 상태) | .001 ± .005 | |
| 사이트 | .001 ± .009 | |

- **(c)는 사실상 IQ와 FD 두 묶음으로 작동합니다.** 나머지 묶음은 0에 가깝습니다.
- FD 중요도는 seed마다 크게 다릅니다(.014 – .116). 어떤 학습 분할에서는 FD에 많이 기댑니다.
- 멤버별로 보면 RF만 기타 MRI QC를 조금 씁니다(.016). 나머지 멤버는 FD 중요도가 .054 – .059입니다.

## 4. test에 쓸 제안

- test 후보 (c)는 그대로 둡니다. 아래 값은 **(c)의 test 예측 하나로 계산되므로 test를 추가로 쓰지 않습니다.**
  - test에서도 FD 매칭, FIQ 매칭, FD × FIQ 매칭 AUROC를 보조 결과로 보고합니다. 구간은 test 행에서 같은 방식으로 정합니다.
- **"(c) FD 제거"를 test 후보로 추가할지는 팀 결정이 필요합니다.**
  - 찬성: FD는 진단과 무관한 측정 잡음이라는 사전 근거가 있습니다. 전체 성능 손실이 작고(−.012, 유의하지 않음), 움직임 분포가 같을 때는 더 좋습니다.
  - 반대: validation 전체 AUROC로는 (c)보다 낮습니다. 후보를 늘리면 test 비교가 하나 늘어납니다.

## 5. 주의점

- validation은 seed당 222명입니다. 매칭 부표본은 158–174명이라 sd가 큽니다(.04–.06).
- 매칭은 평가에만 적용했습니다. 학습 때 교란변수를 통제한 것은 2절의 FD 제거뿐입니다.
- 순열 중요도는 "모델이 이 열 묶음을 얼마나 쓰는가"입니다. 그 열이 진단과 인과적으로 관련 있다는 뜻은 아닙니다.
- 이름 충돌: soyeon 브랜치의 `RESULTS_SUMMARY`에서 "stage 14"는 다른 세션의 특성 선택 실험입니다. dongyun의 `stage14_selective_note.md`와는 다른 내용입니다.

## 재현

```bash
.venv/bin/python -I scripts/dongyun_sth_cache.py data_option3/abide.csv results/dongyun 4 3   # UBAI 4코어 약 20분 (캐시가 있으면 건너뜀)
.venv/bin/python -I scripts/dongyun_confound.py data_option3/abide.csv results/dongyun/sth_cache.pkl results/dongyun figures/dongyun 500   # 약 3분
```
