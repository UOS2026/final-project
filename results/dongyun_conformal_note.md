# 등각 예측(conformal prediction)과 거부 옵션: leak-free test 후보 (validation only)

작성 2026-12-05, branch `dongyun` (김동윤). **모든 수치는 validation이고, seed 0–4 평균 ± sd입니다.** test 행은 예측하지도 읽지도 않았습니다.
- 코드: `scripts/dongyun_sth_cache.py` (예측 캐시) → `scripts/dongyun_conformal.py` (이 노트)
- 결과: `results/dongyun/conformal_*.csv`, `selective_*_leakfree.csv`, `repro_check.csv`
- 그림: `figures/dongyun/fig_dy_conformal.{png,pdf}`
- 이전 stage 14 노트(`stage14_selective_note.md`)는 원래 입력의 grand ensemble 기준이었습니다. 11-28 팀 결정으로 leak-free가 주 설정이 되었으므로, 이 노트가 그것을 대체합니다.

## 0. 무엇을 했나

- **모델은 새로 만들지 않았습니다.** 팀 test 후보 (a) S+T, (b) RF, (c) S+T+H를 `scripts/nb_builders/sth_lib.py` 그대로 학습했습니다.
- 점수는 myeonghee v2 노트북(`generalization_study_sth`)과 같은 **개인 단위 보정 확률**입니다. 멤버 점수를 학습 행 5-fold OOF 분포에 대한 순위로 바꿔 평균하고, 학습 행 OOF로 Platt 보정합니다.
- **재현 확인:** validation AUROC (c) .683 ± .034 (팀 방식 .685), (a) .678, (b) .659, leak-free baseline .564. 정확도 (c) .627. v2 노트와 소수 셋째 자리까지 같습니다.

## 1. 등각 예측

- **방법:** split conformal (Vovk et al. 2005, *Algorithmic Learning in a Random World*; Angelopoulos & Bates 2023, *Foundations and Trends in ML*). 클래스별 버전은 Mondrian conformal (Vovk et al. 2005)입니다. 비순응 점수는 1 − P(정답 클래스)입니다.
  - 보정 집합은 **학습 행 222명의 OOF 확률**입니다. validation·test 행은 기준값을 정하는 데 쓰지 않습니다.
  - 그룹마다 n명의 보정 점수 중 ⌈(n+1)(1−α)⌉번째 값을 기준값으로 씁니다.
  - 피험자의 예측 집합은 1 − P(c) ≤ 기준값인 클래스 c를 모두 담습니다.
    - {ASD} 또는 {TC}: 판정
    - {ASD, TC}: 판정 보류(정밀 평가로 의뢰)
- **세 가지 방식:**
  - marginal: 기준값 1개
  - class (Mondrian): 클래스별 기준값. ASD와 TC 각각에 보장
  - class × sex: 클래스 × 성별 기준값

### (c) S+T+H 결과

| α (목표 커버리지) | 방식 | 커버리지 | ASD | TC | 여성 ASD | 판정 비율 | 판정한 사람의 정확도 |
|---|---|---|---|---|---|---|---|
| .05 (.95) | class | .968 | .979 | .959 | .967 | .153 | **.810** |
| .10 (.90) | marginal | .927 | .925 | .930 | .876 | .296 | .758 |
| .10 (.90) | class | .930 | .945 | .915 | .925 | .285 | **.755** |
| .10 (.90) | class × sex | .937 | .950 | .924 | .983 | .251 | .751 |
| .20 (.80) | marginal | .841 | .825 | .856 | **.736** | .538 | .706 |
| .20 (.80) | class | .841 | .870 | .810 | .827 | .548 | **.711** |
| .20 (.80) | class × sex | .844 | .869 | .820 | .845 | .540 | .712 |

- **보장은 지켜지고, 약간 보수적입니다.** 모든 α에서 실제 커버리지가 목표 이상입니다(.90 → .93, .80 → .84).
  - 보정에 쓴 OOF 확률은 학습 행의 4/5로 학습한 모델에서 나와, 전체 학습 모델보다 덜 확신합니다. 그래서 기준값이 조금 넉넉해집니다.
- **판정과 정확도의 교환:** α = .20이면 절반 남짓(55%)을 판정하고 정확도 .711, α = .05이면 15%만 판정하고 정확도 .810입니다. 전원 판정 정확도는 .627입니다.
- **판정은 ASD 쪽이 더 정확합니다.** α = .10 class 기준, 판정한 ASD 중 맞힌 비율(민감도)은 .831, 판정한 TC 중 맞힌 비율(특이도)은 .648입니다.
- **marginal 방식은 여성 ASD를 덜 보장합니다.** α = .20에서 여성 ASD 커버리지가 .736으로 목표 .80에 못 미칩니다.
  - class 방식(.827)과 class × sex 방식(.845)은 목표를 지킵니다.
  - 여성은 seed당 validation 행이 30명 안팎이라 sd가 큽니다. 방향으로 읽어야 합니다.
- (a)와 (b)도 커버리지를 지키지만 판정 비율과 정확도가 낮습니다. α = .10 class 기준 판정한 사람의 정확도는 (a) .724, (b) .709입니다.

## 2. 거부 옵션 다시 계산 (leak-free)

확신도 |P − .5|가 큰 순서로 일부만 판정할 때의 정확도입니다.

| 판정 비율 | baseline (leak-free) | RF (b) | S+T (a) | **S+T+H (c)** |
|---|---|---|---|---|
| 100% | .570 | .586 | .625 | .627 |
| 70% | .564 | .638 | .671 | .677 |
| 50% | .555 | .663 | .710 | **.714** |
| 30% | .564 | .690 | .731 | .749 |

- 커버리지 50%에서 (c)는 baseline보다 +.159입니다(5/5 seed, paired p = .012).
- leak-free baseline은 판정 비율을 줄여도 정확도가 오르지 않습니다. 이 모델의 확신도에는 정보가 없습니다.
- **학습 행 OOF로 기준값을 고정한 규칙**(목표 50%): 실제 판정 비율 .464, 정확도 .721 ± .053.

## 3. test 전에 고정할 규칙 (제안)

test는 후보 하나에 한 번만 돌립니다. 아래 분석은 **(c)의 test 예측 하나로 계산되므로 test를 추가로 쓰지 않습니다.**
- 모델: (c) S+T+H, v2의 개인 단위 보정 확률
- 등각 예측: **class 방식, α = .10을 주 결과로**, α = .20을 보조 결과로 씁니다.
  - 기준값은 seed마다 그 seed의 학습 행 OOF로만 정합니다(`conformal_per_seed.csv`의 `q_*` 열).
- 보고할 값: 전체·ASD·TC·성별 커버리지, 판정 비율, 판정한 사람의 정확도·민감도·특이도, 그리고 거부 옵션 곡선.
- 해석 문장 예시: "(c)는 test의 X%를 판정하고 그 정확도는 Y이며, 나머지는 정밀 평가로 보낸다. 참 진단이 예측 집합에 들어갈 확률은 ASD와 TC 각각 90% 이상으로 보장된다."

## 4. 주의점

- 등각 보장은 학습 행과 새 피험자가 교환 가능(exchangeable)하다는 가정 아래의 **평균적** 보장입니다. 사이트가 바뀌면 깨질 수 있습니다.
- OOF 모델과 최종 모델의 차이 때문에 보장이 약간 보수적입니다. 이 때문에 판정 비율이 조금 낮게 나옵니다.
- 여성 하위군은 표본이 작습니다.

## 재현

```bash
.venv/bin/python -I scripts/dongyun_sth_cache.py data_option3/abide.csv results/dongyun 4 3   # UBAI 4코어 약 20분
.venv/bin/python -I scripts/dongyun_conformal.py data_option3/abide.csv results/dongyun/sth_cache.pkl results/dongyun figures/dongyun
```
