# 테스트 실행 계획 (사전 등록)

작성 2026-12-08. **이 파일은 테스트 행을 한 번도 채점하지 않은 상태에서 쓰고 푸시한다.** 푸시한 뒤에 실행한다. 실행 뒤에는 이 파일의 모델 목록과 설정을 바꾸지 않는다.

계획 작성과 실행은 Claude가 했다(요청: "필요한거 다 test 돌려").

## 1. 규칙

- 데이터는 ABIDE I뿐이다. 분할은 `random_split(1112, seed)`, seed 0–4다. 학습 222 / val 222 / 테스트 668행이다.
- 모든 모델은 학습 행으로만 학습한다(inductive). 대체, 누수 제거 규칙, 보정, 문턱값도 학습 행에서만 정한다.
- val 행은 지금까지와 같은 용도로만 쓴다. 기준선 MLP와 격자의 부스팅·신경망은 val 행으로 조기 종료한다(수업 노트북과 같다).
- **모델마다 테스트는 한 번만 채점한다.** 테스트 수치를 본 뒤에는 설정을 바꾸지 않고 다시 돌리지 않는다. 테스트로 모델을 고르지 않는다.
- 실행이 테스트 수치를 내기 전에 오류로 죽으면 오류를 고쳐 다시 돌린다. 그 사실은 로그와 노트에 적는다.
- **val 재현 관문.** 테스트 라벨을 읽기 전에 같은 실행에서 val AUROC를 먼저 계산한다. seed 5개 평균이 아래 표의 저장소 값과 .005 넘게 다르면 그 모델은 테스트를 채점하지 않고 "재현 실패"로 보고한다.
- 지표는 AUROC가 주 지표다. 정확도는 출력이 P(ASD)이거나 학습 행에서 맞춘 절편이 있는 로짓일 때만 문턱 0.5(로짓 0)로 계산한다. 절편 없는 점수(PCF, PC-GLM, 전형성 거리)는 정확도를 내지 않는다.
- 요약: seed 평균 ± 표준편차, 누수 제거 기준선과의 짝지은 차이(평균, 기준선보다 높은 seed 수, 짝지은 t 검정 p).

## 2. 모델 목록

val 값은 저장소에 기록된 seed 0–4 평균이다. 괄호 안은 seed별 값이다.

### 누수 제거 입력 (주 설정)

| # | 모델 | 고정 설정과 코드 | val AUROC (저장소) |
|---|---|---|---|
| L1 | 수업 기준선 | 노트북 전처리 → 누수 제거 → 0 채움 → MLP(64), val 정확도로 조기 종료. `reproduce_sth.py`의 `baseline_job` | .564 (.619 / .548 / .570 / .532 / .551) |
| L2 | (b) 최종 RF 방식 | F3 + MissForest + IQ 편차 특징, RF 1000그루(leaf 5, sqrt, max_samples .5, entropy). `sth_lib.sth_rf` | .659 (.642 / .630 / .651 / .700 / .672) |
| L3 | (a) S+T | 멤버 glm, pat, rf. 가중치 1/3 고정. `sth_lib.sth_members` | 대상자별 .678, 팀 방식 .680 (.638 / .697 / .655 / .727 / .683) |
| L4 | (c) S+T+H, 팀 후보 | 멤버 glm, pat, rf, H. 가중치 1/4 고정. H의 λ는 학습 행 5-fold OOF로 고른다 | 대상자별 .683 (.643 / .709 / .654 / .721 / .688), 팀 방식 .685 (.644 / .707 / .658 / .726 / .691) |
| L5 | 2차식 GLM (계수 7개) | VIQ, FIQ, PIQ, 평균 FD + VIQ², FIQ², VIQ·FIQ, 중앙값 대체. `nm_harness.ref_glm` | .675 (.621 / .730 / .644 / .728 / .651) |
| L6 | PCF (분수 하강) | `run_nm_ablation.forest(D, 'cmh', 'frac', 'conditional')` | .657 (.617 / .636 / .669 / .711 / .650) |
| L7 | PC-GLM (엄격한 쌍) | `run_nm_pcglm.pc_glm(D)` | .673 (.626 / .707 / .656 / .738 / .636) |
| L8 | 보통 숲 | `run_cc_check`의 'plain forest' (차이 열 + IQ 편차, 500그루) | .644 (.629 / .626 / .622 / .694 / .650) |
| L9 | 우연 보정 사이트 벌점 숲 μ=4 | `run_cc_check`의 'corrected 4' | .669 (.652 / .675 / .641 / .721 / .655) |
| L10 | 전형성 거리, IQ 3개, 레이블 없음 | `run_typical_dist.py`의 IQ3, 대조군 상관 사용 | .636 (.616 / .641 / .582 / .713 / .627) |
| L11a | MLP (scikit-learn) | 누수 제거 격자에서 val로 고른 설정: F1 + MissForest, hidden 128, alpha 0.1 | .606 (.664 / .587 / .609 / .563 / .605) |
| L11b | FT-Transformer (pytabkit) | val로 고른 설정: F1 + MissForest, 기본값 | .648 (.618 / .657 / .694 / .654 / .618) |
| L11c | TabPFN v2 | val로 고른 설정: F3 + MissForest, n_estimators 32 | .643 (.666 / .611 / .627 / .669 / .643) |
| L11d | GRAPE (g3) | val로 고른 설정: G2, dim 128, layers 1, aux 1.0, keep 0.5, 에폭은 학습 행 CV | .627 (.660 / .603 / .590 / .652 / .629) |
| L13 | stage-3 전체 평균 앙상블 | stage 3 / 3b / 3c 파일에서 seed 5개가 모두 있는 설정 2,109개의 P(ASD) 평균. 선택 없음 | .640 (.635 / .622 / .656 / .645 / .643) |

### 원래(노트북) 입력: 누수 전후 표에 쓴다

| # | 모델 | 고정 설정과 코드 | val AUROC (저장소) |
|---|---|---|---|
| O12 | 최종 RF | 저장된 모델 `models/final_rf/seed{0..4}.joblib`을 그대로 불러 예측한다. `save_final_rf.predict_bundle` | .680 (.661 / .656 / .670 / .717 / .699) |
| O13 | stage-3 전체 평균 앙상블 | L13과 같은 2,109개 설정, 원래 입력 | .685 (.687 / .671 / .705 / .684 / .677) |
| – | 수업 기준선 | **다시 돌리지 않는다.** 11-24에 한 번 돌린 값(acc .585 ± .027, AUROC .632 ± .035)을 인용한다 | .638 |

### (c)에 붙이는 부가 판독 (모델을 새로 학습하지 않는다)

L4의 대상자별 보정 확률에, `origin/dongyun` 노트가 미리 정한 규칙 두 개를 테스트 행에 한 번 적용한다. 문턱값은 학습 행 OOF 확률에서만 나온다.

| 판독 | 규칙 | val (dongyun 노트) |
|---|---|---|
| 컨포멀 예측 | 클래스별 split conformal, α = .10. `dongyun_conformal.thresholds(..., 'class')` | 포함률 .930 (ASD .945, TC .915), 한 라벨로 정해진 비율 28.5 %, 그 안의 정확도 .755 |
| 3단계 분류 | 10 % / 10 %. `dongyun_triage.cuts(p_oof, y, .10, .10)` | 유병률 3.2 %에서 1,000명당 배제 147명(ASD 1.8명), 의뢰 762명, 고위험 91명 |

## 3. 판독 방식 메모

- L2–L4의 주 판독은 대상자별 보정 확률이다. 멤버 점수를 학습 행 OOF 점수의 경험 분포에 대어 순위로 바꾸고, 평균하고, OOF에서 Platt 보정한다(`dongyun_common.ensemble_prob`, `reproduce_sth.per_subject_prob`). 다른 평가 행의 점수를 쓰지 않는다. AUROC와 정확도를 낸다.
- L3, L4에는 팀 방식 판독(평가 행 안에서 멤버별 순위를 평균)의 AUROC도 함께 적는다. 같은 멤버 예측의 두 번째 판독이고, 따로 학습하지 않는다. 테스트에서는 테스트 668행 안에서 순위를 매긴다.
- L11a–d는 "val로 설정을 고르고 테스트는 한 번"이다. 노트는 이 val 값을 낙관적이라고 적었다.
- L13 / O13: 노트는 "2,001개 설정"이라고 부르지만, 저장된 파일에서 중복을 빼고 세면 2,109개다. 이 2,109개의 val 평균이 노트의 값(.685 / .641)과 같다. 테스트에는 이 2,109개를 쓴다.
- L5–L9의 입력 캐시(`results/new_models/cache/seed*.pkl`)에는 ABIDE II 행이 뒤에 붙어 있다. 모델은 ABIDE I 학습 행만 쓴다. ABIDE II 행은 채점하지 않는다.

## 4. 실행 환경과 명령

- 이 PC (`final/.venv`, scikit-learn 1.9.1): L1–L10, O12, 부가 판독.

```powershell
.venv\Scripts\python -I scripts\run_final_test.py data_option3\abide.csv results\final_test
```

- UBAI (`~/ailab_final/venv`): L11a–d, L13, O13. 이 PC에는 CatBoost, PyTorch, TabPFN, pytabkit이 없다. UBAI에서는 예측값(val, 테스트 행의 확률)만 저장한다. 테스트 라벨로 하는 채점은 이 PC에서 val 관문을 통과한 뒤에 한다.

```bash
sbatch ubai/final_test_cpu.sbatch   # 격자 2,109개 × 입력 2종 (CPU), FT-Transformer
sbatch ubai/final_test_gpu.sbatch   # TabPFN v2, GRAPE
```

```powershell
.venv\Scripts\python -I scripts\score_final_test_grid.py data_option3\abide.csv results\final_test
```

## 5. 뺄 수 있는 경우

- val 재현 관문을 통과하지 못한 모델.
- UBAI 작업이 돌지 않거나 끝나지 않은 모델(L11a–d, L13, O13).
- GRAPE는 GPU 연산이 완전히 결정적이지 않을 수 있다. val이 .005 넘게 다르면 규칙대로 뺀다.

뺀 모델과 이유는 `results/final_test_note.md`에 적는다.

## 6. 결과 파일

- `results/final_test/final_test_results.csv`: model, input setting, seed, val_auc, test_auc, val_acc, test_acc
- `results/final_test/final_test_summary.csv`: 평균 ± 표준편차, 기준선과의 짝지은 차이
- `results/final_test/*_stdout.txt`: 실행 로그
- `results/final_test_note.md`: 노트

## 7. 추가 항목: 누수 사다리 (2026-12-08 추가)

**이 절은 1부(L1–L10, O12)의 테스트 수치가 나온 뒤에 추가했다(1부 커밋 e07be6e).** 위 1–6절의 목록과 설정은 바꾸지 않았다. 이 절을 쓰고 푸시하는 시점에 사다리의 테스트 행은 한 번도 예측하거나 채점하지 않았다. 푸시한 뒤에 실행한다.

- 이유: 사용자 요청(2026-12-08, "val1찍은 내용은 앞에 보고서 서두에 넣고 이거 테스트 결과도 appendix에 넣어줘"). 보고서 부록에 넣는다.
- **최종 모델 후보가 아니다.** 누수를 일부러 쓰면 점수가 어디까지 오르는지 보이는 상한이다. T1 이상의 단계는 진단을 받지 않은 새 사람에게는 같은 형태로 없는 정보를 쓴다. 이 수치는 모델 비교나 모델 선택에 쓰지 않는다.

### 규칙

- 1절과 같다. ABIDE I, seed 0–4, 학습 행으로만 학습, 단위마다 테스트는 한 번이다.
- 설정은 `scripts/run_leak_max.py`와 `results/leak_max_note.md` 그대로다. 튜닝하지 않는다. 단계 구성, 모델 설정, 난수 seed를 바꾸지 않는다.
- 누수 정보(공정 누수 인코딩, SUB_ID가 가까운 학습 행의 라벨)는 각 seed의 학습 행 라벨로만 만든다. 테스트 행에는 val 행과 같은 방식으로, 학습 행 전체에서 만든 값을 넣는다. val 행의 라벨은 테스트 행의 특징에 쓰지 않는다.
- 예측 단계에는 학습 행 밖의 라벨을 가린 배열을 넘긴다.
- **val 재현 관문.** 단위마다 seed 5개 평균 val AUROC가 `results/leak_max/leak_max_val.csv`의 값과 .005 넘게 다르면 그 단위는 테스트를 채점하지 않고 "재현 실패"로 보고한다.
- 정확도는 P(ASD)에 문턱 0.5다. 단일 신호는 정확도를 내지 않는다.

### 채점할 단위

단계마다 val에서 가장 좋았던 모델(노트 §2의 표)과 다섯 모델 평균(`mean5`)이다. 단일 신호 5개도 함께 채점한다. val 값은 `leak_max_summary.csv`의 seed 0–4 평균이고 괄호 안은 seed별 값이다.

| 단계 | 모델 | val AUROC (저장소) |
|---|---|---|
| T0 노트북 입력 | rf | .658 (.635 / .626 / .689 / .673 / .667) |
| T0 | mean5 | .645 (.641 / .615 / .650 / .687 / .630) |
| T1 + 공정 누수 인코딩 | rf | .657 (.642 / .693 / .654 / .642 / .655) |
| T1 | mean5 | .648 (.666 / .687 / .643 / .640 / .605) |
| T2 + SUB_ID, 행 번호, SUB_ID 이웃 라벨 | xgb | .965 (.992 / .974 / .930 / .957 / .970) |
| T2 | mean5 | .963 (.994 / .965 / .923 / .965 / .970) |
| T3a + 진단 도구·약물 | mean5 (가장 좋은 모델과 같다) | .996 (.999 / .990 / .995 / .996 / .999) |
| T3b + DSM_IV_TR | hgb | 1.000 (1.000 / 1.000 / .999 / 1.000 / 1.000) |
| T3b | mean5 | 1.000 (1.000 / 1.000 / .998 / 1.000 / 1.000) |
| 신호 | 공정 누수 점수 (`leak_nb`) | .584 (.652 / .576 / .569 / .587 / .535) |
| 신호 | SUB_ID 바로 아래·위 학습 행의 라벨 평균 (`SUB_ID_nearest`) | .943 (.985 / .938 / .898 / .934 / .959) |
| 신호 | SUB_ID가 가까운 학습 행 3개의 라벨 평균 (`nb_k3`) | .938 (.976 / .929 / .872 / .959 / .954) |
| 신호 | ADOS 측정 여부 (`has_ADOS`) | .828 (.815 / .805 / .837 / .856 / .825) |
| 신호 | DSM_IV_TR > 0 | .945 (.968 / .945 / .942 / .923 / .944) |

- T0의 `mean5`는 모델 4개의 평균이다(T0에는 누수 열이 없어서 가중치 XGBoost가 없다).
- 채점하지 않는 것: 가중치 XGBoost(`xgb_w5`), stack, 위 표에 없는 단일 모델. 이들은 지금처럼 val 수치만 둔다.

### 실행

```powershell
.venv\Scripts\python -I scripts\run_leak_ladder_test.py data_option3\abide.csv results\final_test --val-only
.venv\Scripts\python -I scripts\run_leak_ladder_test.py data_option3\abide.csv results\final_test
```

첫 줄은 예측을 만들고 val만 채점한다. 둘째 줄이 관문을 통과한 단위의 테스트를 한 번 채점한다.

### 결과 파일

- `results/final_test/leak_ladder_test.csv`: stage, model, seed, val_auc, test_auc, val_acc, test_acc
- `results/final_test/leak_ladder_test_summary.csv`: 평균 ± 표준편차
- `results/final_test/leak_ladder_gate.csv`: val 재현 관문 기록
- `results/final_test/leak_ladder_*stdout.txt`: 실행 로그
- `results/final_test_note.md`에 절을 추가한다.

## 8. 추가 항목: ABIDE II 외부 테스트 (2026-12-08 추가)

**이 절은 1부, 2부, 누수 사다리의 수치가 나온 뒤에 추가했다(커밋 c30911d 이후).** 위 1–7절의 목록과 설정은 바꾸지 않았다. 이 절을 쓰고 푸시한 뒤에 실행한다.

- 이유: 사용자 요청(2026-12-08, "그리고 appendix에 abdie2로 test돌려서 해봐 일반화되는지"). 보고서 부록에 넣는다.
- 질문: ABIDE I 학습 행 222개로 학습한 모델이 ABIDE II(다른 피험자, 다른 기관 19곳)에서도 통하는가.
- ABIDE II는 평가에만 쓴다. 학습, 모델 선택, 튜닝, 보정, 문턱값 어디에도 쓰지 않는다. 최종 모델과 팀 후보는 바꾸지 않는다.

### 이미 본 수치 (숨기지 않고 적는다)

아래 모델은 앞선 작업에서 ABIDE II 전이 AUROC를 이미 계산했다(`results/new_models_note.md`, `results/abide2_check_note.md`). 이들에게 이번 실행은 재현이다. 나머지 모델은 ABIDE II를 처음 채점한다.

| 모델 | 저장소의 ABIDE II 전이 AUROC (주 표, seed 0–4 평균) |
|---|---|
| 2차식 GLM (L5) | .631 (.657 / .623 / .632 / .639 / .602) |
| PCF 분수 하강 (L6) | .649 (.659 / .642 / .632 / .641 / .671) |
| PC-GLM 엄격한 쌍 (L7) | .626 (.654 / .612 / .619 / .615 / .631) |
| 보통 숲 (L8) | .643 (.662 / .646 / .636 / .645 / .626). 칸 비움 표 .643 |
| RF (scikit-learn), `nm_harness.ref_rf` | .640 (.656 / .651 / .636 / .641 / .615). 테스트 계획에는 없던 기준 모델이다. 재현 확인용으로만 넣는다 |

### 대상

누수 제거 입력의 모델이다. seed 0–4마다 ABIDE I 학습 행 222개로 한 번 학습하고, 같은 학습 결과로 ABIDE I val·테스트 행과 ABIDE II 행을 함께 예측한다. 설정은 2절과 같다. 다시 튜닝하지 않는다.

| # | 모델 | 판독 | 정확도 |
|---|---|---|---|
| L1 | 수업 기준선 (0 채움 + MLP) | P(ASD) | 문턱 0.5 |
| L2 | (b) 최종 RF 방식 | 대상자별 보정 확률 | 문턱 0.5 |
| L3 | (a) S+T | 대상자별 보정 확률, 팀 방식 순위 평균 | 대상자별만 |
| L4 | (c) S+T+H | 대상자별 보정 확률, 팀 방식 순위 평균 | 대상자별만 |
| – | 멤버 단독: S(glm), T(pat), H | 멤버의 원래 점수 | 없음 |
| L5 | 2차식 GLM | 로짓 | 로짓 0 |
| L6 | PCF | 점수 | 없음 |
| L7 | PC-GLM | 점수 | 없음 |
| L8 | 보통 숲 | 로짓 | 로짓 0 |
| L9 | 우연 보정 사이트 벌점 숲 μ=4 | 로짓 | 로짓 0 |
| L10 | 전형성 거리 (IQ 3개, 레이블 없음) | 점수 | 없음 |
| – | RF (scikit-learn) 기준 모델 | P(ASD) | 없음 |

- 문턱값과 보정은 ABIDE I 학습 행(OOF 포함)에서만 나온다. ABIDE I에서 쓴 것 그대로다.
- 팀 방식 순위 평균은 ABIDE II 1,114명 안에서 순위를 매긴다.
- 멤버 단독(S, T, H)은 ABIDE I 테스트 계획에 없었다. ABIDE I 테스트는 채점하지 않고 val 값만 나란히 적는다.
- 하지 않는 것: L11a–d(val로 고른 격자 모델)와 L13(2,109개 앙상블)은 UBAI 격자 코드에 ABIDE II용 전처리가 없어서 뺀다. O12, O13은 원래 입력(검사 종류 열 포함) 모델인데 ABIDE II 표에는 검사 종류가 비어 있어서 뺀다. 누수 사다리는 뺀다.

### ABIDE II 입력

- 주 설정: `data_abide2/prepared/abide2_inputs.csv` (1,114명, 라벨을 쓰지 않는 처리만 한 표).
- 민감도: `abide2_inputs_cellblank.csv` (IP_1의 FIQ·VIQ, GU_1의 PIQ를 더 비운 표). **이 칸 비움은 ABIDE II 라벨을 본 뒤에 정한 것이다**(`results/abide2_leakage_note.md`).
- 재방문 컬렉션의 38명(UCLA_Long, UPSM_Long)은 쓰지 않는다. 준비된 표에 없는지 SUB_ID로 확인한다.
- ABIDE II에 없는 열(27개)은 결측으로 둔다. 대체는 ABIDE I 학습 행에서 맞춘 대체기로 한다.
- min-max 범위, 더미 열, 결측 표시 열은 ABIDE I 표에서 구한 것을 ABIDE II에 적용한다. ABIDE I 행의 값은 원래 실행과 같아야 한다(아래 관문 1).
- ABIDE II 기관은 모두 새 기관으로 다룬다. `SITE_ID`에 `ABIDEII-` 접두어가 있어서 ABIDE I의 기관과 이름이 겹치지 않는다. 기관을 쓰는 부분(누수 규칙의 기관 × 열 비우기, 기관 원-핫 입력, H의 기관 오프셋, S의 ComBat 변형, 사이트 벌점)이 새 기관을 어떻게 처리하는지는 코드에서 확인해 노트에 적는다. 새 기관을 위한 규칙을 새로 만들지 않는다. 지금 코드가 "학습 행이 없는 ABIDE I 기관"에 하는 처리를 그대로 쓴다.

### 관문

1. **ABIDE I 재현 (ABIDE II 라벨을 읽기 전).** 같은 학습에서 나온 ABIDE I val·테스트 행의 예측이 테스트 실행 때 저장한 예측(`final_test_preds.pkl`)과 같아야 한다(최대 차이 1e-6 이하). val AUROC도 저장소 값과 .005 안이어야 한다. 벗어난 모델은 ABIDE II를 채점하지 않고 보고한다.
2. **ABIDE II 재현.** 위 표의 다섯 모델은 채점한 값이 저장소 값과 .005 안인지 확인한다. 벗어나면 원인을 적어 보고한다.

### 지표

- ABIDE II 전체를 합친 AUROC와 정확도. seed별 값, 평균 ± 표준편차.
- 기관 안 AUROC: 두 집단이 3명 이상씩 있는 기관의 AUROC를 표본 수로 가중 평균한다(`run_pn_boost.within_site_auroc`).
- ASD만 있는 두 기관(KUL_3, NYU_2)을 뺀 AUROC.
- 같은 모델의 ABIDE I val·테스트 값을 나란히 적는다.
- 기준선(L1)과의 차이: 평균, 기준선보다 높은 seed 수, 짝지은 t 검정 p.

### 한계 (노트에도 적는다)

- seed 5개가 같은 ABIDE II 피험자 1,114명을 채점한다. seed 사이 표준편차는 학습 행 표본의 흔들림만 보여 준다. 평가 표본의 불확실성은 들어 있지 않다. p 값은 참고용이다.
- 칸 비움 표는 ABIDE II 라벨을 보고 만든 것이다. 주 표가 아니라 민감도 분석이다.
- 위 다섯 모델의 ABIDE II 수치는 이미 본 것이다. ABIDE II를 보고 고른 모델이나 설정은 없다.
- ABIDE II는 ABIDE I과 나이, 성별 구성, 결측 양상이 다르다(`data_abide2/README.md`).

### 실행

```powershell
.venv\Scripts\python -I scripts\run_abide2_external.py data_option3\abide.csv results\final_test --predict-only
.venv\Scripts\python -I scripts\run_abide2_external.py data_option3\abide.csv results\final_test
```

첫 줄은 예측을 만들고 관문 1만 확인한다. ABIDE II 라벨을 읽지 않는다. 둘째 줄이 ABIDE II를 한 번 채점한다. 결과 파일이 이미 있으면 다시 채점하지 않는다.

### 결과 파일

- `results/final_test/abide2_external.csv`: model, inputs, seed, auc, acc, within_site_auc, auc_excl_asd_only_sites (+ 같은 seed의 ABIDE I val·테스트 AUROC)
- `results/final_test/abide2_external_summary.csv`: 평균 ± 표준편차, 기준선과의 차이
- `results/final_test/abide2_external_gate.csv`: 관문 기록
- `results/final_test/abide2_external_*stdout.txt`: 실행 로그
- `results/final_test_note.md`에 "ABIDE II 외부 테스트" 절을 추가한다.

## 9. 추가 항목: 비교군 기준선 (2026-12-08 추가)

**이 절은 1–8절의 수치가 나온 뒤에 추가했다(커밋 3568202 이후).** 위 목록과 설정은 바꾸지 않는다. 이 절을 쓰고 푸시한 뒤에 실행한다.

- 이유: 사용자 요청(2026-12-08, "이런 task에서 사용하는 다른 모델 기준선 직접 추가해서 넣어"). 보고서 테스트 표의 비교군(남이 만든 방법)이 수업 기준선, MLP, FT-Transformer, TabPFN v2, GRAPE뿐이라서다.
- 대상: 누수 제거 재실행(`results/leakfree_rerun_note.md` 2절)에서 val 수치가 있는 남의 방법 모델 계열 **전부**다. 이미 테스트한 네 계열(L11a–d)은 뺀다. 계열을 골라서 넣지 않는다.
- 입력은 누수 제거 입력(주 설정)뿐이다. 원래 입력으로는 돌리지 않는다.
- 설정은 계열마다 하나다. 저장된 누수 제거 val 결과에서 seed 0–4 평균 val AUROC가 가장 높은 설정이다. L11a–d와 같은 규칙이다. `results/leakfree/summary/family_summary.csv`의 `best_leak-free` 값과 같다. 아래 표로 고정한다. 테스트 수치를 보고 바꾸지 않는다.

| # | 계열 | val로 고른 설정 | 저장소의 val AUROC (seed 0–4) | 계열 안 설정 수 |
|---|---|---|---|---|
| C1 | 로지스틱 회귀 | F3 + MissForest, C 0.003 | .624 (.650 / .619 / .610 / .620 / .620) | 135 |
| C2 | 랜덤 포레스트 (scikit-learn) | F3 + MissForest, 나무 1000, leaf 8, sqrt | .648 (.631 / .613 / .651 / .661 / .684) | 426 |
| C3 | ExtraTrees | F3 + MissForest, 나무 1000, leaf 5, sqrt | .629 (.642 / .569 / .652 / .632 / .653) | 228 |
| C4 | XGBoost | F3 + MissForest, depth 1, min_child_weight 5, colsample 0.3 | .658 (.613 / .686 / .621 / .673 / .699) | 468 |
| C5 | LightGBM | F3 + MICE, leaves 2, min_child_samples 10 | .660 (.625 / .700 / .679 / .641 / .657) | 288 |
| C6 | CatBoost | F3 + MissForest, depth 3 | .654 (.623 / .643 / .633 / .681 / .690) | 351 |
| C7 | SVM (RBF) | F3 + MissForest, C 1.0 | .623 (.677 / .563 / .632 / .608 / .633) | 18 |
| C8 | kNN | F3 + MissForest, k 31 | .617 (.632 / .566 / .628 / .627 / .629) | 12 |
| C9 | 가우시안 과정 분류기 | F3 + MissForest | .612 (.658 / .575 / .620 / .570 / .636) | 6 |
| C10 | LDA | F3 + MissForest | .605 (.683 / .594 / .577 / .613 / .559) | 6 |
| C11 | TabM식 MLP 앙상블 (직접 짠 간이 구현) | F3 + MissForest, hidden 256, dropout 0.1 | .631 (.636 / .617 / .622 / .638 / .640) | 24 |
| C12 | TabM (pytabkit `TabM_D`) | F3 + MissForest, 기본값 | .653 (.650 / .643 / .664 / .653 / .655) | 6 |
| C13 | MLP-PLR (pytabkit) | F3 + MissForest, 기본값 | .654 (.623 / .666 / .667 / .659 / .654) | 6 |
| C14 | RealMLP (pytabkit) | F1 + MissForest, 기본값 | .618 (.625 / .565 / .631 / .660 / .608) | 6 |
| C15 | RealTabR (pytabkit) | F1 + MissForest, 기본값 | .632 (.611 / .636 / .663 / .603 / .647) | 6 |
| C16 | xRFM (pytabkit) | F1 + MICE-clip, 기본값 | .611 (.636 / .526 / .643 / .656 / .593) | 6 |
| C17 | TabICL v2 | F3 + MissForest, n_estimators 32 | .641 (.654 / .620 / .645 / .667 / .618) | 18 |
| C18 | HGNN, 귀납형 (직접 짠 간이 구현) | F1 + MissForest, kNN 하이퍼엣지 k 10, hidden 32 | .614 (.639 / .571 / .625 / .621 / .616) | 48 |

- 이 val 값은 val로 설정을 고른 값이라 낙관적이다(L11a–d와 같다). 테스트는 고른 설정 하나를 한 번만 채점한다.
- C11과 C18은 논문의 방법을 직접 짠 간이 구현이다. 공식 구현이 아니다. 결과 표에 그렇게 적는다.
- 뺀 것: 임퓨터만 바꾼 부스터 격자(kNN·평균 임퓨터, GRAPE·확산 임퓨터)는 모델 계열이 C2–C6과 같아서 뺀다. 2,109개 격자 밖의 설정이다.

### 이미 본 수치 (숨기지 않고 적는다)

- C1–C6의 계열은 L13(2,109개 설정 평균 앙상블)의 구성원이다. L13의 테스트 AUROC .672는 이미 봤다. 계열별, 설정별 테스트 값은 계산한 적이 없다.
- 이 절의 설정 선택은 저장된 val 결과만으로 했다. 테스트 라벨과 테스트 행 예측은 읽지 않았다.

### 실행

- A군(C1–C6): 테스트 실행 때 UBAI에서 만든 예측(`results/final_test/ubai/leakfree_cpu.pkl`)을 그대로 쓴다. 새로 학습하지 않는다.
- B군(C7–C18): UBAI에서 val 행과 테스트 행의 확률만 새로 만든다(`ubai/final_test_baselines.sbatch`, `ubai/final_test_baselines_gpu.sbatch`, 설정 목록 `baseline_manifest.csv`, `baseline_manifest_gpu.csv`). 학습 방식은 val 실행과 같다. 테스트 라벨은 이 PC의 채점 실행에서만 읽는다.
- 관문은 2절과 같다. seed 5개 평균 val AUROC가 위 표의 값과 .005 안이어야 테스트를 채점한다. 벗어난 모델은 채점하지 않고 보고한다. 저장된 val 예측과의 차이도 함께 적는다.
- 채점 코드는 고정한 설정이 저장된 val 결과에서 실제로 계열 최고인지 다시 확인하고, 다르면 멈춘다.
- 결과는 `final_test_results.csv`에 같은 형식으로 더한다. 이미 채점한 모델은 다시 채점하지 않는다.

```powershell
.venv\Scripts\python -I scripts\score_final_test_baselines.py data_option3\abide.csv results\final_test --val-only
.venv\Scripts\python -I scripts\score_final_test_baselines.py data_option3\abide.csv results\final_test
```

B군의 예측이 늦게 끝나면 위 두 줄을 A군에 먼저 실행하고, B군 예측이 온 뒤에 다시 실행한다. 다시 실행해도 A군은 다시 채점되지 않는다.

### ABIDE II

이 절의 모델은 ABIDE II에서 채점하지 않는다. UBAI 격자 코드에 ABIDE II용 전처리가 없다(8절과 같은 이유).
