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
