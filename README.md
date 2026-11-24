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
