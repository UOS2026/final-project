"""Build final/ABIDE_progress_analysis.ipynb (executed afterwards with nbconvert)."""
import os
import sys

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'ABIDE_progress_analysis.ipynb')
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Final Project – Progress: ABIDE 자폐 스펙트럼 장애(ASD) 분류 (Option 3, Medical AI)

> **주제 변경:** Proposal(Final Project 1) 때의 주제에서 **Option 3 (Medical AI, ABIDE)** 로 바꿨습니다.
> 이 노트북은 진행보고서(11/26 14:00 마감)에 들어갈 **데이터 분석 + 지금까지의 실험 + 그래프 해석**을 정리한 것입니다.

**과제 규칙 (Medical_Classification.ipynb §4) – 그대로 지킴**
1. 분할은 `random_split(len(y), seed)`, seed 0–4 (학습 20% / 검증 20% / 테스트 60%), 결과는 5 seed 평균 ± 표준편차.
2. 하이퍼파라미터·모델 선택은 **검증 세트로만**. 테스트는 최종 보고 때만.
3. 학습+검증 합쳐 재학습 금지. 최종 모델은 학습 세트로만 학습.

그래서 이 노트북의 **우리 모델 숫자는 전부 validation** 입니다. 테스트 숫자는 교수님 baseline(노트북 그대로) 하나만 있습니다.

| 파일 | 내용 |
|---|---|
| `data_option3/` | `Option_3.zip` 압축 해제 (abide.csv, Medical_Classification.ipynb) |
| `scripts/abide_lab.py` | 전처리·분할·결측 대치·모델 공통 코드 (baseline 코드 그대로 + 변형) |
| `scripts/run_val_grid.py` | 피처 6종 × 결측 처리 10종 × 모델 5종 × seed 5 검증 그리드 |
| `scripts/run_val_groups.py`, `run_imputation_quality.py` | 신호 출처 분석, IQ 대치 정확도 |
| `results/*.csv`, `figures/*.png|pdf` | 결과 표와 그림 (보고서에 바로 사용) |
""")

code(r"""
import os, sys, json
import numpy as np, pandas as pd
from IPython.display import Image, display
ROOT = os.path.abspath('.')            # final/
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import abide_lab as L
pd.set_option('display.width', 200)
CSV = os.path.join(ROOT, 'data_option3', 'abide.csv')
FIG = lambda n: display(Image(os.path.join(ROOT, 'figures', n + '.png'), width=900))
df = L.load_raw(CSV)
X, y = L.preprocess_baseline(df)
print('subjects', len(df), '| ASD', y.sum(), '| TC', (1 - y).sum(), '| baseline features', X.shape[1],
      '| observed %.1f%%' % (100 * X.notna().to_numpy().mean()))
""")

md(r"""
## 1. 데이터 구성 – 사이트(촬영 기관)별 분포
""")
code("FIG('fig1_cohort_sites')")
md(r"""
**해석**
- 1,112명(ASD 539 / TC 573)으로 클래스는 거의 균형입니다. 20개 사이트에서 모였고 NYU 한 곳이 184명(17%)입니다.
- 사이트별 ASD 비율은 37–60%로 차이가 크지 않습니다. 그래서 **"어느 사이트냐"만으로는 진단을 맞히기 어렵습니다**. 실제로 사이트 one-hot만 쓰면 val AUROC 0.499로 우연 수준입니다(그림 6).
- 대신 사이트는 **어떤 검사를 했는지(결측 패턴)와 측정 척도**를 결정합니다(그림 2). 그래서 사이트는 shortcut보다는 결측과 측정 편차의 원인으로 봐야 합니다.
""")

md("## 2. 결측 구조 – 결측은 '진단'이 아니라 '사이트 프로토콜'을 따른다")
code("FIG('fig2_missingness')")
md(r"""
**해석**
- 입력 49개 원본 컬럼 기준 평균 결측률은 35%입니다. 그런데 결측은 무작위가 아니라 **블록 단위**입니다. WISC-IV 16개 항목은 KKI 한 곳만, BMI는 NYU·SBL만, Age-at-MPRAGE는 UCLA_1·UCLA_2만 기록했습니다.
- VIQ는 MAX_MUN, KKI, OLIN, OHSU에서 100% 결측입니다. PIQ도 KKI·OLIN·OHSU는 100%, MAX_MUN은 67% 결측입니다. 이 사이트들은 FIQ만 기록했습니다(검사 종류도 WST, WISC-IV 4개 소검사 등으로 제각각).
- (a)를 보면 ASD와 TC의 결측률이 거의 같습니다(차이 ≤ 5%p). 예외는 SBL 한 곳입니다(TC의 IQ가 전부 결측).
  → 처음 세웠던 **"결측 자체가 진단 정보다(MNAR)"라는 가설은 이 데이터에서 약합니다**. 결측 지시자만으로 학습하면 val AUROC 0.491입니다(그림 6a).
- **baseline의 0 채우기가 왜 문제인지:** 전처리에서 min-max 스케일링을 먼저 하므로 0은 "그 피처의 최솟값"을 뜻합니다. VIQ가 빠진 사람은 **데이터셋에서 가장 낮은 언어 IQ**로 들어갑니다. 그러면 IQ 축에서 실제 값과 평균 ~68점 어긋납니다(그림 7a). IQ가 가장 중요한 신호인데 거기에 큰 잡음을 넣는 셈입니다.
""")

md("## 3. 단변량 차이 – 어떤 피처가 ASD/TC를 가르나")
code("FIG('fig3_effect_sizes'); FIG('fig4_distributions')")
md(r"""
**해석 (Cohen's d, ASD − TC)**
- **IQ**: 언어성 IQ(VIQ) d = −0.48로 가장 크고, 전체 IQ(FIQ) −0.40, 동작성 IQ(PIQ) −0.19 순입니다. ASD 집단은 특히 **언어 IQ가 낮고**(중앙값 104 vs 112), 동작성 IQ 차이는 작습니다. 그래서 VIQ−PIQ 차이를 파생 피처로 넣었습니다.
- **머리 움직임(fMRI QC)**: `func_perc_fd`, `func_mean_fd`, `func_num_fd`가 d ≈ +0.36–0.39로 IQ 다음으로 큽니다. ASD 피험자가 스캔 중 더 많이 움직입니다(평균 FD 중앙값 0.093 mm vs 0.071 mm).
  이건 **진단의 생물학적 신호가 아니라 촬영 품질 교란변수(confound)** 입니다. 분류기가 "움직임 = ASD"를 배울 위험이 있습니다(그림 6에서 정량화).
- 구조 MRI 품질(`anat_*`), 나이는 차이가 거의 없습니다. 손잡이 점수는 d = −0.34이지만 67%가 결측입니다.
- 성별: 여성은 ASD 65명, TC 99명이라 약한 정보가 있습니다.
""")

md(r"""
## 4. Baseline 재현 (교수님 노트북 코드 그대로)
0으로 결측 채우기 + MLP(64), 검증 정확도로 early stopping. 노트북의 테스트 출력과 같은 코드이므로 **reference 테스트 숫자**로 씁니다.
""")
code(r"""
rows = [L.run_one(X, y, s, 'mlp', {}, 'zero', evaluate_test=True) for s in range(5)]
base = pd.DataFrame(rows)
print(base.round(3).to_string(index=False))
print('\nval  acc %.3f ± %.3f | val  AUROC %.3f ± %.3f' % (base.val_acc.mean(), base.val_acc.std(), base.val_auc.mean(), base.val_auc.std()))
print('test acc %.3f ± %.3f | test AUROC %.3f ± %.3f' % (base.test_acc.mean(), base.test_acc.std(), base.test_auc.mean(), base.test_auc.std()))
""")

md(r"""
## 5. 결측 처리 × 모델 (검증 그리드)
- 결측 처리: zero(baseline) / 트리 native NaN / mean / median / kNN(k=10) / MICE(BayesianRidge, 10 iter) / MICE+clip([0,1]로 자르기).
- 대치기를 **학습 행으로만 fit**(inductive)하는 경우와, **모든 피험자의 피처(레이블 없음)로 fit**(transductive, 굵은 선 아래)하는 경우를 나눴습니다.
- 모델: LogReg, MLP(baseline 학습 루프), HistGB, XGBoost(검증 early stopping), RandomForest. 각 모델마다 하이퍼파라미터 4–7개 중 val AUROC가 가장 좋은 것을 칸에 표시합니다.
- 전체 1,410개 설정 × 5 seed. 결과는 `results/val_grid*.csv`에 있고 `scripts/run_val_grid.py`로 다시 만들 수 있습니다.
""")
code("FIG('fig5_imputer_x_model')")
md(r"""
**해석**
- **0 채우기가 거의 모든 모델에서 최하위**입니다. 특히 트리 모델(HistGB 0.610)이 큰 손해를 봅니다. 0이 "최저 IQ"라는 실제 값처럼 보여서 트리가 그 값으로 분기하기 때문입니다.
- **MICE가 트리 모델에서 가장 좋습니다.** MICE는 IQ 사이의 선형 관계를 이용해 빠진 IQ를 복원합니다(FIQ와 (VIQ+PIQ)/2의 상관이 0.989). 중앙값 오차가 ~4점으로 mean/kNN의 절반 이하입니다(그림 7a).
- 반면 **LogReg/MLP는 MICE로 오히려 나빠집니다**(MLP 0.638 → 0.629). 그림 7b를 보면 MICE는 가끔 **수백 점짜리 극단값**을 만듭니다(선형 외삽). 트리는 극단값을 그냥 한쪽 가지로 보내서 괜찮지만, 선형/신경망 모델은 그 값에 크게 끌려갑니다. [0,1]로 clip하면 LogReg가 일부 회복합니다(F4에서 0.642 → 0.663).
- **모든 피험자(레이블 없음)로 대치기를 학습하면 트리 모델이 +0.02–0.03 더 오릅니다**(XGB 0.657 → 0.686). 학습 레이블이 222명뿐이라, 레이블 없는 피험자 890명의 피처 분포가 대치에 큰 도움이 됩니다.
  → 이게 **최종 프로젝트의 핵심 질문**입니다: *레이블이 적을 때(20%) 레이블 없는 피험자를 결측 대치에 쓰면 얼마나 이득인가?* GRAPE(9주차) 같은 그래프 기반 transductive 대치로 확장할 계획입니다.
- ⚠ 대치기를 val/test **피처**(레이블 X)로 fit하는 것이 규칙 위반인지 TA 확인이 필요합니다. 근거는 두 가지입니다. baseline 전처리도 min-max를 전체 행으로 계산합니다. 반면 규칙 3은 "최종 모델은 학습 세트로만"이라고 합니다. 그래서 inductive 결과(굵은 선 위)를 기본 숫자로 함께 보고합니다.
""")
code(r"""
g = pd.concat([pd.read_csv(os.path.join(ROOT, 'results', f)) for f in ('val_grid.csv', 'val_grid_miceclip.csv')])
g['imp_full'] = g.imp + '/' + g.fit_on
a = (g.groupby(['feat', 'imp_full', 'model', 'hp'])
       .agg(val_auc=('val_auc', 'mean'), auc_sd=('val_auc', 'std'), val_acc=('val_acc', 'mean'), acc_sd=('val_acc', 'std'))
       .reset_index())
best = a.sort_values('val_auc', ascending=False).groupby(['feat', 'imp_full', 'model']).head(1)
print('피처셋별 최고 val AUROC (결측 처리·HP 중 최고)')
print(best.pivot_table(index='feat', columns='model', values='val_auc', aggfunc='max').round(3).to_string())
""")
md(r"""
**피처 가공 해석** (F0 = baseline 그대로, F1 = 범주형 정리, F2 = +결측 지시자, F3 = +VIQ−PIQ 등 파생, F4 = +사이트 내 표준화, F5 = 90% 이상 결측 컬럼 제거)
- **F1 범주형 정리**: 원본에는 결측이 `'-9999'` **문자열**로 남은 범주가 있습니다(HANDEDNESS_CATEGORY, FIQ_TEST_TYPE). baseline은 이걸 하나의 범주로 취급합니다. 또 `Ravens/RAVENS/ravens`, `PPVT/ppvt`처럼 같은 검사가 대소문자 때문에 다른 열로 갈립니다.
- **F4 사이트 내 표준화**(ComBat의 위치·척도 보정과 비슷)는 MLP·LogReg에 가장 도움이 됩니다(MLP 0.648 → 0.663, LogReg 0.638 → 0.663). 사이트마다 다른 IQ 검사와 스캐너 척도를 맞춰주기 때문입니다.
- 결측 지시자(F2)와 sparse 컬럼 제거(F5)는 효과가 작거나 오히려 손해입니다. 결측이 진단 정보가 아니라는 §2 결론과 맞습니다.
- 피처 셋 사이 차이(±0.01)는 seed 표준편차(~0.02–0.03)보다 작습니다. 그래서 결측 처리와 모델만큼 확실한 효과는 아닙니다.
""")

md("## 6. 신호는 어디서 오나 – 피처 그룹 제거/단독 실험")
code("FIG('fig6_signal_groups')")
md(r"""
RF + MICE(inductive), F3 피처. 한 그룹만 쓰거나(a), 한 그룹만 빼고(b) 다시 학습했습니다.
- **IQ 그룹이 압도적**입니다. IQ만으로 0.646이고(baseline 전체 피처 0.638보다 높음), 빼면 0.669 → 0.574입니다.
- **MRI QC/머리 움직임** 그룹만으로도 0.564가 나옵니다. 빼면 −0.027입니다. 즉 성능의 일부는 **ASD 진단이 아니라 "많이 움직였다"를 맞히는 것**입니다. 임상적으로 의미 있는 분류기라면 이 부분을 분리해 보고해야 합니다. 최종 보고서에서는 움직임을 회귀로 제거한 버전도 같이 비교할 계획입니다.
- 결측 지시자·사이트는 단독으로 우연 수준입니다. 결측 지시자는 빼는 게 오히려 +0.002입니다.
""")

md("## 7. 결측 대치 정확도 (IQ 값을 일부러 가려서 측정)")
code("FIG('fig7_imputation_quality')")
md(r"""
검증 행에서 관측된 FIQ/VIQ/PIQ의 30%를 가리고, 각 대치기로 복원한 값과 실제 값을 비교했습니다. 레이블은 쓰지 않습니다.
- 0 채우기는 평균 ~68 IQ점 오차입니다. mean/median/kNN은 ~10점입니다.
- **MICE는 중앙값 오차 ~4점으로 가장 정확**합니다. 다만 **최악 오차는 150–350점**입니다(선형 회귀 외삽, 특히 FIQ/VIQ가 같이 빠진 사이트).
  → "대부분 아주 정확하지만 가끔 크게 틀리는" 대치기입니다. 그래서 트리에는 좋고 선형/MLP에는 나쁩니다(§5). 최종 단계에서 clip, 그리고 범위를 지키는 GNN/트리 기반 대치(GRAPE, MissForest)로 이 꼬리를 없애는 것이 목표입니다.
""")

md("## 8. 지금까지의 결과 요약 (validation, 5 seed 평균 ± sd)")
code("FIG('fig8_progress')")
code(r"""
S = json.load(open(os.path.join(ROOT, 'results', 'result_summary.json')))
P = pd.DataFrame(S['progress'])
P['label'] = P.label.str.replace('\n', ' ')
print(P[['label', 'cfg', 'acc', 'acc_sd', 'auc', 'auc_sd', 'd_auc', 'seeds_auc_up', 'd_acc', 'seeds_acc_up']].round(3).to_string(index=False))
""")
md(r"""
**해석**
- AUROC: baseline 0.638 → inductive 최고(F3 + MICE-clip + RF) **0.673 (+0.034, 5 seed 중 4개 상승)**, transductive 최고(F4 + MICE-clip[all] + RF) **0.687 (+0.049, 5/5 상승)**.
- 정확도는 덜 올랐습니다. RF/XGB는 0.63 근처이고, 가장 높은 건 MLP(F4 + MICE-clip[all], α=0.1)의 **0.646**입니다. 트리 모델은 순위(AUROC)는 좋지만 0.5 임계값에서 보정(calibration)이 맞지 않습니다. 검증으로 임계값을 정하는 것이 다음 단계입니다.
- 주의할 점이 두 가지 있습니다.
  1. 1,410개 설정 중 최고를 고른 것이라 **검증 점수에는 선택 편향**이 있습니다.
  2. XGB·MLP는 검증으로 early stopping도 합니다(baseline과 같은 방식).
  그래서 **테스트는 최종 모델을 확정한 뒤 비교 모델마다 한 번씩만** 돌릴 예정입니다.

## 9. 다음 단계 (12/10 최종 보고서까지)
1. **Transductive 그래프 대치 + 분류 (GRAPE)**: 피험자–피처 이분 그래프로 대치와 진단 예측을 함께 학습합니다. 9주차 GRAPE 코드를 재사용합니다. 사이트 노드/엣지를 추가하고, 레이블은 학습 20%만 사용합니다.
2. **범위 보존 대치**: MICE clip, MissForest(트리 기반 MICE). 극단 외삽 문제를 해결합니다.
3. **움직임 교란 통제**: FD 피처 제거, 그리고 학습 세트 기반 회귀로 제거한 버전과 비교해 "진단 신호"만의 성능을 보고합니다.
4. **정확도 개선**: 검증 기반 임계값 선택/Platt 보정, 그리고 RF + XGB + MLP 앙상블(같은 피처·같은 분할).
5. 위 비교 모델마다 **테스트 1회**, 5 seed 평균 ± sd로 보고합니다.
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, out)
print('wrote', out)
