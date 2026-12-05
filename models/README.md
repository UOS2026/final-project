# Trained models (ABIDE, Option 3)

The `.joblib` model files are **not in git** (several are ~110 MB, 1.9 GB in total; GitHub refuses files over 100 MB).
They are attached, one zip per model, to the private GitHub Release
[**models-stage2**](https://github.com/UOS2026/final-project/releases/tag/models-stage2). In git, this folder holds only
this README, `index.csv`, `reproduce_models.ipynb` (which rebuilds the stage-2 files from scratch) and
`final_rf/index.csv`.

## 최종 RF (`final_rf/`)

> **11-28 결정: 메인 결과는 누수를 제거한 입력으로 낸다** (`results/RESULTS_SUMMARY.md`의 Decided 절).
> 아래 모델은 노트북 원래 입력으로 학습한 것이라 참고용이 됐다. 누수 제거 입력의 val AUROC는 .659다.
> 누수 제거 최종 모델은 무엇으로 할지 정한 뒤 따로 저장한다.

노트북 원래 입력으로 만든 팀 최종 모델 후보(11-27)인 랜덤 포레스트다. `results/rf_focus`의 RF 설정 288개 중 평균 val AUROC가 가장 높은 것을 골랐다.

- **모델**
  - 피처: F3에 IQ 편차 변수 7개를 더한 168개다.
    - FIQ·VIQ·PIQ마다 |z|와 z²를 넣는다. z는 학습셋 TC의 평균과 표준편차로 만든다.
    - VIQ×FIQ를 하나 더 넣는다.
  - 결측값 처리: MissForest.
  - 모델: `RandomForestClassifier(n_estimators=1000, min_samples_leaf=5, max_features='sqrt', max_samples=0.5, criterion='entropy')`.
- **학습 방식**
  - imputer, IQ 편차 통계, 포레스트는 모두 seed별 학습셋 222명으로만 학습했다.
  - val은 점수만 냈다. 테스트셋은 아직 쓰지 않았다.
- **val 점수**: AUROC **.680 ± .026**, 정확도 .631이다.
  - seed별 AUROC: .661 / .656 / .670 / .717 / .698.
  - 기존 RF(`01_rf_F3_miceclip`)는 .673 / .632다.
  - 288개 중 최댓값이라 조금 낙관적이다. 기존 RF보다 높은 seed는 5개 중 3개다.
  - **민감도 (함께 보고한다)**: IQ 검사 종류 열을 빼면 AUROC가 .655 ± .030이다.
    - 뺀 열은 원-핫 34개와 결측 표시 3개다.
    - seed 5개 모두 낮아졌다.
    - 일부 사이트에서 검사 종류가 진단에 따라 달랐다.
    - 이 열은 노트북 입력이어서 모델은 그대로 둔다(팀 결정 11-27). 근거는 `results/ablation_testtype_note.md`에 있다.
- **파일**: `final_rf/seed{0..4}.joblib`이다.
  - 파일 하나가 23 MB, 다섯 개 합쳐 115 MB다.
  - git에는 `final_rf/index.csv`만 있다.
- **받기**: private GitHub Release [**models-final-rf**](https://github.com/UOS2026/final-project/releases/tag/models-final-rf)에 zip 하나(113 MB)로 올려 두었다.
  - zip을 `models/final_rf/`에 풀면 된다.
  - 2026-11-27에 다시 받아서 확인했다. zip과 joblib 5개 모두 PC 원본과 sha256이 같다.
  ```powershell
  gh release download models-final-rf -R UOS2026/final-project -D models/zips
  Expand-Archive models/zips/abide_rf_final_F3iqdev_missforest.zip -DestinationPath models/final_rf -Force
  ```
  ```bash
  gh release download models-final-rf -R UOS2026/final-project -D models/zips
  unzip -o models/zips/abide_rf_final_F3iqdev_missforest.zip -d models/final_rf
  ```
  - UBAI에는 `gh`가 없고 저장소가 private라 `wget`으로는 받을 수 없다. 두 가지 방법이 있다.
    1. PC에서 받아 `scp`로 올린다.
    2. 아래 명령으로 다시 만든다.
- **만들기**: final/에서 아래 명령을 실행한다. CPU로 약 1분 걸린다.
  ```bash
  python -I scripts/save_final_rf.py data_option3/abide.csv models
  ```
  - 2026-11-27에 PC(Windows)에서 만들었다.
  - 다섯 seed 모두 `results/rf_focus/rf_focus_val.csv`의 val 점수와 정확히 같았다.
  - 다시 불러온 파일도 같은 예측을 냈다.
  - 2026-11-27에 UBAI(Linux, `~/ailab_final/venv`, scikit-learn 1.9.1, numpy 2.5.4)에서도 같은 명령으로 다시 만들어 보았다.
    - 다섯 seed 모두 val AUROC와 정확도가 PC와 같았다.
    - 1112명 전체의 imputation 결과, IQ 편차 통계, P(ASD)도 PC 파일과 소수점 끝자리까지 같았다(최대 차이 0).
    - 테스트 행은 예측값만 비교했고 점수는 내지 않았다.
- **불러오기**
  ```python
  import sys, joblib
  sys.path.insert(0, 'scripts')
  import abide_lab as L, save_final_rf as F
  b = joblib.load('models/final_rf/seed0.joblib')
  p_asd = F.predict_bundle(b, L.load_raw('data_option3/abide.csv'), b['val_idx'])   # val의 P(ASD)
  ```
  테스트 행(`random_split(1112, seed)[2]`)은 최종 보고 때 한 번만 점수를 낸다.

## 모델을 얻는 두 가지 방법 (팀원용 요약)

1. **다시 만들기**. Release를 받을 필요가 없어서 UBAI에서 가장 쉽다.
   - [`reproduce_models.ipynb`](reproduce_models.ipynb)를 위에서부터 실행한다. 30개 파일(6 모델 × seed 5)이 `models/stage2_inductive/`에 만들어진다.
   - 필요한 것은 git에 있는 파일뿐이다. CPU로 약 1분, 파일은 25 MB다.
   - Windows + `requirements.txt` 버전에서는 30개 모두 `index.csv`와 같다.
   - UBAI(Linux)에서는 MICE imputer를 쓰는 모델이 소수점 끝자리만 다르다. XGB가 seed당 최대 .02, 평균 .661 vs .665이고 나머지는 거의 같다.
2. **Release 파일 받기**. 아래 Download 절을 본다.
   - 2026-11-27에 UBAI에서 확인했다. Release zip 6개는 PC 원본과 sha256이 같다.
   - 30개 모두 열리고, 검증 AUROC도 저장된 값과 30개 모두 같았다.

**UBAI에서 안 될 때**
- UBAI의 Jupyter 기본 커널 `python3`이 다른 conda 환경을 가리킬 수 있다. scikit-learn과 joblib이 없는 `ailab` 환경이면 `No module named 'joblib'`이 난다.
- Python 3.11 이상 환경에 `pip install -r requirements.txt`를 하고, 커널을 등록해서 고른다.
  ```bash
  conda create -n abide python=3.12 -y && conda activate abide
  pip install -r requirements.txt
  python -m ipykernel install --user --name abide --display-name "abide (py3.12)"
  ```
- 저장소가 private라서 UBAI에서 `wget`/`curl`로 Release를 받으면 실패한다. UBAI에는 `gh`도 없다. 두 가지 방법이 있다.
  1. PC에서 받아 `scp`로 올린다.
  2. 1번(다시 만들기)을 쓴다.
- Release `.joblib`은 scikit-learn 1.9.1과 numpy 2.5로 저장했다. 오래된 환경(예: Python 3.7, scikit-learn 1.0)에서는 열리지 않는다.

## Download
Each zip (`abide_<name>.zip`) holds `<name>/seed0.joblib` … `seed4.joblib` plus a copy of this README and `index.csv`.
Unzip it into `models/stage2_inductive/` so the files land at `models/stage2_inductive/<name>/seed{s}.joblib`.

| zip | size |
|---|---|
| abide_00_baseline_zero_mlp.zip | 1.2 MB |
| abide_01_rf_F3_miceclip.zip | 536 MB |
| abide_02_xgb_F3_mice.zip | 533 MB |
| abide_03_mlp_F3_mice.zip | 535 MB |
| abide_04_hgb_F1_mice.zip | 283 MB |
| abide_05_lr_F1_median.zip | 0.03 MB |

- **In the browser**: open the Release link while signed in to GitHub (the repo is private), download the zips you
  need under *Assets*, and extract each into `models/stage2_inductive/`.
- **With the GitHub CLI**, from the repo root (needs `gh auth login` once):

```powershell
gh release download models-stage2 -R UOS2026/final-project -D models/zips
Get-ChildItem models/zips/*.zip | ForEach-Object { Expand-Archive $_.FullName -DestinationPath models/stage2_inductive -Force }
```

```bash
gh release download models-stage2 -R UOS2026/final-project -D models/zips
for z in models/zips/*.zip; do unzip -o "$z" -d models/stage2_inductive; done
```

  Add `-p 'abide_01_*'` to `gh release download` to fetch only one model. `models/zips/` is gitignored.

## What is saved
`stage2_inductive/<name>/seed{0..4}.joblib`: one file per seed (splits from `random_split(1112, seed)`).
Every file was re-fit on that seed's **training split only** (inductive). The validation split was used only for
early stopping and model selection, and **the test split was never scored**.

| name | model | features | imputation | mean val acc / AUROC |
|---|---|---|---|---|
| 00_baseline_zero_mlp | MLP (notebook baseline) | F0 (notebook) | zero fill | .622 / .638 |
| 01_rf_F3_miceclip | RandomForest | F3 | MICE + clip | .631 / .673 |
| 02_xgb_F3_mice | XGBoost | F3 | MICE | .618 / .665 |
| 03_mlp_F3_mice | MLP | F3 | MICE | .637 / .656 |
| 04_hgb_F1_mice | HistGradientBoosting | F1 | MICE | .607 / .654 |
| 05_lr_F1_median | LogReg (L1) | F1 | median | .608 / .642 |

`index.csv` lists every file with its seed, hyper-parameters and validation scores. The first five rows reproduce the
stage-2 grid exactly. LogReg differs slightly (by at most .013 AUROC on one seed): its liblinear solver was unseeded in
the grid and is now seeded.

## File format
Each file is a Python dict saved with `joblib` (pickle-based; load only files you trust). It was written with
scikit-learn 1.9.1, xgboost 3.4.1, numpy 2.5.5 and pandas 3.1.1; load it with the same versions.

| key | meaning |
|---|---|
| `model` | fitted classifier |
| `imputer` | fitted sklearn imputer (`None` for zero fill) |
| `scaler` | fitted `StandardScaler` (LogReg only, else `None`) |
| `columns` | feature names in order |
| `feature_set`, `preprocess`, `imputer_name`, `hp`, `seed` | how it was built |
| `train_idx`, `val_idx` | the split used |
| `val_acc`, `val_auc` | validation scores |

```python
import sys, joblib
sys.path.insert(0, 'scripts')
import abide_lab as L
from run_val_grid import FEATURES

b = joblib.load('models/stage2_inductive/01_rf_F3_miceclip/seed0.joblib')
df = L.load_raw('data_option3/abide.csv')
kw = FEATURES[b['feature_set']]
X, y = L.preprocess_baseline(df) if kw is None else L.preprocess_v2(df, **kw)
Xi = L.apply_imputer(b['imputer'], X.to_numpy(float), b['imputer_name'])
Z = Xi if b['scaler'] is None else b['scaler'].transform(Xi)
p_asd = b['model'].predict_proba(Z)[:, 1]   # P(ASD) for every subject; score only b['val_idx']
```

Rebuild everything with: `python -I scripts/save_models.py data_option3/abide.csv results/val_grid.csv models full`
(add nothing after `models` for small files: this drops an unused covariance matrix from the MICE imputers, which
gives the same predictions).
