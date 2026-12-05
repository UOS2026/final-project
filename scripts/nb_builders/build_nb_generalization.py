"""Build notebooks/generalization_study.ipynb (ideas 1 + 2 + 3).

Run:  python build_nb_generalization.py <out.ipynb>

Layout: [0] environment check (stdlib only) -> [1] one setup cell with every definition and lazy,
memoised getters -> analysis cells that each start with a guard and call the getters they need,
so after the setup cell any cell can be run in any order.
"""
import os
import sys

import nbformat as nbf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nb_common import DATA_CANDIDATES, ENV_CODE, ENV_MD, GUARD, NJOBS_CODE  # noqa: E402

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))


def code(s, guard=True):
    cells.append(nbf.v4.new_code_cell(((GUARD + '\n') if guard else '') + s.strip('\n')))


md(r"""
# ABIDE 분류기는 모집 설계·성별·연령·실제 유병률을 넘어 일반화되는가?

**AI Lab Final Project, Option 3 — 조명희 (branch `myeonghee`)**

공학적 성능 경쟁 대신, 의학 연구 방법론의 세 관점에서 "우리 분류기가 실제로 무엇을 배웠고 어디까지 쓸 수 있는가"를 묻는다.

| 파트 | 질문 | 근거 |
|---|---|---|
| **1. 모집 설계** | 주 신호인 IQ는 질병의 특성인가, 사이트의 대조군 모집 정책(IQ 매칭)의 산물인가? | case-control 설계는 진단 정확도를 과대추정 (Lijmer 1999 JAMA; Rutjes 2006 CMAJ). ABIDE 사이트별 IQ 매칭 정책이 다름 (ABIDE site pages). 다기관 바이오마커의 dataset shift 취약성 (Traut 2022 NeuroImage) |
| **2. 하위군 일반성** | 성별 × 연령대마다 성능이 같은가? worst-group 성능을 Group DRO로 올릴 수 있는가? | 여성 자폐 표현형·camouflaging (Hull 2020; Neuropsychol Rev 2025 meta-analysis), TRIPOD+AI 공정성 항목 (Collins 2024 BMJ), Group DRO (Sagawa 2020 ICLR) |
| **3. 임상 유용성** | 50:50 표본에서 학습한 확률을 실제 유병률(3.2%)에 옮기면 얼마나 쓸모 있는가? | CDC ADDM 2025: 8세 아동 1,000명당 32.2명 (Shaw 2025 MMWR), decision curve analysis (Vickers & Elkin 2006) |

### 지키는 규칙 (원 노트북 `Medical_Classification.ipynb`)
1. 분할은 `random_split(len(y), seed)`, seed 0–4만 사용하고 평균 ± 표준편차로 보고한다. 행을 고르는 처리는 **분할 후** 학습 행 안에서만 한다.
2. 하이퍼파라미터와 모델 선택은 **검증 세트로만** 한다. 테스트 세트는 맨 끝 `RUN_TEST` 셀에서 최종 보고에만 쓴다 (기본값 `False`).
3. 최종 모델은 **학습 세트로만** 학습한다 (학습+검증 재학습 없음).

이 노트북의 모든 수치는 `RUN_TEST` 셀을 제외하면 **validation** 수치다.

### 실행 방법
- **[0] → [1] 셀을 먼저 실행**한다. 그 뒤로는 어떤 셀이든 어떤 순서로 실행해도 된다.
  - 각 셀은 필요한 결과(예: 검증 예측표 `VAL`)가 아직 없으면 그 자리에서 계산하고, 한 번 계산한 결과는 다시 쓴다.
- 처음부터 끝까지 한 번에: Kernel → Restart & Run All, 또는 `sbatch ubai/myeonghee_notebooks.sbatch`.
- 빠른 점검: 환경변수 `NB_QUICK=1` (seed 2개, 작은 grid).
""")

md(ENV_MD)
code(ENV_CODE, guard=False)

md(r"""
## 1. 준비: 설정, 데이터, 모델, 분석 함수 (모두 이 셀 하나에)

- `preprocess`, `random_split`, `train_mlp`는 `Medical_Classification.ipynb`에서 **그대로** 가져왔다.
- 입력 열 구성
  - `ALL`: 노트북 입력 전체. 단 `DROP_TEST_TYPE=True`이면 IQ 검사 종류 one-hot은 뺀다. 일부 사이트에서 진단에 따라 다른 검사를 썼기 때문이다 (UCLA는 ASD에만 WISC-IV, UM_1은 ASD에만 DAS-II; 팀 `results/leakage_note.md`).
  - `NO_IQ`: `ALL`에서 FIQ, VIQ, PIQ와 WISC-IV 하위점수를 뺀 것. 파트 1에서 "IQ 밖의 신호"를 보는 데 쓴다.
- 모델은 계열마다 작은 grid를 두고 **검증 AUROC**로 하이퍼파라미터를 고른다. 모든 계열이 같은 방식으로 골라지므로 비교는 공정하다.

| 계열 | 결측 처리 | grid |
|---|---|---|
| `baseline` | 0 채움 (노트북) | 노트북 MLP, 검증 정확도 early stopping |
| `logreg` | 학습 행 중앙값 + 결측 indicator, 표준화 | C ∈ {0.01, 0.1, 1} |
| `rf` | 학습 행 중앙값 + 결측 indicator | min_samples_leaf ∈ {3, 10} |
| `hgb` | NaN 그대로 (native) | max_depth ∈ {2, 3}, lr 0.05, 200 iter |

- 무거운 결과는 `get_VAL()`, `get_MATCH()`, `get_SUB()`, `get_CV()`, `get_DRO()`로 얻는다. 처음 부를 때 계산하고 그 뒤로는 저장된 값을 돌려준다.
- 이 셀을 다시 실행하면 저장된 값이 지워지고 처음부터 다시 계산한다 (설정을 바꿨을 때).
""")
code(r"""
import os, copy, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy.stats import spearmanr, ttest_rel
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')
try:
    display
except NameError:          # 일반 Python에서 실행할 때
    display = print

# ======================= 실행 설정 =======================
QUICK = os.environ.get('NB_QUICK', '0') == '1'          # True: 빠른 점검 (seed 2개, 작은 grid)
__NJOBS__
RUN_TEST = os.environ.get('NB_RUN_TEST', '0') == '1'     # 12/7 최종 test 때만 True
OUT_DIR = os.environ.get('NB_OUT', 'results/generalization')
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]
TARGET_PREVALENCE = 0.032   # CDC ADDM 2025 (2022년 8세 아동): 32.2 / 1,000 = 1 in 31
DROP_TEST_TYPE = True       # IQ 검사 종류 열 제외 (과정 누출; 팀 leakage_note)
D_MATCH, D_UNMATCH = 0.3, 0.5   # 사이트 IQ 표준화 차이 |d|: < 0.3 매칭, >= 0.5 비매칭 (Cohen의 small / medium)
MIN_PER_CLASS = 4               # 하위군 AUROC를 계산할 최소 클래스별 인원
PT = np.linspace(0.005, 0.30, 60)                       # decision curve 임계 확률
DRO_GRID = {'logreg': [{'C': c} for c in (0.01, 0.03, 0.1)], 'hgb': [{'depth': 2}]}
ETAS = (0.5,) if QUICK else (0.5, 1.0, 2.0)
ROUNDS = 5 if QUICK else 10

for p in __DATA__:
    if p and os.path.exists(p):
        DATA_PATH = p
        break
else:
    raise FileNotFoundError('abide.csv를 찾지 못했습니다. ABIDE_CSV 환경변수나 위 DATA 후보 경로를 확인하세요.')
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9})

# ======================= 원 노트북 코드 그대로 =======================
df_raw = pd.read_csv(DATA_PATH).replace(-9999, np.nan)

NUMERICAL_COLS = (
    ['AGE_AT_SCAN', 'HANDEDNESS_SCORES', 'FIQ', 'VIQ', 'PIQ', 'AGE_AT_MPRAGE', 'BMI']
    + [c for c in df_raw.columns if c.startswith('WISC_IV_')]
    + [c for c in df_raw.columns if c.startswith(('anat_', 'func_'))]
)
CATEGORICAL_COLS = [
    'SITE_ID', 'SEX', 'HANDEDNESS_CATEGORY', 'FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE',
    'EYE_STATUS_AT_SCAN', 'qc_rater_1', 'qc_anat_rater_2', 'qc_func_rater_2', 'qc_anat_rater_3', 'qc_func_rater_3',
]


def preprocess(df):
    # 수치형: min-max 스케일링 (NaN은 그대로 유지)
    num = df[NUMERICAL_COLS].astype(float)
    num = (num - num.min()) / (num.max() - num.min())

    # 범주형: one-hot 인코딩, 결측이면 해당 one-hot 컬럼 전체를 NaN으로
    cat_blocks = []
    for col in CATEGORICAL_COLS:
        values = df[col].astype('string')
        onehot = pd.get_dummies(values, prefix=col, dtype=float)
        onehot[values.isna().to_numpy()] = np.nan
        cat_blocks.append(onehot)

    X = pd.concat([num] + cat_blocks, axis=1)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    return X, y


def random_split(n, seed, train_ratio=0.2, val_ratio=0.2):
    perm = np.random.RandomState(seed).permutation(n)
    n_train, n_val = int(n * train_ratio), int(n * val_ratio)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def train_mlp(X_train, y_train, X_val, y_val, seed, max_epochs=1000, patience=100):
    mlp = MLPClassifier(hidden_layer_sizes=(64,), learning_rate_init=0.005, alpha=5e-4, random_state=seed)
    best_val, best_model, bad_epochs = -1, None, 0
    for epoch in range(max_epochs):
        mlp.partial_fit(X_train, y_train, classes=[0, 1])   # 1 epoch 학습
        val_acc = accuracy_score(y_val, mlp.predict(X_val))
        if val_acc > best_val:
            best_val, best_model, bad_epochs = val_acc, copy.deepcopy(mlp), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    return best_model


X, y = preprocess(df_raw)

# ======================= 입력 열과 하위군 =======================
TEST_TYPE = [c for c in X.columns if c.startswith(('FIQ_TEST_TYPE', 'VIQ_TEST_TYPE', 'PIQ_TEST_TYPE'))]
IQ_COLS = [c for c in X.columns if c in ('FIQ', 'VIQ', 'PIQ') or c.startswith('WISC_IV_')]
COLS_ALL = [c for c in X.columns if not (DROP_TEST_TYPE and c in TEST_TYPE)]
COLS_NO_IQ = [c for c in COLS_ALL if c not in IQ_COLS]
FEATS = {'ALL': COLS_ALL, 'NO_IQ': COLS_NO_IQ}

SITE = df_raw['SITE_ID'].astype(str).to_numpy()
SEX = np.where(df_raw['SEX'].to_numpy() == 2, 'F', 'M')
AGE = df_raw['AGE_AT_SCAN'].to_numpy(float)
AGEBAND = np.select([AGE <= 12, AGE <= 18], ['child', 'adolescent'], 'adult')
GROUP = np.char.add(np.char.add(SEX.astype(str), '-'), AGEBAND.astype(str))

# ======================= 모델과 검증 기반 선택 =======================
class DropEmptyColumns(BaseEstimator, TransformerMixin):
    # 학습 행에서 값이 하나도 없는 열을 뺀다 (HistGradientBoosting은 그런 열을 binning하지 못함)
    def fit(self, X, y=None):
        self.keep_ = ~np.all(np.isnan(np.asarray(X, float)), axis=0)
        return self

    def transform(self, X):
        return np.asarray(X, float)[:, self.keep_]


def make_model(family, hp, seed):
    imp = SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)
    if family == 'logreg':
        return make_pipeline(imp, StandardScaler(), LogisticRegression(C=hp['C'], max_iter=5000))
    if family == 'rf':
        return make_pipeline(imp, RandomForestClassifier(n_estimators=300 if QUICK else 500, min_samples_leaf=hp['leaf'],
                                                         max_features='sqrt', random_state=seed, n_jobs=1))
    if family == 'hgb':
        return make_pipeline(DropEmptyColumns(),
                             HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=hp['depth'],
                                                            min_samples_leaf=10, l2_regularization=1.0,
                                                            early_stopping=False, random_state=seed))
    raise ValueError(family)


GRIDS = {'logreg': [{'C': c} for c in (0.01, 0.1, 1.0)],
         'rf': [{'leaf': l} for l in ((5,) if QUICK else (3, 10))],
         'hgb': [{'depth': d} for d in ((3,) if QUICK else (2, 3))]}
FAMILIES = ['baseline', 'logreg', 'rf', 'hgb']


def fit_with_weight(model, Xt, yt, w=None):
    if w is None:
        return model.fit(Xt, yt)
    last = model.steps[-1][0] if hasattr(model, 'steps') else None
    return model.fit(Xt, yt, **({f'{last}__sample_weight': w} if last else {'sample_weight': w}))


def fit_select(family, Xtr, ytr, Xva, yva, seed, w=None, score=None):
    # 검증 세트로 hp 선택. score(p_val) -> 클수록 좋음 (기본: 검증 AUROC)
    score = score or (lambda p: roc_auc_score(yva, p))
    if family == 'baseline':
        m = train_mlp(np.nan_to_num(Xtr), ytr, np.nan_to_num(Xva), yva, seed)
        return {}, m, m.predict_proba(np.nan_to_num(Xva))[:, 1], (lambda Z, m=m: m.predict_proba(np.nan_to_num(Z))[:, 1])
    best = None
    for hp in GRIDS[family]:
        m = fit_with_weight(make_model(family, hp, seed), Xtr, ytr, w)
        p = m.predict_proba(Xva)[:, 1]
        s = score(p)
        if best is None or s > best[0]:
            best = (s, hp, m, p)
    _, hp, m, p = best
    return hp, m, p, (lambda Z, m=m: m.predict_proba(Z)[:, 1])


# ======================= 기본 실행: 5 seed × 4 계열 × {ALL, NO_IQ} =======================
def run_main(seed, family, feat):
    tr, va, _ = random_split(len(y), seed)          # 테스트 인덱스는 쓰지 않는다
    A = X[FEATS[feat]].to_numpy(float)
    hp, _, p, _ = fit_select(family, A[tr], y[tr], A[va], y[va], seed)
    return pd.DataFrame({'seed': seed, 'model': family, 'feat': feat, 'row': va, 'y': y[va], 'p': p,
                         'site': SITE[va], 'sex': SEX[va], 'ageband': AGEBAND[va], 'group': GROUP[va],
                         'hp': json.dumps(hp)})


def seed_metrics(df):
    rows = []
    for (m, ft, s), g in df.groupby(['model', 'feat', 'seed']):
        rows.append(dict(model=m, feat=ft, seed=s, auc=roc_auc_score(g.y, g.p), acc=accuracy_score(g.y, g.p > .5)))
    return pd.DataFrame(rows)


# ======================= 파트 1 함수 =======================
def site_match_table(seed):
    tr, _, _ = random_split(len(y), seed)
    d = pd.DataFrame({'site': SITE[tr], 'y': y[tr], 'fiq': df_raw['FIQ'].to_numpy(float)[tr]}).dropna()
    rows = []
    for s, g in d.groupby('site'):
        a, b = g.fiq[g.y == 0], g.fiq[g.y == 1]   # TC, ASD
        if len(a) >= 3 and len(b) >= 3:
            sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
            dd = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
        else:
            dd = np.nan
        rows.append(dict(seed=seed, site=s, d=dd, n_tc=len(a), n_asd=len(b)))
    t = pd.DataFrame(rows)
    t['design'] = np.select([t.d.abs() < D_MATCH, t.d >= D_UNMATCH], ['matched', 'unmatched'], 'other')
    t.loc[t.d.isna(), 'design'] = 'other'
    return t


def site_auc(df):
    out = []
    for (m, ft, s), g in df.groupby(['model', 'feat', 'site']):
        if g.y.nunique() == 2 and min((g.y == 1).sum(), (g.y == 0).sum()) >= 5:
            out.append(dict(model=m, feat=ft, site=s, auc=roc_auc_score(g.y, g.p), n=len(g)))
    return pd.DataFrame(out)


def design_metrics(df, match):
    m = df.merge(match[['seed', 'site', 'design']], on=['seed', 'site'], how='left').fillna({'design': 'other'})
    rows = []
    for (mod, ft, s, des), g in m.groupby(['model', 'feat', 'seed', 'design']):
        if g.y.nunique() == 2 and min((g.y == 1).sum(), (g.y == 0).sum()) >= 5:
            rows.append(dict(model=mod, feat=ft, seed=s, design=des, n=len(g), auc=roc_auc_score(g.y, g.p)))
    return pd.DataFrame(rows)


def run_subset(seed, family, mode, rep, match):
    tr, va, _ = random_split(len(y), seed)
    mt = match[match.seed == seed].set_index('site').design
    is_m = np.array([mt.get(s, 'other') == 'matched' for s in SITE[tr]])
    n = int(is_m.sum())
    if n < 30 or y[tr][is_m].sum() < 10:
        return None
    if mode == 'matched_only':
        sub = tr[is_m]
    else:
        sub = np.random.RandomState(1000 * seed + rep).choice(tr, size=n, replace=False)
    A = X[COLS_ALL].to_numpy(float)
    hp, _, p, _ = fit_select(family, A[sub], y[sub], A[va], y[va], seed)
    return pd.DataFrame({'seed': seed, 'model': family, 'feat': mode, 'rep': rep, 'n_train': n, 'row': va,
                         'y': y[va], 'p': p, 'site': SITE[va]})


def cv_gap(seed, family):
    tr, _, _ = random_split(len(y), seed)
    A, yt, g = X[COLS_ALL].to_numpy(float)[tr], y[tr], SITE[tr]
    hp = GRIDS[family][len(GRIDS[family]) // 2]       # grid 가운데 값으로 고정 (검증 세트 미사용)
    out = {}
    for name, splitter, groups in (('random', StratifiedKFold(5, shuffle=True, random_state=seed), None),
                                   ('site', GroupKFold(5), g)):
        oof = np.zeros(len(yt))
        for a, b in splitter.split(A, yt, groups):
            m = make_model(family, hp, seed).fit(A[a], yt[a])
            oof[b] = m.predict_proba(A[b])[:, 1]
        out[name] = roc_auc_score(yt, oof)
    return dict(seed=seed, model=family, **out)


# ======================= 파트 2 함수 =======================
def group_aucs(yv, pv, gv):
    out = {}
    for g in np.unique(gv):
        k = gv == g
        if min((yv[k] == 1).sum(), (yv[k] == 0).sum()) >= MIN_PER_CLASS:
            out[g] = roc_auc_score(yv[k], pv[k])
    return out


def boot_ci(yv, pv, B=300 if QUICK else 1000, seed=0):
    rng, vals = np.random.RandomState(seed), []
    for _ in range(B):
        i = rng.randint(0, len(yv), len(yv))
        if yv[i].min() != yv[i].max():
            vals.append(roc_auc_score(yv[i], pv[i]))
    return np.percentile(vals, [2.5, 97.5])


def worst_group(yv, pv, gv):
    a = group_aucs(yv, pv, gv)
    return min(a.values()) if a else np.nan


def fit_weighted(family, hp, seed, A, yt, w):
    return fit_with_weight(make_model(family, hp, seed), A, yt, w)


def group_dro(family, hp, seed, A, yt, gt, eta):
    groups = np.unique(gt)
    q = np.ones(len(groups)) / len(groups)
    n_g = np.array([(gt == g).sum() for g in groups], float)
    for _ in range(ROUNDS):
        w = np.zeros(len(yt))
        for k, g in enumerate(groups):
            w[gt == g] = q[k] / n_g[k]
        w *= len(yt) / w.sum()
        m = fit_weighted(family, hp, seed, A, yt, w)
        p = np.clip(m.predict_proba(A)[:, 1], 1e-6, 1 - 1e-6)
        loss = np.array([log_loss(yt[gt == g], p[gt == g], labels=[0, 1]) for g in groups])
        q = q * np.exp(eta * loss); q /= q.sum()
    return m, dict(zip(groups, np.round(q, 3)))


def run_dro(seed, family):
    tr, va, _ = random_split(len(y), seed)
    A = X[COLS_ALL].to_numpy(float)
    yt, gt, yv, gv = y[tr], GROUP[tr], y[va], GROUP[va]
    out = []
    n_g = pd.Series(gt).value_counts()
    w_bal = np.array([1.0 / n_g[g] for g in gt]); w_bal *= len(yt) / w_bal.sum()
    for method in ('ERM', 'balanced', 'GroupDRO'):
        best = None
        for hp in DRO_GRID[family]:
            for eta in (ETAS if method == 'GroupDRO' else (None,)):
                if method == 'GroupDRO':
                    m, q = group_dro(family, hp, seed, A[tr], yt, gt, eta)
                else:
                    m, q = fit_weighted(family, hp, seed, A[tr], yt, None if method == 'ERM' else w_bal), None
                p = m.predict_proba(A[va])[:, 1]
                wg = worst_group(yv, p, gv)
                if best is None or (np.nan_to_num(wg, nan=-1) > np.nan_to_num(best[0], nan=-1)):
                    best = (wg, hp, eta, p, q)
        wg, hp, eta, p, q = best
        out.append(dict(seed=seed, model=family, method=method, hp=json.dumps(hp), eta=eta, q=json.dumps(q),
                        auc=roc_auc_score(yv, p), acc=accuracy_score(yv, p > .5), worst_group_auc=wg,
                        **{f'auc_{k}': v for k, v in group_aucs(yv, p, gv).items()}))
    return out


# ======================= 파트 3 함수 =======================
def calib_stats(yv, pv):
    lp = np.log(np.clip(pv, 1e-6, 1 - 1e-6) / (1 - np.clip(pv, 1e-6, 1 - 1e-6)))
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], yv)
    citl = np.log(yv.mean() / (1 - yv.mean())) - lp.mean()   # calibration-in-the-large (근사)
    return dict(brier=brier_score_loss(yv, pv), slope=slope.coef_[0, 0], citl=citl)


def prior_shift(p, pi_train, pi_target):
    o = p / (1 - p) * (pi_target / (1 - pi_target)) / (pi_train / (1 - pi_train))
    return o / (1 + o)


def at_sensitivity(yv, pv, se_target):
    fpr, tpr, thr = roc_curve(yv, pv)
    k = np.argmax(tpr >= se_target)
    return tpr[k], 1 - fpr[k], thr[k]


def net_benefit(yv, p_shift, pi, pts):
    nb = []
    for pt in pts:
        pos = p_shift >= pt
        se = pos[yv == 1].mean() if (yv == 1).any() else 0
        fp = pos[yv == 0].mean() if (yv == 0).any() else 0
        nb.append(se * pi - fp * (1 - pi) * pt / (1 - pt))
    return np.array(nb)


# ======================= 결과 getter (처음 부를 때 계산, 이후 재사용) =======================
_CACHE = {}


def _cached(name, fn):
    if name not in _CACHE:
        t0 = time.time()
        print(f'[{name}] 계산 중 ...', flush=True)
        _CACHE[name] = fn()
        print(f'[{name}] 완료 ({time.time() - t0:.0f}s)', flush=True)
    return _CACHE[name]


def _compute_val():
    jobs = [(s, f, ft) for s in SEEDS for f in FAMILIES for ft in FEATS]
    V = pd.concat(Parallel(n_jobs=N_JOBS)(delayed(run_main)(*j) for j in jobs), ignore_index=True)
    V.to_csv(f'{OUT_DIR}/val_predictions.csv', index=False)
    return V


def _compute_match():
    M = pd.concat([site_match_table(s) for s in SEEDS], ignore_index=True)
    M.to_csv(f'{OUT_DIR}/site_match_index.csv', index=False)
    return M


def _compute_sub():
    match, fams = get_MATCH(), ['logreg', 'rf', 'hgb']
    jobs = [(s, f, 'matched_only', 0) for s in SEEDS for f in fams]
    jobs += [(s, f, 'random_same_n', r) for s in SEEDS for f in fams for r in range(1 if QUICK else 3)]
    parts = [d for d in Parallel(n_jobs=N_JOBS)(delayed(run_subset)(*j, match) for j in jobs) if d is not None]
    S = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    S.to_csv(f'{OUT_DIR}/subset_train_val_predictions.csv', index=False)
    return S


def _compute_cv():
    C = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(cv_gap)(s, f) for s in SEEDS for f in ['logreg', 'rf', 'hgb']))
    C['optimism'] = C.random - C.site
    C.to_csv(f'{OUT_DIR}/train_cv_site_vs_random.csv', index=False)
    return C


def _compute_dro():
    D = pd.DataFrame([r for rs in Parallel(n_jobs=N_JOBS)(delayed(run_dro)(s, f) for s in SEEDS for f in DRO_GRID)
                      for r in rs])
    D.to_csv(f'{OUT_DIR}/group_dro.csv', index=False)
    return D


def get_VAL():   return _cached('VAL: 기본 검증 예측', _compute_val)
def get_MATCH(): return _cached('MATCH: 사이트 매칭 지수', _compute_match)
def get_SUB():   return _cached('SUB: 매칭 사이트만으로 학습', _compute_sub)
def get_CV():    return _cached('CV: 학습 행 내부 CV', _compute_cv)
def get_DRO():   return _cached('DRO: Group DRO', _compute_dro)


def get_summary():
    SM = seed_metrics(get_VAL())
    return SM.groupby(['feat', 'model']).agg(auc=('auc', 'mean'), auc_sd=('auc', 'std'),
                                             acc=('acc', 'mean'), acc_sd=('acc', 'std'))


def get_DM():
    return design_metrics(get_VAL(), get_MATCH())


def get_CAL():
    V = get_VAL()
    rows = [dict(model=m, seed=s, **calib_stats(g.y.to_numpy(), g.p.to_numpy()))
            for (m, s), g in V[V.feat == 'ALL'].groupby(['model', 'seed'])]
    return pd.DataFrame(rows)


def get_OP():
    V, rows = get_VAL(), []
    for (m, s), g in V[V.feat == 'ALL'].groupby(['model', 'seed']):
        tr, _, _ = random_split(len(y), s)
        for se_t in (0.8, 0.9):
            se, sp, thr = at_sensitivity(g.y.to_numpy(), g.p.to_numpy(), se_t)
            for pi in (y[tr].mean(), TARGET_PREVALENCE):
                ppv = se * pi / (se * pi + (1 - sp) * (1 - pi))
                npv = sp * (1 - pi) / (sp * (1 - pi) + (1 - se) * pi)
                rows.append(dict(model=m, seed=s, target_sens=se_t, prevalence=round(pi, 3), sens=se, spec=sp,
                                 ppv=ppv, npv=npv, positives_per_true_case=1 / ppv))
    OP = pd.DataFrame(rows)
    OP['setting'] = np.where(OP.prevalence < .1, f'population ({TARGET_PREVALENCE:.1%})', 'ABIDE sample')
    return OP


def get_DCA():
    V, rows = get_VAL(), []
    for (m, s), g in V[V.feat == 'ALL'].groupby(['model', 'seed']):
        tr, _, _ = random_split(len(y), s)
        ps = prior_shift(np.clip(g.p.to_numpy(), 1e-6, 1 - 1e-6), y[tr].mean(), TARGET_PREVALENCE)
        for pt, nb in zip(PT, net_benefit(g.y.to_numpy(), ps, TARGET_PREVALENCE, PT)):
            rows.append(dict(model=m, seed=s, pt=pt, nb=nb))
    return pd.DataFrame(rows)


READY = True
print(f'DATA_PATH={DATA_PATH}  QUICK={QUICK}  N_JOBS={N_JOBS}  RUN_TEST={RUN_TEST}  OUT_DIR={OUT_DIR}')
print('X', X.shape, ' ASD', int(y.sum()), ' TC', int((1 - y).sum()), ' | features', {k: len(v) for k, v in FEATS.items()},
      ' | dropped test-type columns:', len(TEST_TYPE) if DROP_TEST_TYPE else 0)
print('groups', pd.Series(GROUP).value_counts().to_dict())
""".replace('__NJOBS__', NJOBS_CODE).replace('__DATA__', DATA_CANDIDATES), guard=False)

md(r"""
## 2. 기본 실행: 5 seed × 4 계열 × {ALL, NO_IQ}

이후 모든 파트가 이 검증 예측표 `VAL`을 쓴다. 한 행은 (seed, 계열, 입력, 검증 피험자 1명)이다.
""")
code(r"""
VAL = get_VAL()
get_summary().round(3)
""")

# ---------------------------------------------------------------- PART 1
md(r"""
---
## 파트 1. IQ 신호는 진짜인가, 모집 설계의 산물인가?

### 배경
- ABIDE는 사이트마다 대조군 모집 기준이 달랐다 (ABIDE 사이트별 문서; 팀 `leakage_note.md`에 정리).
  - Pittsburgh는 대조군을 ASD와 FIQ 12점 이내로 매칭했다.
  - Caltech는 ASD에만 FIQ < 80 제외 기준을 적용했다.
  - KKI는 ASD에 더 느슨한 IQ 기준을 썼다.
- IQ로 매칭한 사이트에서는 IQ가 진단을 구별할 수 없다. 매칭하지 않은 사이트에서는 IQ 차이가 모집 정책을 그대로 반영한다.
- 일반적으로 case-control 설계는 진단 정확도를 과대추정한다 (Lijmer 1999; Rutjes 2006).

### 사이트 매칭 지수 (학습 행으로만)
- 각 seed의 **학습 행**에서 사이트별 FIQ 표준화 차이 $d = (\bar x_{TC} - \bar x_{ASD}) / s_{pooled}$를 계산한다. 두 군 모두 FIQ 관측이 3명 이상인 사이트만 계산한다.
- $|d| <$ `D_MATCH`이면 **매칭**, $d \ge$ `D_UNMATCH`이면 **비매칭**(TC의 IQ가 더 높음), 나머지는 **중간/미상**으로 둔다.
- 검증 라벨은 매칭 판정에 쓰지 않는다. 학습 행이 사이트당 11명 안팎이라 $d$는 seed마다 흔들린다. 그래서 아래에서 seed별 판정과 그 일치도를 함께 본다.
""")
code(r"""
MATCH = get_MATCH()
piv = MATCH.pivot(index='site', columns='seed', values='design')
piv['agree'] = piv.apply(lambda r: r.value_counts().iloc[0] / len(r), axis=1)
piv.join(MATCH.groupby('site').d.mean().rename('mean_d').round(2)).sort_values('mean_d')
""")

md(r"""
### 1-a. 사이트별 검증 AUROC와 매칭 지수의 관계

사이트마다 검증 예측을 seed 전체에서 모아 AUROC를 계산하고, 그 값이 사이트의 IQ 차이 $d$와 함께 움직이는지 본다.
- 한 피험자가 여러 seed의 검증 세트에 들어갈 수 있으므로 이 그림은 **기술 통계**다.
- IQ가 주 신호라면 $d$가 큰 사이트일수록 AUROC가 높을 것이다.
""")
code(r"""
SA = site_auc(get_VAL()).merge(get_MATCH().groupby('site').d.mean().rename('mean_d').reset_index(), on='site', how='left')
SA.to_csv(f'{OUT_DIR}/site_auc.csv', index=False)
fig, axes = plt.subplots(1, len(FAMILIES), figsize=(3.2 * len(FAMILIES), 3), sharey=True)
for ax, m in zip(axes, FAMILIES):
    for ft, mk in (('ALL', 'o'), ('NO_IQ', 'x')):
        g = SA[(SA.model == m) & (SA.feat == ft)].dropna(subset=['mean_d'])
        rho = spearmanr(g.mean_d, g.auc).statistic if len(g) > 3 else np.nan
        ax.scatter(g.mean_d, g.auc, marker=mk, s=18, label=f'{ft} (ρ={rho:.2f})')
    ax.axhline(.5, c='grey', lw=.6); ax.set_title(m); ax.set_xlabel('site FIQ gap d (train rows)')
    ax.legend(fontsize=7)
axes[0].set_ylabel('site val AUROC (pooled over seeds)')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig1a_site_auc_vs_d.png', dpi=200); plt.show()
""")

md(r"""
### 1-b. 매칭 사이트 vs 비매칭 사이트의 검증 성능 (seed별)

각 seed의 검증 행을, 그 seed의 학습 행으로 판정한 사이트 유형으로 나눈다. `NO_IQ`의 성능이 매칭 사이트에서 유지된다면 IQ 밖의 신호가 있다는 뜻이다.
""")
code(r"""
DM = get_DM()
DM.to_csv(f'{OUT_DIR}/design_auc_by_seed.csv', index=False)
tab = DM.groupby(['feat', 'model', 'design']).agg(auc=('auc', 'mean'), sd=('auc', 'std'), n=('n', 'mean'), seeds=('seed', 'nunique'))
tab.unstack('design').round(3)
""")

md(r"""
### 1-c. 매칭 사이트의 학습 행만으로 학습하기

- **처리군**: 각 seed의 학습 행 중 매칭 사이트 피험자만 남긴다. 분할은 이미 끝난 뒤이므로 규칙 1을 지킨다.
  - 이 모델은 "IQ 차이가 모집으로 만들어지지 않은 표본"에서 배운다.
- **대조군**: 같은 인원을 학습 행 전체에서 무작위로 뽑아 학습한다 (3회 반복). 인원이 줄어드는 효과를 통제하기 위해서다.
- 두 모델을 모든 검증 행, 그리고 사이트 유형별 검증 행에서 비교한다.
  - 매칭 학습 모델이 비매칭 사이트에서도 덜 떨어진다면, 그 모델은 모집 설계에 덜 의존하는 신호를 배운 것이다.
- 매칭 사이트 학습 행이 30명 미만이거나 ASD가 10명 미만인 seed는 건너뛴다.
""")
code(r"""
SUB = get_SUB()
if len(SUB):
    allv = SUB.groupby(['model', 'feat', 'seed', 'rep']).apply(lambda g: roc_auc_score(g.y, g.p)).rename('auc').reset_index()
    print('all validation rows:')
    display(allv.groupby(['model', 'feat']).auc.agg(['mean', 'std']).unstack().round(3))
    print('by site design:')
    display(design_metrics(SUB, get_MATCH()).groupby(['model', 'feat', 'design']).auc.mean().unstack().round(3))
    print('training size per seed:', SUB.groupby('seed').n_train.first().to_dict())
else:
    print('매칭 사이트 학습 행이 충분한 seed가 없습니다.')
""")

md(r"""
### 1-d. 학습 행 안에서의 site-grouped CV vs 무작위 CV

검증·테스트 행을 쓰지 않고, **학습 행 222명만으로** 두 CV를 비교한다.
- 무작위 stratified 5-fold와 사이트 단위 GroupKFold의 AUROC를 비교한다.
- 그 차이는 "같은 사이트가 학습과 평가에 섞여 있어서 생기는 낙관"의 추정치다 (Traut 2022의 dataset shift 문제).
""")
code(r"""
get_CV().groupby('model')[['random', 'site', 'optimism']].agg(['mean', 'std']).round(3)
""")

# ---------------------------------------------------------------- PART 2
md(r"""
---
## 파트 2. 성별 × 연령대 하위군 일반성과 Group DRO

### 배경
- ABIDE의 여성은 164명(15%)이다.
- 자폐 여성은 위장(camouflaging) 때문에 핵심 특징이 덜 드러난다는 "여성 자폐 표현형" 연구가 있다. 2025년 메타분석은 진단 절차가 남성 쪽으로 편향되어 있다고 결론지었다.
- 연령에 따라서도 IQ 프로파일이 달라진다 (Mayes & Calhoun 2003; Joseph 2002).
- TRIPOD+AI(2024)는 공정성을 위해 쓴 접근을 보고하라고 권고한다.

### 방법
- **그룹**: 성별(M/F) × 연령대(child ≤ 12, adolescent 12–18, adult > 18) = 6개.
- **2-a.** 기본 실행의 그룹별 검증 AUROC. seed별 값의 평균과, seed를 모은 예측의 부트스트랩 95% CI를 본다.
- **2-b. Group DRO** (Sagawa 2020): 그룹 손실의 최댓값을 줄이도록 그룹 가중치 $q_g$를 지수 갱신한다.
  - 갱신 식: $q_g \leftarrow q_g \exp(\eta\, \ell_g)$, 표본 가중치 $w_i = q_{g(i)} / n_{g(i)}$.
  - 강한 정규화를 함께 쓴다(논문 권고). logreg는 C를 작게, hgb는 depth 2를 쓴다.
  - 비교 대상은 ERM(가중치 없음)과 그룹 균형 가중치(1 / n_g)다.
  - 선택 기준(η, C)은 **검증 worst-group AUROC**다. 그룹당 각 클래스가 `MIN_PER_CLASS`(4)명 이상인 그룹만 센다.
""")
code(r"""
V = get_VAL()
V = V[V.feat == 'ALL']
rows = []
for (m, s), g in V.groupby(['model', 'seed']):
    for grp, a in group_aucs(g.y.to_numpy(), g.p.to_numpy(), g.group.to_numpy()).items():
        rows.append(dict(model=m, seed=s, group=grp, auc=a, n=int((g.group == grp).sum())))
GA = pd.DataFrame(rows)

ci_rows = []
for (m, grp), g in V.groupby(['model', 'group']):
    if g.y.nunique() == 2:
        lo, hi = boot_ci(g.y.to_numpy(), g.p.to_numpy())
        ci_rows.append(dict(model=m, group=grp, pooled_auc=roc_auc_score(g.y, g.p), ci_lo=lo, ci_hi=hi,
                            n_pooled=len(g), asd_rate=g.y.mean()))
GCI = pd.DataFrame(ci_rows).merge(GA.groupby(['model', 'group']).auc.agg(seed_mean='mean', seeds='count').reset_index(),
                                  on=['model', 'group'], how='left')
GCI.to_csv(f'{OUT_DIR}/subgroup_auc.csv', index=False)
display(GCI.pivot(index='group', columns='model', values='pooled_auc').round(3))

fig, ax = plt.subplots(figsize=(8, 3.2))
order = sorted(GCI.group.unique())
for k, m in enumerate(FAMILIES):
    g = GCI[GCI.model == m].set_index('group').reindex(order)
    xs = np.arange(len(order)) + (k - 1.5) * 0.18
    ax.errorbar(xs, g.pooled_auc, yerr=[g.pooled_auc - g.ci_lo, g.ci_hi - g.pooled_auc], fmt='o', ms=3, capsize=2, label=m)
ax.axhline(.5, c='grey', lw=.6); ax.set_xticks(range(len(order)))
ax.set_xticklabels([f'{o}\n(n={int(GCI[GCI.group == o].n_pooled.iloc[0])})' for o in order], fontsize=8)
ax.set_ylabel('val AUROC, pooled over seeds (95% bootstrap CI)'); ax.legend(ncol=4, fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig2a_subgroup_auc.png', dpi=200); plt.show()
""")
code(r"""
DRO = get_DRO()
display(DRO.groupby(['model', 'method'])[['auc', 'worst_group_auc', 'acc']].agg(['mean', 'std']).round(3))

# ERM 대비 차이 (seed 짝지음)
rows = []
for m in DRO.model.unique():
    e = DRO[(DRO.model == m) & (DRO.method == 'ERM')].set_index('seed')
    for meth in ('balanced', 'GroupDRO'):
        d = DRO[(DRO.model == m) & (DRO.method == meth)].set_index('seed')
        for metric in ('auc', 'worst_group_auc'):
            diff = (d[metric] - e[metric]).dropna()
            rows.append(dict(model=m, method=meth, metric=metric, diff=diff.mean(), seeds_up=int((diff > 0).sum()),
                             n=len(diff), p=ttest_rel(d.loc[diff.index, metric], e.loc[diff.index, metric]).pvalue if len(diff) > 1 else np.nan))
pd.DataFrame(rows).round(3)
""")

# ---------------------------------------------------------------- PART 3
md(r"""
---
## 파트 3. 실제 유병률에서의 임상 유용성

### 배경
- ABIDE 학습 표본은 ASD가 약 48%다.
- 실제 유병률은 미국 ADDM 2022년 8세 아동 기준 **3.2% (31명 중 1명)**이다 (Shaw et al., MMWR 2025).
- 같은 민감도·특이도라도 유병률이 낮으면 양성예측도(PPV)가 급격히 떨어진다.
- decision curve analysis(Vickers & Elkin 2006)는 임계 확률 $p_t$마다 순이익(net benefit)을 계산해 "모두 의뢰", "아무도 의뢰 안 함"과 비교한다.

### 방법 (검증 예측만 사용, 새 학습 없음)
- **3-a. 보정(calibration).** Brier 점수, calibration intercept·slope, reliability diagram.
- **3-b. 사전확률 이동(prior shift).**
  - 식: $\text{odds}' = \text{odds} \times \frac{\pi'/(1-\pi')}{\pi/(1-\pi)}$. $\pi$는 seed의 학습 행 ASD 비율, $\pi' =$ `TARGET_PREVALENCE`다.
  - 그다음 민감도 0.8과 0.9가 되는 임계값에서 특이도, 실제 유병률에서의 PPV·NPV, 그리고 ASD 1명을 찾기 위해 양성으로 판정되는 인원을 본다.
- **3-c. Decision curve.** 대상 유병률에서 $NB(p_t) = \text{Se}(p_t)\,\pi' - (1-\text{Sp}(p_t))(1-\pi')\frac{p_t}{1-p_t}$를 계산한다.
  - Se와 Sp는 재보정된 확률에 $p_t$를 적용해 검증 행에서 구한다.
  - 유병률을 바꿔도 Se와 Sp는 그대로라고 가정한다(spectrum이 같다는 가정). 이 가정 자체가 파트 1의 질문이다.
""")
code(r"""
CAL = get_CAL()
CAL.to_csv(f'{OUT_DIR}/calibration.csv', index=False)
display(CAL.groupby('model')[['brier', 'slope', 'citl']].agg(['mean', 'std']).round(3))

V = get_VAL()
fig, axes = plt.subplots(1, len(FAMILIES), figsize=(3 * len(FAMILIES), 2.9), sharey=True)
for ax, m in zip(axes, FAMILIES):
    g = V[(V.feat == 'ALL') & (V.model == m)]
    bins = np.quantile(g.p, np.linspace(0, 1, 11)); idx = np.clip(np.digitize(g.p, bins[1:-1]), 0, 9)
    t = g.assign(b=idx).groupby('b').agg(pm=('p', 'mean'), ym=('y', 'mean'))
    ax.plot([0, 1], [0, 1], c='grey', lw=.6); ax.plot(t.pm, t.ym, 'o-', ms=3); ax.set_title(m)
    ax.set_xlabel('predicted P(ASD)')
axes[0].set_ylabel('observed ASD rate (val, pooled)')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig3a_calibration.png', dpi=200); plt.show()
""")
code(r"""
OP = get_OP()
OP.to_csv(f'{OUT_DIR}/operating_points.csv', index=False)
display(OP.groupby(['setting', 'target_sens', 'model'])[['sens', 'spec', 'ppv', 'npv', 'positives_per_true_case']].mean().round(3))

# PPV를 유병률의 함수로 (민감도 0.8 운영점, seed 평균 Se/Sp)
prev = np.linspace(0.005, 0.5, 200)
fig, ax = plt.subplots(figsize=(5, 3.2))
for m in FAMILIES:
    o = OP[(OP.model == m) & (OP.target_sens == 0.8)].groupby('seed')[['sens', 'spec']].first().mean()
    ax.plot(prev, o.sens * prev / (o.sens * prev + (1 - o.spec) * (1 - prev)), label=f'{m} (Se {o.sens:.2f}, Sp {o.spec:.2f})')
ax.axvline(TARGET_PREVALENCE, c='k', ls='--', lw=.8); ax.text(TARGET_PREVALENCE, .9, ' 3.2% (CDC 2025)', fontsize=7)
ax.axvline(0.48, c='grey', ls=':', lw=.8); ax.text(0.48, .1, 'ABIDE ', ha='right', fontsize=7)
ax.set_xscale('log'); ax.set_xlabel('prevalence'); ax.set_ylabel('PPV at sensitivity 0.8'); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig3b_ppv_vs_prevalence.png', dpi=200); plt.show()
""")
code(r"""
DCA = get_DCA()
DCA.to_csv(f'{OUT_DIR}/decision_curve.csv', index=False)

fig, ax = plt.subplots(figsize=(5.5, 3.4))
for m in FAMILIES:
    g = DCA[DCA.model == m].groupby('pt').nb.mean()
    ax.plot(g.index, g.values * 1000, label=m)
treat_all = TARGET_PREVALENCE - (1 - TARGET_PREVALENCE) * PT / (1 - PT)
ax.plot(PT, treat_all * 1000, 'k--', lw=.8, label='refer all'); ax.axhline(0, c='grey', lw=.8, label='refer none')
ax.set_ylim(-5, TARGET_PREVALENCE * 1000 * 1.1); ax.set_xlabel('threshold probability $p_t$')
ax.set_ylabel(f'net benefit per 1,000 (prevalence {TARGET_PREVALENCE:.1%})'); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig3c_decision_curve.png', dpi=200); plt.show()

best = DCA.groupby(['model', 'pt']).nb.mean().reset_index()
default = np.maximum(0, TARGET_PREVALENCE - (1 - TARGET_PREVALENCE) * best.pt / (1 - best.pt))
best['gain'] = best.nb - default          # 두 기본 전략 중 나은 쪽 대비 추가 순이익
best.to_csv(f'{OUT_DIR}/decision_curve_gain.csv', index=False)
print('추가 순이익 = 모델 NB − max(모두 의뢰, 아무도 안 함), 1,000명당 (seed 평균)')
for m, g in best.groupby('model'):
    ok = g[g.gain > 0]
    k = g.gain.idxmax()
    print(f'  {m:8s} 이득 구간 p_t:', f'{ok.pt.min():.3f}–{ok.pt.max():.3f}' if len(ok) else '없음',
          f'| 최대 추가 이득 {g.gain.max() * 1000:.2f}/1000 (p_t={g.pt[k]:.3f})')
""")

md(r"""
---
## 요약 표 저장
""")
code(r"""
CAL = get_CAL()
summary_out = {
    'main_val': get_summary().reset_index().to_dict('records'),
    'design_auc': get_DM().groupby(['feat', 'model', 'design']).auc.mean().reset_index().to_dict('records'),
    'train_cv_optimism': get_CV().groupby('model').optimism.mean().to_dict(),
    'group_dro': get_DRO().groupby(['model', 'method'])[['auc', 'worst_group_auc']].mean().reset_index().to_dict('records'),
    'calibration': CAL.groupby('model')[['brier', 'slope', 'citl']].mean().reset_index().to_dict('records'),
    'settings': dict(QUICK=QUICK, SEEDS=SEEDS, DROP_TEST_TYPE=DROP_TEST_TYPE, D_MATCH=D_MATCH, D_UNMATCH=D_UNMATCH,
                     TARGET_PREVALENCE=TARGET_PREVALENCE),
}
with open(f'{OUT_DIR}/summary.json', 'w') as f:
    json.dump(summary_out, f, indent=1, default=float)
print('saved to', OUT_DIR, sorted(os.listdir(OUT_DIR)))
""")

md(r"""
---
## (최종 보고 전용) 테스트 세트 평가

**12/7 최종 평가 때 한 번만** 환경변수 `NB_RUN_TEST=1`로 실행한다 (또는 [1] 셀에서 `RUN_TEST = True`로 바꾼 뒤 [1]부터 다시 실행).
- 하이퍼파라미터는 검증 세트로 고른 값을 그대로 쓴다.
- 모델은 학습 세트로만 학습한다.
- 테스트 결과를 보고 무언가를 다시 고르는 일은 하지 않는다.
""")
code(r"""
if RUN_TEST:
    rows = []
    A = X[COLS_ALL].to_numpy(float)
    for s in SEEDS:
        tr, va, te = random_split(len(y), s)
        for fam in FAMILIES:
            hp, m, _, predict = fit_select(fam, A[tr], y[tr], A[va], y[va], s)
            p = predict(A[te])
            rows.append(dict(seed=s, model=fam, hp=json.dumps(hp), test_auc=roc_auc_score(y[te], p),
                             test_acc=accuracy_score(y[te], p > .5),
                             **{f'auc_{k}': v for k, v in group_aucs(y[te], p, GROUP[te]).items()}))
    TEST = pd.DataFrame(rows)
    TEST.to_csv(f'{OUT_DIR}/TEST_results.csv', index=False)
    display(TEST.groupby('model')[['test_auc', 'test_acc']].agg(['mean', 'std']).round(3))
else:
    print('RUN_TEST=False: 테스트 세트는 사용하지 않았습니다.')
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, sys.argv[1])
print('wrote', sys.argv[1], len(cells), 'cells')
