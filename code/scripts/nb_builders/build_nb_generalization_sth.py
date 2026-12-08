"""Build notebooks/generalization_study_sth.ipynb: ideas 1-3 rerun on soyeon's leak-free S+T+H ensemble.

Run:  python build_nb_generalization_sth.py <out.ipynb>
"""
import os
import sys

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nb_common import DATA_CANDIDATES, ENV_CODE, ENV_MD, GUARD, NJOBS_CODE  # noqa: E402

STH_SRC = open(os.path.join(HERE, 'sth_lib.py')).read()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))


def code(s, guard=True):
    cells.append(nbf.v4.new_code_cell(((GUARD + '\n') if guard else '') + s.strip('\n')))


md(r"""
# 일반화 연구 v2: 소연 방식(leak-free S + T + H)으로 성능을 올린 뒤 다시 묻기

**AI Lab Final Project, Option 3 — 조명희 (branch `myeonghee`)**

`generalization_study.ipynb`(v1)는 단순 모델(MLP·logreg·RF·HGB, 검증 AUROC .57–.63)로 세 질문을 던졌다. 이 v2는 모델을 **팀 최고 모델**로 바꾸고 같은 질문을 다시 던진다.

### 모델: 소연 방식 = 팀 test 후보 (c)
- 입력은 **leak-free** 표다. 학습 행으로 찾은 "진단에 따라 측정 여부·검사 종류가 갈린 사이트 × 열"을 비우고, IQ 검사 종류 열을 뺀다 (`leakage_note.md`).
- 네 멤버의 순위 평균, 가중치 1/4씩 (가중치는 미리 고정, 검증으로 고르지 않음):

| 멤버 | 내용 | 근거 노트 |
|---|---|---|
| **S** `glm` | 이차 IQ GLM (VIQ, FIQ, PIQ, 평균 FD + VIQ², FIQ², VIQ·FIQ) 12개 변형의 평균: F1/F3 × median/MICE-clip/MI5 × 없음/ComBat | `stats_classical_note` |
| **T** `pat` | 결측 패턴별 GLM (Mercaldo & Blume 2020): 같은 변수가 관측된 학습 행으로 다시 적합, 대치 없음 | `leakfree_rerun_note` §3b |
| `rf` | final-RF 레시피: F3 + MissForest + IQ 편차 특성, RF(leaf 5, sqrt, max_samples .5, entropy) — 팀 후보 (b) | `rf_focus_note` |
| **H** | 사이트 계층 가우시안 생성 모델: 사이트 offset을 부분 풀링, 결측은 적분으로 처리 | `leakfree_rerun_note` §3e |

- 코드는 soyeon 브랜치 `scripts/`에서 **그대로** 옮겼다. 저장된 팀 예측과 멤버별로 같은 값(차이 < 10⁻⁶)이고, 검증 AUROC .685를 재현한다.

### 이 노트북에서 새로 더한 것 (소연 방식 위에)
- **개인 단위 점수 + 보정 확률.** 팀 방식은 검증 행끼리 순위를 매긴다. 여기서는 각 멤버 점수를 학습 행 **OOF 점수 분포**에 대한 순위로 바꾸고, 학습 행 OOF로 Platt 보정한다.
  - 그래서 새 피험자 한 명도 따로 점수를 받고, 확률(→ 정확도, PPV, decision curve)을 쓸 수 있다.
  - 검증·테스트 행은 보정에 쓰지 않는다.
- 파트 1–3(모집 설계, 성별×연령 하위군, 실제 유병률)을 이 모델에 다시 적용한다.

### 규칙 (원 노트북 `Medical_Classification.ipynb`)
1. 분할은 `random_split(len(y), seed)`, seed 0–4. 행 선택(1-c)은 분할 뒤 학습 행 안에서만 한다.
2. 선택은 검증으로만 한다. 이 노트북은 검증으로 아무것도 고르지 않는다 (가중치·하이퍼파라미터는 고정이거나 학습 행 OOF로 정함). 테스트는 맨 끝 `RUN_TEST` 셀에서만 쓴다.
3. 최종 모델은 학습 세트로만 학습한다.

### 실행
- **[0] → [1]을 먼저** 실행하면 그 뒤 셀은 어떤 순서로 실행해도 된다.
- 가장 무거운 단계는 `get_PRED()`다 (5 seed × (검증 1 + OOF 5) 적합). CPU 8개 기준 수 분, 2개면 10분 안팎.
- 빠른 점검: `NB_QUICK=1` (seed 2개, 나무 수·MI 수 축소).
""")

md(ENV_MD)
code(ENV_CODE, guard=False)

md(r"""
## 1. 준비: 소연 방식 코드, 원 노트북 코드, 분석 함수 (모두 이 셀 하나에)
""")
code(STH_SRC + r"""

# ===================================================================================================
# 이 노트북의 설정과 원 노트북 코드
# ===================================================================================================
import os, copy, json, time, warnings
import matplotlib
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy.stats import spearmanr, ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('PYTHONWARNINGS', 'ignore')
try:
    display
except NameError:
    display = print

QUICK = os.environ.get('NB_QUICK', '0') == '1'
__NJOBS__
RUN_TEST = os.environ.get('NB_RUN_TEST', '0') == '1'
OUT_DIR = os.environ.get('NB_OUT', 'results/generalization_sth')
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]
N_TREES = 200 if QUICK else 1000
N_MI = 2 if QUICK else 5           # 팀 방식은 5 (QUICK에서만 줄임)
TARGET_PREVALENCE = 0.032
D_MATCH, D_UNMATCH = 0.3, 0.5
MIN_PER_CLASS = 4
PT = np.linspace(0.005, 0.30, 60)
RUN_CV_GAP = not QUICK       # 1-d (학습 행 안 site CV): OOF와 같은 만큼 더 걸린다

for p in __DATA__:
    if p and os.path.exists(p):
        DATA_PATH = p
        break
else:
    raise FileNotFoundError('abide.csv를 찾지 못했습니다. ABIDE_CSV 환경변수나 위 DATA 후보 경로를 확인하세요.')
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9})

# ---- 원 노트북 코드 그대로 ----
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
    num = df[NUMERICAL_COLS].astype(float)
    num = (num - num.min()) / (num.max() - num.min())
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
        mlp.partial_fit(X_train, y_train, classes=[0, 1])
        val_acc = accuracy_score(y_val, mlp.predict(X_val))
        if val_acc > best_val:
            best_val, best_model, bad_epochs = val_acc, copy.deepcopy(mlp), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    return best_model


X, y = preprocess(df_raw)
SITE = df_raw['SITE_ID'].astype(str).to_numpy()
SEX = np.where(df_raw['SEX'].to_numpy() == 2, 'F', 'M')
AGE = df_raw['AGE_AT_SCAN'].to_numpy(float)
AGEBAND = np.select([AGE <= 12, AGE <= 18], ['child', 'adolescent'], 'adult')
GROUP = np.char.add(np.char.add(SEX.astype(str), '-'), AGEBAND.astype(str))

# ---- 비교 모델 ----
FAMILIES = {'RF (b)': ['rf'], 'S+T (a)': ['glm', 'pat', 'rf'], 'S+T+H (c)': ['glm', 'pat', 'rf', 'H']}
MODELS = ['baseline (leak-free)'] + list(FAMILIES)       # 파트 2·3의 비교 대상 (보정 확률)
IQ_PREFIX = ('FIQ', 'VIQ', 'PIQ', 'WISC_IV_')


def baseline_leakfree(seed, pred_kind='val'):
    # 원 노트북 baseline (0 채움 + MLP)을 같은 leak-free 입력에: 규칙은 학습 행으로, 검사 종류 열 제거
    tr, va, te = random_split(len(y), seed)
    d = sth_leakfree_df(df_raw, y, tr)
    Xd, _ = preprocess(d)
    Xd = Xd[[c for c in Xd.columns if not c.startswith(STH_TT)]].fillna(0.0).to_numpy()
    m = train_mlp(Xd[tr], y[tr], Xd[va], y[va], seed)
    return m.predict_proba(Xd[va if pred_kind == 'val' else te])[:, 1]


def rf_no_iq(ctx, fit_rows, pred_rows, seed):
    # 파트 1 비교용: final-RF 레시피에서 IQ 관련 열(값, 파생, 결측 표시)과 IQ 편차 특성을 모두 뺀 것
    X3, cols3 = ctx['F3']
    keep = [j for j, c in enumerate(cols3)
            if not (c[5:] if c.startswith('MISS_') else c).startswith(IQ_PREFIX)]
    Xk = X3[:, keep]
    Xi = sth_apply_imputer(sth_fit_imputer(Xk[fit_rows], 'missforest'), Xk, 'missforest')
    rf = RandomForestClassifier(N_TREES, min_samples_leaf=5, max_features='sqrt', max_samples=0.5,
                                criterion='entropy', random_state=seed, n_jobs=1).fit(Xi[fit_rows], ctx['y'][fit_rows])
    return rf.predict_proba(Xi[pred_rows])[:, 1]


def member_job(seed, kind, k=None, rows=None):
    # 한 번의 적합: 학습 행(또는 그 일부)으로 네 멤버를 적합하고 pred 행을 예측
    warnings.filterwarnings('ignore')
    tr, va, te = random_split(len(y), seed)
    ctx = sth_context(df_raw, y, tr)
    if kind == 'val':
        fit, pred = tr, va
    elif kind == 'test':
        fit, pred = tr, te
    elif kind == 'oof':
        a, b = sth_folds(y[tr], seed)[k]
        fit, pred = tr[a], tr[b]
    elif kind == 'sitecv':
        a, b = list(GroupKFold(5).split(tr, y[tr], SITE[tr]))[k]
        fit, pred = tr[a], tr[b]
    elif kind == 'sub':
        fit, pred = rows, va
    elif kind == 'noiq':
        return (seed, kind, k), va, {'rf_noIQ': rf_no_iq(ctx, tr, va, seed)}
    else:
        raise ValueError(kind)
    return (seed, kind, k), pred, sth_members(ctx, fit, pred, seed, N_TREES, N_MI)


def ecdf_rank(ref, v):
    r = np.sort(ref)
    return (np.searchsorted(r, v, 'left') + np.searchsorted(r, v, 'right')) / (2 * len(r))


def _logit(s):
    s = np.clip(s, 1e-3, 1 - 1e-3)
    return np.log(s / (1 - s))


def ensemble_prob(members, O, Vd, ytr):
    # 개인 단위 점수: 멤버 점수를 학습 행 OOF 분포에 대한 순위로 바꿔 평균 → 학습 행 OOF로 Platt 보정
    s_oof = np.mean([sth_rank(O[m]) for m in members], 0)
    s_new = np.mean([ecdf_rank(O[m], Vd[m]) for m in members], 0)
    cal = LogisticRegression(C=1e6).fit(_logit(s_oof)[:, None], ytr)
    return cal.predict_proba(_logit(s_new)[:, None])[:, 1]


# ---- 파트 1–3 함수 (v1과 같음) ----
def site_match_table(seed):
    tr, _, _ = random_split(len(y), seed)
    d = pd.DataFrame({'site': SITE[tr], 'y': y[tr], 'fiq': df_raw['FIQ'].to_numpy(float)[tr]}).dropna()
    rows = []
    for s, g in d.groupby('site'):
        a, b = g.fiq[g.y == 0], g.fiq[g.y == 1]
        if len(a) >= 3 and len(b) >= 3:
            sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
            dd = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
        else:
            dd = np.nan
        rows.append(dict(seed=seed, site=s, d=dd))
    t = pd.DataFrame(rows)
    t['design'] = np.select([t.d.abs() < D_MATCH, t.d >= D_UNMATCH], ['matched', 'unmatched'], 'other')
    t.loc[t.d.isna(), 'design'] = 'other'
    return t


def site_auc(df):
    out = []
    for (m, s), g in df.groupby(['model', 'site']):
        if g.y.nunique() == 2 and min((g.y == 1).sum(), (g.y == 0).sum()) >= 5:
            out.append(dict(model=m, site=s, auc=roc_auc_score(g.y, g.p), n=len(g)))
    return pd.DataFrame(out)


def design_metrics(df, match):
    m = df.merge(match[['seed', 'site', 'design']], on=['seed', 'site'], how='left').fillna({'design': 'other'})
    rows = []
    for (mod, s, des), g in m.groupby(['model', 'seed', 'design']):
        if g.y.nunique() == 2 and min((g.y == 1).sum(), (g.y == 0).sum()) >= 5:
            rows.append(dict(model=mod, seed=s, design=des, n=len(g), auc=roc_auc_score(g.y, g.p)))
    return pd.DataFrame(rows)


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


def calib_stats(yv, pv):
    lp = _logit(pv)
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], yv)
    citl = np.log(yv.mean() / (1 - yv.mean())) - lp.mean()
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
        nb.append(pos[yv == 1].mean() * pi - pos[yv == 0].mean() * (1 - pi) * pt / (1 - pt))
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


def _compute_pred():
    jobs = [(s, 'val', None) for s in SEEDS] + [(s, 'oof', k) for s in SEEDS for k in range(5)] \
        + [(s, 'noiq', None) for s in SEEDS]
    res = Parallel(n_jobs=N_JOBS)(delayed(member_job)(*j) for j in jobs)
    base = Parallel(n_jobs=N_JOBS)(delayed(baseline_leakfree)(s) for s in SEEDS)
    P = {}
    for s, b in zip(SEEDS, base):
        tr, va, _ = random_split(len(y), s)
        P[s] = dict(tr=tr, va=va, val={}, oof={m: np.zeros(len(tr)) for m in STH_MEMBERS}, baseline=b)
    for (s, kind, k), pred, out in res:
        if kind == 'val':
            P[s]['val'] = out
        elif kind == 'noiq':
            P[s]['rf_noIQ'] = out['rf_noIQ']
        else:
            b = sth_folds(y[P[s]['tr']], s)[k][1]
            for m in STH_MEMBERS:
                P[s]['oof'][m][b] = out[m]
    return P


def _compute_val():
    rows = []
    for s, R in get_PRED().items():
        tr, va = R['tr'], R['va']
        preds = {'baseline (leak-free)': R['baseline'], 'RF no-IQ': R['rf_noIQ']}
        for name, mem in FAMILIES.items():
            preds[name] = ensemble_prob(mem, R['oof'], R['val'], y[tr])
        for name, p in preds.items():
            rows.append(pd.DataFrame({'seed': s, 'model': name, 'row': va, 'y': y[va], 'p': p, 'site': SITE[va],
                                      'sex': SEX[va], 'ageband': AGEBAND[va], 'group': GROUP[va]}))
    V = pd.concat(rows, ignore_index=True)
    V.to_csv(f'{OUT_DIR}/val_predictions.csv', index=False)
    return V


def _compute_match():
    M = pd.concat([site_match_table(s) for s in SEEDS], ignore_index=True)
    M.to_csv(f'{OUT_DIR}/site_match_index.csv', index=False)
    return M


def _compute_sub():
    match, jobs = get_MATCH(), []
    for s in SEEDS:
        tr, _, _ = random_split(len(y), s)
        mt = match[match.seed == s].set_index('site').design
        is_m = np.array([mt.get(x, 'other') == 'matched' for x in SITE[tr]])
        n = int(is_m.sum())
        if n < 30 or y[tr][is_m].sum() < 10:
            continue
        jobs.append((s, 'sub', ('matched_only', 0, n), tr[is_m]))
        for r in range(1 if QUICK else 3):
            jobs.append((s, 'sub', ('random_same_n', r, n), np.random.RandomState(1000 * s + r).choice(tr, n, replace=False)))
    res = Parallel(n_jobs=N_JOBS)(delayed(member_job)(*j) for j in jobs)
    rows = []
    for (s, _, (mode, rep, n)), va, out in res:
        rows.append(dict(seed=s, mode=mode, rep=rep, n_train=n,
                         auc=roc_auc_score(y[va], np.mean([sth_rank(out[m]) for m in STH_MEMBERS], 0)),
                         **{f'auc_{m}': roc_auc_score(y[va], out[m]) for m in STH_MEMBERS}))
    S = pd.DataFrame(rows)
    S.to_csv(f'{OUT_DIR}/subset_train.csv', index=False)
    return S


def _compute_cv():
    jobs = [(s, 'sitecv', k) for s in SEEDS for k in range(5)]
    res = Parallel(n_jobs=N_JOBS)(delayed(member_job)(*j) for j in jobs)
    P, rows = get_PRED(), []
    site_oof = {s: {m: np.zeros(len(P[s]['tr'])) for m in STH_MEMBERS} for s in SEEDS}
    for (s, _, k), _, out in res:
        tr = P[s]['tr']
        b = list(GroupKFold(5).split(tr, y[tr], SITE[tr]))[k][1]
        for m in STH_MEMBERS:
            site_oof[s][m][b] = out[m]
    for s in SEEDS:
        tr = P[s]['tr']
        for name, mem in FAMILIES.items():
            rnd = roc_auc_score(y[tr], np.mean([sth_rank(P[s]['oof'][m]) for m in mem], 0))
            sit = roc_auc_score(y[tr], np.mean([sth_rank(site_oof[s][m]) for m in mem], 0))
            rows.append(dict(seed=s, model=name, random=rnd, site=sit, optimism=rnd - sit))
    C = pd.DataFrame(rows)
    C.to_csv(f'{OUT_DIR}/train_cv_site_vs_random.csv', index=False)
    return C


def get_PRED():  return _cached('PRED: 멤버 적합 (검증 + 학습 행 OOF)', _compute_pred)
def get_VAL():   return _cached('VAL: 보정된 검증 예측', _compute_val)
def get_MATCH(): return _cached('MATCH: 사이트 매칭 지수', _compute_match)
def get_SUB():   return _cached('SUB: 매칭 사이트만으로 학습', _compute_sub)
def get_CV():    return _cached('CV: 학습 행 내부 CV', _compute_cv)


def get_summary():
    V, rows = get_VAL(), []
    for (m, s), g in V.groupby(['model', 'seed']):
        rows.append(dict(model=m, seed=s, auc=roc_auc_score(g.y, g.p), acc=accuracy_score(g.y, g.p > .5)))
    P = get_PRED()
    for s in SEEDS:   # 팀(소연) 방식 그대로: 검증 행끼리 순위 평균
        va = P[s]['va']
        rows.append(dict(model='S+T+H (c), team val-rank', seed=s,
                         auc=roc_auc_score(y[va], np.mean([sth_rank(P[s]['val'][m]) for m in STH_MEMBERS], 0)), acc=np.nan))
        for m in STH_MEMBERS:
            rows.append(dict(model=f'member {m}', seed=s, auc=roc_auc_score(y[va], P[s]['val'][m]), acc=np.nan))
    SM = pd.DataFrame(rows)
    SM.to_csv(f'{OUT_DIR}/summary_by_seed.csv', index=False)
    return SM


def get_CAL():
    V = get_VAL()
    return pd.DataFrame([dict(model=m, seed=s, **calib_stats(g.y.to_numpy(), g.p.to_numpy()))
                         for (m, s), g in V[V.model.isin(MODELS)].groupby(['model', 'seed'])])


def get_OP():
    V, rows = get_VAL(), []
    for (m, s), g in V[V.model.isin(MODELS)].groupby(['model', 'seed']):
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
    for (m, s), g in V[V.model.isin(MODELS)].groupby(['model', 'seed']):
        tr, _, _ = random_split(len(y), s)
        ps = prior_shift(np.clip(g.p.to_numpy(), 1e-6, 1 - 1e-6), y[tr].mean(), TARGET_PREVALENCE)
        for pt, nb in zip(PT, net_benefit(g.y.to_numpy(), ps, TARGET_PREVALENCE, PT)):
            rows.append(dict(model=m, seed=s, pt=pt, nb=nb))
    return pd.DataFrame(rows)


READY = True
print(f'DATA_PATH={DATA_PATH}  QUICK={QUICK}  N_JOBS={N_JOBS}  RUN_TEST={RUN_TEST}  OUT_DIR={OUT_DIR}')
print('X', X.shape, ' ASD', int(y.sum()), ' TC', int((1 - y).sum()), ' | models:', MODELS)
""".replace('__NJOBS__', NJOBS_CODE).replace('__DATA__', DATA_CANDIDATES), guard=False)

md(r"""
## 2. 성능: 소연 방식으로 바꾼 뒤 (검증, seed 평균 ± sd)

- `baseline (leak-free)`: 원 노트북 MLP를 같은 leak-free 입력에. 팀 노트의 .564에 해당한다.
- `RF (b)`, `S+T (a)`, `S+T+H (c)`: 팀 test 후보 세 개. 개인 단위 점수 + 학습 행 OOF Platt 보정이므로 **정확도는 확률 0.5 기준**이다.
- `S+T+H (c), team val-rank`: 팀(소연) 스크립트와 똑같이 검증 행끼리 순위를 매긴 값. .685가 나와야 한다.
- `member ...`: 네 멤버 각각.
""")
code(r"""
SM = get_summary()
tab = SM.groupby('model').agg(auc=('auc', 'mean'), auc_sd=('auc', 'std'), acc=('acc', 'mean'), acc_sd=('acc', 'std'))
order = MODELS + ['S+T+H (c), team val-rank', 'RF no-IQ'] + [f'member {m}' for m in STH_MEMBERS]
tab.reindex([o for o in order if o in tab.index]).round(3)
""")
code(r"""
# seed별 비교: baseline 대비
SM = get_summary()
piv = SM.pivot(index='seed', columns='model', values='auc')
rows = []
for m in [c for c in FAMILIES]:
    d = piv[m] - piv['baseline (leak-free)']
    rows.append(dict(model=m, d_auc_vs_baseline=d.mean(), seeds_up=int((d > 0).sum()),
                     p=ttest_rel(piv[m], piv['baseline (leak-free)']).pvalue if len(d) > 1 else np.nan))
pd.DataFrame(rows).round(3)
""")

# ---------------------------------------------------------------- PART 1
md(r"""
---
## 파트 1. 강한 모델도 모집 설계에 기대는가?

v1에서 사이트 IQ 차이 $d$(학습 행, TC − ASD 표준화 차이)가 클수록 사이트 AUROC가 높았다 (rf ρ = .62). 같은 검사를 소연 방식에 한다.
- **1-a.** 사이트별 검증 AUROC(seed 통합) vs $d$. IQ를 뺀 `RF no-IQ`와 비교한다.
- **1-b.** 매칭 / 비매칭 사이트의 검증 AUROC.
- **1-c.** 매칭 사이트 학습 행만으로 S+T+H를 적합 vs 같은 인원 무작위 (분할 뒤 학습 행 안에서만 고름).
- **1-d.** 학습 행 안 random CV vs site-grouped CV (사이트 계층 모델 H가 사이트 차이를 흡수하는지).
""")
code(r"""
MATCH = get_MATCH()
piv = MATCH.pivot(index='site', columns='seed', values='design')
piv['agree'] = piv.apply(lambda r: r.value_counts().iloc[0] / len(r), axis=1)
piv.join(MATCH.groupby('site').d.mean().rename('mean_d').round(2)).sort_values('mean_d')
""")
code(r"""
SA = site_auc(get_VAL()).merge(get_MATCH().groupby('site').d.mean().rename('mean_d').reset_index(), on='site', how='left')
SA.to_csv(f'{OUT_DIR}/site_auc.csv', index=False)
show = MODELS + ['RF no-IQ']
fig, axes = plt.subplots(1, len(show), figsize=(3.1 * len(show), 3), sharey=True)
rho_rows = []
for ax, m in zip(axes, show):
    g = SA[SA.model == m].dropna(subset=['mean_d'])
    r = spearmanr(g.mean_d, g.auc)
    rho_rows.append(dict(model=m, rho=r.statistic, p=r.pvalue, n_sites=len(g)))
    ax.scatter(g.mean_d, g.auc, s=18)
    for _, rr in g.iterrows():
        ax.annotate(rr.site, (rr.mean_d, rr.auc), fontsize=5)
    ax.axhline(.5, c='grey', lw=.6); ax.set_title(f'{m}\nρ = {r.statistic:.2f} (p = {r.pvalue:.3f})', fontsize=8)
    ax.set_xlabel('site FIQ gap d (train rows)')
axes[0].set_ylabel('site val AUROC (pooled over seeds)')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig1a_site_auc_vs_d.png', dpi=200); plt.show()
pd.DataFrame(rho_rows).round(3)
""")
code(r"""
DM = design_metrics(get_VAL(), get_MATCH())
DM.to_csv(f'{OUT_DIR}/design_auc_by_seed.csv', index=False)
DM[DM.model.isin(MODELS + ['RF no-IQ'])].groupby(['model', 'design']).auc.agg(['mean', 'std', 'count']).unstack('design').round(3)
""")
code(r"""
SUB = get_SUB()
if len(SUB):
    g = SUB.groupby(['seed', 'mode']).auc.mean().unstack('mode')
    g['diff'] = g.matched_only - g.random_same_n
    display(g.round(3))
    print(f"matched-only − random same-n: {g['diff'].mean():+.3f}, seeds up {int((g['diff'] > 0).sum())}/{len(g)}")
    display(SUB.groupby('mode')[[f'auc_{m}' for m in STH_MEMBERS]].mean().round(3))
else:
    print('매칭 사이트 학습 행이 충분한 seed가 없습니다.')
""")
code(r"""
if RUN_CV_GAP:
    display(get_CV().groupby('model')[['random', 'site', 'optimism']].agg(['mean', 'std']).round(3))
else:
    print('RUN_CV_GAP=False')
""")

# ---------------------------------------------------------------- PART 2
md(r"""
---
## 파트 2. 성별 × 연령대 하위군

v1에서는 가장 약한 하위군의 AUROC가 .42–.46이었다. 강한 모델이 이 격차를 줄이는지 본다.
- 그룹: 성별(M/F) × 연령대(child ≤ 12, adolescent 12–18, adult > 18).
- seed를 모은 예측의 그룹 AUROC와 부트스트랩 95% CI, 그리고 seed별 worst-group AUROC(클래스당 4명 이상인 그룹만).
""")
code(r"""
V = get_VAL()
V = V[V.model.isin(MODELS)]
ci_rows = []
for (m, grp), g in V.groupby(['model', 'group']):
    if g.y.nunique() == 2:
        lo, hi = boot_ci(g.y.to_numpy(), g.p.to_numpy())
        ci_rows.append(dict(model=m, group=grp, pooled_auc=roc_auc_score(g.y, g.p), ci_lo=lo, ci_hi=hi, n_pooled=len(g)))
GCI = pd.DataFrame(ci_rows)
GCI.to_csv(f'{OUT_DIR}/subgroup_auc.csv', index=False)
display(GCI.pivot(index='group', columns='model', values='pooled_auc')[MODELS].round(3))

wg = []
for (m, s), g in V.groupby(['model', 'seed']):
    a = group_aucs(g.y.to_numpy(), g.p.to_numpy(), g.group.to_numpy())
    wg.append(dict(model=m, seed=s, worst_group_auc=min(a.values()), worst_group=min(a, key=a.get)))
WG = pd.DataFrame(wg)
display(WG.groupby('model').worst_group_auc.agg(['mean', 'std']).reindex(MODELS).round(3))

fig, ax = plt.subplots(figsize=(8, 3.2))
order = sorted(GCI.group.unique())
for k, m in enumerate(MODELS):
    g = GCI[GCI.model == m].set_index('group').reindex(order)
    xs = np.arange(len(order)) + (k - 1.5) * 0.18
    ax.errorbar(xs, g.pooled_auc, yerr=[g.pooled_auc - g.ci_lo, g.ci_hi - g.pooled_auc], fmt='o', ms=3, capsize=2, label=m)
ax.axhline(.5, c='grey', lw=.6); ax.set_xticks(range(len(order)))
ax.set_xticklabels([f'{o}\n(n={int(GCI[GCI.group == o].n_pooled.iloc[0])})' for o in order], fontsize=8)
ax.set_ylabel('val AUROC, pooled over seeds (95% CI)'); ax.legend(ncol=4, fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig2a_subgroup_auc.png', dpi=200); plt.show()
""")

# ---------------------------------------------------------------- PART 3
md(r"""
---
## 파트 3. 실제 유병률(3.2%)에서의 임상 유용성

- 보정 확률을 쓰므로 v1보다 이 파트의 의미가 크다. Brier < .25이면 "모두에게 0.5"보다 낫다.
- 학습 행 ASD 비율 → 3.2%로 사전확률 이동 (CDC ADDM 2025, Shaw et al. MMWR).
- decision curve: "모두 의뢰"와 "아무도 안 함" 중 나은 쪽 대비 1,000명당 추가 순이익.
""")
code(r"""
CAL = get_CAL()
CAL.to_csv(f'{OUT_DIR}/calibration.csv', index=False)
display(CAL.groupby('model')[['brier', 'slope', 'citl']].agg(['mean', 'std']).reindex(MODELS).round(3))
V = get_VAL()
fig, axes = plt.subplots(1, len(MODELS), figsize=(3 * len(MODELS), 2.9), sharey=True)
for ax, m in zip(axes, MODELS):
    g = V[V.model == m]
    bins = np.quantile(g.p, np.linspace(0, 1, 11)); idx = np.clip(np.digitize(g.p, bins[1:-1]), 0, 9)
    t = g.assign(b=idx).groupby('b').agg(pm=('p', 'mean'), ym=('y', 'mean'))
    ax.plot([0, 1], [0, 1], c='grey', lw=.6); ax.plot(t.pm, t.ym, 'o-', ms=3); ax.set_title(m, fontsize=8)
    ax.set_xlabel('predicted P(ASD)')
axes[0].set_ylabel('observed ASD rate (val, pooled)')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig3a_calibration.png', dpi=200); plt.show()
""")
code(r"""
OP = get_OP()
OP.to_csv(f'{OUT_DIR}/operating_points.csv', index=False)
OP.groupby(['setting', 'target_sens', 'model'])[['sens', 'spec', 'ppv', 'npv', 'positives_per_true_case']].mean().round(3)
""")
code(r"""
DCA = get_DCA()
DCA.to_csv(f'{OUT_DIR}/decision_curve.csv', index=False)
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for m in MODELS:
    g = DCA[DCA.model == m].groupby('pt').nb.mean()
    ax.plot(g.index, g.values * 1000, label=m)
treat_all = TARGET_PREVALENCE - (1 - TARGET_PREVALENCE) * PT / (1 - PT)
ax.plot(PT, treat_all * 1000, 'k--', lw=.8, label='refer all'); ax.axhline(0, c='grey', lw=.8, label='refer none')
ax.set_ylim(-5, TARGET_PREVALENCE * 1000 * 1.1); ax.set_xlabel('threshold probability $p_t$')
ax.set_ylabel(f'net benefit per 1,000 (prevalence {TARGET_PREVALENCE:.1%})'); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig3c_decision_curve.png', dpi=200); plt.show()

best = DCA.groupby(['model', 'pt']).nb.mean().reset_index()
best['gain'] = best.nb - np.maximum(0, TARGET_PREVALENCE - (1 - TARGET_PREVALENCE) * best.pt / (1 - best.pt))
best.to_csv(f'{OUT_DIR}/decision_curve_gain.csv', index=False)
print('추가 순이익 = 모델 NB − max(모두 의뢰, 아무도 안 함), 1,000명당 (seed 평균)')
for m in MODELS:
    g = best[best.model == m]
    ok = g[g.gain > 0]
    k = g.gain.idxmax()
    print(f'  {m:22s} 이득 구간 p_t:', f'{ok.pt.min():.3f}–{ok.pt.max():.3f}' if len(ok) else '없음',
          f'| 최대 {g.gain.max() * 1000:.2f}/1000 (p_t={g.pt[k]:.3f})')
""")

md(r"""
---
## 요약 저장
""")
code(r"""
SM = get_summary()
out = {
    'val': SM.groupby('model')[['auc', 'acc']].mean().reset_index().to_dict('records'),
    'site_rho': site_auc(get_VAL()).merge(get_MATCH().groupby('site').d.mean().rename('mean_d').reset_index(), on='site')
                .dropna().groupby('model').apply(lambda g: spearmanr(g.mean_d, g.auc).statistic).to_dict(),
    'calibration': get_CAL().groupby('model')[['brier', 'slope']].mean().reset_index().to_dict('records'),
    'settings': dict(QUICK=QUICK, SEEDS=SEEDS, N_TREES=N_TREES, N_MI=N_MI, TARGET_PREVALENCE=TARGET_PREVALENCE),
}
with open(f'{OUT_DIR}/summary.json', 'w') as f:
    json.dump(out, f, indent=1, default=float)
print('saved to', OUT_DIR, sorted(os.listdir(OUT_DIR)))
""")

md(r"""
---
## (최종 보고 전용) 테스트 세트 평가

**12/7 한 번만** `NB_RUN_TEST=1`로 (또는 [1] 셀에서 `RUN_TEST = True`로 바꾸고 [1]부터) 실행한다.
- 멤버는 학습 세트로만 적합하고, 보정은 학습 행 OOF로 한 그대로 쓴다. 검증으로 고른 것은 없다.
""")
code(r"""
if RUN_TEST:
    P = get_PRED()
    res = Parallel(n_jobs=N_JOBS)(delayed(member_job)(s, 'test') for s in SEEDS)
    rows = []
    for (s, _, _), te, out in res:
        tr = P[s]['tr']
        for name, mem in FAMILIES.items():
            p = ensemble_prob(mem, P[s]['oof'], out, y[tr])
            rows.append(dict(seed=s, model=name, test_auc=roc_auc_score(y[te], p), test_acc=accuracy_score(y[te], p > .5)))
        rows.append(dict(seed=s, model='S+T+H (c), team test-rank',
                         test_auc=roc_auc_score(y[te], np.mean([sth_rank(out[m]) for m in STH_MEMBERS], 0)), test_acc=np.nan))
        b = baseline_leakfree(s, 'test')
        rows.append(dict(seed=s, model='baseline (leak-free)', test_auc=roc_auc_score(y[te], b), test_acc=accuracy_score(y[te], b > .5)))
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
