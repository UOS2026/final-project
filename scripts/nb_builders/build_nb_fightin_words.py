"""Build notebooks/phenotype_fightin_words.ipynb (idea 5).

Run:  python build_nb_fightin_words.py <out.ipynb>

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
# 표현형 서술어의 "Fightin' Words": ASD와 TC를 가르는 임상 서술어 워드클라우드

**AI Lab Final Project, Option 3 — 조명희 (branch `myeonghee`)**

### 아이디어
1. 각 피험자를 짧은 **임상 서술어 토큰**의 모음으로 바꾼다. 예: `FIQ<85`, `V<P(15+)`, `left-handed`, `motion:high`, `child`.
   - 토큰 기준은 학습 데이터에서 정하지 않는다. IQ 규준(평균 100, SD 15), WHO BMI 기준, 머리 움직임 관례값처럼 **외부 임상 기준**에서 가져온다.
   - 그래서 토큰화 자체에는 라벨도, 학습도 쓰이지 않는다.
2. 학습 행에서 ASD와 TC의 토큰 빈도 차이를 **informative Dirichlet prior를 둔 가중 log-odds**(Monroe, Colaresi & Quinn 2008, *Political Analysis*, "Fightin' Words")로 잰다.
   - 단순 빈도 워드클라우드는 희귀한 토큰을 과장한다. 이 방법은 Bayesian shrinkage로 그 문제를 고친다.
3. z-점수를 글자 크기로, 방향을 색으로 한 **워드클라우드**를 그린다. 성별, 연령대, 사이트 모집 설계(IQ 매칭 여부)별로도 그린다. 어떤 서술어가 어느 집단에서나 안정적인지 볼 수 있다.
4. 같은 토큰으로 **해석 가능한 희소 분류기**(L1 logistic)를 만들어 baseline과 비교한다.

### 규칙 (원 노트북 `Medical_Classification.ipynb`)
- 분할은 `random_split` seed 0–4를 쓴다. log-odds는 각 seed의 **학습 행**으로만 계산한다.
- 분류기의 C는 **검증 세트**로 고른다. 테스트는 맨 끝 `NB_RUN_TEST=1`일 때만 쓴다.
- 최종 모델은 학습 세트로만 학습한다.

### 누출 방지
- IQ 검사 종류, IQ 미측정 여부, QC 평가자 판정, 사이트는 **토큰으로 쓰지 않는다**.
  - 팀 `leakage_note.md`에 따르면 일부 사이트에서 이 정보들이 진단에 따라 달라졌다.
- 사이트는 하위군을 나누는 데만 쓴다.

### 실행 방법
- **[0] → [1] 셀을 먼저 실행**한다. 그 뒤로는 어떤 셀이든 어떤 순서로 실행해도 된다.
  - 각 셀은 필요한 결과가 아직 없으면 그 자리에서 계산하고, 한 번 계산한 결과는 다시 쓴다.
- 처음부터 끝까지 한 번에: Kernel → Restart & Run All, 또는 `sbatch ubai/myeonghee_notebooks.sbatch fw`.
""")

md(ENV_MD)
code(ENV_CODE, guard=False)

md(r"""
## 1. 준비: 설정, 데이터, 토큰화, 분석 함수 (모두 이 셀 하나에)

`preprocess`, `random_split`, `train_mlp`는 `Medical_Classification.ipynb`에서 **그대로** 가져왔다.

### 임상 서술어 토큰
결측인 측정값은 토큰을 만들지 않는다. "측정 안 됨"이라는 토큰도 만들지 않는다 (누출 방지).
전체 피험자의 `MIN_SHARE`(2%) 미만에만 나오는 토큰은 뺀다. 이 기준도 라벨을 보지 않는다.

| 영역 | 토큰 | 기준 |
|---|---|---|
| 인구통계 | `male` / `female`, `child`(≤12) / `adolescent`(12–18) / `adult`(>18) | |
| 지능 | `FIQ<85`, `FIQ 85-114`, `FIQ>=115` (VIQ, PIQ도 같음) | 규준 평균 100, SD 15 |
| 지능 프로파일 | `V<P(15+)`, `V>P(15+)`, `V~P` | VIQ–PIQ ≥ 15 |
| 손잡이 | `right-handed`, `left-handed`, `mixed-handed` | 범주 우선. 없으면 Edinburgh 점수 ±40 |
| 머리 움직임 | `motion:high`(평균 FD ≥ `FD_HIGH`), `motion:low` | 관례값 0.25 mm |
| 체질량 | `BMI:overweight`, `BMI:obese`, `BMI:normal` (성인만) | WHO. 측정자가 매우 적으면 희귀 토큰 규칙으로 빠진다 |
| 촬영 | `eyes-open`, `eyes-closed` | |

### 가중 log-odds with informative Dirichlet prior (Monroe et al. 2008)
각 토큰 $w$에 대해 다음을 계산한다. $y^{A}_w$, $y^{T}_w$는 ASD·TC 학습 행에서 그 토큰을 가진 사람 수이고, $n^A$, $n^T$는 각 군의 토큰 총수다.

$$\hat\delta_w = \log\frac{y^{A}_w + \alpha_w}{n^{A} + \alpha_0 - y^{A}_w - \alpha_w} - \log\frac{y^{T}_w + \alpha_w}{n^{T} + \alpha_0 - y^{T}_w - \alpha_w}, \qquad \sigma^2(\hat\delta_w) \approx \frac{1}{y^{A}_w + \alpha_w} + \frac{1}{y^{T}_w + \alpha_w}$$

- 사전분포 $\alpha_w = \alpha_0 \cdot \pi_w$는 **라벨을 보지 않은** 학습 행 전체의 토큰 비율 $\pi_w$에 비례한다.
- 보고하는 값은 $z_w = \hat\delta_w / \sigma$다. seed마다 학습 행으로 계산한 뒤 seed 평균 z와 부호 일치 seed 수(안정성)를 본다.
""")
code(r"""
import os, copy, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.naive_bayes import BernoulliNB
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings('ignore')
try:
    display
except NameError:          # 일반 Python에서 실행할 때
    display = print

# ======================= 실행 설정 =======================
QUICK = os.environ.get('NB_QUICK', '0') == '1'
__NJOBS__
RUN_TEST = os.environ.get('NB_RUN_TEST', '0') == '1'
OUT_DIR = os.environ.get('NB_OUT', 'results/fightin_words')
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]

# ---- 외부 임상 기준 (학습 데이터에서 정하지 않음) ----
IQ_LOW, IQ_HIGH = 85, 115        # IQ 규준 평균 100, SD 15 -> ±1 SD
DISCREPANCY = 15                 # VIQ–PIQ 차이 1 SD 이상 (ASD에서 흔하다고 보고: Joseph et al. 2002 JCPP)
FD_HIGH = 0.25                   # 평균 framewise displacement (mm). 관례적 run 제외 기준값 중 하나. 바꿔도 됨
EHI_LEFT, EHI_RIGHT = -40, 40    # Edinburgh handedness 점수의 흔한 구분값 (범주가 없을 때만 사용)
BMI_OVER, BMI_OBESE = 25, 30     # WHO 성인 기준 (18세 이상에만 적용)
PRIOR_STRENGTH = 10.0            # Dirichlet prior 총량 α0 (Monroe et al. 2008의 informative prior)
MIN_SHARE = 0.02                 # 전체 피험자의 2% 미만에만 나오는 토큰은 제외 (라벨 미사용)
Z_CAP = 3.0                      # 워드클라우드 글자 크기의 상한 z (모든 패널 같은 척도)
D_MATCH, D_UNMATCH = 0.3, 0.5    # 사이트 IQ 매칭 판정 (generalization_study.ipynb와 같은 기준)

for p in __DATA__:
    if p and os.path.exists(p):
        DATA_PATH = p
        break
else:
    raise FileNotFoundError('abide.csv를 찾지 못했습니다. ABIDE_CSV 환경변수나 위 DATA 후보 경로를 확인하세요.')
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9})
try:
    from wordcloud import WordCloud
    HAVE_WC = True
except ImportError:              # 없으면 matplotlib로 직접 배치
    HAVE_WC = False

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
X_zero = X.fillna(0.0).to_numpy()        # baseline 입력 (노트북처럼 0 채움)

# ======================= 임상 서술어 토큰화 (라벨 미사용) =======================
def band(v, name):
    if np.isnan(v):
        return None
    return f'{name}<{IQ_LOW}' if v < IQ_LOW else (f'{name}>={IQ_HIGH}' if v >= IQ_HIGH else f'{name} {IQ_LOW}-{IQ_HIGH - 1}')


def tokens_of(r):
    t = ['female' if r.SEX == 2 else 'male']
    a = r.AGE_AT_SCAN
    t.append('child' if a <= 12 else ('adolescent' if a <= 18 else 'adult'))
    for c in ('FIQ', 'VIQ', 'PIQ'):
        b = band(getattr(r, c), c)
        if b:
            t.append(b)
    if not (np.isnan(r.VIQ) or np.isnan(r.PIQ)):
        d = r.VIQ - r.PIQ
        t.append('V<P(15+)' if d <= -DISCREPANCY else ('V>P(15+)' if d >= DISCREPANCY else 'V~P'))
    hc = str(r.HANDEDNESS_CATEGORY) if pd.notna(r.HANDEDNESS_CATEGORY) else ''
    if hc == 'R':
        t.append('right-handed')
    elif hc == 'L':
        t.append('left-handed')
    elif hc in ('Ambi', 'Mixed', 'L->R'):
        t.append('mixed-handed')
    elif not np.isnan(r.HANDEDNESS_SCORES):
        s = r.HANDEDNESS_SCORES
        t.append('left-handed' if s <= EHI_LEFT else ('right-handed' if s >= EHI_RIGHT else 'mixed-handed'))
    if not np.isnan(r.func_mean_fd):
        t.append('motion:high' if r.func_mean_fd >= FD_HIGH else 'motion:low')
    if a >= 18 and not np.isnan(r.BMI):
        t.append('BMI:obese' if r.BMI >= BMI_OBESE else ('BMI:overweight' if r.BMI >= BMI_OVER else 'BMI:normal'))
    if r.EYE_STATUS_AT_SCAN in (1, 2):
        t.append('eyes-open' if r.EYE_STATUS_AT_SCAN == 1 else 'eyes-closed')
    return t


num = df_raw.copy()
for c in ('AGE_AT_SCAN', 'FIQ', 'VIQ', 'PIQ', 'HANDEDNESS_SCORES', 'func_mean_fd', 'BMI'):
    num[c] = pd.to_numeric(num[c], errors='coerce')
DOCS = [tokens_of(r) for r in num.itertuples(index=False)]
_cnt = pd.Series([w for d in DOCS for w in d]).value_counts()
VOCAB = sorted(_cnt[_cnt >= MIN_SHARE * len(DOCS)].index)
RARE = sorted(set(_cnt.index) - set(VOCAB))
DOCS = [[w for w in d if w in VOCAB] for d in DOCS]
T = np.zeros((len(DOCS), len(VOCAB)), dtype=np.int8)
for i, d in enumerate(DOCS):
    for w in d:
        T[i, VOCAB.index(w)] = 1
TOK = pd.DataFrame(T, columns=VOCAB)

# 하위군 정보
SITE = df_raw['SITE_ID'].astype(str).to_numpy()
SEXS = np.where(df_raw['SEX'].to_numpy() == 2, 'female', 'male')
AGE = num['AGE_AT_SCAN'].to_numpy()
AGEB = np.select([AGE <= 12, AGE <= 18], ['child', 'adolescent'], 'adult')

# ======================= Fightin' Words =======================
def fightin_words(Tm, yv, alpha0=PRIOR_STRENGTH):
    Tm = np.asarray(Tm, float)
    ya, yt = Tm[yv == 1].sum(0), Tm[yv == 0].sum(0)
    na, nt = ya.sum(), yt.sum()
    pi = (Tm.sum(0) + 0.01) / (Tm.sum() + 0.01 * Tm.shape[1])   # 라벨을 보지 않은 토큰 비율
    a = alpha0 * pi
    delta = np.log((ya + a) / (na + alpha0 - ya - a)) - np.log((yt + a) / (nt + alpha0 - yt - a))
    var = 1 / (ya + a) + 1 / (yt + a)
    return delta / np.sqrt(var), delta, ya, yt


def _sign_agree(v):
    return max((v > 0).sum(), (v < 0).sum())


def site_design(seed):
    # generalization_study.ipynb 파트 1과 같은 판정: 학습 행의 사이트별 FIQ 표준화 차이 d
    tr, _, _ = random_split(len(y), seed)
    d = pd.DataFrame({'site': SITE[tr], 'y': y[tr], 'fiq': num['FIQ'].to_numpy()[tr]}).dropna()
    out = {}
    for s, g in d.groupby('site'):
        a, b = g.fiq[g.y == 0], g.fiq[g.y == 1]
        if len(a) >= 3 and len(b) >= 3:
            sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
            dd = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
            out[s] = 'matched' if abs(dd) < D_MATCH else ('unmatched' if dd >= D_UNMATCH else 'other')
    return np.array([out.get(s, 'other') for s in SITE])


def subgroup_fw(labels_fn, values):
    res = {}
    for v in values:
        rows = []
        for s in SEEDS:
            tr, _, _ = random_split(len(y), s)
            k = tr[labels_fn(s)[tr] == v]
            if len(k) < 20 or y[k].min() == y[k].max():
                continue
            z, *_ = fightin_words(T[k], y[k])
            share = T[k].mean(0)
            # 하위군 안에서 항상 있거나 전혀 없는 토큰(예: 남성 하위군의 male)은 정보가 없으므로 제외
            rows += [dict(seed=s, token=w, z=zz) for w, zz, sh in zip(VOCAB, z, share) if 0 < sh < 1]
        if rows:
            d = pd.DataFrame(rows)
            res[v] = d.groupby('token').agg(z=('z', 'mean'), sign_agree=('z', _sign_agree), seeds=('seed', 'nunique'))
    return res


# ======================= 워드클라우드 =======================
def _spiral_cloud(ax, words, sizes, colors, alphas, W=10, H=6, seed=0):
    # 큰 단어부터 아르키메데스 나선을 따라 겹치지 않는 자리에 배치
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    box = ax.get_window_extent(renderer=rend)
    placed = []
    rng = np.random.RandomState(seed)
    for w, s, c, a in sorted(zip(words, sizes, colors, alphas), key=lambda t: -t[1]):
        theta0 = rng.uniform(0, 2 * np.pi)
        for k in range(4000):
            th = theta0 + 0.25 * k
            r = 0.035 * k ** 0.85
            x, yy = W / 2 + r * np.cos(th) * W / H, H / 2 + r * np.sin(th)
            txt = ax.text(x, yy, w, fontsize=s, color=c, alpha=a, ha='center', va='center', fontweight='bold')
            bb = txt.get_window_extent(renderer=rend).expanded(1.04, 1.08)
            if box.contains(bb.x0, bb.y0) and box.contains(bb.x1, bb.y1) and not any(bb.overlaps(p) for p in placed):
                placed.append(bb)
                break
            txt.remove()


def draw_cloud(ax, table, title, min_abs_z=0.0, max_font=34, min_font=7):
    t = table[table.z.abs() >= min_abs_z]
    if t.empty:
        ax.axis('off'); ax.set_title(title + ' (no token)'); return
    sizes = min_font + (max_font - min_font) * (t.z.abs() / Z_CAP).clip(0, 1)   # 모든 패널 같은 척도
    colors = ['#c0392b' if v > 0 else '#1f5fa8' for v in t.z]
    agree = t['sign_agree'] if 'sign_agree' in t else pd.Series(len(SEEDS), index=t.index)
    alphas = (0.35 + 0.65 * agree / len(SEEDS)).clip(0.35, 1).tolist()
    if HAVE_WC:
        freqs = dict(zip(t.index, t.z.abs().clip(upper=Z_CAP) + 0.05))
        cmap = dict(zip(t.index, colors))
        wc = WordCloud(width=1000, height=600, background_color='white', prefer_horizontal=1.0, random_state=0,
                       color_func=lambda word, **kw: cmap[word]).generate_from_frequencies(freqs)
        ax.imshow(wc, interpolation='bilinear'); ax.axis('off')
    else:
        _spiral_cloud(ax, t.index.tolist(), sizes.tolist(), colors, alphas)
    ax.set_title(title)


# ======================= 토큰 분류기 =======================
MAKERS = {
    'L1 logistic (tokens)': (lambda hp: LogisticRegression(l1_ratio=1.0, solver='liblinear', C=hp, max_iter=5000),
                             (0.1, 1.0) if QUICK else (0.03, 0.1, 0.3, 1.0)),
    'Bernoulli NB (tokens)': (lambda hp: BernoulliNB(alpha=hp), (1.0,) if QUICK else (0.5, 1.0, 2.0)),
}


def select(make, grid, Xtr, ytr, Xva, yva):
    # 검증 AUROC로 하이퍼파라미터 선택
    best = None
    for hp in grid:
        m = make(hp).fit(Xtr, ytr)
        p = m.predict_proba(Xva)[:, 1]
        a = roc_auc_score(yva, p)
        if best is None or a > best[0]:
            best = (a, hp, m, p)
    return best[1:]


def run_seed(s):
    tr, va, _ = random_split(len(y), s)
    out, coefs = [], []
    m = train_mlp(X_zero[tr], y[tr], X_zero[va], y[va], s)
    p = m.predict_proba(X_zero[va])[:, 1]
    out.append(dict(seed=s, model='baseline (notebook)', hp='', auc=roc_auc_score(y[va], p), acc=accuracy_score(y[va], p > .5)))
    for name, (mk, grid) in MAKERS.items():
        hp, m, p = select(mk, grid, T[tr], y[tr], T[va], y[va])
        out.append(dict(seed=s, model=name, hp=hp, auc=roc_auc_score(y[va], p), acc=accuracy_score(y[va], p > .5)))
        if name.startswith('L1'):
            coefs += [dict(seed=s, token=w, coef=c) for w, c in zip(VOCAB, m.coef_[0])]
    return out, coefs


# ======================= 결과 getter (처음 부를 때 계산, 이후 재사용) =======================
_CACHE = {}


def _cached(name, fn):
    if name not in _CACHE:
        t0 = time.time()
        print(f'[{name}] 계산 중 ...', flush=True)
        _CACHE[name] = fn()
        print(f'[{name}] 완료 ({time.time() - t0:.0f}s)', flush=True)
    return _CACHE[name]


def _compute_fw():
    rows = []
    for s in SEEDS:
        tr, _, _ = random_split(len(y), s)
        z, d, ya, yt = fightin_words(T[tr], y[tr])
        rows += [dict(seed=s, token=w, z=zz, log_odds=dd, n_asd=a, n_tc=b) for w, zz, dd, a, b in zip(VOCAB, z, d, ya, yt)]
    FW = pd.DataFrame(rows)
    FWS = FW.groupby('token').agg(z=('z', 'mean'), z_sd=('z', 'std'), log_odds=('log_odds', 'mean'),
                                  n_asd=('n_asd', 'mean'), n_tc=('n_tc', 'mean'),
                                  sign_agree=('z', _sign_agree)).sort_values('z')
    FW.to_csv(f'{OUT_DIR}/fightin_words_by_seed.csv', index=False)
    FWS.to_csv(f'{OUT_DIR}/fightin_words_summary.csv')
    return FWS


def _compute_sub():
    S = {}
    S.update({f'sex={k}': v for k, v in subgroup_fw(lambda s: SEXS, ['male', 'female']).items()})
    S.update({f'age={k}': v for k, v in subgroup_fw(lambda s: AGEB, ['child', 'adolescent', 'adult']).items()})
    S.update({f'sites={k}': v for k, v in subgroup_fw(site_design, ['matched', 'unmatched']).items()})
    pd.concat({k: v.z for k, v in S.items()}, axis=1).round(3).to_csv(f'{OUT_DIR}/fightin_words_subgroups.csv')
    return S


def _compute_clf():
    res = Parallel(n_jobs=N_JOBS)(delayed(run_seed)(s) for s in SEEDS)
    CLF = pd.DataFrame([r for o, _ in res for r in o])
    COEF = pd.DataFrame([c for _, cs in res for c in cs])
    CLF.to_csv(f'{OUT_DIR}/token_classifier_val.csv', index=False)
    COEF.to_csv(f'{OUT_DIR}/token_l1_coefficients.csv', index=False)
    return CLF, COEF


def get_FWS():     return _cached("FWS: Fightin' Words (전체)", _compute_fw)
def get_SUBFW():   return _cached("SUBFW: Fightin' Words (하위군)", _compute_sub)
def get_CLF():     return _cached('CLF: 토큰 분류기', _compute_clf)


READY = True
print(f'DATA_PATH={DATA_PATH}  QUICK={QUICK}  N_JOBS={N_JOBS}  RUN_TEST={RUN_TEST}  OUT_DIR={OUT_DIR}  wordcloud package: {HAVE_WC}')
print('X', X.shape, ' ASD', int(y.sum()), ' TC', int((1 - y).sum()))
print(len(VOCAB), 'tokens; 제외된 희귀 토큰:', RARE, '; tokens per subject:',
      TOK.sum(1).describe()[['mean', 'min', 'max']].round(1).to_dict())
print('예시:', DOCS[0])
""".replace('__NJOBS__', NJOBS_CODE).replace('__DATA__', DATA_CANDIDATES), guard=False)

md(r"""
## 2. 토큰 분포 (라벨 미사용)
""")
code(r"""
TOK.mean().sort_values(ascending=False).round(3).to_frame('share of all subjects (label-free)')
""")

md(r"""
## 3. 학습 행 기준 Fightin' Words z-점수 (seed 평균)
""")
code(r"""
get_FWS().round(2)
""")

md(r"""
## 4. 시각화

### 4-a. 발산형 막대 그래프 (정량)

막대는 seed 평균 z, 오차막대는 seed 간 SD다. |z| ≥ 1.96 기준선을 함께 그린다.
""")
code(r"""
FWS = get_FWS()
fig, ax = plt.subplots(figsize=(6, 0.22 * len(FWS) + 1))
cols = ['#d62728' if v > 0 else '#1f77b4' for v in FWS.z]
ax.barh(FWS.index, FWS.z, xerr=FWS.z_sd, color=cols, alpha=.85, error_kw=dict(lw=.6))
for x in (-1.96, 1.96):
    ax.axvline(x, c='grey', ls=':', lw=.8)
ax.axvline(0, c='k', lw=.6)
ax.set_xlabel('weighted log-odds z (ASD + / TC −), mean ± sd over seeds, training rows')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig5a_logodds_bars.png', dpi=200); plt.show()
""")

md(r"""
### 4-b. 워드클라우드

- 글자 크기는 |z|, 색은 방향이다 (빨강 = ASD 쪽, 파랑 = TC 쪽). 투명도는 seed 간 부호 일치도다.
- 크기 척도는 모든 패널에서 같다 (|z| ≥ `Z_CAP`이면 최대). 그래서 패널끼리 크기를 바로 비교할 수 있다.
- `wordcloud` 패키지가 있으면 그것을 쓰고, 없으면 matplotlib 나선 배치로 직접 그린다.
""")
code(r"""
fig, ax = plt.subplots(figsize=(10, 6))
draw_cloud(ax, get_FWS(), "ABIDE phenotype descriptors: red = ASD-leaning, blue = TC-leaning (size = |z|)")
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig5b_wordcloud_all.png', dpi=200); plt.show()
""")

md(r"""
### 4-c. 하위군별 워드클라우드: 어떤 서술어가 어디서나 안정적인가?

같은 계산을 각 seed의 학습 행 중 한 하위군 안에서만 한다.
- **성별**: male / female
- **연령대**: child / adolescent / adult
- **사이트 모집 설계**: 학습 행으로 계산한 사이트 FIQ 표준화 차이 $d$로 IQ 매칭 사이트와 비매칭 사이트를 나눈다 (`generalization_study.ipynb` 파트 1과 같은 기준).

하위군이 작을수록 prior 쪽으로 강하게 줄어든다(shrinkage). 그래서 작은 하위군의 큰 z가 우연일 가능성은 줄어든다. 패널에서는 |z| < 0.3인 토큰을 생략한다.
""")
code(r"""
SUB = get_SUBFW()
keys = list(SUB)
ncol, nrow = 2, int(np.ceil(len(keys) / 2))
fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.4 * nrow))
for ax, k in zip(np.ravel(axes), keys):
    draw_cloud(ax, SUB[k], k, min_abs_z=0.3, max_font=26, min_font=6)
for ax in np.ravel(axes)[len(keys):]:
    ax.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig5c_wordcloud_subgroups.png', dpi=200); plt.show()
""")

md(r"""
### 4-d. 하위군 안정성 지도

하위군 쌍마다 토큰 z를 나란히 놓는다. 대각선에 가까울수록 두 하위군에서 같은 방향·크기로 작동하는 서술어다.
""")
code(r"""
SUB = get_SUBFW()
pairs = [p for p in [('sex=male', 'sex=female'), ('age=child', 'age=adult'), ('sites=matched', 'sites=unmatched')]
         if p[0] in SUB and p[1] in SUB]
fig, axes = plt.subplots(1, max(len(pairs), 1), figsize=(4.2 * max(len(pairs), 1), 4))
for ax, (a, b) in zip(np.atleast_1d(axes), pairs):
    j = SUB[a][['z']].join(SUB[b][['z']], lsuffix='_a', rsuffix='_b').dropna()
    ax.scatter(j.z_a, j.z_b, s=10)
    for w, r in j.iterrows():
        if abs(r.z_a) > 1.5 or abs(r.z_b) > 1.5:
            ax.annotate(w, (r.z_a, r.z_b), fontsize=6)
    lim = max(3, np.abs(j.values).max() + .5)
    ax.plot([-lim, lim], [-lim, lim], c='grey', lw=.6); ax.axhline(0, c='grey', lw=.4); ax.axvline(0, c='grey', lw=.4)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xlabel(f'z in {a}'); ax.set_ylabel(f'z in {b}')
    ax.set_title(f'Spearman ρ = {j.z_a.corr(j.z_b, method="spearman"):.2f}')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig5d_subgroup_stability.png', dpi=200); plt.show()
""")

md(r"""
## 5. 같은 토큰으로 만든 해석 가능한 분류기

| 모델 | 입력 | 선택 |
|---|---|---|
| baseline | 노트북 그대로 (0 채움 + MLP) | 노트북의 검증 정확도 early stopping |
| L1 logistic | 토큰 0/1 | C ∈ {0.03, 0.1, 0.3, 1}을 검증 AUROC로 |
| Bernoulli NB | 토큰 0/1 | alpha ∈ {0.5, 1, 2}를 검증 AUROC로 |

목표는 baseline을 이기는 것이 아니다. **임상 서술어 몇 개만으로 어디까지 되는가**, 그리고 어떤 서술어가 남는가를 보는 것이다.
""")
code(r"""
CLF, COEF = get_CLF()
display(CLF.groupby('model')[['auc', 'acc']].agg(['mean', 'std']).round(3))
card = COEF.groupby('token').coef.agg(mean='mean', nonzero=lambda v: int((v != 0).sum())).query('nonzero > 0')
card.sort_values('mean').round(3)
""")
code(r"""
# "규칙 카드": L1 계수 (seed 평균), 0이 아닌 seed 수를 막대 옆에 표시
CLF, COEF = get_CLF()
card = COEF.groupby('token').coef.agg(mean='mean', nonzero=lambda v: int((v != 0).sum())).query('nonzero > 0')
c2 = card.sort_values('mean')
fig, ax = plt.subplots(figsize=(5.5, 0.25 * max(len(c2), 4) + 1))
ax.barh(c2.index, c2['mean'], color=['#c0392b' if v > 0 else '#1f5fa8' for v in c2['mean']])
for i, (w, r) in enumerate(c2.iterrows()):
    ax.text(r['mean'], i, f"  {int(r['nonzero'])}/{len(SEEDS)}", va='center', fontsize=7)
ax.axvline(0, c='k', lw=.6); ax.set_xlabel('L1 logistic coefficient (mean over seeds; ASD + / TC −)')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig5e_rule_card.png', dpi=200); plt.show()
""")

md(r"""
## (최종 보고 전용) 테스트 세트

`NB_RUN_TEST=1`일 때만 실행한다 (또는 [1] 셀에서 `RUN_TEST = True`로 바꾼 뒤 [1]부터 다시 실행).
검증으로 고른 하이퍼파라미터를 그대로 쓰고, 모델은 학습 세트로만 학습한다.
""")
code(r"""
if RUN_TEST:
    rows = []
    for s in SEEDS:
        tr, va, te = random_split(len(y), s)
        for name, (mk, grid) in MAKERS.items():
            hp, m, _ = select(mk, grid, T[tr], y[tr], T[va], y[va])
            p = m.predict_proba(T[te])[:, 1]
            rows.append(dict(seed=s, model=name, hp=hp, test_auc=roc_auc_score(y[te], p), test_acc=accuracy_score(y[te], p > .5)))
    TEST = pd.DataFrame(rows); TEST.to_csv(f'{OUT_DIR}/TEST_results.csv', index=False)
    display(TEST.groupby('model')[['test_auc', 'test_acc']].agg(['mean', 'std']).round(3))
else:
    print('RUN_TEST=False: 테스트 세트는 사용하지 않았습니다.')
print('outputs:', sorted(os.listdir(OUT_DIR)))
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, sys.argv[1])
print('wrote', sys.argv[1], len(cells), 'cells')
