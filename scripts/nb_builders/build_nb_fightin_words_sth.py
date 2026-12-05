"""Build notebooks/phenotype_fightin_words_sth.ipynb: idea 5 + soyeon's leak-free S+T+H ensemble.

Run:  python build_nb_fightin_words_sth.py <out.ipynb>
Needs run/phenotype_fightin_words.ipynb (v1, for its setup code) and sth_lib.py next to this file.
"""
import os
import sys

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nb_common import ENV_CODE, ENV_MD, GUARD  # noqa: E402

STH_SRC = open(os.path.join(HERE, 'sth_lib.py')).read()
_V1 = [os.path.join(HERE, 'run', 'phenotype_fightin_words.ipynb'),
       os.path.join(HERE, '..', '..', 'notebooks', 'phenotype_fightin_words.ipynb')]
_v1 = nbf.read(next(p for p in _V1 if os.path.exists(p)), 4)
V1_SETUP = [c.source for c in _v1.cells if c.cell_type == 'code'][1]
PRE = V1_SETUP[:V1_SETUP.index('# ======================= 토큰 분류기')]
for a, b in [("OUT_DIR = os.environ.get('NB_OUT', 'results/fightin_words')",
              "OUT_DIR = os.environ.get('NB_OUT', 'results/fightin_words_sth')"),
             ("            z, *_ = fightin_words(T[k], y[k])\n            share = T[k].mean(0)",
              "            Ts = tokens_for(s)\n            z, *_ = fightin_words(Ts[k], y[k])\n            share = Ts[k].mean(0)")]:
    assert PRE.count(a) == 1, a
    PRE = PRE.replace(a, b)

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))


def code(s, guard=True):
    cells.append(nbf.v4.new_code_cell(((GUARD + '\n') if guard else '') + s.strip('\n')))


md(r"""
# 표현형 Fightin' Words v2: 소연 방식(leak-free S + T + H)과 함께

**AI Lab Final Project, Option 3 — 조명희 (branch `myeonghee`)**

`phenotype_fightin_words.ipynb`(v1)에서 임상 서술어 24개로 ASD/TC를 가르는 서술어를 찾았다 (토큰 분류기 검증 AUROC ≈ .60). v2는 세 가지를 바꾼다.

1. **leak-free 토큰.** 토큰을 만들기 전에 팀 leak-free 규칙(학습 행으로 찾은 "진단에 따라 측정 여부가 갈린 사이트 × 열"을 비움)을 seed마다 적용한다. 예를 들어 ASD만 IQ를 잰 사이트에서는 "IQ 토큰이 있다는 사실"이 진단을 알려 주므로, 그 사이트의 IQ를 비운다.
2. **성능: 소연 방식.** 팀 test 후보 (c) = 이차 IQ GLM 평균(S) + 결측 패턴 GLM(T) + final RF + 사이트 계층 모델(H)의 순위 평균. 코드는 soyeon 브랜치 `scripts/`에서 그대로 옮겼고, 팀 예측을 같은 값으로 재현한다 (검증 AUROC .685). 여기에 **서술어 토큰 모델을 다섯 번째 멤버로** 넣어 본다.
3. **누구를 놓치는가.** 가장 좋은 모델(S+T+H)이 놓친 ASD(위음성)와 잡은 ASD(진양성)를 Fightin' Words로 비교하고, 잘못 경보한 TC(위양성)도 같은 방식으로 본다. 워드클라우드로 그린다.

### 규칙
- 분할은 `random_split` seed 0–4. Fightin' Words와 모든 적합은 **학습 행**으로만 한다.
- 이 노트북은 검증으로 아무것도 고르지 않는다. 토큰 모델의 C·alpha는 학습 행 5-fold OOF로 고른다. 앙상블 가중치는 미리 고정(1/4, 1/5).
- 섹션 6(오류 분석)은 검증 라벨을 **평가에만** 쓴다 (모델 선택에 쓰지 않음).
- 테스트는 맨 끝 `NB_RUN_TEST=1` 셀에서만.

### 실행
- **[0] → [1]을 먼저** 실행하면 그 뒤 셀은 어떤 순서로 실행해도 된다.
- 가장 무거운 단계는 `get_PRED()`(5 seed × (검증 1 + OOF 5) 적합)다. CPU 8개 기준 수 분.
- 빠른 점검: `NB_QUICK=1`.
""")

md(ENV_MD)
code(ENV_CODE, guard=False)

md(r"""
## 1. 준비 (모두 이 셀 하나에)

- 앞부분: v1과 같은 설정·원 노트북 코드·토큰화·Fightin' Words·워드클라우드 함수.
- 뒷부분: 소연 방식 코드(soyeon 브랜치에서 그대로), seed별 leak-free 토큰, 분류기, 결과 getter.
""")
code(PRE + "\n" + STH_SRC + r"""

# ======================= v2: seed별 leak-free 토큰 =======================
from scipy.stats import ttest_rel
from sklearn.model_selection import StratifiedKFold

N_TREES = 200 if QUICK else 1000
N_MI = 2 if QUICK else 5           # 팀 방식은 5 (QUICK에서만 줄임)
_TOK_CACHE = {}


def make_tokens(dsrc):
    nn = dsrc.copy()
    for c in ('AGE_AT_SCAN', 'FIQ', 'VIQ', 'PIQ', 'HANDEDNESS_SCORES', 'func_mean_fd', 'BMI'):
        nn[c] = pd.to_numeric(nn[c], errors='coerce')
    Tm = np.zeros((len(nn), len(VOCAB)), dtype=np.int8)
    for i, r in enumerate(nn.itertuples(index=False)):
        for w in tokens_of(r):
            if w in VOCAB:
                Tm[i, VOCAB.index(w)] = 1
    return Tm


def tokens_for(seed):
    # leak-free 규칙(학습 행으로 적합)을 적용한 뒤의 토큰. 어휘(VOCAB)는 라벨 없이 전체에서 고정
    if seed not in _TOK_CACHE:
        tr, _, _ = random_split(len(y), seed)
        _TOK_CACHE[seed] = make_tokens(sth_leakfree_df(df_raw, y, tr))
    return _TOK_CACHE[seed]


# ======================= 분류기 =======================
TOKEN_MODELS = {
    'tokens L1 logistic': (lambda hp: LogisticRegression(l1_ratio=1.0, solver='liblinear', C=hp, max_iter=5000),
                           (0.1, 1.0) if QUICK else (0.03, 0.1, 0.3, 1.0)),
    'tokens Bernoulli NB': (lambda hp: BernoulliNB(alpha=hp), (1.0,) if QUICK else (0.5, 1.0, 2.0)),
}


def token_fit(name, Ts, seed, fit_rows, pred_rows):
    # 하이퍼파라미터는 fit_rows 안 5-fold OOF AUROC로 고른다 (검증 미사용)
    make, grid = TOKEN_MODELS[name]
    best = None
    for hp in grid:
        oof = np.zeros(len(fit_rows))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(fit_rows, y[fit_rows]):
            oof[b] = make(hp).fit(Ts[fit_rows[a]], y[fit_rows[a]]).predict_proba(Ts[fit_rows[b]])[:, 1]
        sc = roc_auc_score(y[fit_rows], oof)
        if best is None or sc > best[0]:
            best = (sc, hp)
    m = make(best[1]).fit(Ts[fit_rows], y[fit_rows])
    return m.predict_proba(Ts[pred_rows])[:, 1], best[1], m


def member_job(seed, kind, k=None):
    warnings.filterwarnings('ignore')
    tr, va, te = random_split(len(y), seed)
    ctx = sth_context(df_raw, y, tr)
    Ts = make_tokens(ctx['d'])
    if kind == 'val':
        fit, pred = tr, va
    elif kind == 'test':
        fit, pred = tr, te
    else:
        a, b = sth_folds(y[tr], seed)[k]
        fit, pred = tr[a], tr[b]
    out = sth_members(ctx, fit, pred, seed, N_TREES, N_MI)
    out['tok'] = token_fit('tokens L1 logistic', Ts, seed, fit, pred)[0]
    return (seed, kind, k), pred, out


def baseline_leakfree(seed, pred_kind='val'):
    tr, va, te = random_split(len(y), seed)
    d = sth_leakfree_df(df_raw, y, tr)
    Xd, _ = preprocess(d)
    Xd = Xd[[c for c in Xd.columns if not c.startswith(STH_TT)]].fillna(0.0).to_numpy()
    m = train_mlp(Xd[tr], y[tr], Xd[va], y[va], seed)
    return m.predict_proba(Xd[va if pred_kind == 'val' else te])[:, 1]


def ecdf_rank(ref, v):
    r = np.sort(ref)
    return (np.searchsorted(r, v, 'left') + np.searchsorted(r, v, 'right')) / (2 * len(r))


def _logit(s):
    s = np.clip(s, 1e-3, 1 - 1e-3)
    return np.log(s / (1 - s))


def ensemble_prob(members, O, Vd, ytr):
    # 개인 단위 점수: 학습 행 OOF 분포에 대한 순위의 평균 → 학습 행 OOF로 Platt 보정
    s_oof = np.mean([sth_rank(O[m]) for m in members], 0)
    s_new = np.mean([ecdf_rank(O[m], Vd[m]) for m in members], 0)
    cal = LogisticRegression(C=1e6).fit(_logit(s_oof)[:, None], ytr)
    return cal.predict_proba(_logit(s_new)[:, None])[:, 1]


ENSEMBLES = {'S+T+H (c)': ['glm', 'pat', 'rf', 'H'], 'S+T+H + tokens': ['glm', 'pat', 'rf', 'H', 'tok']}
ALL_MEMBERS = STH_MEMBERS + ('tok',)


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
        z, d, ya, yt = fightin_words(tokens_for(s)[tr], y[tr])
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


def _compute_pred():
    jobs = [(s, 'val', None) for s in SEEDS] + [(s, 'oof', k) for s in SEEDS for k in range(5)]
    res = Parallel(n_jobs=N_JOBS)(delayed(member_job)(*j) for j in jobs)
    base = Parallel(n_jobs=N_JOBS)(delayed(baseline_leakfree)(s) for s in SEEDS)
    P = {}
    for s, b in zip(SEEDS, base):
        tr, va, _ = random_split(len(y), s)
        P[s] = dict(tr=tr, va=va, val={}, oof={m: np.zeros(len(tr)) for m in ALL_MEMBERS}, baseline=b)
    for (s, kind, k), pred, out in res:
        if kind == 'val':
            P[s]['val'] = out
        else:
            b = sth_folds(y[P[s]['tr']], s)[k][1]
            for m in ALL_MEMBERS:
                P[s]['oof'][m][b] = out[m]
    return P


def _compute_clf():
    P, rows, preds, coefs = get_PRED(), [], [], []
    for s in SEEDS:
        tr, va = P[s]['tr'], P[s]['va']
        Ts = tokens_for(s)
        cand = {'baseline (leak-free)': P[s]['baseline']}
        for name in TOKEN_MODELS:
            p, hp, m = token_fit(name, Ts, s, tr, va)
            cand[name] = p
            if name.startswith('tokens L1'):
                coefs += [dict(seed=s, token=w, coef=c) for w, c in zip(VOCAB, m.coef_[0])]
        for name, mem in ENSEMBLES.items():
            cand[name] = ensemble_prob(mem, P[s]['oof'], P[s]['val'], y[tr])
        for name, p in cand.items():
            rows.append(dict(seed=s, model=name, auc=roc_auc_score(y[va], p), acc=accuracy_score(y[va], p > .5)))
            preds.append(pd.DataFrame({'seed': s, 'model': name, 'row': va, 'y': y[va], 'p': p}))
        for name, mem in ENSEMBLES.items():   # 팀(소연) 방식: 검증 행끼리 순위 평균
            rows.append(dict(seed=s, model=name + ', team val-rank',
                             auc=roc_auc_score(y[va], np.mean([sth_rank(P[s]['val'][m]) for m in mem], 0)), acc=np.nan))
    CLF, PRD, COEF = pd.DataFrame(rows), pd.concat(preds, ignore_index=True), pd.DataFrame(coefs)
    CLF.to_csv(f'{OUT_DIR}/classifier_val.csv', index=False)
    PRD.to_csv(f'{OUT_DIR}/val_predictions.csv', index=False)
    COEF.to_csv(f'{OUT_DIR}/token_l1_coefficients.csv', index=False)
    return CLF, PRD, COEF


def _compute_err():
    # S+T+H (c) 보정 확률 0.5 기준 판정. 검증 행, seed 통합. 라벨은 평가에만 사용
    _, PRD, _ = get_CLF()
    g = PRD[PRD.model == 'S+T+H (c)'].copy()
    g['pred'] = (g.p > .5).astype(int)
    T_rows = np.vstack([tokens_for(s)[r] for s, r in zip(g.seed, g.row)])
    out = {}
    for name, grp, pos in (('missed ASD (FN) vs caught ASD (TP)', 1, 0), ('false alarm TC (FP) vs correct TC (TN)', 0, 1)):
        k = (g.y == grp).to_numpy()
        lab = (g.pred[k] == pos).astype(int).to_numpy()       # 1 = 오류 쪽
        z, d, ya, yt = fightin_words(T_rows[k], lab)
        out[name] = pd.DataFrame({'z': z, 'n_error': ya, 'n_correct': yt}, index=VOCAB).sort_values('z')
        out[name].attrs['n'] = (int(lab.sum()), int((1 - lab).sum()))
    pd.concat({k: v.z for k, v in out.items()}, axis=1).round(3).to_csv(f'{OUT_DIR}/error_fightin_words.csv')
    return out


def get_FWS():   return _cached("FWS: Fightin' Words (전체)", _compute_fw)
def get_SUBFW(): return _cached("SUBFW: Fightin' Words (하위군)", _compute_sub)
def get_PRED():  return _cached('PRED: 멤버 적합 (검증 + 학습 행 OOF)', _compute_pred)
def get_CLF():   return _cached('CLF: 분류기 비교', _compute_clf)
def get_ERR():   return _cached('ERR: 오류 분석', _compute_err)


READY = True
print(f'DATA_PATH={DATA_PATH}  QUICK={QUICK}  N_JOBS={N_JOBS}  RUN_TEST={RUN_TEST}  OUT_DIR={OUT_DIR}  wordcloud package: {HAVE_WC}')
print(len(VOCAB), 'tokens; 제외된 희귀 토큰:', RARE)
""", guard=False)

md(r"""
## 2. leak-free 규칙이 토큰에 미친 영향 (라벨 미사용)

seed 0 학습 행으로 만든 규칙에서, 원래 표와 leak-free 표의 토큰 비율 차이.
""")
code(r"""
lf = pd.Series(tokens_for(SEEDS[0]).mean(0), index=VOCAB)
raw = TOK.mean()
pd.DataFrame({'raw': raw, 'leak-free (seed 0)': lf, 'diff': lf - raw}).sort_values('diff').round(3)
""")

md(r"""
## 3. Fightin' Words (학습 행, seed 평균; leak-free 토큰)
""")
code(r"""
get_FWS().round(2)
""")
code(r"""
FWS = get_FWS()
fig, ax = plt.subplots(figsize=(6, 0.22 * len(FWS) + 1))
ax.barh(FWS.index, FWS.z, xerr=FWS.z_sd, color=['#d62728' if v > 0 else '#1f77b4' for v in FWS.z], alpha=.85, error_kw=dict(lw=.6))
for x in (-1.96, 1.96):
    ax.axvline(x, c='grey', ls=':', lw=.8)
ax.axvline(0, c='k', lw=.6); ax.set_xlabel('weighted log-odds z (ASD + / TC −), mean ± sd over seeds, training rows')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig5a_logodds_bars.png', dpi=200); plt.show()
""")
code(r"""
fig, ax = plt.subplots(figsize=(10, 6))
draw_cloud(ax, get_FWS(), "Leak-free phenotype descriptors: red = ASD-leaning, blue = TC-leaning (size = |z|)")
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig5b_wordcloud_all.png', dpi=200); plt.show()
""")
code(r"""
SUB = get_SUBFW()
keys = list(SUB)
nrow = int(np.ceil(len(keys) / 2))
fig, axes = plt.subplots(nrow, 2, figsize=(12, 3.4 * nrow))
for ax, k in zip(np.ravel(axes), keys):
    draw_cloud(ax, SUB[k], k, min_abs_z=0.3, max_font=26, min_font=6)
for ax in np.ravel(axes)[len(keys):]:
    ax.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig5c_wordcloud_subgroups.png', dpi=200); plt.show()
""")

md(r"""
## 4. 성능: 토큰 모델, 소연 방식, 소연 방식 + 토큰 (검증, seed 평균 ± sd)

- 정확도는 확률 0.5 기준. 앙상블 확률은 학습 행 OOF로 보정한 개인 단위 점수다.
- `..., team val-rank`: 팀 스크립트와 똑같이 검증 행끼리 순위 평균 (S+T+H는 .685가 나와야 한다).
- `S+T+H + tokens`: 서술어 L1 모델을 다섯 번째 멤버로(1/5씩, 미리 고정).
""")
code(r"""
CLF, _, _ = get_CLF()
order = ['baseline (leak-free)', 'tokens Bernoulli NB', 'tokens L1 logistic', 'S+T+H (c)', 'S+T+H + tokens',
         'S+T+H (c), team val-rank', 'S+T+H + tokens, team val-rank']
tab = CLF.groupby('model').agg(auc=('auc', 'mean'), auc_sd=('auc', 'std'), acc=('acc', 'mean'), acc_sd=('acc', 'std'))
display(tab.reindex(order).round(3))
piv = CLF.pivot(index='seed', columns='model', values='auc')
for a, b in [('S+T+H + tokens', 'S+T+H (c)'), ('S+T+H (c)', 'baseline (leak-free)'), ('tokens L1 logistic', 'baseline (leak-free)')]:
    d = piv[a] - piv[b]
    print(f'{a} − {b}: {d.mean():+.3f}  seeds up {int((d > 0).sum())}/{len(d)}',
          f'  paired t p = {ttest_rel(piv[a], piv[b]).pvalue:.3f}' if len(d) > 1 else '')
""")
code(r"""
# 규칙 카드: L1 계수 (seed 평균), 0이 아닌 seed 수
_, _, COEF = get_CLF()
card = COEF.groupby('token').coef.agg(mean='mean', nonzero=lambda v: int((v != 0).sum())).query('nonzero > 0').sort_values('mean')
fig, ax = plt.subplots(figsize=(5.5, 0.25 * max(len(card), 4) + 1))
ax.barh(card.index, card['mean'], color=['#c0392b' if v > 0 else '#1f5fa8' for v in card['mean']])
for i, (w, r) in enumerate(card.iterrows()):
    ax.text(r['mean'], i, f"  {int(r['nonzero'])}/{len(SEEDS)}", va='center', fontsize=7)
ax.axvline(0, c='k', lw=.6); ax.set_xlabel('L1 logistic coefficient (mean over seeds; ASD + / TC −)')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig5e_rule_card.png', dpi=200); plt.show()
""")

md(r"""
## 5. 누구를 놓치는가: 소연 방식의 오류를 서술어로 보기

- S+T+H (c)의 보정 확률 0.5 기준 판정을 검증 행에서 seed 통합으로 모은다.
- **왼쪽**: ASD 중 놓친 사람(위음성, 빨강 쪽) vs 잡은 사람(진양성, 파랑 쪽).
- **오른쪽**: TC 중 잘못 경보된 사람(위양성, 빨강 쪽) vs 맞게 분류된 사람(진음성, 파랑 쪽).
- 같은 피험자가 여러 seed의 검증 세트에 들어갈 수 있으므로 **기술 통계**로 읽는다.
""")
code(r"""
ERR = get_ERR()
for k, v in ERR.items():
    print(k, ' n(error, correct) =', v.attrs.get('n'))
display(pd.concat({k: v.z for k, v in ERR.items()}, axis=1).round(2))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, (k, v) in zip(axes, ERR.items()):
    draw_cloud(ax, v, k + '\nred = error side, blue = correct side', min_abs_z=0.3, max_font=28, min_font=6)
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/fig6_error_wordclouds.png', dpi=200); plt.show()
""")

md(r"""
## (최종 보고 전용) 테스트 세트

`NB_RUN_TEST=1`일 때만. 멤버와 토큰 모델은 학습 세트로만 적합하고, 보정은 학습 행 OOF 그대로 쓴다.
""")
code(r"""
if RUN_TEST:
    P = get_PRED()
    res = Parallel(n_jobs=N_JOBS)(delayed(member_job)(s, 'test') for s in SEEDS)
    rows = []
    for (s, _, _), te, out in res:
        tr = P[s]['tr']
        for name, mem in ENSEMBLES.items():
            p = ensemble_prob(mem, P[s]['oof'], out, y[tr])
            rows.append(dict(seed=s, model=name, test_auc=roc_auc_score(y[te], p), test_acc=accuracy_score(y[te], p > .5)))
        p = out['tok']
        rows.append(dict(seed=s, model='tokens L1 logistic', test_auc=roc_auc_score(y[te], p), test_acc=accuracy_score(y[te], p > .5)))
    TEST = pd.DataFrame(rows)
    TEST.to_csv(f'{OUT_DIR}/TEST_results.csv', index=False)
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
