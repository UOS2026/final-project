"""Leak ladder: how far validation AUROC climbs when leakage is used on purpose (ABIDE I, inductive, validation only).

The team already knew that the raw table contains columns that give away the diagnosis. This script re-runs that fact
on 2026-12-06 so the report can show it (the "observation" step of the leak-discovery story), with leakage used and
weighted on purpose. It is NOT a candidate for the final model: every tier above T0 uses information that a new,
undiagnosed subject would not have in the same form. Test rows are never scored and their labels are never read.

Tiers (each one adds to the previous one):
  T0   notebook inputs as given (IQ test types and missingness kept) = the course's X, preprocess_v2 defaults
  T1   + process-leak encodings fit on training labels only: for every notebook column, the ASD log-odds of the
         row's (site, state) cell relative to its site (state = test name, or measured vs missing; out-of-fold on
         training rows), their sum (a naive-Bayes leak score) and counts of exclusive cells
  T2   + artefacts: SUB_ID, row number, labels of the nearest training SUB_IDs at the same site
  T3a  + diagnostic instruments and medication (ADOS, ADI-R, SRS, SCQ, AQ, Vineland: values and measured flags)
  T3b  + DSM_IV_TR (the diagnosis subtype)

Models per tier: HGB, XGBoost, XGBoost with leak features up-weighted (feature_weights), RF, LR, mean of the five,
and a stack (logistic regression on the out-of-fold T0 ensemble logit plus the leak summaries; it learns the weights).

Usage (from final/): python -I scripts/run_leak_max.py data_option3/abide.csv results/leak_max
"""
import os
import sys
import warnings

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
os.environ.setdefault('OMP_NUM_THREADS', '4')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import abide_lab as AL  # noqa: E402

warnings.filterwarnings('ignore')

INSTR = ['ADI_R_SOCIAL_TOTAL_A', 'ADI_R_VERBAL_TOTAL_BV', 'ADI_RRB_TOTAL_C', 'ADI_R_ONSET_TOTAL_D', 'ADOS_TOTAL',
         'ADOS_COMM', 'ADOS_SOCIAL', 'ADOS_STEREO_BEHAV', 'ADOS_GOTHAM_SOCAFFECT', 'ADOS_GOTHAM_RRB',
         'ADOS_GOTHAM_TOTAL', 'ADOS_GOTHAM_SEVERITY', 'SRS_RAW_TOTAL', 'SRS_AWARENESS', 'SRS_COGNITION',
         'SRS_COMMUNICATION', 'SRS_MOTIVATION', 'SRS_MANNERISMS', 'SCQ_TOTAL', 'AQ_TOTAL', 'VINELAND_ABC_STANDARD',
         'VINELAND_SUM_SCORES', 'VINELAND_COMMUNICATION_STANDARD', 'VINELAND_SOCIAL_STANDARD',
         'VINELAND_DAILYLVNG_STANDARD', 'CURRENT_MED_STATUS', 'OFF_STIMULANTS_AT_SCAN']
INSTR_STR = ['COMORBIDITY', 'MEDICATION_NAME']
TIERS = ['T0', 'T1', 'T2', 'T3a', 'T3b']
LEAK_SUMMARY = ['leak_nb', 'ex_asd', 'ex_tc', 'nb_low', 'nb_up', 'nb_k3']


# ----------------------------------------------------------------------------- leak features
def process_states(df):
    """State of every notebook column per row: measured vs missing for numbers, the cleaned value for categories."""
    num_cols, cat_cols = AL.column_lists(df)
    S = {}
    for c in num_cols:
        S['m:' + c] = np.where(df[c].isna(), 'NA', 'ok')
    for c in cat_cols:
        if c == 'SITE_ID':
            continue
        v = AL._clean_cat(df[c])
        if c.endswith('_TEST_TYPE'):
            v = v.str.lower()
        S['s:' + c] = v.fillna('NA').astype(str).to_numpy()
    return pd.DataFrame(S)


def leak_encode(S, site, y, fit, app, b=1.0):
    """Within-site log-odds shift of each (site, state) cell, fit on rows `fit`, applied to rows `app`.

    The cell rate is shrunk toward the site rate (b pseudo-counts), and the site rate toward the overall rate, so a
    cell never seen in training gets 0 and a column that is constant within a site gives about 0.
    """
    p = y[fit].mean()
    g = pd.DataFrame({'s': site[fit], 'y': y[fit]}).groupby('s').y.agg(['sum', 'count'])
    n1s = pd.Series(site[app]).map(g['sum']).fillna(0).to_numpy()
    ns = pd.Series(site[app]).map(g['count']).fillna(0).to_numpy()
    ps = (n1s + p) / (ns + 1.0)
    lo_site = np.log(ps / (1 - ps))
    dev = np.zeros((len(app), S.shape[1]))
    ex_a, ex_t = np.zeros(len(app)), np.zeros(len(app))
    n0s = ns - n1s
    for k, c in enumerate(S.columns):
        st = S[c].to_numpy()
        d = pd.DataFrame({'k': site[fit] + '|' + st[fit], 'y': y[fit]}).groupby('k').y.agg(['sum', 'count'])
        key = pd.Series(site[app] + '|' + st[app])
        n1 = key.map(d['sum']).fillna(0).to_numpy()
        n0 = key.map(d['count']).fillna(0).to_numpy() - n1
        dev[:, k] = np.log((n1 + b * ps) / (n0 + b * (1 - ps))) - lo_site
        ex_a += (n1 >= 2) & (n0 == 0) & (n0s >= 2)
        ex_t += (n0 >= 2) & (n1 == 0) & (n1s >= 2)
    out = pd.DataFrame(dev, columns=['te_' + c for c in S.columns])
    out['leak_nb'] = dev.sum(1) + lo_site
    out['ex_asd'], out['ex_tc'] = ex_a, ex_t
    return out


def neighbour_encode(sub_id, site, y, fit, app):
    """Labels of the nearest training SUB_IDs at the same site (the row itself is never its own neighbour)."""
    fit = np.asarray(fit)
    rows = []
    for i in app:
        m = fit[(site[fit] == site[i]) & (fit != i)]
        ids, ys = sub_id[m], y[m]
        lo, up = ids < sub_id[i], ids > sub_id[i]
        r = dict(nb_low=np.nan, nb_up=np.nan, gap_low=np.nan, gap_up=np.nan, nb_k3=np.nan)
        if lo.any():
            j = np.argmax(np.where(lo, ids, -np.inf))
            r['nb_low'], r['gap_low'] = ys[j], sub_id[i] - ids[j]
        if up.any():
            j = np.argmin(np.where(up, ids, np.inf))
            r['nb_up'], r['gap_up'] = ys[j], ids[j] - sub_id[i]
        if len(m):
            r['nb_k3'] = ys[np.argsort(np.abs(ids - sub_id[i]), kind='stable')[:3]].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def oof(fn, tr, va, y, seed):
    """Training rows get out-of-fold values (5 folds inside training); validation rows use all training rows."""
    parts = [None] * len(tr)
    for f_idx, a_idx in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y[tr]):
        block = fn(tr[f_idx], tr[a_idx])
        for k, j in enumerate(a_idx):
            parts[j] = block.iloc[k]
    return pd.DataFrame(parts).reset_index(drop=True), fn(tr, va).reset_index(drop=True)


def instrument_block(df):
    out = {}
    for c in INSTR:
        v = pd.to_numeric(df[c], errors='coerce')
        out[c], out['has_' + c] = v, v.notna().astype(float)
    for c in INSTR_STR:
        v = AL._clean_cat(df[c])
        out['has_' + c] = (v.notna() & ~v.str.lower().isin(['none', 'n/a', 'na', '0'])).astype(float)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- models
def models(seed, leak_cols, cols):
    w = np.array([5.0 if c in leak_cols else 1.0 for c in cols])
    base = dict(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bynode=0.5,
                min_child_weight=2, reg_lambda=1.0, tree_method='hist', random_state=seed, n_jobs=4,
                eval_metric='logloss')
    return {
        'hgb': HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=10, l2_regularization=1.0, random_state=seed),
        'xgb': xgb.XGBClassifier(**base),
        'xgb_w5': xgb.XGBClassifier(**base, feature_weights=w) if leak_cols else None,
        'rf': make_pipeline(SimpleImputer(strategy='median'),
                            RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features='sqrt',
                                                   max_samples=0.5, criterion='entropy', random_state=seed,
                                                   n_jobs=4)),
        'lr': make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                            LogisticRegression(C=0.1, max_iter=2000)),
    }


def fit_proba(model, Xtr, ytr, Xap):
    Xtr = Xtr.astype(float)
    Xap = Xap.astype(float)
    model.fit(Xtr.to_numpy(), ytr)
    return model.predict_proba(Xap.to_numpy())[:, 1]


def t0_oof_logit(X0, y, tr, va, seed):
    """Out-of-fold T0 ensemble (HGB + RF + LR mean) on training rows, and the full-training fit on validation rows."""
    def ens(fit, app):
        ms = models(seed, [], list(X0.columns))
        p = np.mean([fit_proba(ms[k], X0.iloc[fit], y[fit], X0.iloc[app]) for k in ('hgb', 'rf', 'lr')], 0)
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return pd.DataFrame({'t0_logit': np.log(p / (1 - p))})
    return oof(ens, tr, va, y, seed)


# ----------------------------------------------------------------------------- run
def run_seed(df, X0, S, INS, seed):
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    site = df['SITE_ID'].astype(str).to_numpy()
    sub_id = df['SUB_ID'].to_numpy().astype(float)
    tr, va, _ = AL.random_split(len(y), seed)          # the third part (test) is never touched

    L_tr, L_va = oof(lambda f, a: leak_encode(S, site, y, f, a), tr, va, y, seed)
    N_tr, N_va = oof(lambda f, a: neighbour_encode(sub_id, site, y, f, a), tr, va, y, seed)
    T_tr, T_va = t0_oof_logit(X0, y, tr, va, seed)
    art = pd.DataFrame({'SUB_ID': sub_id, 'row_number': df['Unnamed: 0.1'].to_numpy().astype(float)})
    dsm = pd.DataFrame({'DSM_IV_TR': pd.to_numeric(df['DSM_IV_TR'], errors='coerce')})

    def block(rows, L, N):
        b = {'T0': X0.iloc[rows].reset_index(drop=True)}
        b['T1'] = pd.concat([b['T0'], L], axis=1)
        b['T2'] = pd.concat([b['T1'], art.iloc[rows].reset_index(drop=True), N], axis=1)
        b['T3a'] = pd.concat([b['T2'], INS.iloc[rows].reset_index(drop=True)], axis=1)
        b['T3b'] = pd.concat([b['T3a'], dsm.iloc[rows].reset_index(drop=True)], axis=1)
        return b

    B_tr, B_va = block(tr, L_tr, N_tr), block(va, L_va, N_va)
    leak_cols = set(L_va.columns) | set(art.columns) | set(N_va.columns) | set(INS.columns) | {'DSM_IV_TR'}
    rows = []
    preds = {}

    def score(tier, name, p):
        rows.append(dict(seed=seed, tier=tier, model=name, auroc=roc_auc_score(y[va], p),
                         acc=accuracy_score(y[va], (p >= 0.5).astype(int)), n_features=B_va[tier].shape[1]))
        preds[(tier, name)] = p

    for tier in TIERS:
        cols = list(B_va[tier].columns)
        lc = [c for c in cols if c in leak_cols]
        ps = {}
        for name, m in models(seed, lc, cols).items():
            if m is None:
                continue
            ps[name] = fit_proba(m, B_tr[tier], y[tr], B_va[tier])
            score(tier, name, ps[name])
        score(tier, 'mean5', np.mean(list(ps.values()), 0))
        # stack: learns the weight of the T0 ensemble logit against the leak summaries available in this tier
        summ = [c for c in LEAK_SUMMARY if c in cols]
        extra = {'T3a': ['has_ADOS_TOTAL', 'has_SRS_RAW_TOTAL', 'has_ADI_R_SOCIAL_TOTAL_A', 'has_CURRENT_MED_STATUS'],
                 'T3b': ['has_ADOS_TOTAL', 'has_SRS_RAW_TOTAL', 'has_ADI_R_SOCIAL_TOTAL_A', 'has_CURRENT_MED_STATUS',
                         'DSM_IV_TR']}.get(tier, [])
        Ztr = pd.concat([T_tr, B_tr[tier][summ + extra]], axis=1)
        Zva = pd.concat([T_va, B_va[tier][summ + extra]], axis=1)
        st = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                           LogisticRegression(C=1.0, max_iter=2000))
        score(tier, 'stack', fit_proba(st, Ztr, y[tr], Zva))

    # single signals, for reading the ladder
    for name, v in [('leak_nb', L_va['leak_nb']), ('nb_k3', N_va['nb_k3'].fillna(y[tr].mean())),
                    ('SUB_ID_nearest', N_va[['nb_low', 'nb_up']].mean(1).fillna(y[tr].mean())),
                    ('has_ADOS', INS.iloc[va]['has_ADOS_TOTAL']),
                    ('DSM_IV_TR>0', (dsm.iloc[va]['DSM_IV_TR'].fillna(0) > 0).astype(float))]:
        rows.append(dict(seed=seed, tier='signal', model=name, auroc=roc_auc_score(y[va], np.asarray(v, float)),
                         acc=np.nan, n_features=1))
    return rows


def main():
    csv, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    df = AL.load_raw(csv)
    X0, _ = AL.preprocess_v2(df)
    X0 = X0.reset_index(drop=True)
    S = process_states(df)
    INS = instrument_block(df)
    R = pd.DataFrame([r for s in range(5) for r in run_seed(df, X0, S, INS, s)])
    R.to_csv(os.path.join(out, 'leak_max_val.csv'), index=False)
    g = R.groupby(['tier', 'model'], sort=False)
    summ = g.agg(auroc=('auroc', 'mean'), sd=('auroc', 'std'), acc=('acc', 'mean'),
                 n_features=('n_features', 'first')).reset_index()
    summ['per_seed'] = g.auroc.apply(lambda s: ' / '.join(f'{v:.3f}' for v in s)).to_numpy()
    summ.to_csv(os.path.join(out, 'leak_max_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(summ.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
