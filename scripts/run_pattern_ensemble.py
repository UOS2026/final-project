"""Missingness-pattern-aware ensemble (validation only, inductive; leak-free with ABIDE_LEAKFREE=1).

Members (the same models as run_stats3.py):
  glm   quadratic-IQ GLM, F1 + median imputation
  pat   pattern submodels of the quadratic GLM (no imputation)
  rf    the final-RF recipe
Subjects are split into IQ patterns by what is observed: A = VIQ and PIQ observed, B = VIQ / PIQ missing but FIQ
observed, C = no FIQ. For every seed, 5-fold out-of-fold (OOF) predictions of the three members are made on the
222 training rows (every member is refit inside each fold). The rank-average weights are chosen on those OOF
predictions only, from the simplex grid with step .25:
  global   one weight vector for everybody
  pattern  one weight vector per pattern (pattern C, and any pattern with < 20 training subjects or one class,
           falls back to the global vector)
Validation rows are scored with those weights; validation labels are never used to choose anything. The equal
1/3 weights of combine_stats_rf.py are the reference. The leak-free rule itself is fit on all training rows of the
seed (a small in-training simplification for the OOF step; validation is unaffected).

Usage (from final/): [ABIDE_LEAKFREE=1] python -I scripts/run_pattern_ensemble.py data_option3/abide.csv <out_dir>
"""
import itertools
import os
import sys
import warnings

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

KEY4 = ['VIQ', 'FIQ', 'PIQ', 'func_mean_fd']
GRID = [w for w in itertools.product(np.arange(0, 1.01, .25), repeat=3) if abs(sum(w) - 1) < 1e-9]
MEMBERS = ('glm', 'pat', 'rf')


def R(p):
    return rankdata(p) / len(p)


def quad(Z):
    return np.column_stack([Z, Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 0] * Z[:, 1]])


def members_fit_predict(L, S, LF, df, d, X1, cols1, Xa, cols, y, fit_rows, pred_rows, seed):
    """Fit the three members on fit_rows, predict pred_rows. d: raw table after the leak-free rule."""
    from sklearn.ensemble import RandomForestClassifier
    from run_rf_focus import apply_iqdev, iqdev_stats
    out = {}
    # glm: F1 + median imputation (median from fit_rows), standardised on fit_rows
    k4 = [cols1.index(c) for c in KEY4]
    A = X1[:, k4].copy()
    med = np.nanmedian(A[fit_rows], 0)
    A = np.where(np.isnan(A), med, A)
    mu, sd = A[fit_rows].mean(0), A[fit_rows].std(0) + 1e-9
    Z = (A - mu) / sd
    out['glm'] = S.logit_predict(S.logit_fit(quad(Z[fit_rows]), y[fit_rows]), quad(Z[pred_rows]))
    # pattern submodels on the raw values (log FD)
    raw = np.array(d[KEY4].astype(float).to_numpy(), copy=True)
    raw[:, 3] = np.log(raw[:, 3])
    obs = ~np.isnan(raw)
    p = np.array(out['glm'], float)
    cache = {}
    for i, v in enumerate(pred_rows):
        o = tuple(obs[v])
        if o not in cache:
            rows = fit_rows[np.all(obs[fit_rows][:, list(o)], 1)] if any(o) else fit_rows[:0]
            if len(rows) < 40:
                cache[o] = None
            else:
                oi = [k for k in range(4) if o[k]]
                m_, s_ = raw[rows][:, oi].mean(0), raw[rows][:, oi].std(0) + 1e-9

                def des(Zo, oi=oi):
                    pos = {c: a for a, c in enumerate(oi)}
                    c = [Zo[:, a] for a in range(len(oi))]
                    c += [Zo[:, pos[k]] ** 2 for k in (0, 1) if k in pos]
                    if 0 in pos and 1 in pos:
                        c.append(Zo[:, pos[0]] * Zo[:, pos[1]])
                    return np.column_stack(c)
                cache[o] = (oi, m_, s_, des, S.logit_fit(des((raw[rows][:, oi] - m_) / s_), y[rows]))
        c = cache[o]
        if c is not None:
            oi, m_, s_, des, f = c
            p[i] = S.logit_predict(f, des(((raw[v, oi] - m_) / s_)[None]))[0]
    out['pat'] = p
    # final-RF recipe
    Xi = L.apply_imputer(L.fit_imputer(Xa[fit_rows], 'missforest'), Xa, 'missforest')
    Zr, _ = apply_iqdev(Xi, cols, iqdev_stats(Xi, cols, fit_rows, y))
    rf = RandomForestClassifier(1000, min_samples_leaf=5, max_features='sqrt', max_samples=0.5, criterion='entropy',
                                random_state=seed, n_jobs=1).fit(Zr[fit_rows], y[fit_rows])
    out['rf'] = rf.predict_proba(Zr[pred_rows])[:, 1]
    return out


def best_w(P, y, mask):
    if mask.sum() < 20 or y[mask].min() == y[mask].max():
        return None
    from sklearn.metrics import roc_auc_score
    sc = [roc_auc_score(y[mask], sum(w[k] * P[m][mask] for k, m in enumerate(MEMBERS))) for w in GRID]
    return GRID[int(np.argmax(sc))]


def task(csv, seed):
    sys.path.insert(0, LIB)
    warnings.filterwarnings('ignore')
    import abide_lab as L
    import leakfree as LF
    import run_stats as S
    import run_val_improve as RV
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from run_rf_focus import FEAT
    from run_val_grid import FEATURES
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    d = LF.leakfree_df(df, tr) if LF.enabled() else df
    X1df, _ = RV.features(L, df, 'F1 clean', tr)
    X1, cols1 = X1df.to_numpy(float), list(X1df.columns)
    X, _ = L.preprocess_v2(d, **FEATURES[FEAT])
    if LF.enabled():
        X = X[LF.leakfree_cols(X.columns)]
    Xa, cols = X.to_numpy(float), list(X.columns)
    viq, fiq = d['VIQ'].notna().to_numpy() & d['PIQ'].notna().to_numpy(), d['FIQ'].notna().to_numpy()
    pat = np.where(viq, 'A', np.where(fiq, 'B', 'C'))

    # OOF on the training rows
    oof = {m: np.zeros(len(tr)) for m in MEMBERS}
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y[tr]):
        o = members_fit_predict(L, S, LF, df, d, X1, cols1, Xa, cols, y, tr[a], tr[b], seed)
        for m in MEMBERS:
            oof[m][b] = o[m]
    Po = {m: R(oof[m]) for m in MEMBERS}
    yt, pt = y[tr], pat[tr]
    w_glob = best_w(Po, yt, np.ones(len(tr), bool))
    w_pat = {g: best_w(Po, yt, pt == g) or w_glob for g in 'ABC'}
    oof_auc = {m: roc_auc_score(yt, oof[m]) for m in MEMBERS}

    # validation
    v = members_fit_predict(L, S, LF, df, d, X1, cols1, Xa, cols, y, tr, va, seed)
    Pv = {m: R(v[m]) for m in MEMBERS}
    pv = pat[va]
    comb = {
        'equal 1/3': sum(Pv[m] for m in MEMBERS) / 3,
        'global OOF weights': sum(w_glob[k] * Pv[m] for k, m in enumerate(MEMBERS)),
        'pattern OOF weights': np.array([sum(w_pat[g][k] * Pv[m][i] for k, m in enumerate(MEMBERS))
                                         for i, g in enumerate(pv)]),
    }
    rows = []
    for name, p in {**{m: v[m] for m in MEMBERS}, **comb}.items():
        r = dict(model=name, seed=seed, val_auc=roc_auc_score(y[va], p))
        for g in 'AB':
            m = pv == g
            if m.sum() >= 10 and y[va][m].min() != y[va][m].max():
                r[f'auc_{g}'] = roc_auc_score(y[va][m], p[m])
        rows.append(r)
    info = dict(seed=seed, w_global=w_glob, **{f'w_{g}': w_pat[g] for g in 'ABC'},
                n_train={g: int((pt == g).sum()) for g in 'ABC'}, n_val={g: int((pv == g).sum()) for g in 'ABC'},
                **{f'oof_{m}': round(x, 3) for m, x in oof_auc.items()})
    return rows, info


def main():
    csv, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    res = Parallel(n_jobs=5)(delayed(task)(csv, s) for s in range(5))
    d = pd.DataFrame([r for rr, _ in res for r in rr])
    d.to_csv(os.path.join(out, 'pattern_ensemble_val.csv'), index=False)
    info = pd.DataFrame([i for _, i in res])
    info.to_csv(os.path.join(out, 'pattern_ensemble_weights.csv'), index=False)
    pd.set_option('display.width', 250)
    print(d.groupby('model')[['val_auc', 'auc_A', 'auc_B']].mean().round(3).to_string())
    print(d.groupby('model').val_auc.std().round(3).to_string())
    print(info.to_string(index=False))


if __name__ == '__main__':
    main()
