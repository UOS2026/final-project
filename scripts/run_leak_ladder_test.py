"""Leak ladder on the held-out test rows, once (results/final_test/PLAN.md section 7; ABIDE I, seeds 0-4).

NOT a candidate for the final model. The ladder (scripts/run_leak_max.py, results/leak_max_note.md) shows how far the
score climbs when leakage is used on purpose; this script adds the test rows to it for the report appendix.

Everything is taken from run_leak_max unchanged: tiers, leak features, models, random seeds.  The leak features of the
validation and the test rows are built from the labels of the training rows only (the label array handed to the
prediction step has every label outside the training rows hidden).  Each model is fit once on the training rows and
predicts the validation and the test rows from that fit.

Rules (same as scripts/run_final_test.py): the validation AUROC is computed first; a unit whose 5-seed mean differs
from the stored value (results/leak_max/leak_max_val.csv) by more than .005 is not scored on test.  The test labels
are read once; the script refuses to run again when leak_ladder_test.csv exists.

Usage (from final/):
    python -I scripts/run_leak_ladder_test.py data_option3/abide.csv results/final_test --val-only
    python -I scripts/run_leak_ladder_test.py data_option3/abide.csv results/final_test
Code by Claude (on request).
"""
import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

LIB = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(LIB)
sys.path.insert(0, LIB)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402

import abide_lab as AL  # noqa: E402
import run_leak_max as LM  # noqa: E402

GATE = 0.005
SEEDS = range(5)
UNITS = [('T0', 'rf'), ('T0', 'mean5'), ('T1', 'rf'), ('T1', 'mean5'), ('T2', 'xgb'), ('T2', 'mean5'),
         ('T3a', 'mean5'), ('T3b', 'hgb'), ('T3b', 'mean5'),
         ('signal', 'leak_nb'), ('signal', 'SUB_ID_nearest'), ('signal', 'nb_k3'), ('signal', 'has_ADOS'),
         ('signal', 'DSM_IV_TR>0')]


def predict_seed(csv, seed):
    """run_leak_max.run_seed with the test rows appended to the rows that are predicted; nothing is scored here."""
    df = AL.load_raw(csv)
    X0, _ = AL.preprocess_v2(df)
    X0 = X0.reset_index(drop=True)
    S, INS = LM.process_states(df), LM.instrument_block(df)
    y_all = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    site = df['SITE_ID'].astype(str).to_numpy()
    sub_id = df['SUB_ID'].to_numpy().astype(float)
    tr, va, te = AL.random_split(len(y_all), seed)
    y = np.full(len(y_all), -9)       # labels outside the training rows are hidden from the prediction step
    y[tr] = y_all[tr]
    ap = np.r_[va, te]                # validation rows first, then test rows

    L_tr, L_ap = LM.oof(lambda f, a: LM.leak_encode(S, site, y, f, a), tr, ap, y, seed)
    N_tr, N_ap = LM.oof(lambda f, a: LM.neighbour_encode(sub_id, site, y, f, a), tr, ap, y, seed)
    art = pd.DataFrame({'SUB_ID': sub_id, 'row_number': df['Unnamed: 0.1'].to_numpy().astype(float)})
    dsm = pd.DataFrame({'DSM_IV_TR': pd.to_numeric(df['DSM_IV_TR'], errors='coerce')})

    def block(rows, L, N):
        b = {'T0': X0.iloc[rows].reset_index(drop=True)}
        b['T1'] = pd.concat([b['T0'], L], axis=1)
        b['T2'] = pd.concat([b['T1'], art.iloc[rows].reset_index(drop=True), N], axis=1)
        b['T3a'] = pd.concat([b['T2'], INS.iloc[rows].reset_index(drop=True)], axis=1)
        b['T3b'] = pd.concat([b['T3a'], dsm.iloc[rows].reset_index(drop=True)], axis=1)
        return b

    B_tr, B_ap = block(tr, L_tr, N_tr), block(ap, L_ap, N_ap)
    leak_cols = set(L_ap.columns) | set(art.columns) | set(N_ap.columns) | set(INS.columns) | {'DSM_IV_TR'}
    P = {}
    for tier in LM.TIERS:
        cols = list(B_ap[tier].columns)
        lc = [c for c in cols if c in leak_cols]
        ps = {}
        for name, m in LM.models(seed, lc, cols).items():
            if m is None:
                continue
            ps[name] = LM.fit_proba(m, B_tr[tier], y[tr], B_ap[tier])
            P[(tier, name)] = ps[name]
        P[(tier, 'mean5')] = np.mean(list(ps.values()), 0)
    prior = y[tr].mean()
    P[('signal', 'leak_nb')] = L_ap['leak_nb'].to_numpy(float)
    P[('signal', 'nb_k3')] = N_ap['nb_k3'].fillna(prior).to_numpy(float)
    P[('signal', 'SUB_ID_nearest')] = N_ap[['nb_low', 'nb_up']].mean(1).fillna(prior).to_numpy(float)
    P[('signal', 'has_ADOS')] = INS.iloc[ap]['has_ADOS_TOTAL'].to_numpy(float)
    P[('signal', 'DSM_IV_TR>0')] = (dsm.iloc[ap]['DSM_IV_TR'].fillna(0) > 0).to_numpy(float)
    return seed, {u: np.asarray(P[u], float) for u in UNITS}


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument('csv')
    ap_.add_argument('out')
    ap_.add_argument('--val-only', action='store_true')
    a = ap_.parse_args()
    res_file = os.path.join(a.out, 'leak_ladder_test.csv')
    if os.path.exists(res_file) and not a.val_only:
        sys.exit(f'{res_file} exists: the ladder was already scored on test. Nothing is scored twice.')
    import sklearn
    import xgboost
    print(f'versions: python {sys.version.split()[0]} numpy {np.__version__} pandas {pd.__version__} '
          f'sklearn {sklearn.__version__} xgboost {xgboost.__version__} | val_only={a.val_only} | '
          f'{time.strftime("%Y-%m-%d %H:%M:%S")}', flush=True)

    cache = os.path.join(a.out, 'leak_ladder_preds.pkl')
    if os.path.exists(cache):
        P = pickle.load(open(cache, 'rb'))
        print(f'predictions read from {cache}', flush=True)
    else:
        t = time.time()
        with ProcessPoolExecutor(5) as ex:
            P = dict(ex.map(predict_seed, [a.csv] * 5, SEEDS))
        pickle.dump(P, open(cache, 'wb'))
        print(f'predictions for the validation and test rows: {time.time() - t:.0f} s', flush=True)

    y = (AL.load_raw(a.csv)['DX_GROUP'] == 1).astype(int).to_numpy()
    old = pd.read_csv(os.path.join(ROOT, 'results', 'leak_max', 'leak_max_val.csv')).set_index(['tier', 'model', 'seed'])
    split = {s: AL.random_split(len(y), s) for s in SEEDS}
    nv = {s: len(split[s][1]) for s in SEEDS}

    gate, passed = [], []
    for u in UNITS:                                   # validation first; no test label is read in this loop
        val = np.array([roc_auc_score(y[split[s][1]], P[s][u][:nv[s]]) for s in SEEDS])
        exp = np.array([old.loc[u + (s,), 'auroc'] for s in SEEDS])
        d = val.mean() - exp.mean()
        ok = abs(d) <= GATE
        gate.append(dict(stage=u[0], model=u[1], repo_val_auc=exp.mean(), val_auc=val.mean(), diff=d, passed=ok,
                         max_abs_seed_diff=np.abs(val - exp).max(), val_only=a.val_only,
                         val_auc_per_seed=' '.join(f'{v:.4f}' for v in val)))
        print(f'[gate {"PASS" if ok else "FAIL"}] {u[0]} {u[1]}: val AUROC {val.mean():.4f} vs repo {exp.mean():.4f} '
              f'(diff {d:+.4f}, largest per-seed diff {np.abs(val - exp).max():.4f})', flush=True)
        if ok:
            passed.append(u)
    G = pd.DataFrame(gate)
    gf = os.path.join(a.out, 'leak_ladder_gate.csv')
    G.to_csv(gf, mode='a', header=not os.path.exists(gf), index=False)
    if a.val_only:
        print('val-only run: no test label was read.')
        return

    rows = []
    for u in passed:                                  # the test labels are read here, once
        for s in SEEDS:
            _, va, te = split[s]
            pv, pt = P[s][u][:nv[s]], P[s][u][nv[s]:]
            acc = u[0] != 'signal'
            rows.append(dict(stage=u[0], model=u[1], seed=s, val_auc=roc_auc_score(y[va], pv),
                             test_auc=roc_auc_score(y[te], pt),
                             val_acc=accuracy_score(y[va], (pv >= 0.5).astype(int)) if acc else np.nan,
                             test_acc=accuracy_score(y[te], (pt >= 0.5).astype(int)) if acc else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(res_file, index=False)
    g = R.groupby(['stage', 'model'], sort=False)
    summ = g.agg(n_seeds=('seed', 'count'), val_auc_mean=('val_auc', 'mean'), val_auc_sd=('val_auc', 'std'),
                 test_auc_mean=('test_auc', 'mean'), test_auc_sd=('test_auc', 'std'),
                 val_acc_mean=('val_acc', 'mean'), val_acc_sd=('val_acc', 'std'),
                 test_acc_mean=('test_acc', 'mean'), test_acc_sd=('test_acc', 'std')).reset_index()
    summ['test_auc_per_seed'] = g.test_auc.apply(lambda v: ' / '.join(f'{x:.3f}' for x in v)).to_numpy()
    summ.to_csv(os.path.join(a.out, 'leak_ladder_test_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print('\nleak ladder, mean over seeds 0-4 (upper bound that shows the leak; not a model candidate)')
    print(summ.round(4).to_string(index=False))
    for u in UNITS:
        if u not in passed:
            print('[not scored: validation not reproduced]', *u)


if __name__ == '__main__':
    main()
