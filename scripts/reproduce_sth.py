"""Reproduce the S+T+H (team candidate (c)) validation numbers from scratch, in one command.

    python scripts/reproduce_sth.py                       # auto-finds abide.csv, uses all CPUs
    python scripts/reproduce_sth.py --data path/to/abide.csv --jobs 8
    python scripts/reproduce_sth.py --seeds 0             # one seed only (quick check, ~1/5 of the time)

What it computes (validation only; the test rows are never touched):
  * S+T+H, team style   : rank average of the 4 members within the validation rows   -> expected mean AUROC .685
  * S+T+H, per-subject  : each member score ranked against its training-row OOF scores,
                          averaged, then Platt-calibrated on training-row OOF      -> expected mean AUROC .683, acc .627
  * the 4 members alone (glm .670, pat .676, rf .659, H .678)
  * notebook baseline on the same leak-free input (0-fill + MLP)                     -> expected mean AUROC .564

Rules of Medical_Classification.ipynb: random_split seeds 0-4, everything is fit on the train rows only,
nothing is selected on validation (weights fixed at 1/4, lambda of H and calibration from train-row OOF).

Runtime: 5 seeds x (1 fit + 5 OOF fits) of the 4 members. ~5 min on 8 CPUs, ~10 min on 2 CPUs.
Outputs go to --out (default results/reproduce_sth/): per-seed table, validation predictions, versions.
The script exits with status 1 if a per-seed value differs from the expected one by more than --tol.
"""
import argparse
import copy
import json
import os
import platform
import sys
import time
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('PYTHONWARNINGS', 'ignore')
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, 'nb_builders'))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
import joblib  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402

import sth_lib as T  # noqa: E402  (soyeon's S, T, final RF and H, ported verbatim from scripts/)

# Expected per-seed validation values (seeds 0-4), from the run behind results/sth_v2_note.md
# (scikit-learn 1.9.1, numpy 2.5, pandas 3.0; the UBAI run gave the same numbers).
EXPECTED = {
    'S+T+H team val-rank AUROC': [0.6438, 0.7067, 0.6584, 0.7262, 0.6908],
    'S+T+H per-subject AUROC':   [0.6433, 0.7086, 0.6537, 0.7213, 0.6875],
    'S+T+H per-subject acc':     [0.6081, 0.6532, 0.6081, 0.6532, 0.6126],
    'member glm AUROC':          [0.6292, 0.7034, 0.6261, 0.7150, 0.6758],
    'member pat AUROC':          [0.6289, 0.7222, 0.6613, 0.7203, 0.6474],
    'member rf AUROC':           [0.6415, 0.6303, 0.6510, 0.7002, 0.6722],
    'member H AUROC':            [0.6477, 0.6974, 0.6562, 0.6935, 0.6931],
}


# ---------------- Medical_Classification.ipynb, verbatim ----------------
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


def notebook_preprocess(df):
    num_cols, cat_cols = T.sth_column_lists(df)
    num = df[num_cols].astype(float)
    num = (num - num.min()) / (num.max() - num.min())
    blocks = []
    for col in cat_cols:
        values = df[col].astype('string')
        onehot = pd.get_dummies(values, prefix=col, dtype=float)
        onehot[values.isna().to_numpy()] = np.nan
        blocks.append(onehot)
    return pd.concat([num] + blocks, axis=1)


# ---------------- jobs ----------------
def member_job(df, y, seed, kind, k):
    warnings.filterwarnings('ignore')
    tr, va, _ = random_split(len(y), seed)
    ctx = T.sth_context(df, y, tr)                      # leak-free rule fit on the train rows
    if kind == 'val':
        fit, pred = tr, va
    else:
        a, b = T.sth_folds(y[tr], seed)[k]
        fit, pred = tr[a], tr[b]
    return seed, kind, k, T.sth_members(ctx, fit, pred, seed, n_trees=1000, n_mi=5)


def baseline_job(df, y, seed):
    warnings.filterwarnings('ignore')
    tr, va, _ = random_split(len(y), seed)
    X = notebook_preprocess(T.sth_leakfree_df(df, y, tr))
    X = X[[c for c in X.columns if not c.startswith(T.STH_TT)]].fillna(0.0).to_numpy()
    m = train_mlp(X[tr], y[tr], X[va], y[va], seed)
    return seed, m.predict_proba(X[va])[:, 1]


def ecdf_rank(ref, v):
    r = np.sort(ref)
    return (np.searchsorted(r, v, 'left') + np.searchsorted(r, v, 'right')) / (2 * len(r))


def logit(s):
    s = np.clip(s, 1e-3, 1 - 1e-3)
    return np.log(s / (1 - s))


def per_subject_prob(O, V, ytr):
    s_oof = np.mean([T.sth_rank(O[m]) for m in T.STH_MEMBERS], 0)
    s_val = np.mean([ecdf_rank(O[m], V[m]) for m in T.STH_MEMBERS], 0)
    cal = LogisticRegression(C=1e6).fit(logit(s_oof)[:, None], ytr)
    return cal.predict_proba(logit(s_val)[:, None])[:, 1]


def find_data(arg):
    for p in [arg, os.path.join(ROOT, 'data_option3', 'abide.csv'), os.path.join(ROOT, 'data', 'abide.csv'), 'abide.csv',
              os.path.expanduser('~/ailab_final/data/abide.csv')]:
        if p and os.path.exists(p):
            return p
    sys.exit('abide.csv not found: pass --data path/to/abide.csv')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='')
    ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 0)) or (os.cpu_count() or 1))
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'reproduce_sth'))
    ap.add_argument('--tol', type=float, default=0.002, help='allowed |difference| per seed vs EXPECTED')
    ap.add_argument('--no-baseline', action='store_true')
    a = ap.parse_args()

    seeds = [int(s) for s in a.seeds.split(',')]
    data = find_data(a.data)
    os.makedirs(a.out, exist_ok=True)
    versions = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                    sklearn=sklearn.__version__, joblib=joblib.__version__, platform=platform.platform(), data=data)
    print('versions:', versions, '\nseeds', seeds, '| jobs', a.jobs, flush=True)

    df = pd.read_csv(data).replace(-9999, np.nan)          # as in the notebook
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    assert len(y) == 1112 and y.sum() == 539, f'unexpected data: n={len(y)}, ASD={y.sum()} (expected 1112, 539)'

    t0 = time.time()
    jobs = [(s, 'val', None) for s in seeds] + [(s, 'oof', k) for s in seeds for k in range(5)]
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(member_job)(df, y, *j) for j in jobs)
    base = {} if a.no_baseline else dict(Parallel(n_jobs=a.jobs)(delayed(baseline_job)(df, y, s) for s in seeds))
    print(f'fits done in {time.time() - t0:.0f}s', flush=True)

    P = {s: dict(val=None, oof={m: np.zeros(222) for m in T.STH_MEMBERS}) for s in seeds}
    for s, kind, k, out in res:
        if kind == 'val':
            P[s]['val'] = out
        else:
            tr, _, _ = random_split(len(y), s)
            b = T.sth_folds(y[tr], s)[k][1]
            for m in T.STH_MEMBERS:
                P[s]['oof'][m][b] = out[m]

    rows, preds = [], []
    for s in seeds:
        tr, va, _ = random_split(len(y), s)
        V, O = P[s]['val'], P[s]['oof']
        p_rank = np.mean([T.sth_rank(V[m]) for m in T.STH_MEMBERS], 0)
        p_cal = per_subject_prob(O, V, y[tr])
        r = {'seed': s,
             'S+T+H team val-rank AUROC': roc_auc_score(y[va], p_rank),
             'S+T+H per-subject AUROC': roc_auc_score(y[va], p_cal),
             'S+T+H per-subject acc': accuracy_score(y[va], p_cal > .5),
             **{f'member {m} AUROC': roc_auc_score(y[va], V[m]) for m in T.STH_MEMBERS}}
        if s in base:
            r['baseline AUROC'] = roc_auc_score(y[va], base[s])
            r['baseline acc'] = accuracy_score(y[va], base[s] > .5)
        rows.append(r)
        preds.append(pd.DataFrame({'seed': s, 'row': va, 'y': y[va], 'p_team_rank': p_rank, 'p_per_subject': p_cal,
                                   **{f'member_{m}': V[m] for m in T.STH_MEMBERS}}))

    R = pd.DataFrame(rows).set_index('seed')
    R.round(4).to_csv(os.path.join(a.out, 'per_seed.csv'))
    pd.concat(preds).to_csv(os.path.join(a.out, 'val_predictions.csv'), index=False)
    with open(os.path.join(a.out, 'versions.json'), 'w') as f:
        json.dump(versions, f, indent=1)

    print('\nper seed (validation):')
    print(R.round(4).to_string())
    print('\nmean ± sd over seeds:')
    print(pd.DataFrame({'mean': R.mean(), 'sd': R.std()}).round(3).to_string())

    bad = []
    for col, exp in EXPECTED.items():
        for s in seeds:
            d = R.loc[s, col] - exp[s]
            if abs(d) > a.tol:
                bad.append(f'{col} seed {s}: got {R.loc[s, col]:.4f}, expected {exp[s]:.4f} (diff {d:+.4f})')
    if bad:
        print('\nMISMATCH vs expected values:\n  ' + '\n  '.join(bad))
        print('Small differences usually come from another scikit-learn/numpy version (IterativeImputer, '
              'ExtraTrees and RandomForest results change across versions). See versions.json.')
        sys.exit(1)
    print(f'\nOK: all per-seed values match the expected ones within {a.tol} '
          f'(S+T+H team rank {R["S+T+H team val-rank AUROC"].mean():.3f}, '
          f'per-subject {R["S+T+H per-subject AUROC"].mean():.3f}, acc {R["S+T+H per-subject acc"].mean():.3f}).')


if __name__ == '__main__':
    main()
