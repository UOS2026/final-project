"""Held-out TEST evaluation of the models compared in the final report (ABIDE I, seeds 0-4, 668 test rows per seed).

Pre-registered in results/final_test/PLAN.md, which was pushed before this script was run. Rules enforced here:
  * every model is fit on the training rows of a seed only (inductive); no setting is tuned here
  * validation gate: the 5-seed mean validation AUROC must reproduce the repository value within GATE (.005);
    only then are the test labels read for that model
  * each model is scored on test once: a model already present in final_test_results.csv is never scored again
  * predictions (validation and test rows, no labels) are cached in final_test_preds.pkl, so a crash after the
    fits does not need a refit

This script covers the models that run on the PC: L1-L10, O12 and the conformal / triage read-outs of (c).
scripts/score_final_test_grid.py scores the models whose predictions come from UBAI (L11a-d, L13, O13).

Usage (from final/):
    python -I scripts/run_final_test.py data_option3/abide.csv results/final_test --val-only   # fits + gate, no test label
    python -I scripts/run_final_test.py data_option3/abide.csv results/final_test              # gate, then test once
Code by Claude (on request).
"""
import argparse
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('PYTHONWARNINGS', 'ignore')
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'nb_builders'))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

GATE = 0.005
SEEDS = range(5)
LF, ORIG = 'leak-free', 'original'
RES, PREDS, GATELOG = 'final_test_results.csv', 'final_test_preds.pkl', 'final_test_gate.csv'
COLS = ['model', 'input_setting', 'seed', 'val_auc', 'test_auc', 'val_acc', 'test_acc']

# name -> (input setting, repository validation AUROC per seed or a single mean, accuracy rule)
# accuracy rule: 'prob' = P(ASD) > .5, 'prob_ge' = P(ASD) >= .5, 'logit' = score > 0, None = no accuracy
EXPECTED = {
    'L1 baseline (zero fill + MLP)': (LF, [.6187, .5478, .5701, .5319, .5514], 'prob'),
    'L2 (b) final-RF recipe': (LF, .659, 'prob'),
    'L3 (a) S+T, per-subject': (LF, .678, 'prob'),
    'L3 (a) S+T, team rank average': (LF, [.638, .697, .655, .727, .683], None),
    'L4 (c) S+T+H, per-subject': (LF, [.6433, .7086, .6537, .7213, .6875], 'prob'),
    'L4 (c) S+T+H, team rank average': (LF, [.6438, .7067, .6584, .7262, .6908], None),
    'L5 quadratic GLM (7 coefficients)': (LF, [.6207, .7295, .6439, .7277, .6514], 'logit'),
    'L6 PCF (fractional descent)': (LF, [.6174, .6359, .6687, .7107, .6499], None),
    'L7 PC-GLM (strict pairs)': (LF, [.6263, .7073, .6561, .7382, .6363], None),
    'L8 plain forest': (LF, [.6286, .6261, .6216, .6937, .6501], 'logit'),
    'L9 chance-corrected site-penalty forest, mu=4': (LF, [.6519, .6752, .6414, .7211, .6545], 'logit'),
    'L10 typicality distance (IQ3, label-free)': (LF, [.6156, .6408, .5824, .7126, .6272], None),
    'O12 final RF (saved models)': (ORIG, [.6607, .6555, .6703, .7166, .6985], 'prob_ge'),
}
BASELINE = 'L1 baseline (zero fill + MLP)'
FAMILIES = {'L2 (b) final-RF recipe': ['rf'], 'L3 (a) S+T': ['glm', 'pat', 'rf'], 'L4 (c) S+T+H': ['glm', 'pat', 'rf', 'H']}


def split(n, seed):  # Medical_Classification.ipynb
    perm = np.random.RandomState(seed).permutation(n)
    n_train, n_val = int(n * 0.2), int(n * 0.2)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def load(csv):
    df = pd.read_csv(csv).replace(-9999, np.nan)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    assert len(y) == 1112 and y.sum() == 539
    return df, y


# ----------------------------------------------------------------------------- prediction jobs (no test label is read)
def job_sth(a):
    """Members of S+T+H: 'eval' = fit on the training rows, predict validation + test rows; 'oof' = fold k inside
    the training rows (for the per-subject calibration).  scripts/nb_builders/sth_lib.py (branch myeonghee)."""
    csv, seed, kind, k = a
    import reproduce_sth as RS
    T = RS.T
    df, y = load(csv)
    tr, va, te = split(len(y), seed)
    ctx = T.sth_context(df, y, tr)
    if kind == 'eval':
        fit, pred = tr, np.r_[va, te]
    else:
        f = T.sth_folds(y[tr], seed)[k]
        fit, pred = tr[f[0]], tr[f[1]]
    return ('sth', seed, kind, k), T.sth_members(ctx, fit, pred, seed, n_trees=1000, n_mi=5)


def job_baseline(a):
    """Notebook baseline on the leak-free inputs (reproduce_sth.baseline_job, plus the test rows)."""
    csv, seed = a
    import reproduce_sth as RS
    T = RS.T
    df, y = load(csv)
    tr, va, te = split(len(y), seed)
    X = RS.notebook_preprocess(T.sth_leakfree_df(df, y, tr))
    X = X[[c for c in X.columns if not c.startswith(T.STH_TT)]].fillna(0.0).to_numpy()
    m = RS.train_mlp(X[tr], y[tr], X[va], y[va], seed)
    return ('base', seed), m.predict_proba(X[np.r_[va, te]])[:, 1]


def job_harness(a):
    """Models of results/new_models_note.md on the harness inputs (ABIDE II rows of the cache are never scored)."""
    which, seed = a
    import nm_harness as H
    D = H.data(seed)
    tr, va, te = split(D['n1'], seed)
    assert np.array_equal(D['tr'], tr) and np.array_equal(D['va'], va)
    if which == 'L5':
        s = H.ref_glm(D)
    elif which == 'L6':
        import run_nm_ablation as A
        s = A.forest(D, 'cmh', 'frac', 'conditional')
    else:
        import run_nm_pcglm as G
        s = G.pc_glm(D)
    s = np.asarray(s, float)
    return (which, seed), np.r_[s[va], s[te]]


def job_cc(a):
    """'plain forest' and 'corrected 4' of scripts/run_cc_check.py (run_job, protocol 'std'), plus the test rows."""
    which, seed = a
    import run_cc_trees as cc
    import run_hg_boost as hg
    import run_kp_trees as kp
    import run_pn_boost as pn
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    tr, va, te = pn.random_split(len(y), seed)
    X, names = pn.features(pn.harmonise(df, pn.detect_cells(df, y, tr)), 'leakfree')
    X, names = kp.augment(X, names, tr, y, site, d['n_num'], ('gap', 'dev_iq'))
    mu, corrected = (0.0, False) if which == 'L8' else (4.0, True)
    B = kp.site_onehot(site[tr])
    m = cc.CCEnsemble([('hyper', B, 0.0, mu)] if mu else [], cc=corrected, site_oh=B, seed=seed,
                      **cc.MODE).fit(X[tr], y[tr].astype(float), X[np.r_[va, te]], None)
    return (which, seed), np.asarray(m.Fv, float)


def _td_stage1(X, C, rows, shrink=0.2, eig_floor=0.05):  # scripts/run_typical_dist.py, fit_stage1 (verbatim)
    p = X.shape[1]
    beta, sd = np.zeros((p, C.shape[1])), np.ones(p)
    Xt = X.copy()
    for j in range(p):
        v = X[rows, j]
        v = v[~np.isnan(v)]
        if v.min() >= 0 and pd.Series(v).skew() > 1.5:
            Xt[:, j] = np.log1p(X[:, j])
        o = rows[~np.isnan(Xt[rows, j])]
        beta[j] = np.linalg.lstsq(C[o], Xt[o, j], rcond=None)[0]
        sd[j] = np.std(Xt[o, j] - C[o] @ beta[j]) or 1.0
    Z = (Xt - C @ beta.T) / sd
    R = pd.DataFrame(Z[rows]).corr(min_periods=10).fillna(0).to_numpy().copy()
    np.fill_diagonal(R, 1.0)
    R = (1 - shrink) * R + shrink * np.eye(p)
    w, V = np.linalg.eigh(R)
    return Z, (V * np.clip(w, eig_floor, None)) @ V.T


def _td_score(Z, R):  # scripts/run_typical_dist.py, score (verbatim)
    out = np.zeros(len(Z))
    obs = ~np.isnan(Z)
    for i in range(len(Z)):
        o = np.where(obs[i])[0]
        if len(o):
            d2 = Z[i, o] @ np.linalg.solve(R[np.ix_(o, o)], Z[i, o])
            out[i] = -stats.chi2.logsf(d2, len(o))
    return out


def job_typical(a):
    """Label-free typicality distance, IQ3, with the control correlation (scripts/run_typical_dist.py)."""
    csv, seed = a
    import abide_lab as L
    import leakfree as LFm
    df = L.load_raw(csv)
    tr, va, te = L.random_split(len(df), seed)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    d = LFm.leakfree_df(df, tr)
    la = np.log(d['AGE_AT_SCAN'].astype(float).to_numpy())
    la = la - la[tr].mean()
    male = (d['SEX'].astype(float).to_numpy() == 1).astype(float)
    C = np.column_stack([np.ones(len(d)), la, la ** 2, male])
    Z, R = _td_stage1(d[['FIQ', 'VIQ', 'PIQ']].astype(float).to_numpy(), C, tr[y[tr] == 0])
    s = _td_score(Z, R)
    return ('L10', seed), np.r_[s[va], s[te]]


# ----------------------------------------------------------------------------- read-outs of the S+T+H members
def per_subject(members, O, V, ytr):
    """Per-subject calibrated P(ASD) (dongyun_common.ensemble_prob / reproduce_sth.per_subject_prob): each member's
    score is ranked against its training-row OOF scores, averaged, and Platt-scaled on the training OOF."""
    import reproduce_sth as RS
    s_oof = np.mean([RS.T.sth_rank(O[m]) for m in members], 0)
    s_new = np.mean([RS.ecdf_rank(O[m], V[m]) for m in members], 0)
    cal = LogisticRegression(C=1e6).fit(RS.logit(s_oof)[:, None], ytr)
    return cal.predict_proba(RS.logit(s_new)[:, None])[:, 1], cal.predict_proba(RS.logit(s_oof)[:, None])[:, 1]


def team_rank(members, V, n_val):
    """Team read-out (soyeon's scripts): members ranked inside the evaluated split, averaged."""
    from scipy.stats import rankdata
    r = lambda v: rankdata(v) / len(v)
    return np.r_[np.mean([r(V[m][:n_val]) for m in members], 0), np.mean([r(V[m][n_val:]) for m in members], 0)]


def qhat(scores, alpha):  # origin/dongyun: scripts/dongyun_conformal.py
    s = np.sort(np.asarray(scores, float))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return np.inf if k > len(s) else s[k - 1]


def conformal_class(p_oof, ytr, p, y, alpha=0.10):
    """Class-conditional split conformal (dongyun_conformal.thresholds 'class', conformal_sets, set_metrics)."""
    a_true = np.where(ytr == 1, 1 - p_oof, p_oof)
    q = {c: qhat(a_true[ytr == c], alpha) for c in (0, 1)}
    inc1, inc0 = (1 - p) <= q[1], p <= q[0]
    covered = np.where(y == 1, inc1, inc0)
    single = inc1 ^ inc0
    pred = inc1[single].astype(int)
    return dict(coverage=covered.mean(), cov_ASD=covered[y == 1].mean(), cov_TC=covered[y == 0].mean(),
                decided=single.mean(), refer=(inc1 & inc0).mean(), empty=(~(inc1 | inc0)).mean(),
                acc_decided=(pred == y[single]).mean() if single.any() else np.nan)


def triage(p_oof, ytr, p, y, a_out=0.10, a_high=0.10, prev=0.032):
    """Three tiers at prevalence 3.2 % (dongyun_triage.cuts, tiers, per_1000)."""
    lo, hi = 1 - qhat(1 - p_oof[ytr == 1], a_out), qhat(p_oof[ytr == 0], a_high)
    t = np.full(len(p), 'refer', dtype=object)
    t[p < lo] = 'rule-out'
    t[(p > hi) & ~(p < lo)] = 'high'
    n1, n0 = 1000 * prev, 1000 * (1 - prev)
    out = dict(cut_rule_out=lo, cut_high=hi)
    for k in ('rule-out', 'refer', 'high'):
        r1, r0 = (t[y == 1] == k).mean(), (t[y == 0] == k).mean()
        out[f'rate_ASD_{k}'], out[f'rate_TC_{k}'] = r1, r0
        out[f'n_{k}'], out[f'asd_{k}'] = n1 * r1 + n0 * r0, n1 * r1
    for k in ('rule-out', 'high'):
        ppv = out[f'asd_{k}'] / out[f'n_{k}'] if out[f'n_{k}'] > 0 else np.nan
        out[f'P_ASD_{k}'], out[f'risk_ratio_{k}'] = ppv, ppv / prev
    return out


# ----------------------------------------------------------------------------- scoring with the validation gate
class Book:
    def __init__(self, out, y, val_only):
        self.out, self.y, self.val_only = out, y, val_only
        self.res = os.path.join(out, RES)
        self.done = set(pd.read_csv(self.res).model) if os.path.exists(self.res) else set()
        self.pp = os.path.join(out, PREDS)
        self.preds = pickle.load(open(self.pp, 'rb')) if os.path.exists(self.pp) else {}

    def keep(self, key, value):
        self.preds[key] = value
        with open(self.pp, 'wb') as fh:
            pickle.dump(self.preds, fh)

    def score(self, name, P, expected=None):
        """P: {seed: scores for the validation rows followed by the test rows}.  Returns True if test was scored."""
        setting, exp, rule = expected or EXPECTED[name]
        if name in self.done:
            print(f'[skip] {name}: already scored on test once')
            return False
        y = self.y
        acc = {'prob': lambda s: s > .5, 'prob_ge': lambda s: s >= .5, 'logit': lambda s: s > 0}.get(rule)
        rows = []
        for seed in SEEDS:
            _, va, _ = split(len(y), seed)
            s = np.asarray(P[seed], float)[:len(va)]
            rows.append(dict(model=name, input_setting=setting, seed=seed, val_auc=roc_auc_score(y[va], s),
                             val_acc=(acc(s) == y[va]).mean() if acc else np.nan))
        got = np.array([r['val_auc'] for r in rows])
        exp_mean = float(np.mean(exp))
        ok = abs(got.mean() - exp_mean) <= GATE
        per = '' if np.isscalar(exp) else ' | per-seed diff ' + ' '.join(f'{d:+.4f}' for d in got - np.array(exp))
        print(f'[gate {"PASS" if ok else "FAIL"}] {name}: val AUROC {got.mean():.4f} vs repo {exp_mean:.4f} '
              f'(diff {got.mean() - exp_mean:+.4f}){per}', flush=True)
        g = pd.DataFrame([dict(model=name, input_setting=setting, repo_val_auc=exp_mean, val_auc=got.mean(),
                               diff=got.mean() - exp_mean, passed=ok, val_only=self.val_only,
                               val_auc_per_seed=' '.join(f'{a:.4f}' for a in got))])
        gp = os.path.join(self.out, GATELOG)
        g.to_csv(gp, mode='a', header=not os.path.exists(gp), index=False)
        if not ok or self.val_only:
            return False
        for r in rows:                                    # the test labels are read here and nowhere earlier
            _, va, te = split(len(y), r['seed'])
            s = np.asarray(P[r['seed']], float)[len(va):]
            r['test_auc'] = roc_auc_score(y[te], s)
            r['test_acc'] = (acc(s) == y[te]).mean() if acc else np.nan
        d = pd.DataFrame(rows)[COLS]
        d.to_csv(self.res, mode='a', header=not os.path.exists(self.res), index=False)
        self.done.add(name)
        print(f'[test] {name}: val {d.val_auc.mean():.4f} ± {d.val_auc.std():.4f} | TEST AUROC {d.test_auc.mean():.4f} ± '
              f'{d.test_auc.std():.4f}' + (f' | acc val {d.val_acc.mean():.4f} test {d.test_acc.mean():.4f}' if acc else ''),
              flush=True)
        return True


def summarize(out):
    r = pd.read_csv(os.path.join(out, RES))
    order = list(dict.fromkeys(r.model))
    g = r.groupby('model')
    s = pd.DataFrame({'input_setting': g.input_setting.first(), 'n_seeds': g.seed.size()})
    for c in ('val_auc', 'test_auc', 'val_acc', 'test_acc'):
        s[c + '_mean'], s[c + '_sd'] = g[c].mean(), g[c].std()
    if BASELINE in order:
        b = r[r.model == BASELINE].set_index('seed')
        for c in ('val_auc', 'test_auc'):
            for m in order:
                a = r[r.model == m].set_index('seed')
                if m == BASELINE or s.loc[m, 'input_setting'] != LF or len(a) != 5:
                    continue
                d = (a[c] - b[c]).to_numpy()
                s.loc[m, f'{c}_minus_baseline'] = d.mean()
                s.loc[m, f'{c}_seeds_above'] = int((d > 0).sum())
                s.loc[m, f'{c}_paired_p'] = stats.ttest_1samp(d, 0).pvalue
    s = s.reindex(order)
    s.to_csv(os.path.join(out, 'final_test_summary.csv'))
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print('\nsummary (mean over seeds 0-4)')
    print(s.round(4).to_string())
    return s


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('out')
    ap.add_argument('--val-only', action='store_true', help='fits and validation gate only; no test label is read')
    ap.add_argument('--jobs', type=int, default=14)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import sklearn
    print(f'versions: python {sys.version.split()[0]} numpy {np.__version__} pandas {pd.__version__} sklearn '
          f'{sklearn.__version__} | val_only={a.val_only} | {time.strftime("%Y-%m-%d %H:%M:%S")}', flush=True)
    df, y = load(a.csv)
    B = Book(a.out, y, a.val_only)
    n_val = len(split(len(y), 0)[1])

    jobs = []
    for seed in SEEDS:
        if ('sth', seed, 'eval', None) not in B.preds:
            jobs.append((job_sth, (a.csv, seed, 'eval', None)))
        jobs += [(job_sth, (a.csv, seed, 'oof', k)) for k in range(5) if ('sth', seed, 'oof', k) not in B.preds]
        if ('base', seed) not in B.preds:
            jobs.append((job_baseline, (a.csv, seed)))
        jobs += [(job_harness, (w, seed)) for w in ('L5', 'L6', 'L7') if (w, seed) not in B.preds]
        jobs += [(job_cc, (w, seed)) for w in ('L8', 'L9') if (w, seed) not in B.preds]
        if ('L10', seed) not in B.preds:
            jobs.append((job_typical, (a.csv, seed)))
    t0 = time.time()
    if jobs:
        print(f'{len(jobs)} prediction jobs on {a.jobs} workers', flush=True)
        with ProcessPoolExecutor(a.jobs) as ex:
            futs = [ex.submit(f, arg) for f, arg in jobs]
            for fu in futs:
                k, v = fu.result()
                B.keep(k, v)
        print(f'predictions done in {time.time() - t0:.0f} s', flush=True)

    # L1, L5-L10
    B.score(BASELINE, {s: B.preds[('base', s)] for s in SEEDS})
    # L2-L4: per-subject calibrated probabilities and the team rank average
    cal = {}
    for fam, mem in FAMILIES.items():
        P, R = {}, {}
        for s in SEEDS:
            tr = split(len(y), s)[0]
            V = B.preds[('sth', s, 'eval', None)]
            O = {m: np.zeros(len(tr)) for m in mem}
            import reproduce_sth as RS
            for k, (_, b) in enumerate(RS.T.sth_folds(y[tr], s)):
                for m in mem:
                    O[m][b] = B.preds[('sth', s, 'oof', k)][m]
            P[s], p_oof = per_subject(mem, O, V, y[tr])
            cal[(fam, s)] = (P[s], p_oof)
            R[s] = team_rank(mem, V, n_val)
        if len(mem) == 1:
            B.score(fam, P)
        else:
            B.score(fam + ', per-subject', P)
            B.score(fam + ', team rank average', R)
    for w, name in (('L5', 'L5 quadratic GLM (7 coefficients)'), ('L6', 'L6 PCF (fractional descent)'),
                    ('L7', 'L7 PC-GLM (strict pairs)'), ('L8', 'L8 plain forest'),
                    ('L9', 'L9 chance-corrected site-penalty forest, mu=4'),
                    ('L10', 'L10 typicality distance (IQ3, label-free)')):
        B.score(name, {s: B.preds[(w, s)] for s in SEEDS})

    # O12: the saved final RF on the original inputs
    import joblib
    import save_final_rf as F
    P = {}
    for s in SEEDS:
        b = joblib.load(os.path.join(ROOT, 'models', 'final_rf', f'seed{s}.joblib'))
        tr, va, te = split(len(y), s)
        assert np.array_equal(b['train_idx'], tr) and np.array_equal(b['val_idx'], va)
        P[s] = F.predict_bundle(b, df, rows=np.r_[va, te])
    B.score('O12 final RF (saved models)', P)

    # read-outs of (c): class-conditional conformal alpha = .10 and the 10 % / 10 % triage (rules of origin/dongyun)
    name = 'L4 (c) S+T+H, per-subject'
    cf = os.path.join(a.out, 'final_test_conformal_triage.csv')
    if name in B.done and not os.path.exists(cf):
        rows = []
        for s in SEEDS:
            tr, va, te = split(len(y), s)
            p, p_oof = cal[('L4 (c) S+T+H', s)]
            for part, q, pq in (('val', va, p[:len(va)]), ('test', te, p[len(va):])):
                rows.append(dict(seed=s, split=part, **{'conformal_' + k: v for k, v in
                                                        conformal_class(p_oof, y[tr], pq, y[q]).items()},
                                 **{'triage_' + k: v for k, v in triage(p_oof, y[tr], pq, y[q]).items()}))
        c = pd.DataFrame(rows)
        c.to_csv(cf, index=False)
        print('\n(c) conformal alpha=.10 (class-conditional) and triage 10%/10% at prevalence 3.2%, mean over seeds')
        print(c.drop(columns='seed').groupby('split', sort=False).mean().round(4).T.to_string())
    elif os.path.exists(cf):
        print('[skip] conformal / triage read-outs: already written once')

    if not a.val_only and os.path.exists(B.res):
        summarize(a.out)


if __name__ == '__main__':
    main()
