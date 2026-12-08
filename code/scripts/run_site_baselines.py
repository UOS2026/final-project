"""Published site-handling methods on the same leak-free inputs (validation only; ABIDE II transfer with fixed settings).

The site penalties of run_kp_trees / run_cc_trees were so far compared only with controls written inside this code.
Here the comparison uses public implementations, with settings fixed beforehand (nothing is selected):

  RF                      scikit-learn RandomForestClassifier, 500 trees, leaf 5, sqrt columns, half of the rows;
                          median imputation from the training rows.  Anchor.
  ComBat -> RF            neuroCombat (Johnson et al. 2007; Fortin et al. 2018) fitted on the training rows, batch = site,
                          age and sex preserved, applied to the other rows with the training estimates; then the RF.
                          Only numeric columns measured in at least 80% of the training rows are harmonised.  Rows of a
                          site with fewer than 3 training rows, and all ABIDE II rows (unseen sites), are left as they are.
  MERF                    mixed-effects random forest (Hajjem et al. 2014; package merf): RF regressor on the 0/1 label
                          plus a random site intercept, 20 EM iterations.  Two readouts: with the site effect, and the
                          fixed part alone.
  boosting                GPBoost's tree booster without a site model: depth 3, rate 0.05, 200 rounds, leaf 5.  Anchor.
  GPBoost                 the same booster with a random site intercept (Sigrist 2022), Bernoulli logit likelihood.
                          Two readouts: with the site effect, and the fixed part alone.

Run with the project venv (scikit-learn, gpboost, merf, neuroCombat):

    .venv/Scripts/python.exe scripts/run_site_baselines.py
    .venv/Scripts/python.exe scripts/run_site_baselines.py --summary

Code by Claude (on request).  No test rows of ABIDE I.
"""
import argparse
import contextlib
import io
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_abide2_check as ac  # noqa: E402
import run_hg_boost as hg      # noqa: E402
import run_kp_trees as kp      # noqa: E402
import run_pn_boost as pn      # noqa: E402

OUT = os.path.join(pn.ROOT, 'results', 'site_baselines')
INPUTS = ('leak-free', 'leak-free + gap + dev_iq')


def rf(seed):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features='sqrt', max_samples=0.5,
                                  n_jobs=-1, random_state=seed)


def combat(Xi, names, n_num, tr, site, n1):
    """Harmonise the well-measured numeric columns of the ABIDE I rows with estimates from the training rows."""
    from neuroCombat import neuroCombat
    X = Xi.copy()
    cols = [j for j in range(n_num) if names[j] != 'AGE_AT_SCAN' and np.ptp(Xi[tr, j]) > 0]
    cols = [j for j in cols if COVER[j] >= 0.8]
    cnt = pd.Series(site[tr]).value_counts()
    ok_sites = set(cnt.index[cnt >= 3])
    use = tr[np.isin(site[tr], list(ok_sites))]
    sex = Xi[:, [j for j, n in enumerate(names) if n.startswith('SEX=')][0]]
    cov = pd.DataFrame(dict(site=site[use], age=Xi[use, names.index('AGE_AT_SCAN')], sex=sex[use]))
    with contextlib.redirect_stdout(io.StringIO()):
        est = neuroCombat(dat=Xi[np.ix_(use, cols)].T, covars=cov, batch_col='site', categorical_cols=['sex'],
                          continuous_cols=['age'])['estimates']
    levels = np.array(est['batches'], dtype=str)
    rows = np.flatnonzero(np.isin(site[:n1], levels))                      # ABIDE I rows of sites seen in training
    wh = np.array([int(np.flatnonzero(levels == s)[0]) for s in site[rows]])
    mean = (est['stand.mean'][:, 0] + est['mod.mean'].mean(axis=1))[:, None]   # as in neuroCombatFromTraining
    sd = np.sqrt(est['var.pooled']).reshape(-1, 1)
    z = (Xi[np.ix_(rows, cols)].T - mean) / sd
    z = (z - est['gamma.star'][wh].T) / np.sqrt(est['delta.star'][wh].T)
    X[np.ix_(rows, cols)] = (z * sd + mean).T
    return X, len(cols), len(rows)


COVER = None


def run(seed, inputs):
    global COVER
    import gpboost as gpb
    from merf import MERF
    from sklearn.ensemble import RandomForestRegressor
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    a2 = ac.abide2(False)
    tr, va, _ = pn.random_split(len(y), seed)
    X1, names = pn.features(pn.harmonise(df, pn.detect_cells(df, y, tr)), 'leakfree')
    X2 = ac.align(a2['df'], names)
    X, n1 = np.vstack([X1, X2]), len(X1)
    sall = np.concatenate([site, a2['site']])
    if inputs.endswith('dev_iq'):
        X, names = kp.augment(X, names, tr, np.concatenate([y, np.zeros(len(X2), int)]), sall, d['n_num'],
                              ('gap', 'dev_iq'))
    keep = [j for j in range(X.shape[1]) if (~np.isnan(X[tr, j])).sum() > 0]
    X, names = X[:, keep], [names[j] for j in keep]
    n_num = sum(k < d['n_num'] for k in keep)
    COVER = (~np.isnan(X[tr])).mean(0)
    med = np.nanmedian(X[tr], 0)
    Xi = np.where(np.isnan(X), med, X)
    ytr = y[tr].astype(float)
    q2 = np.arange(n1, len(X))
    S = {}
    m = rf(seed).fit(Xi[tr], y[tr])
    S['RF'] = m.predict_proba(Xi)[:, 1]
    Xc, n_cols, n_rows = combat(Xi, names, n_num, tr, site, n1)
    m = rf(seed).fit(Xc[tr], y[tr])
    S['ComBat -> RF'] = m.predict_proba(Xc)[:, 1]
    S['ComBat -> RF'][q2] = np.nan                                          # unseen sites: not defined
    me = MERF(fixed_effects_model=RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features='sqrt',
                                                        max_samples=0.5, n_jobs=-1, random_state=seed),
              max_iterations=20)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        me.fit(Xi[tr], np.ones((len(tr), 1)), pd.Series(site[tr]), ytr)
    S['MERF, with site effect'] = me.predict(Xi, np.ones((len(Xi), 1)), pd.Series(sall))
    S['MERF, fixed part'] = me.trained_fe_model.predict(Xi)
    params = dict(objective='binary', learning_rate=0.05, max_depth=3, num_leaves=8, min_data_in_leaf=5, verbose=-1,
                  seed=seed)
    bst = gpb.train(params=params, train_set=gpb.Dataset(X[tr], ytr), num_boost_round=200)
    S['boosting'] = bst.predict(X)
    gm = gpb.GPModel(group_data=site[tr], likelihood='bernoulli_logit')
    p2 = {k: v for k, v in params.items() if k != 'objective'}
    bst = gpb.train(params=p2, train_set=gpb.Dataset(X[tr], ytr), gp_model=gm, num_boost_round=200)
    pr = bst.predict(data=X, group_data_pred=sall, pred_latent=True)
    S['GPBoost, with site effect'] = pr['fixed_effect'] + pr['random_effect_mean']
    S['GPBoost, fixed part'] = pr['fixed_effect']
    sd_site = float(np.sqrt(gm.get_cov_pars().to_numpy().ravel()[0]))
    rows = []
    for name, s in S.items():
        for target, q in (('ABIDE I val', va), ('ABIDE II', q2)):
            if np.isnan(s[q]).any():
                continue
            rows.append(dict(seed=seed, inputs=inputs, model=name, target=target, auc=pn.auroc(yall(y, a2)[q], s[q]),
                             within_site=pn.within_site_auroc(yall(y, a2)[q], s[q], sall[q]),
                             site_share=hg.site_share(s[q], sall[q]), combat_cols=n_cols, combat_rows=n_rows,
                             merf_site_sd=float(np.sqrt(me.D_hat_history[-1][0, 0])), gpboost_site_sd=sd_site))
    return rows, ((seed, inputs), {k: (v[va], v[q2]) for k, v in S.items()})


def yall(y, a2):
    return np.concatenate([y, a2['y']])


def summary():
    pd.set_option('display.width', 250)
    r = pd.read_csv(os.path.join(OUT, 'site_baselines.csv'))
    P = dict(pd.read_pickle(os.path.join(OUT, 'site_baselines_preds.pkl')))
    y = hg.data()['y']
    order = list(dict.fromkeys(r.model))
    for inp in INPUTS:
        g = r[r.inputs == inp]
        t = g.pivot_table(index='model', columns='target', values=['auc', 'within_site', 'site_share']).reindex(order)
        w = g[g.target == 'ABIDE I val'].pivot(index='model', columns='seed', values='auc').reindex(order)
        t['per_seed_val'] = [' '.join(f'{a:.3f}' for a in w.loc[m]) for m in order]
        print(f'\n[{inp}] mean over seeds 0-4, trained on the 222 ABIDE I training rows')
        print(t.round(3).to_string())
        print(f'estimated site sd: MERF {g.merf_site_sd.mean():.3f} (label scale), GPBoost {g.gpboost_site_sd.mean():.3f} '
              f'(logit scale); ComBat harmonised {g.combat_cols.mean():.0f} columns')
        print('val AUROC difference, subject-level bootstrap 95% interval (2,000 draws, mean over seeds)')
        rng = np.random.RandomState(0)
        idx = [[rng.randint(0, 222, 222) for _ in range(5)] for _ in range(2000)]
        for a, b in (('ComBat -> RF', 'RF'), ('MERF, fixed part', 'RF'), ('MERF, with site effect', 'RF'),
                     ('GPBoost, fixed part', 'boosting'), ('GPBoost, with site effect', 'boosting'),
                     ('boosting', 'RF')):
            def diff(ix):
                v = []
                for seed in range(5):
                    va = pn.random_split(len(y), seed)[1]
                    i = np.arange(len(va)) if ix is None else ix[seed]
                    yy = y[va][i]
                    v.append(pn.auroc(yy, P[(seed, inp)][a][0][i]) - pn.auroc(yy, P[(seed, inp)][b][0][i]))
                return np.mean(v)
            dr = np.array([diff(ix) for ix in idx])
            lo, hi = np.percentile(dr, [2.5, 97.5])
            print(f'  {a:28s} - {b:10s}: {diff(None):+.3f} [{lo:+.3f}, {hi:+.3f}]')
    print('\nreference, same leak-free + gap + dev_iq inputs, own forest code (results/cc_check): plain forest .644, '
          'centred labels .659, penalty 4 .662, corrected 4 .669; ABIDE II (results/abide2_check): plain .643, '
          'centred .642, penalty 4 .638, corrected 16 .627')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if a.summary:
        return summary()
    os.makedirs(OUT, exist_ok=True)
    warnings.filterwarnings('ignore')
    rows, preds = [], []
    for inp in INPUTS:
        for seed in range(5):
            r, p = run(seed, inp)
            rows += r
            preds.append(p)
            print(f'{inp} seed {seed} done', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'site_baselines.csv'), index=False)
    pd.to_pickle(preds, os.path.join(OUT, 'site_baselines_preds.pkl'))
    summary()


if __name__ == '__main__':
    main()
