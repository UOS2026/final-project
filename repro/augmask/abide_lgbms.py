"""AugMask's LGBM-S augmenter as a stochastic, inductive imputer for ABIDE (validation only).

Kim, Park & Lee, "AugMask: Training Diffusion Models on Incomplete Tabular Data via Stochastic Augmentation and
Masking", ICML 2026. The augmenter is the official one (augmask.augment.LGBMSAugmenter, Algorithm 1), imported from
the upstream clone given by $AUGMASK_SRC.

Per seed (L.random_split seeds 0-4: 222 train / 222 val; the test rows are never imputed, fit on or scored):
  * F3 features (L.preprocess_v2 clean + indicators + derived): 39 min-max numeric columns, 12 one-hot blocks and
    46 MISS_ flags.
  * LGBM-S is fit on the training rows only. Numeric columns are quantile-normal transformed with the paper's
    encoder (augmask.data.transforms.NumQuantile, fit on the observed training values); one-hot blocks become integer
    codes (-1 = missing, K = block width). The MISS_ flags are not augmenter inputs (LGBM-S adds its own mask
    indicators) and stay as they are.
  * Draw k (k = 0..9, LGBMSAugmenter(seed=42+seed, draw=k)) fills the missing training and validation cells; numeric
    fills go back to the min-max scale through the inverse quantile transform (so they stay inside the training range).
  * Each stage-11 student (CatBoost, RF, ET, XGB, LGBM, LR; run_stage11_synth.fit_student) is fit per draw on the
    training rows (the boosters early-stop on the validation rows of the same draw, as in stage 3) and the validation
    probabilities are averaged over the first M draws (M = 1, 5, 10).
References on the same students and seeds:
  miceclip, missforest   single imputation (identical to the stage-11 'F3|none' rows)
  lgbmmean               LGBM-S without sampling: numeric = mu_j(u), categorical = arg-max class (ablation, not in the paper)
  micepost               MICE posterior draws (L.fit_imputer('micepost<k>')), M = 1, 5, 10: the classical stochastic
                         multiple imputation, for comparison with the LGBM-S draws
A label-free check (`--rmse`): hide 10 % of the observed numeric training cells and score each imputer's RMSE on them
(training rows only, min-max scale).

Follow-up (`--corrected`): LGBM-S with log_var_offset = augmask LOG_CHI2_BIAS (the README's optional correction of the
downward bias of the log-variance fit), draws 0..9, written to abide_lgbms_corrected.csv / _preds.pkl; with
`--rmse --corrected` the RMSE check (now including the corrected draws) goes to abide_lgbms_rmse2.csv.

Usage: python -I abide_lgbms.py <abide.csv> <out_dir> [n_jobs] [--rmse] [--corrected]
Writes <out_dir>/abide_lgbms.csv (one row per variant, draw, student, seed) and abide_lgbms_preds.pkl
({(variant, draw, model, seed): validation probabilities} plus {('y_va', seed): labels}).
"""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.environ.get('ABIDE_SCRIPTS', os.path.join(HERE, '..', '..', 'scripts'))
AUGMASK_SRC = os.environ.get('AUGMASK_SRC', '')
for p in (LIB, AUGMASK_SRC):
    if p and p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

BASE_FEAT = 'F3 clean+ind+derived'
N_DRAWS = 10
MS = (1, 5, 10)
SEEDS = range(5)


# ----------------------------------------------------------------------------- F3 layout and encoding
def layout(X, cat_cols):
    """Positions of the numeric columns, the one-hot block of each categorical column, and the MISS_ flags."""
    cols = list(X.columns)
    miss = [i for i, c in enumerate(cols) if c.startswith('MISS_')]
    groups = [[i for i, k in enumerate(cols) if k.startswith(c + '_') and not k.startswith('MISS_')] for c in cat_cols]
    in_group = {i for g in groups for i in g}
    num = [i for i in range(len(cols)) if i not in in_group and i not in miss]
    assert len(num) + len(in_group) + len(miss) == len(cols) and all(groups)
    return num, groups, miss


def encode(Xa, rows, num_idx, grp_idx):
    """F3 rows -> numeric values (NaN = missing), categorical codes (-1 = missing) and observed masks."""
    Xn = Xa[np.ix_(rows, num_idx)]
    codes = np.full((len(rows), len(grp_idx)), -1, np.int64)
    for j, gi in enumerate(grp_idx):
        B = Xa[np.ix_(rows, gi)]
        obs = ~np.isnan(B).any(1)
        codes[obs, j] = B[obs].argmax(1)
    return Xn, codes, ~np.isnan(Xn), codes >= 0


def assemble(Xa, rows, num_idx, keep, grp_idx, fill_num, fill_cat):
    """Write the fills into the missing F3 cells of `rows` (observed cells and MISS_ flags unchanged)."""
    out = Xa[rows].copy()
    num_idx = np.asarray(num_idx)
    sub = out[:, num_idx[keep]]
    m = np.isnan(sub)
    sub[m] = fill_num[m]
    out[:, num_idx[keep]] = sub
    out[:, num_idx[~keep]] = np.nan_to_num(out[:, num_idx[~keep]], nan=0.0)  # no observed training value: 0
    for j, gi in enumerate(grp_idx):
        B = out[:, gi]
        mm = np.isnan(B).any(1)
        oh = np.zeros((mm.sum(), len(gi)))
        oh[np.arange(mm.sum()), fill_cat[mm, j]] = 1.0
        B[mm] = oh
        out[:, gi] = B
    assert not np.isnan(out).any()
    return out


def lgbm_mean_class():
    """LGBM-S without sampling (ablation): numeric fill = mu_j(u), categorical fill = arg-max of the classifier."""
    from augmask.augment import LGBMSAugmenter
    from lightgbm import LGBMClassifier, LGBMRegressor

    class LGBMMean(LGBMSAugmenter):
        def _fill_feature(self, kind, k, blocks, designs, n_categories, rng):
            num = kind == 'num'
            name = f'n{k}' if num else f'c{k}'
            drop = [name, f'm{name}']
            masks = [b.M_num[:, k] if num else b.M_cat[:, k] for b in blocks]
            if not any((~m).any() for m in masks):
                return None
            obs = masks[0]
            X_fit = designs[0].loc[obs].drop(columns=drop)
            X_miss = [d.loc[~m].drop(columns=drop) for d, m in zip(designs, masks)]
            if num:
                mu_model = LGBMRegressor(**self.lgbm_params).fit(X_fit, blocks[0].X_num[obs, k])
                return [mu_model.predict(X) if len(X) else np.empty(0) for X in X_miss]
            y = blocks[0].X_cat[obs, k]
            classes = np.unique(y)
            clf = LGBMClassifier(**self.lgbm_params).fit(X_fit, y) if len(classes) > 1 else None
            out = []
            for X in X_miss:
                if len(X) == 0:
                    out.append(np.empty(0, dtype=np.int64))
                elif clf is None:
                    out.append(np.full(len(X), classes[0], dtype=np.int64))
                else:
                    out.append(clf.classes_[clf.predict_proba(X).argmax(1)].astype(np.int64))
            return out

    return LGBMMean


def lgbms_impute(Xa, tr, others, num_idx, grp_idx, seed, draw, mean=False, offset=0.0):
    """Fit LGBM-S on the training rows `tr`; return the filled F3 rows of `tr` and of each index array in `others`."""
    from augmask.augment import Encoded, LGBMSAugmenter
    from augmask.data.transforms import NumQuantile
    enc = [encode(Xa, r, num_idx, grp_idx) for r in [tr, *others]]
    keep = enc[0][2].sum(0) > 0  # numeric columns with at least one observed training value
    qt = NumQuantile().fit(enc[0][0][:, keep])
    blocks = [Encoded(qt.transform(Xn[:, keep]), C, Mn[:, keep], Mc) for Xn, C, Mn, Mc in enc]
    K = [len(g) for g in grp_idx]
    aug = lgbm_mean_class()(seed=42 + seed, n_jobs=1) if mean else LGBMSAugmenter(seed=42 + seed, draw=draw, n_jobs=1,
                                                                                    log_var_offset=offset)
    filled = aug.augment(blocks[0], blocks[1:], K)
    return [assemble(Xa, r, num_idx, keep, grp_idx, qt.inverse_transform(fn), fc)
            for r, (fn, fc) in zip([tr, *others], filled)]


def classic_impute(L, Xa, tr, others, how):
    """abide_lab imputer fit on the training rows only, applied to the training rows and `others` (never the test rows)."""
    imp = L.fit_imputer(Xa[tr], how)
    return [L.apply_imputer(imp, Xa[r], how) for r in [tr, *others]]


# ----------------------------------------------------------------------------- one task = (seed, variant, draw)
def data(csv, seed):
    import abide_lab as L
    import run_val_improve as R
    df = L.load_raw(csv)
    tr, va, _ = L.random_split(len(df), seed)  # the test indices are never used
    X, y = R.features(L, df, BASE_FEAT, tr)
    _, cat_cols = L.column_lists(df)
    num_idx, grp_idx, _ = layout(X, cat_cols)
    return L, X.to_numpy(float), y, tr, va, num_idx, grp_idx


def task(csv, seed, variant, draw):
    import run_stage11_synth as S11
    from sklearn.metrics import accuracy_score, roc_auc_score
    L, Xa, y, tr, va, num_idx, grp_idx = data(csv, seed)
    t0 = time.time()
    if variant == 'lgbmsc':  # LGBM-S with the log-chi^2 variance-bias correction (augmask LOG_CHI2_BIAS)
        from augmask.augment import LOG_CHI2_BIAS
        Xtr, Xva = lgbms_impute(Xa, tr, [va], num_idx, grp_idx, seed, draw, offset=LOG_CHI2_BIAS)
    elif variant == 'lgbms':
        Xtr, Xva = lgbms_impute(Xa, tr, [va], num_idx, grp_idx, seed, draw)
    elif variant == 'lgbmmean':
        Xtr, Xva = lgbms_impute(Xa, tr, [va], num_idx, grp_idx, seed, 0, mean=True)
    elif variant == 'micepost':
        Xtr, Xva = classic_impute(L, Xa, tr, [va], f'micepost{draw}')
    else:
        Xtr, Xva = classic_impute(L, Xa, tr, [va], variant)
    t_imp = time.time() - t0
    rows, preds = [], {}
    for model, hp in S11.STUDENTS.items():
        t1 = time.time()
        p = S11.fit_student(model, Xtr, y[tr], np.ones(len(tr)), Xva, y[va], seed, hp)(Xva)
        rows.append(dict(variant=variant, draw=draw, model=model, hp=json.dumps(hp), seed=seed,
                         val_auc=roc_auc_score(y[va], p), val_acc=accuracy_score(y[va], p > 0.5),
                         sec_imp=t_imp, sec=time.time() - t1))
        preds[(variant, draw, model, seed)] = p.astype(np.float32)
    preds[('y_va', seed)] = y[va]
    return rows, preds


# ----------------------------------------------------------------------------- label-free imputation check
def rmse_task(csv, seed, frac=0.1):
    """Hide `frac` of the observed numeric training cells; RMSE (min-max scale) of each imputer on them."""
    L, Xa, y, tr, va, num_idx, grp_idx = data(csv, seed)
    rng = np.random.default_rng(1000 + seed)
    Xt = Xa[tr]
    num = np.zeros(Xa.shape[1], bool)
    num[num_idx] = True
    cand = np.argwhere(~np.isnan(Xt) & num[None])
    hide = cand[rng.random(len(cand)) < frac]
    Xh = Xa.copy()
    Xh[tr[hide[:, 0]], hide[:, 1]] = np.nan  # MISS_ flags keep the original pattern: the hidden cells look observed
    truth = Xt[hide[:, 0], hide[:, 1]]
    out = {}
    for how in ('miceclip', 'missforest'):
        out[how] = classic_impute(L, Xh, tr, [], how)[0]
    out['lgbmmean'] = lgbms_impute(Xh, tr, [], num_idx, grp_idx, seed, 0, mean=True)[0]
    draws = [lgbms_impute(Xh, tr, [], num_idx, grp_idx, seed, k)[0] for k in range(N_DRAWS)]
    out['lgbms draw 0'] = draws[0]
    out['lgbms mean of 10 draws'] = np.mean(draws, 0)
    from augmask.augment import LOG_CHI2_BIAS
    draws_c = [lgbms_impute(Xh, tr, [], num_idx, grp_idx, seed, k, offset=LOG_CHI2_BIAS)[0] for k in range(N_DRAWS)]
    out['lgbms-corrected draw 0'] = draws_c[0]
    out['lgbms-corrected mean of 10 draws'] = np.mean(draws_c, 0)
    post = [classic_impute(L, Xh, tr, [], f'micepost{k}')[0] for k in range(N_DRAWS)]
    out['micepost draw 0'] = post[0]
    out['micepost mean of 10 draws'] = np.mean(post, 0)
    res = [dict(seed=seed, imputer=k, n_hidden=len(truth),
                rmse=float(np.sqrt(np.mean((v[hide[:, 0], hide[:, 1]] - truth) ** 2)))) for k, v in out.items()]
    # spread of the stochastic fills: mean over hidden cells of the sd across the 10 draws
    res.append(dict(seed=seed, imputer='lgbms sd across draws', n_hidden=len(truth),
                    rmse=float(np.std([d[hide[:, 0], hide[:, 1]] for d in draws], 0).mean())))
    res.append(dict(seed=seed, imputer='lgbms-corrected sd across draws', n_hidden=len(truth),
                    rmse=float(np.std([d[hide[:, 0], hide[:, 1]] for d in draws_c], 0).mean())))
    # spread on the cells that are really missing in the training rows (mostly sparse columns: WISC, BMI, handedness)
    miss = np.isnan(Xt) & num[None]
    for name, dd in (('lgbms', draws), ('lgbms-corrected', draws_c), ('micepost', post)):
        res.append(dict(seed=seed, imputer=f'{name} sd across draws, really missing cells', n_hidden=int(miss.sum()),
                        rmse=float(np.std([d[miss] for d in dd], 0).mean())))
    res.append(dict(seed=seed, imputer='micepost sd across draws', n_hidden=len(truth),
                    rmse=float(np.std([d[hide[:, 0], hide[:, 1]] for d in post], 0).mean())))
    return res


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    csv, out = args[0], args[1]
    n_jobs = int(args[2]) if len(args) > 2 else 8
    os.makedirs(out, exist_ok=True)
    t = time.time()
    if '--rmse' in sys.argv:
        res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(rmse_task)(csv, s) for s in (0, 1, 2))
        df = pd.DataFrame([r for rr in res for r in rr])
        df.to_csv(os.path.join(out, 'abide_lgbms_rmse.csv' if '--corrected' not in sys.argv else 'abide_lgbms_rmse2.csv'), index=False)
        print(df.groupby('imputer', sort=False).rmse.agg(['mean', 'std']).round(4).to_string())
        print('sec %.0f' % (time.time() - t))
        return
    jobs = []
    if '--corrected' in sys.argv:  # follow-up: only the variance-corrected LGBM-S draws, written to separate files
        jobs = [(s, 'lgbmsc', k) for s in SEEDS for k in range(N_DRAWS)]
        res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, *j) for j in jobs)
        pd.DataFrame([r for rr, _ in res for r in rr]).to_csv(os.path.join(out, 'abide_lgbms_corrected.csv'), index=False)
        with open(os.path.join(out, 'abide_lgbms_corrected_preds.pkl'), 'wb') as fh:
            pickle.dump({k: v for _, pp in res for k, v in pp.items()}, fh)
        print('sec %.0f' % (time.time() - t))
        return
    for s in SEEDS:
        jobs += [(s, 'miceclip', 0), (s, 'missforest', 0), (s, 'lgbmmean', 0)]
        jobs += [(s, 'lgbms', k) for k in range(N_DRAWS)] + [(s, 'micepost', k) for k in range(N_DRAWS)]
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(task)(csv, *j) for j in jobs)
    rows = [r for rr, _ in res for r in rr]
    preds = {k: v for _, pp in res for k, v in pp.items()}
    pd.DataFrame(rows).to_csv(os.path.join(out, 'abide_lgbms.csv'), index=False)
    with open(os.path.join(out, 'abide_lgbms_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    print('rows', len(rows), 'sec %.0f' % (time.time() - t))


if __name__ == '__main__':
    main()
