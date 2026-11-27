"""Part 2b: TabDiff trained with AugMask on the 222 training rows of a seed, as a generator of synthetic training rows
for the stage-11 students (validation only).

Generator table (training rows of the seed only):
  numeric      the 39 F3 numeric columns (min-max scale, NaN = missing) -> the paper's quantile-normal encoder
               (augmask NumQuantile, fit on the observed training values) -> LGBM-S fills -> standardised on the
               observed entries (augmask NumStandardizer), as in augmask.data.scenario
  categorical  DX label (always observed), the 12 categorical columns as codes (-1 = missing) and the 46 MISS_ flags
               as 0/1 columns (always observed), so the generator also produces a site-structured missingness pattern
Generators (official augmask.models.tabdiff.TabDiff, paper configuration: 30k steps, batch min(4096, n) = 222):
  augmask  LGBM-S fills (5 fills alternated, the release default), loss on observed entries only
  noaug    train mean / mode fill, loss on every entry (the paper's plain baseline)
Synthetic rows (5 x 222 per seed) are mapped back to F3: numeric values through the inverse transforms, codes to
one-hot blocks, the generated flags to the MISS_ columns. Labels are the generated DX ('gen') or P(ASD) from the
stage-11 teacher (CatBoost + RF + XGB + LR fit on the real MICE-clip training rows; 'teacher', soft labels as two
weighted copies). The real rows are MICE-clip imputed (the stage-11 'none' reference, .684).
Students and early stopping are those of stage 11 (run_stage11_synth.fit_student).
Checks (label-free, training rows only): column mean / sd agreement with the real training rows and the distance to
the closest real training row (DCR) of synthetic rows vs real validation rows.

Usage: python -I abide_tabdiff_gen.py <abide.csv> <out_dir> [generators, comma-separated] [n_jobs]
Writes <out_dir>/abide_gen.csv, abide_gen_checks.csv and abide_gen_preds.pkl (validation probabilities only).
"""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import abide_lgbms as A  # noqa: E402  (sets up the paths to abide_lab / run_stage11_synth and the AugMask clone)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RATIOS = (1, 5)
N_FILLS = 5


def build_table(Xa, y, tr, num_idx, grp_idx, miss_idx):
    from augmask.augment import Encoded
    from augmask.data.transforms import NumQuantile
    Xn, C, Mn, Mc = A.encode(Xa, tr, num_idx, grp_idx)
    flags = Xa[np.ix_(tr, miss_idx)].astype(np.int64)
    C_all = np.column_stack([y[tr].astype(np.int64), C, flags])
    M_all = np.column_stack([np.ones(len(tr), bool), Mc, np.ones_like(flags, bool)])
    K = [2] + [len(g) for g in grp_idx] + [2] * len(miss_idx)
    qt = NumQuantile().fit(Xn)
    return Encoded(qt.transform(Xn), C_all, Mn, M_all), K, qt


def train_generator(enc, K, kind, seed, device):
    from augmask.augment import LGBMSAugmenter, MeanModeFill
    from augmask.data.transforms import NumStandardizer
    from augmask.models.tabdiff import TabDiff
    if kind == 'augmask':
        fills = [LGBMSAugmenter(seed=42 + seed, draw=k).augment(enc, [], K)[0] for k in range(N_FILLS)]
    else:
        fills = MeanModeFill().augment(enc, [], K)
    sc = NumStandardizer().fit(enc.X_num, enc.M_num)
    train = [(sc.transform(xn).astype(np.float32), xc.astype(np.int64), enc.M_num, enc.M_cat) for xn, xc in fills]
    smoke = {'train_steps': int(os.environ['GEN_TRAIN_STEPS'])} if os.environ.get('GEN_TRAIN_STEPS') else {}
    model = TabDiff(enc.X_num.shape[1], K, loss_mask=(kind == 'augmask'), device=device, **smoke)
    t0 = time.time()
    model.fit(train if len(train) > 1 else train[0], seed=seed)
    return model, sc, time.time() - t0


def to_f3(Xs_num, Xs_cat, sc, qt, K, n_cols, num_idx, grp_idx, miss_idx):
    """Model-space samples -> F3 rows and generated labels."""
    num = qt.inverse_transform(sc.inverse_transform(np.asarray(Xs_num, np.float64)))
    codes = np.clip(np.rint(Xs_cat).astype(np.int64), 0, np.asarray(K) - 1)
    out = np.zeros((len(num), n_cols))
    out[:, num_idx] = num
    for j, gi in enumerate(grp_idx):
        out[np.arange(len(out))[:, None], np.asarray(gi)[codes[:, 1 + j:2 + j]]] = 1.0
    out[:, miss_idx] = codes[:, 1 + len(grp_idx):]
    return out, codes[:, 0].astype(float)


def checks(Xr, Xs, Xva, seed, kind):
    """Label-free fidelity / memorisation checks against the real (MICE-clip) training rows."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=2).fit(Xr)
    d_syn = nn.kneighbors(Xs, 1)[0][:, 0]
    d_va = nn.kneighbors(Xva, 1)[0][:, 0]
    d_tr = nn.kneighbors(Xr, 2)[0][:, 1]
    sd_r = Xr.std(0)
    ok = sd_r > 0
    return dict(seed=seed, generator=kind, mean_abs_diff_of_col_means=float(np.abs(Xs.mean(0) - Xr.mean(0)).mean()),
                median_sd_ratio=float(np.median(Xs.std(0)[ok] / sd_r[ok])),
                dcr_syn_median=float(np.median(d_syn)), dcr_val_median=float(np.median(d_va)),
                dcr_train_loo_median=float(np.median(d_tr)), share_syn_closer_than_val_median=float(
                    (d_syn < np.median(d_va)).mean()), nan_rows=int(np.isnan(Xs).any(1).sum()))


def seed_generate(csv, seed, kinds, device):
    """GPU part: train the generators of one seed and sample 5 x n_train rows (F3 + generated labels)."""
    import torch
    torch.set_num_threads(1)
    L, Xa, y, tr, va, num_idx, grp_idx = A.data(csv, seed)
    import run_val_improve as R
    X, _ = R.features(L, L.load_raw(csv), A.BASE_FEAT, tr)
    miss_idx = [i for i, c in enumerate(X.columns) if c.startswith('MISS_')]
    enc, K, qt = build_table(Xa, y, tr, num_idx, grp_idx, miss_idx)
    out = {}
    for kind in kinds:
        model, sc, sec = train_generator(enc, K, kind, seed, device)
        n = max(RATIOS) * len(tr)
        Xs_num, Xs_cat = model.sample(n, seed=42 + seed)
        Xs, ys = to_f3(Xs_num, Xs_cat, sc, qt, K, Xa.shape[1], num_idx, grp_idx, miss_idx)
        out[kind] = (Xs, ys, sec, [h for h in model.history_[-3:]])
        del model
        torch.cuda.empty_cache()
        print(f'seed {seed} {kind}: {sec:.0f} s, P(ASD) gen {ys.mean():.3f} vs real {y[tr].mean():.3f}', flush=True)
    return out


def seed_students(csv, seed, syn, n_jobs_inner=1):
    """CPU part: stage-11 students on real (MICE-clip) rows plus synthetic rows."""
    import run_stage11_synth as S11
    from sklearn.metrics import accuracy_score, roc_auc_score
    L, Xa, y, tr, va, num_idx, grp_idx = A.data(csv, seed)
    Xr, Xv = A.classic_impute(L, Xa, tr, [va], 'miceclip')
    yr = y[tr]
    teach = [S11.fit_student(m, Xr, yr, np.ones(len(yr)), Xv, y[va], seed, S11.STUDENTS[m]) for m in ('cat', 'rf', 'xgb', 'lr')]
    teacher = lambda Z: np.mean([f(Z) for f in teach], 0)
    rows, preds, chk = [], {}, []

    def run_variant(name, Xs, ys, ws):
        Xtr, ytr, wtr = np.vstack([Xr, Xs]), np.r_[yr, ys], np.r_[np.ones(len(yr)), ws]
        for model, hp in S11.STUDENTS.items():
            p = S11.fit_student(model, Xtr, ytr, wtr, Xv, y[va], seed, hp)(Xv)
            rows.append(dict(variant=name, model=model, seed=seed, val_auc=roc_auc_score(y[va], p),
                             val_acc=accuracy_score(y[va], p > 0.5)))
            preds[(name, model, seed)] = p.astype(np.float32)

    run_variant('none', np.zeros((0, Xr.shape[1])), np.zeros(0), np.zeros(0))
    for kind, (Xs, ys, sec, hist) in syn.items():
        Xs = np.nan_to_num(Xs)
        chk.append({**checks(Xr, Xs, Xv, seed, kind), 'train_sec': sec, 'gen_p_asd': float(ys.mean()),
                    'real_p_asd': float(yr.mean())})
        pt = teacher(Xs)
        for ratio in RATIOS:
            n = ratio * len(tr)
            for lab in ('gen', 'teacher'):
                p = ys[:n] if lab == 'gen' else pt[:n]
                Xd, yd, wd = S11.soft_rows(Xs[:n], p)
                run_variant(f'{kind}|{lab}|x{ratio}', Xd, yd, wd)
    preds[('y_va', seed)] = y[va]
    return rows, preds, chk


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    csv, out = args[0], args[1]
    kinds = args[2].split(',') if len(args) > 2 else ['augmask', 'noaug']
    n_jobs = int(args[3]) if len(args) > 3 else 5
    os.makedirs(out, exist_ok=True)
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    t = time.time()
    syn_path = os.path.join(out, 'abide_gen_synthetic.pkl')
    if os.path.exists(syn_path):
        with open(syn_path, 'rb') as fh:
            syn = pickle.load(fh)
    else:
        from joblib import Parallel, delayed  # one process per (seed, generator), all on the same GPU
        gen = Parallel(n_jobs=int(os.environ.get('GEN_JOBS', '5')), verbose=5)(
            delayed(seed_generate)(csv, s, [k], device) for s in A.SEEDS for k in kinds)
        syn = {s: {} for s in A.SEEDS}
        for (s, k), g in zip([(s, k) for s in A.SEEDS for k in kinds], gen):
            syn[s].update(g)
        with open(syn_path, 'wb') as fh:
            pickle.dump(syn, fh)
    print('generators done, sec %.0f' % (time.time() - t), flush=True)
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(seed_students)(csv, s, syn[s]) for s in A.SEEDS)
    rows = [r for rr, _, _ in res for r in rr]
    preds = {k: v for _, pp, _ in res for k, v in pp.items()}
    chk = [c for _, _, cc in res for c in cc]
    pd.DataFrame(rows).to_csv(os.path.join(out, 'abide_gen.csv'), index=False)
    pd.DataFrame(chk).to_csv(os.path.join(out, 'abide_gen_checks.csv'), index=False)
    with open(os.path.join(out, 'abide_gen_preds.pkl'), 'wb') as fh:
        pickle.dump(preds, fh)
    print('rows', len(rows), 'sec %.0f' % (time.time() - t))


if __name__ == '__main__':
    main()
