"""Part 1: reproduce Diff-Joint Table 1 / Table 2 on the Bayesian-network data (14,000 train / 6,000 test).

Usage: python -I run_bn.py <out_dir> <mech> <ratio> <seed> [outer] [repeats] [K]
Writes <out_dir>/bn_<mech>_<ratio>_s<seed>.json with baseline and Diff-Joint metrics (test = 'out', train = 'in').
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bn_data as B  # noqa: E402


def main():
    out, mech, ratio, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    outer = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    repeats = int(sys.argv[6]) if len(sys.argv) > 6 else 10
    K = int(sys.argv[7]) if len(sys.argv) > 7 else 30
    os.makedirs(out, exist_ok=True)
    tag = f'bn_{mech}_{int(round(ratio * 100))}_s{seed}'
    rng = np.random.default_rng(seed)
    X_full, MM = B.generate(20000, rng)
    M = B.mask_mcar(X_full, ratio, rng) if mech == 'mcar' else B.mask_mar(X_full, ratio, rng)
    X_obs = B.observe(X_full, M)
    tr, te = np.arange(14000), np.arange(14000, 20000)
    res = dict(tag=tag, mech=mech, ratio=ratio, seed=seed, outer=outer, repeats=repeats, K=K,
               obs_missing_rate=float(np.isnan(X_obs).mean()))
    no_mm = np.zeros(X_obs.shape, bool)
    t = time.time()
    res['meanmode_out'] = B.metrics(X_full, MM, X_obs, B.mean_mode(X_obs, tr), no_mm, te)
    res['missforest_out'] = B.metrics(X_full, MM, X_obs, B.missforest(X_obs, tr, seed), no_mm, te)
    print('baselines', round(time.time() - t), 's', json.dumps({k: res[k] for k in ('meanmode_out', 'missforest_out')}),
          flush=True)

    import diffjoint as DJ
    print('device', DJ.DEV, flush=True)

    def diag(V, C, it):
        Vf, Cf = np.full(X_obs.shape, np.nan), np.zeros(X_obs.shape, bool)
        Vf[tr], Cf[tr] = V, C
        m = B.metrics(X_full, MM, X_obs, Vf, Cf, tr)
        return {f'in_{k}': round(m[k], 4) for k in ('acc', 'rmse', 'mm_recall', 'mm_precision', 'rec_C1', 'prec_C1',
                                                    'rec_D2', 'prec_D2', 'rec_D3', 'prec_D3')}

    t = time.time()
    dj = DJ.DiffJoint(B.TYPES, B.CAND, outer=outer, K=K, repeats=repeats, seed=seed,
                      epochs=int(os.environ.get("DJ_EPOCHS", 1001)), steps=int(os.environ.get("DJ_STEPS", 50)),
                      log=lambda r: print(json.dumps(r), flush=True))
    dj.fit(X_obs[tr], diag=diag)
    res['history'] = dj.history
    out_te = dj.transform_both(X_obs[te], seed=seed + 777)
    res['time_s'] = round(time.time() - t)
    for mode in ('own', 'train'):
        V, C = np.full(X_obs.shape, np.nan), np.zeros(X_obs.shape, bool)
        V[te], C[te] = out_te['V'], out_te[f'C_{mode}']
        res[f'diffjoint_out_{mode}'] = B.metrics(X_full, MM, X_obs, V, C, te)
        # ablations from the same samples: vote only / cluster only, and no MM at all (pure imputation)
    V = np.full(X_obs.shape, np.nan)
    V[te] = out_te['V']
    Cv = np.zeros(X_obs.shape, bool)
    Cv[te] = out_te['vote'] & np.isnan(X_obs[te]) & B.CAND[None, :]
    res['diffjoint_out_voteonly'] = B.metrics(X_full, MM, X_obs, V, Cv, te)
    res['diffjoint_out_nomm'] = B.metrics(X_full, MM, X_obs, V, no_mm, te)
    Vtr, Ctr = np.full(X_obs.shape, np.nan), np.zeros(X_obs.shape, bool)
    Vtr[tr], Ctr[tr] = dj.V_train, dj.C_train
    res['diffjoint_in'] = B.metrics(X_full, MM, X_obs, Vtr, Ctr, tr)
    res['thresholds'] = {B.COLS[j]: v for j, v in dj.thr.items()}
    with open(f'{out}/{tag}.json', 'w') as f:
        json.dump(res, f, indent=1)
    for k in ('meanmode_out', 'missforest_out', 'diffjoint_out_own', 'diffjoint_out_train', 'diffjoint_out_voteonly',
              'diffjoint_in'):
        r = res[k]
        print(f"{k:24s} acc {r['acc'] * 100:6.2f}  rmse {r['rmse']:.3f}  rec {r['mm_recall'] * 100:6.2f}  "
              f"prec {r['mm_precision'] * 100:6.2f}", flush=True)
    print('total', res['time_s'], 's', flush=True)


if __name__ == '__main__':
    main()
