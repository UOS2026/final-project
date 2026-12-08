"""Part 2, GPU side: per seed (random_split seeds 0-4), fit Diff-Joint and the stage-6 CSDI-style diffusion imputer on
the 222 training rows only, then transform the training and validation rows (each validation row conditioned on its
own observed cells only; MM thresholds from the training rows). Test rows are never loaded into either model.
No labels are used. Writes <out>/abide_s<seed>.npz.

Usage: python -I run_abide_gpu.py <abide.csv> <out_dir> [seeds] [outer]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'scripts'))
import abide_dj as A  # noqa: E402
import abide_lab as L  # noqa: E402
import diffjoint as DJ  # noqa: E402
from diffusion_tab import DiffImputer  # noqa: E402

DJ_KW = dict(K=30, steps=50, repeats=10, hidden=1024, lr=1e-4, batch=4096, epochs=1, min_steps=6000, patience=None)


def main():
    csv, out = sys.argv[1], sys.argv[2]
    seeds = [int(s) for s in sys.argv[3].split(',')] if len(sys.argv) > 3 else range(5)
    outer = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    os.makedirs(out, exist_ok=True)
    df = L.load_raw(csv)
    R, names, types, levels = A.raw_table(df)
    X3, _ = A.f3_matrix(df)
    site = df['SITE_ID'].to_numpy()
    for seed in seeds:
        tr, va, _ = L.random_split(len(df), seed)
        rows = np.r_[tr, va]
        cand = A.candidates(R, names, site, tr)
        t0 = time.time()
        dj = DJ.DiffJoint(types, cand, outer=outer, seed=seed, log=lambda r: print(seed, json.dumps(r), flush=True),
                          **DJ_KW)
        dj.fit(R[tr])
        o = dj.transform_both(R[va], seed=seed + 777)
        V = np.vstack([dj.V_train, o['V']])
        C = np.vstack([dj.C_train, o['C_train']])  # strictly inductive thresholds for validation rows
        U = np.vstack([dj.U_train, o['U']])
        vote = np.vstack([dj.vote_train, o['vote']])
        Zdj, mm = A.write_back(df, X3, rows, V, C, names, types, levels)
        t1 = time.time()
        Xa = X3.to_numpy(float)
        di = DiffImputer(seed=seed).fit(Xa[tr])
        Zdiff = di.transform(Xa[rows])
        t2 = time.time()
        miss = np.isnan(R[rows])
        share = {names[j]: [float(C[:len(tr), j][miss[:len(tr), j]].mean()) if miss[:len(tr), j].any() else None,
                            float(C[len(tr):, j][miss[len(tr):, j]].mean()) if miss[len(tr):, j].any() else None]
                 for j in np.flatnonzero(cand)}
        print(seed, 'MM share of missing cells [train, val]:', json.dumps(share), flush=True)
        print(seed, f'diffjoint {t1 - t0:.0f}s  diff {t2 - t1:.0f}s', flush=True)
        np.savez_compressed(f'{out}/abide_s{seed}.npz', tr=tr, va=va, Zdj=Zdj, mm=mm, Zdiff=Zdiff, C=C, U=U, vote=vote,
                            V=V, cand=cand, names=np.array(names), cols=np.array(list(X3.columns)),
                            history=json.dumps(dj.history), share=json.dumps(share),
                            thr=json.dumps({names[j]: v for j, v in dj.thr.items()}))


if __name__ == '__main__':
    main()
