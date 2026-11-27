"""Approximate Bayes-optimal reference for the BN task (known generator): for every missing discrete cell, predict
the most frequent truth (a value or na) among cells with the same observed-information key, estimated on 4M
simulated rows and scored on 2M fresh rows. The key keeps everything the generator uses for D2 / D3 / na
(C1: <=26 / (26,27] / missing, C2: <=55 / >55 / missing, D1, D2, D3 observed or missing), so it is a lower bound
on the exact Bayes accuracy only through the coarsened C2 value. Also gives the Bayes MM recall / precision.
Usage: python -I bn_bayes.py <ratio> [seed]
"""
import sys
import os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bn_data as B


def keys(Xo):
    c1 = np.where(np.isnan(Xo[:, 0]), 2, (Xo[:, 0] > 26).astype(int))
    c2 = np.where(np.isnan(Xo[:, 1]), 2, (Xo[:, 1] > 55).astype(int))
    d = [np.where(np.isnan(Xo[:, j]), 3, np.nan_to_num(Xo[:, j])).astype(int) for j in (2, 3, 4)]
    return (((c1 * 3 + c2) * 4 + d[0]) * 4 + d[1]) * 4 + d[2]


def truth_code(Xf, j):
    return np.where(np.isnan(Xf[:, j]), 9, np.nan_to_num(Xf[:, j])).astype(int)  # 9 = na


def run(p, seed=0):
    rng = np.random.default_rng(seed)
    sets = []
    for n in (4_000_000, 2_000_000):
        Xf, MM = B.generate(n, rng)
        Xo = B.observe(Xf, B.mask_mcar(Xf, p, rng))
        sets.append((Xf, MM, Xo, keys(Xo)))
    (Xf, MM, Xo, k), (Xf2, MM2, Xo2, k2) = sets
    cor = tot = 0
    tp = fp = fn = 0
    for j in (0, 2, 3, 4):
        m = np.isnan(Xo[:, j])
        t = truth_code(Xf, j) if j else np.where(MM[:, 0], 9, 0)  # C1: only na vs not
        tab = np.zeros((k.max() + 1, 10))
        np.add.at(tab, (k[m], t[m]), 1)
        best = tab.argmax(1)
        m2 = np.isnan(Xo2[:, j])
        t2 = truth_code(Xf2, j) if j else np.where(MM2[:, 0], 9, 0)
        pred = best[k2[m2]]
        if j in (2, 3, 4):
            cor += (pred == t2[m2]).sum()
            tot += m2.sum()
        if B.CAND[j]:
            pm, tm = pred == 9, t2[m2] == 9
            tp += (pm & tm).sum(); fp += (pm & ~tm).sum(); fn += (~pm & tm).sum()
    return cor / tot, tp / (tp + fn), tp / (tp + fp)


if __name__ == '__main__':
    p = float(sys.argv[1])
    acc, rec, prec = run(p, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    print(f'MCAR {p}: Bayes ACC {acc * 100:.2f}  MM recall {rec * 100:.2f}  precision {prec * 100:.2f}')
