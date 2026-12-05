"""Profile likelihood of the silent share pi in the silent-ASD mixture (training rows only, inductive, ABIDE I, leak-free).

Why: bootstrap intervals are not reliable for a weakly identified mixing proportion (Feller et al. 2016, arXiv 1602.06595).
The profile likelihood shows directly which values of pi the training ASD rows can and cannot tell apart.

For every seed the norm layer and the control normal are fitted as in run_silent_mix.py and then fixed. For each pi on a
grid the deviant normal (mean, covariance) is refitted by EM with pi held fixed; l(pi) is the ASD log-likelihood.
Reported: the drop l_max - l(pi), and the largest pi whose drop is below 1.92 (nominal two-sided 95 %, chi-square 1 df / 2)
and below 1.35 (nominal one-sided 95 %). The chi-square calibration is only approximate here, so read the bound as a
description of the likelihood surface, not as an exact confidence limit. No validation or test row is used.

Usage (from final/): python -I scripts/run_silent_profile.py data_option3/abide.csv results/silent_mix
"""
import os
import sys
import warnings

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_silent_mix as SM  # noqa: E402

GRID = [0.001] + [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)]


def fit_fixed(Za, mT, ST, pi, starts, n_iter=600, tol=1e-8):
    """ASD rows ~ pi * N(mT, ST) + (1 - pi) * N(mD, SD) with pi fixed. Returns the best log-likelihood over the starts."""
    lt = SM.logpdf_rows(Za, mT, ST)
    best = -np.inf
    for mD, SD in starts:
        mD, SD, prev = mD.copy(), SM.floor_eig(SD, SM.EIG_FLOOR), -np.inf
        for _ in range(n_iter):
            a = np.log(pi) + lt
            b = np.log1p(-pi) + SM.logpdf_rows(Za, mD, SD)
            tot = np.logaddexp(a, b)
            ll = tot.sum()
            r = np.exp(b - tot)
            if r.sum() > 1e-6:
                mD, SD = SM.wem_step(Za, r, mD, SD)
                SD = SM.floor_eig(SD, SM.EIG_FLOOR)
            if ll - prev < tol * max(1.0, abs(ll)):
                break
            prev = ll
        best = max(best, float(ll))
    return best


def run_seed(csv, seed):
    warnings.filterwarnings('ignore')
    U, la, male, si, y, tr, _, _ = SM.load(csv, seed, True)
    m = SM.fit_model(U, la, male, si, y, tr, True)
    asd = tr[y[tr] == 1]
    Za = SM.apply_norm(m['nm'], U[asd], la[asd], male[asd], si[asd])
    Za = Za[~np.all(np.isnan(Za), 1)]
    mA, SA = m['mA'], m['SA']
    starts = [(mA, c * SA) for c in (1.0, 2.0, 4.0, 8.0)] + [(m['mix']['mD'], m['mix']['SD'])]
    ll = np.array([fit_fixed(Za, m['mT'], m['ST'], p, starts) for p in GRID])
    ll_max = max(ll.max(), m['mix']['ll'])
    return pd.DataFrame(dict(seed=seed, pi=GRID, ll=ll, drop=ll_max - ll, pi_hat=m['mix']['pi'], n_asd=len(Za)))


def main():
    csv, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    R = pd.concat([run_seed(csv, s) for s in range(5)], ignore_index=True)
    R.to_csv(os.path.join(out, 'profile_pi.csv'), index=False)
    pd.set_option('display.width', 250)
    print(R.pivot(index='pi', columns='seed', values='drop').round(2).to_string())
    rows = []
    for s, g in R.groupby('seed'):
        ok2, ok1 = g.pi[g['drop'] <= 1.92], g.pi[g['drop'] <= 1.35]
        rows.append(dict(seed=s, n_asd=int(g.n_asd.iloc[0]), pi_hat=round(float(g.pi_hat.iloc[0]), 3),
                         drop_at_0=round(float(g['drop'].iloc[0]), 2), upper_two_sided=float(ok2.max()),
                         upper_one_sided=float(ok1.max()), lower_two_sided=float(ok2.min())))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(out, 'profile_pi_summary.csv'), index=False)
    print(S.to_string(index=False))


if __name__ == '__main__':
    main()
