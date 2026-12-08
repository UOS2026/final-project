"""Chance-corrected site discount and the forest's strength / correlation (working name).
Derived and implemented by Claude on 2026-12-06. Validation only.

Two changes on top of scripts/run_kp_trees.py (forest2 mode, penalty in the split gain only):

1. Chance-corrected discount (XGBoost split-gain side).
   The label's between-site share in ABIDE I is at the level of a variable unrelated to site, (S - 1)/(n - 1).
   So a split should be charged only for the site association it has beyond what a random split of the same sizes
   would have. For the node's measured rows (m of them, n_L left, n_R right) and v = n_R on the left rows, -n_L on
   the right rows, the mean of v'Mv over random splits with the same sizes is
       E0 = n_L n_R / (m - 1) * ( m * tr(M_node) - 1' M_node 1 )
   (exact; M_node is the node block of the tree's coupling matrix). The gain becomes
       Gain = N^2 / (2 D),   D = n_R^2 (H_L + lam) + n_L^2 (H_R + lam) + max(v'Mv - E0, 0)
   For one site partition at the root, with constant h and lam = 0, this is
       Gain = Gain_0 * h / ( h + mu * max(phi2 - (E - 1)/(m - 1), 0) ),   E = sites present in the node
   i.e. the discount of run_hg_boost with phi2 replaced by its chance-corrected excess.

2. Strength and correlation (random-forest side).
   Breiman (2001, Theorem 2.3): PE* <= rho_bar (1 - s^2) / s^2. For two classes, with tree votes
   h_t(x) = 1[F_0 + out_t(x) > 0] and raw margin rmg_t = +1 (vote correct) / -1 (wrong):
       mr(x) = mean_t rmg_t(x),  s = mean_x mr(x),  rho_bar = var_x mr(x) / ( mean_t sd_t )^2,
       sd_t = sqrt(1 - (2 p_t - 1)^2),  p_t = share of rows the tree votes correctly on.
   Also the continuous versions: mean pairwise correlation of tree outputs (ESL eq. 15.1) and mean single-tree
   AUROC. All are computed on the validation rows of the split (analysis only, nothing is selected with them).

Inputs, protocols and splits as in run_kp_trees (leak-free recipe, official seeds 0-4, held-out site groups).
Test rows are never read.

    python scripts/run_cc_trees.py --selftest
    python scripts/run_cc_trees.py --workers 14
    python scripts/run_cc_trees.py --summary
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import argparse
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

import run_hg_boost as hg
import run_kp_trees as kp
import run_pn_boost as pn

OUT = os.path.join(pn.ROOT, 'results', 'cc_trees')
MODE = kp.MODES['forest2']


def variants():
    v = {}
    for inputs in ('raw', 'gap+dev_iq'):
        v[f'forest2|{inputs}|none'] = dict(inputs=inputs, mu=0.0, cc=False)
        for mu in (1.0, 4.0):
            v[f'forest2|{inputs}|between {mu:g}'] = dict(inputs=inputs, mu=mu, cc=False)
        for mu in (1.0, 4.0, 16.0, 64.0):
            v[f'forest2|{inputs}|cc {mu:g}'] = dict(inputs=inputs, mu=mu, cc=True)
    return v


# ----------------------------------------------------------------------------- model
class CCEnsemble(kp.KPEnsemble):
    def __init__(self, fams=(), cc=False, **kw):
        super().__init__(fams, couple='split', **kw)
        self.cc = cc

    def _quad(self, rows, c):
        idx = rows[c['o']].T                                    # (q, m) row ids in sorted order
        mk = c['meas'].T.astype(float)
        Ms = self._mq()[idx[:, :, None], idx[:, None, :]] * mk[:, :, None] * mk[:, None, :]
        pre = np.cumsum(2 * np.tril(Ms, -1).sum(2) + np.einsum('qii->qi', Ms), 1).T      # s_L' M s_L
        rs = Ms.sum(2)
        cross = np.cumsum(rs, 1).T                               # s_L' M s_node
        tot = rs.sum(1)                                          # s_node' M s_node
        nm, nL = c['nmeas'][None, :], c['nL']
        Q = nm ** 2 * pre[:-1] - 2 * nm * nL * cross[:-1] + nL ** 2 * tot[None, :]
        if not self.cc:
            return np.maximum(Q, 0.0)
        tr = np.einsum('qii->q', Ms)
        E0 = nL * (nm - nL) / np.maximum(nm - 1, 1) * (c['nmeas'] * tr - tot)[None, :]
        return np.maximum(Q - E0, 0.0)


def strength_corr(m, X, y):
    outs = np.array([m.tree_output(t, X) for t in m.trees])             # (T, n)
    correct = ((m.f0 + outs) > 0) == (y[None, :] == 1)
    mr = np.where(correct, 1.0, -1.0).mean(0)
    s = mr.mean()
    p = correct.mean(1)
    sd = np.sqrt(np.maximum(1 - (2 * p - 1) ** 2, 0.0))
    rho = mr.var() / sd.mean() ** 2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        C = np.corrcoef(outs)
    T = len(outs)
    C = C[~np.eye(T, dtype=bool)]
    tree_auc = np.mean([pn.auroc(y, o) for o in outs if o.std() > 0])
    return dict(s=s, rho_bar=rho, bound=rho * (1 - s ** 2) / s ** 2 if s > 0 else np.nan,
                tree_acc=p.mean(), rho_out=np.nanmean(C), tree_auc=tree_auc)


# ----------------------------------------------------------------------------- self-test
def selftest():
    rng = np.random.RandomState(0)
    n, p = 50, 3
    X = rng.randn(n, p)
    X[rng.rand(n, p) < .15] = np.nan
    site = rng.randint(0, 6, n)
    B = kp.site_onehot(site)
    rows = np.sort(rng.choice(n, 40, replace=False))
    m = CCEnsemble([('hyper', B, 0.0, 2.0)], cc=True, min_child=1)
    m.M = hg.coupling(m.fams, rows, n)
    node = rows[:30]
    c = m._candidates(X, rng.randn(n), rng.rand(n) + .1, node, np.arange(p))
    m.cc = False
    Q = m._quad(node, c)
    m.cc = True
    Qc = m._quad(node, c)
    # 1. E0 equals the mean of v'Mv over every split of a 12-row node with the same sizes (full enumeration),
    #    and the corrected quadratic form is max(v'Mv - E0, 0) at every cut of the real node
    import itertools
    small = rows[:12]
    Mn = m.M[np.ix_(small, small)]
    worst = 0.0
    for nL in (2, 4, 6, 9):
        vals = []
        for comb in itertools.combinations(range(12), nL):
            v = np.full(12, -float(nL))
            v[list(comb)] = 12 - nL
            vals.append(v @ Mn @ v)
        exact = nL * (12 - nL) / 11 * (12 * np.trace(Mn) - Mn.sum())
        worst = max(worst, abs(np.mean(vals) - exact) / exact)
    gap = 0.0
    for q in range(p):
        o = c['o'][:, q][c['meas'][:, q]]
        mm = len(o)
        Mq = m.M[np.ix_(node[o], node[o])]
        for k in range(mm - 1):
            nL = k + 1
            e0 = nL * (mm - nL) / (mm - 1) * (mm * np.trace(Mq) - Mq.sum())
            gap = max(gap, abs(max(Q[k, q] - e0, 0.0) - Qc[k, q]))
    print(f'selftest 1, E0 vs mean of v\'Mv over all splits (enumeration), max rel diff {worst:.1e}; '
          f'corrected form vs max(v\'Mv - E0, 0) at every cut, max abs diff {gap:.1e}')
    # 2. root, one partition, h constant, lam = 0: chance level of phi2 is (E - 1)/(m - 1)
    X2 = rng.randn(n, 2)
    allr = np.arange(n)
    m2 = CCEnsemble([('hyper', B, 0.0, 1.0)], cc=True, min_child=1)
    m2.M = hg.coupling(m2.fams, allr, n)
    c2 = m2._candidates(X2, rng.randn(n), np.ones(n), allr, np.arange(2))
    m2.cc = False
    Q2 = m2._quad(allr, c2)
    m2.cc = True
    Q2c = m2._quad(allr, c2)
    nL, nR = c2['nL'], c2['nR']
    E = len(np.unique(site))
    phi2 = Q2 / (nL * nR * n)
    ref = np.maximum(phi2 - (E - 1) / (n - 1), 0) * nL * nR * n
    print(f'selftest 2, root partition: corrected form vs n_L n_R n max(phi2 - (E-1)/(m-1), 0), max abs diff '
          f'{np.abs(Q2c - ref).max():.1e}; phi2 range {phi2.min():.3f}-{phi2.max():.3f}, chance {(E - 1) / (n - 1):.3f}')
    # 3. strength / correlation on a tiny forest: s equals 2 * (mean vote accuracy) - 1
    y = (rng.rand(n) < .5).astype(float)
    f = CCEnsemble([], rounds=1, per_round=20, eta=1.0, depth=4, lam=0.0, min_child=3, subsample=.6,
                   colsample=1.0, mtry=-1, seed=0).fit(X2, y)
    st = strength_corr(f, X2, y)
    print(f'selftest 3, s {st["s"]:.4f} vs 2 * tree accuracy - 1 {2 * st["tree_acc"] - 1:.4f}; rho_bar {st["rho_bar"]:.3f}')


# ----------------------------------------------------------------------------- experiment
def run_job(job):
    protocol, seed, fold, name = job
    d = hg.data()
    df, y, site = d['df'], d['y'], d['site']
    tr, va, _ = pn.random_split(len(y), seed)
    if protocol == 'newsite':
        held = hg.site_folds(site, seed)[fold]
        tr, va = tr[~np.isin(site[tr], list(held))], va[np.isin(site[va], list(held))]
    cells = pn.detect_cells(df, y, tr)
    X, names = pn.features(pn.harmonise(df, cells), 'leakfree')
    sp = variants()[name]
    inputs = tuple(x for x in sp['inputs'].split('+') if x != 'raw')
    X, names = kp.augment(X, names, tr, y, site, d['n_num'], inputs)
    ytr = y[tr].astype(float)
    B = kp.site_onehot(site[tr])
    t0 = time.time()
    m = CCEnsemble([('hyper', B, 0.0, sp['mu'])] if sp['mu'] else [], cc=sp['cc'], site_oh=B, seed=seed,
                   **MODE).fit(X[tr], ytr, X[va], y[va])
    s = m.Fv
    two = len(np.unique(y[va])) == 2
    row = dict(protocol=protocol, seed=seed, fold=fold, variant=name, n_tr=len(tr), n_va=len(va),
               n_pos=int(y[va].sum()), val_auc=pn.auroc(y[va], s) if two else np.nan,
               within_site_auc=pn.within_site_auroc(y[va], s, site[va]), oob_auc=m.oob_auc,
               val_site_share=hg.site_share(s, site[va]), split_phi2=m.phi2, sec=time.time() - t0)
    if protocol == 'std':
        row.update(strength_corr(m, X[va], y[va]))
    return row, (job, va, s)


def summary():
    pd.set_option('display.width', 250)
    rows = pd.read_csv(os.path.join(OUT, 'cc_val.csv'))
    preds = pd.read_pickle(os.path.join(OUT, 'cc_val_preds.pkl'))
    y, site = hg.data()['y'], hg.data()['site']
    order = list(variants())
    base = {v: v.rsplit('|', 1)[0] + '|none' for v in order}
    std = rows[rows.protocol == 'std']
    s = std.groupby('variant').agg(val=('val_auc', 'mean'), sd=('val_auc', 'std'), oob=('oob_auc', 'mean'),
                                   within_site=('within_site_auc', 'mean'), site_share=('val_site_share', 'mean'),
                                   split_phi2=('split_phi2', 'mean'), s=('s', 'mean'), rho_bar=('rho_bar', 'mean'),
                                   bound=('bound', 'mean'), rho_out=('rho_out', 'mean'), tree_auc=('tree_auc', 'mean'),
                                   sec=('sec', 'mean'))
    w = std.pivot(index='seed', columns='variant', values='val_auc')
    s['d_vs_none'] = [(w[v] - w[base[v]]).mean() for v in s.index]
    s['seeds_up'] = [int(((w[v] - w[base[v]]) > 0).sum()) for v in s.index]
    s['per_seed'] = [' '.join(f'{a:.3f}' for a in w[v]) for v in s.index]
    s = s.reindex([v for v in order if v in s.index])
    print('[std] official split, val AUROC mean over seeds 0-4; s, rho_bar, bound: Breiman strength, correlation and '
          'bound rho(1-s^2)/s^2 on the validation rows; rho_out: mean pairwise correlation of tree outputs; tree_auc: '
          'mean single-tree AUROC')
    print(s.round(3).to_string())
    new = rows[rows.protocol == 'newsite']
    rec = []
    for (seed, name), g in new.groupby(['seed', 'variant']):
        ok = g[(g.n_pos >= 3) & (g.n_va - g.n_pos >= 3)]
        va = np.concatenate([preds[('newsite', seed, f, name)][0] for f in g.fold])
        sc = np.concatenate([preds[('newsite', seed, f, name)][1] for f in g.fold])
        rec.append(dict(seed=seed, variant=name, fold_mean=np.average(ok.val_auc, weights=ok.n_va),
                        pooled=pn.auroc(y[va], sc)))
    rec = pd.DataFrame(rec)
    t = rec.groupby('variant').agg(fold_mean=('fold_mean', 'mean'), sd=('fold_mean', 'std'), pooled=('pooled', 'mean'))
    wn = rec.pivot(index='seed', columns='variant', values='fold_mean')
    t['d_vs_none'] = [(wn[v] - wn[base[v]]).mean() for v in t.index]
    t['seeds_up'] = [int(((wn[v] - wn[base[v]]) > 0).sum()) for v in t.index]
    t = t.reindex([v for v in order if v in t.index])
    print('\n[newsite] held-out site groups, val AUROC')
    print(t.round(3).to_string())
    # paired subject-level bootstrap of the mean difference over seeds (same draw in every seed)
    rng = np.random.RandomState(0)
    pairs = [('forest2|gap+dev_iq|cc 4', 'forest2|gap+dev_iq|between 4'),
             ('forest2|gap+dev_iq|cc 16', 'forest2|gap+dev_iq|between 4'),
             ('forest2|gap+dev_iq|cc 16', 'forest2|gap+dev_iq|none'),
             ('forest2|raw|cc 16', 'forest2|raw|between 4'),
             ('forest2|raw|cc 16', 'forest2|raw|none')]
    P = {k[3] if k[0] == 'std' else None: None for k in preds}
    draws = {pr: [] for pr in pairs}
    for _ in range(2000):
        wt = np.bincount(rng.randint(0, len(y), len(y)), minlength=len(y))
        for a, b in pairs:
            diff = []
            for seed in range(5):
                va, sa = preds[('std', seed, -1, a)]
                sb = preds[('std', seed, -1, b)][1]
                rep = np.repeat(np.arange(len(va)), wt[va])
                diff.append(pn.auroc(y[va][rep], sa[rep]) - pn.auroc(y[va][rep], sb[rep]))
            draws[(a, b)].append(np.mean(diff))
    print('\n[std] mean val AUROC difference over seeds, subject-level bootstrap 95% interval, P(>0)')
    for a, b in pairs:
        obs = (w[a] - w[b]).mean()
        lo, hi = np.percentile(draws[(a, b)], [2.5, 97.5])
        print(f'{a:28s} - {b:30s}: {obs:+.3f} [{lo:+.3f}, {hi:+.3f}]  P(>0) {np.mean(np.array(draws[(a, b)]) > 0):.3f}')
    del P
    pd.concat([s.assign(protocol='std'), t.assign(protocol='newsite')]).to_csv(os.path.join(OUT, 'cc_summary.csv'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    os.makedirs(OUT, exist_ok=True)
    if a.summary:
        return summary()
    jobs = [(prot, seed, fold, v) for prot in ('std', 'newsite') for seed in range(5)
            for fold in (range(hg.N_FOLDS) if prot == 'newsite' else [-1]) for v in variants()]
    jobs.sort(key=lambda j: -(j[0] == 'std') - ('none' not in j[3]))
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(run_job, jobs, chunksize=1)
    pd.DataFrame([r[0] for r in res]).to_csv(os.path.join(OUT, 'cc_val.csv'), index=False)
    pd.to_pickle({r[1][0]: (r[1][1], r[1][2]) for r in res}, os.path.join(OUT, 'cc_val_preds.pkl'))
    print(f'{len(jobs)} fits in {time.time() - t0:.0f} s; mode {MODE}')
    summary()


if __name__ == '__main__':
    main()
