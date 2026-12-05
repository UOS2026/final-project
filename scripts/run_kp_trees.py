"""Key-point trees (working name): the project's findings written into the XGBoost / random-forest formulas.
Derived and implemented by Claude on 2026-12-06. Validation only.

Finding of the project                                  place in the formula
  K1 missingness and IQ instrument follow the diagnosis   a row with a missing split value stays; child increments
     at some sites (process leak)                         sum to zero (no learned default direction); leak-free inputs
  K2 tree ensembles put 24-27 % of their score variance   between-site term M on the scores: gradient g + M(F + c),
     between sites, the label about 10 %                  gain denominator + v'Mv (discount h / (h + mu phi2))
  K3 222 training rows, forests are the best family       K trees averaged per round (variance rho s2 + (1-rho) s2/K);
                                                          gradients from out-of-bag scores (option oobgrad)
  K4 the signal is the distance from the typical          second ordering of a numeric column: |x - c| / s with c, s the
     (control) range, in both tails                       mean and SD of the training controls; a cut in this ordering
                                                          is an interval split 1[|x - c| <= t], same gain formula
  K5 IQ profile (verbal against performance)              two declared difference columns: VIQ - PIQ, FIQ - mean(VIQ, PIQ)
The tree, the coupling matrix and the closed-form gain are those of scripts/run_hg_boost.py.

Inputs (all statistics from the training rows of the split; leak-free recipe first):
  raw    the 79 leak-free columns
  gap    + the two IQ difference columns (K5)
  dev_iq + |x - c| / s for FIQ, VIQ, PIQ;  dev_all the same for every numeric column (K4)
  sitec  numeric columns minus the shrunken site mean (empirical-Bayes location, label-free). Control for the
         question "why not centre the inputs by site instead of penalising the scores"
Coupling: between mu = the between-site term of run_hg_boost. Ablations: 'grad only' keeps M in the gradient and
drops v'Mv from the gain (no curvature for the penalty; it diverges); 'diag only' keeps M in the gradient and only
the diagonal of M in the gain, which is what a custom objective of a standard library can express; 'split only'
keeps v'Mv and drops M from the gradient.
oobgrad: the score used for the gradients of the next round is, for every training row, built only from trees that
did not have the row in their sample (mean over those trees of the round; with one tree per round the tree's
output divided by the out-of-sample probability). New rows are scored with all trees.
siteblock: a tree is grown on all rows of a random half of the sites instead of a random half of the rows, so the
out-of-bag score of a row comes only from trees that never saw its site (a held-out-site estimate from the training
rows). dev_iqs: the control centre of the interval split is taken per site, shrunk towards the global one.
Modes: boost and forest as in run_hg_boost; forest2 = the team's final RF sampling recipe (1 x 500 trees, at least
5 measured rows per side, half of the rows per tree, sqrt(p) columns per node, depth 12); merge2 = 30 rounds x 10
trees, half of the rows per tree, eta .2, depth 5.
Post-hoc controls, computed for every fit: the validation scores minus the site mean of the training rows'
out-of-bag scores (posthoc_oob, inductive), and minus the site mean of the validation scores themselves
(posthoc_val, uses the validation batch but no labels).
Protocols as in run_hg_boost: std (official split) and newsite (held-out site groups). Test rows are never read.

    python scripts/run_kp_trees.py --workers 14
    python scripts/run_kp_trees.py --summary
    python scripts/run_kp_trees.py --power
    python scripts/run_kp_trees.py --sim --workers 14
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import argparse
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import run_hg_boost as hg
import run_pn_boost as pn

OUT = os.path.join(pn.ROOT, 'results', 'kp_trees')
MODES = dict(
    boost=hg.MODES['boost'],
    forest=hg.MODES['forest'],
    forest2=dict(rounds=1, per_round=500, eta=1.0, depth=12, lam=0.0, min_child=5, subsample=0.5, colsample=1.0,
                 mtry=-1),
    merge2=dict(rounds=30, per_round=10, eta=0.2, depth=5, lam=1.0, min_child=5, subsample=0.5, colsample=1.0,
                mtry=-1),
)
IQ = ('FIQ', 'VIQ', 'PIQ')


def variants():
    v = {}

    def add(mode, inputs='', mu=0.0, couple='full', oob=False, sample='row'):
        name = (f"{mode}|{inputs or 'raw'}|" + (f'between {mu:g}' if mu else 'none')
                + (f' ({couple} only)' if mu and couple != 'full' else '') + (' +oobgrad' if oob else '')
                + (' +siteblock' if sample == 'site' else ''))
        v[name] = dict(mode=mode, inputs=tuple(x for x in inputs.split('+') if x), mu=mu, couple=couple, oob=oob,
                       sample=sample)

    add('forest')                                             # must reproduce run_hg_boost 'forest|none'
    for inputs in ('', 'gap', 'gap+dev_iq', 'gap+dev_all', 'sitec', 'sitec+gap+dev_iq'):
        add('forest2', inputs)
    for inputs in ('', 'gap+dev_iq', 'gap+dev_all'):
        for mu in (1.0, 4.0):
            add('forest2', inputs, mu)
    add('forest2', 'sitec+gap+dev_iq', 1.0)
    for couple in ('grad', 'split', 'diag'):
        add('forest2', 'gap+dev_iq', 4.0, couple)
    for oob in (False, True):
        add('merge2', '', oob=oob)
        add('merge2', 'gap+dev_iq', oob=oob)
        add('merge2', 'gap+dev_iq', 1.0, oob=oob)
        add('merge2', 'gap+dev_iq', 4.0, oob=oob)
    for couple in ('grad', 'split', 'diag'):
        add('merge2', 'gap+dev_iq', 4.0, couple)
    add('boost')
    add('boost', 'gap+dev_iq')
    for mu in (4.0, 16.0):
        add('boost', 'gap+dev_iq', mu)
    for couple in ('grad', 'split', 'diag'):
        add('boost', '', 4.0, couple)
    add('boost', '', 4.0)
    add('boost', 'gap+dev_iq', 4.0, oob=True)
    # second run (--tag _rf): the forest as the main model, penalty in the split gain only
    for mu in (1.0, 2.0, 8.0, 16.0):
        add('forest2', 'gap+dev_iq', mu, 'split')
    for mu in (0.0, 1.0, 4.0, 16.0):
        add('forest2', 'gap+dev_iq', mu, 'split', sample='site')
    for mu in (0.0, 4.0):
        add('forest2', 'gap+dev_iqs', mu, 'split')
    return v


# ----------------------------------------------------------------------------- inputs
def site_centre(Xn, site, tr):
    """Numeric columns minus w_s (site mean - grand mean), w_s = tau2 / (tau2 + s2_within / n_s), moments from the
    measured training rows. A site without training rows is left unchanged."""
    out = Xn.copy()
    st = pd.Series(site[tr])
    for j in range(Xn.shape[1]):
        x = Xn[tr, j]
        m = ~np.isnan(x)
        if m.sum() < 20:
            continue
        d = pd.DataFrame({'x': x[m], 's': st[m].to_numpy()}).groupby('s').x.agg(['mean', 'count', 'var'])
        S, N, g = len(d), d['count'].sum(), x[m].mean()
        if S < 2 or N <= S:
            continue
        sw = ((d['count'] - 1) * d['var'].fillna(0.0)).sum() / (N - S)
        n0 = (N - (d['count'] ** 2).sum() / N) / (S - 1)
        tau2 = max(((d['count'] * (d['mean'] - g) ** 2).sum() / (S - 1) - sw) / n0, 0.0)
        if tau2 <= 0:
            continue
        shift = (tau2 / (tau2 + sw / d['count']) * (d['mean'] - g)).to_dict()
        out[:, j] = Xn[:, j] - pd.Series(site).map(shift).fillna(0.0).to_numpy()
    return out


def augment(X, names, tr, y, site, n_num, inputs):
    X, names = X.copy(), list(names)
    num = list(range(n_num))
    if 'sitec' in inputs:
        X[:, num] = site_centre(X[:, num], site, tr)
    if 'gap' in inputs:
        f, v, p = (names.index(c) for c in IQ)
        X = np.column_stack([X, X[:, v] - X[:, p], X[:, f] - (X[:, v] + X[:, p]) / 2])
        num += [len(names), len(names) + 1]
        names += ['VIQ_minus_PIQ', 'FIQ_minus_meanVP']
    by_site = 'dev_iqs' in inputs                              # control centre per site, shrunk to the global one
    dev = [names.index(c) for c in IQ] if ('dev_iq' in inputs or by_site) else num if 'dev_all' in inputs else []
    tc = tr[y[tr] == 0]
    extra = []
    for j in dev:
        x = X[tc, j]
        m = ~np.isnan(x)
        if m.sum() < 10 or x[m].std() <= 0:
            continue
        col = X[:, [j]]
        if by_site:                                            # x minus the shrunken site offset of the controls
            col = site_centre(col, site, tc)
        extra.append(np.abs(col[:, 0] - x[m].mean()) / x[m].std())
        names.append(f'{names[j]}_dev')
    return (np.column_stack([X] + extra) if extra else X), names


# ----------------------------------------------------------------------------- model
class KPEnsemble(hg.HGEnsemble):
    def __init__(self, fams=(), couple='full', oob_grad=False, site_oh=None, sample='row', **kw):
        super().__init__(fams, **kw)
        self.couple, self.oob_grad, self.site_oh, self.sample = couple, oob_grad, site_oh, sample
        self.phi_sum = self.phi_w = 0.0

    def _mq(self):
        if self.couple == 'grad' or self.M is None:
            return None
        return np.diag(np.diag(self.M)) if self.couple == 'diag' else self.M

    def _grow_hg(self, X, g, h, rows, cols, depth, cval):
        if depth >= self.depth or len(rows) < 2 * self.mc:
            return None
        ga = g + h * cval
        if self.M is not None and self.couple != 'split':
            ga = ga + self.M @ (self.Fref + cval)
        s = None
        if self.mtry and self.mtry < len(cols):
            s = self._best_hg(X, ga, h, rows, np.sort(self.rng.choice(cols, self.mtry, replace=False)))
        if s is None:
            s = self._best_hg(X, ga, h, rows, cols)
        if s is None:
            return None
        j, thr, wl, wr, gain = s
        self.gain_used[j] += gain
        x = X[rows, j]
        nan = np.isnan(x)
        L, R, Mi = rows[~nan & (x <= thr)], rows[~nan & (x > thr)], rows[nan]
        if self.site_oh is not None:                           # phi2 of the chosen split, weighted by node size
            a, b = self.site_oh[L].sum(0), self.site_oh[R].sum(0)
            nl, nr, ne = len(L), len(R), a + b
            S = (np.divide((a * nr - b * nl) ** 2, ne, out=np.zeros_like(ne), where=ne > 0)).sum()
            self.phi_sum += (nl + nr) * S / (nl * nr * (nl + nr))
            self.phi_w += nl + nr
        cval[L] += wl
        cval[R] += wr
        return ('s', j, thr, wl, wr, self._grow_hg(X, g, h, L, cols, depth + 1, cval),
                self._grow_hg(X, g, h, R, cols, depth + 1, cval), self._grow_hg(X, g, h, Mi, cols, depth + 1, cval))

    def fit(self, X, y, X_val=None, y_val=None, checkpoints=(), y_fit=None):
        """y_fit: optional targets for the gradient (e.g. site-centred labels); y is still used for the AUROCs."""
        n, p = X.shape
        yg = y if y_fit is None else y_fit
        self.gain_used = np.zeros(p)
        self.f0 = np.log(y.mean() / (1 - y.mean()))
        F = np.full(n, self.f0)
        Fo = F.copy()
        Fv = None if X_val is None else np.full(len(X_val), self.f0)
        self.trees, self.bags = [], []
        n_sub, n_col = int(round(self.subsample * n)), max(1, int(round(self.colsample * p)))
        if self.mtry < 0:
            self.mtry = max(1, int(round(np.sqrt(p))))
        K = self.per_round
        for _ in range(self.n_trees):
            Fg = Fo if self.oob_grad else F
            pr = pn.sigmoid(Fg)
            g, h = pr - yg, np.maximum(pr * (1 - pr), 1e-6)
            self.Fref = Fg
            step, so, co = np.zeros(n), np.zeros(n), np.zeros(n)
            stepv = None if Fv is None else np.zeros(len(X_val))
            for _ in range(K):
                if self.sample == 'site':                      # half of the sites, all of their rows
                    S = self.site_oh.shape[1]
                    pick = self.rng.choice(S, max(2, S // 2), replace=False)
                    rows = np.flatnonzero(self.site_oh[:, pick].sum(1) > 0)
                else:
                    rows = np.sort(self.rng.choice(n, n_sub, replace=False))
                cols = np.sort(self.rng.choice(p, n_col, replace=False))
                self.M = hg.coupling(self.fams, rows, n)
                tree = self._grow_hg(X, g, h, rows, cols, 0, np.zeros(n))
                self.trees.append(tree)
                self.bags.append(rows)
                out = self.tree_output(tree, X)
                step += out
                oob = np.ones(n, bool)
                oob[rows] = False
                so[oob] += out[oob]
                co[oob] += 1
                if Fv is not None:
                    stepv += self.tree_output(tree, X_val)
            F = F + self.eta * step / K
            inc = so / (1 - n_sub / n) if K == 1 else np.where(co > 0, so / np.maximum(co, 1), step / K)
            Fo = Fo + self.eta * inc
            if Fv is not None:
                Fv = Fv + self.eta * stepv / K
        self.F, self.Fo, self.Fv = F, Fo, Fv
        self.train_auc, self.oob_auc = pn.auroc(y, F), pn.auroc(y, Fo)
        self.phi2 = self.phi_sum / self.phi_w if self.phi_w else np.nan
        return self


def site_onehot(site):
    codes, uniq = pd.factorize(site)
    B = np.zeros((len(site), len(uniq)))
    B[np.arange(len(site)), codes] = 1.0
    return B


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
    X, names = augment(X, names, tr, y, site, d['n_num'], sp['inputs'])
    ytr = y[tr].astype(float)
    B = site_onehot(site[tr])
    t0 = time.time()
    m = KPEnsemble([('hyper', B, 0.0, sp['mu'])] if sp['mu'] else [], couple=sp['couple'], oob_grad=sp['oob'],
                   site_oh=B, sample=sp['sample'], seed=seed, **MODES[sp['mode']]).fit(X[tr], ytr, X[va], y[va])
    s = m.Fv
    # post-hoc controls on the same fitted model: subtract a site mean from the validation scores
    mu_oob = pd.Series(m.Fo).groupby(site[tr]).mean()
    s_ind = s - pd.Series(site[va]).map(mu_oob).fillna(m.Fo.mean()).to_numpy()      # training-row OOB site means
    s_tra = s - pd.Series(s).groupby(site[va]).transform('mean').to_numpy()         # validation-row site means
    two = len(np.unique(y[va])) == 2
    row = dict(protocol=protocol, seed=seed, fold=fold, variant=name, mode=sp['mode'], n_tr=len(tr), n_va=len(va),
               n_pos=int(y[va].sum()), n_feat=X.shape[1],
               val_auc=pn.auroc(y[va], s) if two else np.nan,
               posthoc_oob=pn.auroc(y[va], s_ind) if two else np.nan,
               posthoc_val=pn.auroc(y[va], s_tra) if two else np.nan,
               within_site_auc=pn.within_site_auroc(y[va], s, site[va]),
               val_site_share=hg.site_share(s, site[va]), train_site_share=hg.site_share(m.F, site[tr]),
               oob_site_share=hg.site_share(m.Fo, site[tr]), split_phi2=m.phi2,
               train_auc=m.train_auc, oob_auc=m.oob_auc, sec=time.time() - t0)
    return row, (job, va, s, s_ind)


def base_of(name):
    return name.split('|')[0] + '|raw|none'


def base_col(w, v):
    b = base_of(v)
    return w[b] if b in w else w[v] * np.nan                  # base missing in a filtered run


def summary(tag=''):
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    rows = pd.read_csv(os.path.join(OUT, f'kp_val{tag}.csv'))
    preds = pd.read_pickle(os.path.join(OUT, f'kp_val_preds{tag}.pkl'))
    y, site = hg.data()['y'], hg.data()['site']
    order = list(variants())
    out = []
    std = rows[rows.protocol == 'std']
    if len(std):
        s = std.groupby('variant').agg(val=('val_auc', 'mean'), sd=('val_auc', 'std'), oob=('oob_auc', 'mean'),
                                       posthoc_oob=('posthoc_oob', 'mean'), posthoc_val=('posthoc_val', 'mean'),
                                       within_site=('within_site_auc', 'mean'),
                                       val_site_share=('val_site_share', 'mean'),
                                       oob_site_share=('oob_site_share', 'mean'), split_phi2=('split_phi2', 'mean'),
                                       train=('train_auc', 'mean'), n_feat=('n_feat', 'mean'), sec=('sec', 'mean'))
        w = std.pivot(index='seed', columns='variant', values='val_auc')
        s['d_vs_raw'] = [(w[v] - base_col(w, v)).mean() for v in s.index]
        s['seeds_up'] = [int(((w[v] - base_col(w, v)) > 0).sum()) for v in s.index]
        s['per_seed'] = [' '.join(f'{a:.3f}' for a in w[v]) for v in s.index]
        s = s.reindex([v for v in order if v in s.index])
        print('[std] official split, val AUROC mean over seeds 0-4 (d_vs_raw: paired difference to the same mode on the '
              'raw leak-free inputs without coupling)')
        print(s.round(3).to_string())
        out.append(s.assign(protocol='std'))
    new = rows[rows.protocol == 'newsite']
    if len(new):
        rec = []
        for (seed, name), g in new.groupby(['seed', 'variant']):
            ok = g[(g.n_pos >= 3) & (g.n_va - g.n_pos >= 3)]
            va = np.concatenate([preds[('newsite', seed, f, name)][0] for f in g.fold])
            sc = np.concatenate([preds[('newsite', seed, f, name)][1] for f in g.fold])
            rec.append(dict(seed=seed, variant=name, fold_mean=np.average(ok.val_auc, weights=ok.n_va),
                            pooled=pn.auroc(y[va], sc), val_site_share=hg.site_share(sc, site[va])))
        rec = pd.DataFrame(rec)
        s = rec.groupby('variant').agg(fold_mean=('fold_mean', 'mean'), sd=('fold_mean', 'std'),
                                       pooled=('pooled', 'mean'), val_site_share=('val_site_share', 'mean'))
        w = rec.pivot(index='seed', columns='variant', values='fold_mean')
        wp = rec.pivot(index='seed', columns='variant', values='pooled')
        s['d_vs_raw'] = [(w[v] - base_col(w, v)).mean() for v in s.index]
        s['seeds_up'] = [int(((w[v] - base_col(w, v)) > 0).sum()) for v in s.index]
        s['d_pooled'] = [(wp[v] - base_col(wp, v)).mean() for v in s.index]
        s = s.reindex([v for v in order if v in s.index])
        print('\n[newsite] held-out site groups, val AUROC (fold_mean: size-weighted mean over the 5 site groups; '
              'pooled: all held-out validation rows of a seed together)')
        print(s.round(3).to_string())
        out.append(s.assign(protocol='newsite'))
    pd.concat(out).to_csv(os.path.join(OUT, f'kp_summary{tag}.csv'))


def power(tag=''):
    """Uncertainty of the mean (over seeds 0-4) val AUROC difference between two variants. Subjects are resampled
    with replacement once per replicate and the same draw is used in every seed, so the overlap of the validation
    sets across seeds is respected. 2,000 replicates. Also the label's between-site share against chance."""
    d = hg.data()
    y, site = d['y'], d['site']
    P = pd.read_pickle(os.path.join(OUT, f'kp_val_preds{tag}.pkl'))
    rng = np.random.RandomState(0)
    names = {k[3] for k in P}
    pairs = [(a, b) for a, b in PAIRS if a in names and b in names]
    draws = {p: [] for p in pairs}
    for _ in range(2000):
        w = np.bincount(rng.randint(0, len(y), len(y)), minlength=len(y))
        for a, b in pairs:
            diff = []
            for seed in range(5):
                va, sa = P[('std', seed, -1, a)]
                sb = P[('std', seed, -1, b)][1]
                rep = np.repeat(np.arange(len(va)), w[va])
                if y[va][rep].min() == y[va][rep].max():
                    continue
                diff.append(pn.auroc(y[va][rep], sa[rep]) - pn.auroc(y[va][rep], sb[rep]))
            draws[(a, b)].append(np.mean(diff))
    print('[std] mean val AUROC difference over seeds 0-4, subject-level bootstrap 95% interval, share of '
          'replicates above 0')
    for a, b in pairs:
        obs = np.mean([pn.auroc(y[P[('std', s, -1, a)][0]], P[('std', s, -1, a)][1])
                       - pn.auroc(y[P[('std', s, -1, b)][0]], P[('std', s, -1, b)][1]) for s in range(5)])
        lo, hi = np.percentile(draws[(a, b)], [2.5, 97.5])
        print(f'{a:38s} - {b:30s}: {obs:+.3f} [{lo:+.3f}, {hi:+.3f}]  P(>0) {np.mean(np.array(draws[(a, b)]) > 0):.3f}')
    print('\nbetween-site share of the label on the training + validation rows of each seed, and the value expected '
          'for a variable unrelated to site, (S - 1) / (n - 1)')
    for seed in range(5):
        tr, va, _ = pn.random_split(len(y), seed)
        r = np.concatenate([tr, va])
        S = len(np.unique(site[r]))
        print(f'  seed {seed}: label {hg.site_share(y[r].astype(float), site[r]):.3f}, chance {(S - 1) / (len(r) - 1):.3f}; '
              f'validation rows only: label {hg.site_share(y[va].astype(float), site[va]):.3f}, chance '
              f'{(len(np.unique(site[va])) - 1) / (len(va) - 1):.3f}')


PAIRS = [
    ('forest2|raw|none', 'forest|raw|none'),
    ('forest2|gap+dev_iq|none', 'forest2|raw|none'),
    ('forest2|raw|between 4', 'forest2|raw|none'),
    ('forest2|gap+dev_iq|between 1', 'forest2|gap+dev_iq|none'),
    ('forest2|gap+dev_iq|between 4', 'forest2|gap+dev_iq|none'),
    ('forest2|gap+dev_iq|between 4', 'forest2|raw|none'),
    ('forest2|gap+dev_iq|between 4', 'forest|raw|none'),
    ('forest2|sitec|none', 'forest2|raw|none'),
    ('forest2|raw|none [posthoc]', 'forest2|raw|none'),
    ('forest2|raw|between 4', 'forest2|raw|none [posthoc]'),
    ('forest2|raw|between 4', 'forest2|sitec|none'),
    ('forest2|gap+dev_iq|between 4', 'forest2|gap+dev_iq|none [posthoc]'),
    ('forest2|gap+dev_iq|between 4', 'forest2|sitec+gap+dev_iq|none'),
    ('forest2|gap+dev_iq|between 4', 'forest2|gap+dev_iq|between 4 (split only)'),
    ('forest2|gap+dev_iq|between 4', 'forest2|gap+dev_iq|between 4 (diag only)'),
    ('merge2|gap+dev_iq|between 4', 'merge2|raw|none'),
    ('merge2|gap+dev_iq|between 4 +oobgrad', 'merge2|gap+dev_iq|between 4'),
    ('merge2|raw|none +oobgrad', 'merge2|raw|none'),
    ('boost|gap+dev_iq|between 4', 'boost|raw|none'),
]


# ----------------------------------------------------------------------------- simulation
def sim_job(job):
    """Synthetic multi-site table. Logit of the label = a_s + 0.9 z, a_s ~ N(0, tau^2) per site. Columns: 3 noisy
    copies of z with a site offset each, 5 site-proxy columns (site value + small noise, no label information),
    4 noise columns. Scores: fresh rows of the training sites (in-distribution) and rows of 20 new sites."""
    n_s, tau, mu, rep = job
    rng = np.random.RandomState(10_000 * rep + int(100 * tau) + n_s)
    S = 20

    def draw(site_ids, a, off, proxy, n_per):
        s = np.repeat(site_ids, n_per)
        z = rng.randn(len(s))
        yv = (rng.rand(len(s)) < pn.sigmoid(a[s] + 0.9 * z)).astype(float)
        X = np.column_stack([z[:, None] + off[s] + 1.5 * rng.randn(len(s), 3), proxy[s] + 0.3 * rng.randn(len(s), 5),
                             rng.randn(len(s), 4)])
        return X, yv, s

    a, off, proxy = tau * rng.randn(2 * S), 0.7 * rng.randn(2 * S, 3), rng.randn(2 * S, 5)
    Xtr, ytr, str_ = draw(np.arange(S), a, off, proxy, n_s)
    Xin, yin, sin = draw(np.arange(S), a, off, proxy, 200)
    Xnew, ynew, _ = draw(np.arange(S, 2 * S), a, off, proxy, 200)
    B = site_onehot(str_)
    hp = dict(MODES['forest2'], per_round=200)
    m = KPEnsemble([('hyper', B, 0.0, mu)] if mu else [], seed=rep, **hp).fit(Xtr, ytr, Xin, yin)
    s_new = np.full(len(Xnew), m.f0) + sum(m.tree_output(t, Xnew) for t in m.trees) / len(m.trees)
    return dict(n_s=n_s, tau=tau, mu=mu, rep=rep, auc_in=pn.auroc(yin, m.Fv), auc_new=pn.auroc(ynew, s_new),
                share_in=hg.site_share(m.Fv, sin), oob=m.oob_auc,
                label_share=hg.site_share(yin, sin))


def simulate(workers):
    jobs = [(n_s, tau, mu, rep) for n_s in (6, 11, 40) for tau in (0.0, 0.5, 1.0) for mu in (0.0, 1.0, 4.0, 16.0)
            for rep in range(10)]
    with Pool(workers) as pool:
        r = pd.DataFrame(pool.map(sim_job, jobs, chunksize=1))
    r.to_csv(os.path.join(OUT, 'kp_sim.csv'), index=False)
    pd.set_option('display.width', 250)
    for col, title in (('auc_in', 'AUROC on fresh rows of the training sites'), ('auc_new', 'AUROC on 20 new sites'),
                       ('share_in', 'between-site share of the score, training sites'),
                       ('oob', 'out-of-bag AUROC on the training rows')):
        print(f'\n{title}, mean over 10 replicates (rows: rows per site, tau; columns: mu)')
        print(r.pivot_table(index=['n_s', 'tau'], columns='mu', values=col).round(3).to_string())
    print('\nbetween-site share of the label on fresh rows (200 per site):')
    print(r.groupby(['tau']).label_share.mean().round(3).to_string())
    base = r[r.mu == 0].set_index(['n_s', 'tau', 'rep'])
    for mu in (1.0, 4.0, 16.0):
        cur = r[r.mu == mu].set_index(['n_s', 'tau', 'rep'])
        dd = pd.DataFrame({'d_in': cur.auc_in - base.auc_in, 'd_new': cur.auc_new - base.auc_new}).reset_index()
        print(f'\nmu = {mu:g} minus mu = 0: mean difference (replicates above 0 out of 10)')
        print(dd.groupby(['n_s', 'tau']).agg(d_in=('d_in', 'mean'), up_in=('d_in', lambda s: int((s > 0).sum())),
                                             d_new=('d_new', 'mean'), up_new=('d_new', lambda s: int((s > 0).sum())))
              .round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--power', action='store_true')
    ap.add_argument('--sim', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--protocols', default='std,newsite')
    ap.add_argument('--only', default='', help='comma-separated substrings of variant names')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.summary:
        return summary(a.tag)
    if a.power:
        return power(a.tag)
    if a.sim:
        return simulate(a.workers)
    names = [v for v in variants() if not a.only or any(k in v for k in a.only.split(','))]
    jobs = []
    for prot in a.protocols.split(','):
        for seed in map(int, a.seeds.split(',')):
            for fold in (range(hg.N_FOLDS) if prot == 'newsite' else [-1]):
                jobs += [(prot, seed, fold, v) for v in names]
    jobs.sort(key=lambda j: -(('between' in j[3]) * (2 if 'forest2' in j[3] else 1)))       # long fits first
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(run_job, jobs, chunksize=1)
    pd.DataFrame([r[0] for r in res]).to_csv(os.path.join(OUT, f'kp_val{a.tag}.csv'), index=False)
    preds = {r[1][0]: (r[1][1], r[1][2]) for r in res}
    preds.update({(*r[1][0][:3], r[1][0][3] + ' [posthoc]'): (r[1][1], r[1][3]) for r in res})
    pd.to_pickle(preds, os.path.join(OUT, f'kp_val_preds{a.tag}.pkl'))
    print(f'{len(jobs)} fits in {time.time() - t0:.0f} s; modes {MODES}')
    summary(a.tag)


if __name__ == '__main__':
    main()
