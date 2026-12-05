"""Integer point score (risk score card) for ASD vs TC, in the spirit of Ustun & Rudin (2019). Validation only.

A clinician-style card: a few yes/no items, each worth a small whole number of points; the total maps to a risk.
RiskSLIM finds such cards exactly with a MIP solver; here a simple greedy approximation is used:
  1. item pool from the seed's leak-free table (sth_leakfree_df on the seed's training rows): numeric columns are cut
     at training-row quantiles (10/25/50/75/90 %, rounded to 2 significant digits) in both directions ("<= t",
     ">= t"); plus yes/no items. Missing values answer "no". Items true for < 5 % or > 95 % of training rows are
     dropped. Three pools:
       all          every numeric column of the team preprocessing (IQ, age, handedness score, BMI, all MRI QC),
                    FIQ minus the median FIQ of the training TC at the same site, |VIQ - PIQ|, male,
                    not right-handed, eyes closed, FIQ missing (about 218 items)
       clinical+FD  FIQ, VIQ, PIQ, age, site-relative FIQ, |VIQ - PIQ|, male, not right-handed, FIQ missing,
                    and the three head-motion columns
       clinical     the same without head motion (no MRI information at all)
  2. points: logistic regression (C = 1) on the chosen items, weights scaled so the largest is 3 points, rounded.
  3. items are added one at a time by 5-fold cross-validated AUROC of the integer score inside the training rows;
     the card stops when the next item adds less than .005 (cards with 1-5 items are kept for the curve).
  4. risk per total score: logistic fit of the diagnosis on the total score, training rows only.
Validation rows are used only to report. Test rows are never predicted and test labels are never read.

Usage: python -I dongyun_pointscore.py <abide.csv> <sth_cache.pkl> <out_dir> <fig_dir> [n_jobs=4]
"""
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'nb_builders'))
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import dongyun_common as D
import dongyun_sth_cache as K
import sth_lib as S

MAX_POINTS, MAX_ITEMS, MIN_GAIN = 3, 5, 0.005
QS = (0.1, 0.25, 0.5, 0.75, 0.9)
CLINICAL = ('FIQ', 'VIQ', 'PIQ', 'AGE_AT_SCAN', 'FIQ minus site TC median', '|VIQ - PIQ|')
POOLS = {'all': None, 'clinical+FD': CLINICAL + K.FD_COLS, 'clinical': CLINICAL}
SHOW_POOL = 'clinical'
PRETTY = {'func_mean_fd': 'mean FD (mm)', 'func_num_fd': 'high-motion frames (n)',
          'func_perc_fd': 'high-motion frames (%)', 'AGE_AT_SCAN': 'age', 'AGE_AT_MPRAGE': 'age at MPRAGE',
          'FIQ minus site TC median': 'FIQ - site TC median', 'HANDEDNESS_SCORES': 'handedness score'}


def nice(v):
    if not np.isfinite(v) or v == 0:
        return float(v)
    m = 10 ** (np.floor(np.log10(abs(v))) - 1)
    return float(np.round(v / m) * m)


def pretty(name):
    for k, v in PRETTY.items():
        if name.startswith(k + ' '):
            name = v + name[len(k):]
    return name.replace('<=', '≤').replace('>=', '≥').replace(' - ', ' − ')


def item_matrix(d, y, fit_rows, keep_cols=None):
    """Binary items for every row; thresholds and site medians from fit_rows only."""
    num, _ = S.sth_column_lists(d)
    cols = {c: d[c].to_numpy(float) for c in num if c in d.columns}
    fiq = cols['FIQ']
    site = S.sth_clean_cat(d['SITE_ID']).astype(str).to_numpy()
    tc = fit_rows[(y[fit_rows] == 0) & ~np.isnan(fiq[fit_rows])]
    glob = float(np.median(fiq[tc]))
    med = {s: (float(np.median(fiq[tc[site[tc] == s]])) if np.sum(site[tc] == s) >= 3 else glob)
           for s in np.unique(site)}
    cols['FIQ minus site TC median'] = fiq - np.array([med[s] for s in site])
    cols['|VIQ - PIQ|'] = np.abs(cols['VIQ'] - cols['PIQ'])
    items, names = [], []
    for c, v in cols.items():
        if keep_cols is not None and c not in keep_cols:
            continue
        f = v[fit_rows]
        f = f[~np.isnan(f)]
        if len(f) < 0.5 * len(fit_rows) or np.ptp(f) == 0:
            continue
        for t in sorted({nice(np.quantile(f, q)) for q in QS}):
            with np.errstate(invalid='ignore'):
                items += [v <= t, v >= t]
            names += [f'{c} <= {t:g}', f'{c} >= {t:g}']
    hand = S.sth_clean_cat(d['HANDEDNESS_CATEGORY']).str.upper()
    items += [d['SEX'].to_numpy(float) == 1, ((hand != 'R') & hand.notna()).to_numpy(dtype=bool, na_value=False),
              np.isnan(fiq)]
    names += ['male', 'not right-handed', 'FIQ missing']
    if keep_cols is None:
        items.append(d['EYE_STATUS_AT_SCAN'].to_numpy(float) == 2)
        names.append('eyes closed at scan')
    B = np.column_stack(items).astype(float)
    rate = B[fit_rows].mean(0)
    keep = (rate >= 0.05) & (rate <= 0.95)
    B, names = B[:, keep], [n for n, k in zip(names, keep) if k]
    _, first = np.unique(B[fit_rows].T, axis=0, return_index=True)  # identical on the fit rows -> keep one
    first = np.sort(first)
    return B[:, first], [names[i] for i in first]


def to_points(X, yv):
    w = LogisticRegression(C=1.0, max_iter=2000).fit(X, yv).coef_[0]
    m = np.max(np.abs(w))
    return np.zeros(len(w), int) if m < 1e-9 else np.round(w / m * MAX_POINTS).astype(int)


def auc(yv, s):
    return roc_auc_score(yv, s) if np.ptp(s) > 0 else 0.5


def cv_auc(B, y, rows, folds, items):
    return float(np.mean([auc(y[rows[b]], B[rows[b]][:, items] @ to_points(B[rows[a]][:, items], y[rows[a]]))
                          for a, b in folds]))


def fit_card(df, y, tr, fit_rows, seed, pool='all', max_items=MAX_ITEMS):
    """Greedy card on fit_rows (leak-free table from the seed's training rows tr)."""
    d = S.sth_leakfree_df(df, y, tr)
    B, names = item_matrix(d, y, fit_rows, POOLS[pool])
    folds = S.sth_folds(y[fit_rows], seed)
    chosen, path = [], []
    for _ in range(max_items):
        a, j = max((cv_auc(B, y, fit_rows, folds, chosen + [j]), -j) for j in range(B.shape[1]) if j not in chosen)
        chosen.append(-j)
        path.append(a)
    k_auto = 1
    while k_auto < max_items and path[k_auto] - path[k_auto - 1] >= MIN_GAIN:
        k_auto += 1
    cards = {}
    Xf, yf = B[fit_rows], y[fit_rows]
    for k in range(1, max_items + 1):
        it = chosen[:k]
        pts = to_points(Xf[:, it], yf)
        s = Xf[:, it] @ pts
        cal = LogisticRegression(C=1e6, max_iter=2000).fit(s[:, None], yf)
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xf[:, it], yf)
        cards[k] = dict(items=it, names=[names[i] for i in it], points=pts,
                        cal=(float(cal.intercept_[0]), float(cal.coef_[0, 0])), lr=lr)
    return dict(B=B, names=names, path=path, k_auto=k_auto, cards=cards, n_pool=B.shape[1])


def card_score(card, k, rows):
    c = card['cards'][k]
    return card['B'][rows][:, c['items']] @ c['points']


def card_risk(card, k, s):
    a, b = card['cards'][k]['cal']
    return 1 / (1 + np.exp(-(a + b * np.asarray(s, float))))


def seed_job(csv, seed, pool):
    warnings.filterwarnings('ignore')
    t0 = time.time()
    df = pd.read_csv(csv).replace(-9999, np.nan)
    y = (df['DX_GROUP'] == 1).astype(int).to_numpy()
    tr, va, _ = K.random_split(len(y), seed)  # test indices are never used
    card = fit_card(df, y, tr, tr, seed, pool)
    out = dict(seed=seed, pool=pool, tr=tr, va=va, path=card['path'], k_auto=card['k_auto'], n_pool=card['n_pool'],
               val={}, val_lr={}, trs={}, cards={})
    for k, c in card['cards'].items():
        out['val'][k] = card_score(card, k, va)
        out['trs'][k] = card_score(card, k, tr)
        out['val_lr'][k] = c['lr'].predict_proba(card['B'][va][:, c['items']])[:, 1]
        out['cards'][k] = dict(names=c['names'], points=c['points'], cal=c['cal'])
    print(f'{pool} seed {seed}: pool {card["n_pool"]} items, k = {card["k_auto"]}, {time.time() - t0:.0f} s', flush=True)
    return out


def main():
    csv, cache, out_dir, fig_dir = sys.argv[1:5]
    n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    df, y, C, _, _ = D.load(csv, cache)
    res = Parallel(n_jobs=n_jobs)(delayed(seed_job)(csv, s, pl) for pl in POOLS for s in C)
    rows, items, risk = [], [], []
    for r in res:
        s, tr, va, pl = r['seed'], r['tr'], r['va'], r['pool']
        R = C[s]
        p_c = D.ensemble_prob(S.STH_MEMBERS, R['oof'], R['val'], y[tr])[0]
        for k in r['val']:
            sc, c = r['val'][k], r['cards'][k]
            p = 1 / (1 + np.exp(-(c['cal'][0] + c['cal'][1] * sc)))
            rows.append(dict(pool=pl, seed=s, n_items=k, auto=k == r['k_auto'], train_cv_auc=r['path'][k - 1],
                             val_auc=auc(y[va], sc), val_auc_unrounded=roc_auc_score(y[va], r['val_lr'][k]),
                             val_acc=float(np.mean((p >= 0.5) == y[va])), val_auc_c=roc_auc_score(y[va], p_c),
                             n_pool=r['n_pool'], distinct_scores=len(np.unique(sc))))
            for n, pt in zip(c['names'], c['points']):
                items.append(dict(pool=pl, seed=s, n_items=k, auto=k == r['k_auto'], item=n, points=int(pt)))
        k = r['k_auto']
        c = r['cards'][k]
        for v in np.unique(np.concatenate([r['trs'][k], r['val'][k]])):
            mt, mv = r['trs'][k] == v, r['val'][k] == v
            risk.append(dict(pool=pl, seed=s, score=int(v), risk=float(1 / (1 + np.exp(-(c['cal'][0] + c['cal'][1] * v)))),
                             n_train=int(mt.sum()), asd_train=float(y[tr][mt].mean()) if mt.any() else np.nan,
                             n_val=int(mv.sum()), asd_val=float(y[va][mv].mean()) if mv.any() else np.nan))
    rows, items, risk = pd.DataFrame(rows), pd.DataFrame(items), pd.DataFrame(risk)
    rows.to_csv(os.path.join(out_dir, 'pointscore_per_seed.csv'), index=False)
    items.to_csv(os.path.join(out_dir, 'pointscore_cards.csv'), index=False)
    risk.to_csv(os.path.join(out_dir, 'pointscore_risk_table.csv'), index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(rows.groupby(['pool', 'n_items'], sort=False).mean(numeric_only=True).drop(columns='seed').round(3).to_string())
    print(rows.groupby(['pool', 'n_items'], sort=False).std(numeric_only=True).drop(columns='seed').round(3).to_string())
    summ = []
    for pl in POOLS:
        a = rows[rows.auto & (rows.pool == pl)]
        print(f'== {pl}: auto cards')
        print(a[['seed', 'n_items', 'train_cv_auc', 'val_auc', 'val_auc_unrounded', 'val_acc', 'val_auc_c']]
              .round(3).to_string(index=False))
        dd = (a.val_auc_c - a.val_auc).to_numpy()
        summ.append(dict(pool=pl, n_items=a.n_items.mean(), train_cv_auc=a.train_cv_auc.mean(), val_auc=a.val_auc.mean(),
                         val_auc_sd=a.val_auc.std(), val_auc_unrounded=a.val_auc_unrounded.mean(),
                         val_acc=a.val_acc.mean(), val_auc_c=a.val_auc_c.mean(), c_minus_card=dd.mean(),
                         seeds_c_better=int((dd > 0).sum()), p=D.paired_t(dd)))
        for s, g in items[items.auto & (items.pool == pl)].groupby('seed'):
            print(f'seed {s}: ' + ' | '.join(f'{pretty(i)}: {p:+d}' for i, p in zip(g.item, g.points)))
    summ = pd.DataFrame(summ)
    summ.round(4).to_csv(os.path.join(out_dir, 'pointscore_summary.csv'), index=False)
    print(summ.round(3).to_string(index=False))
    print(risk[risk.pool == SHOW_POOL].round(3).to_string(index=False))

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e4e3df', 'axes.axisbelow': True})
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8), gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
    pc = {'all': '#52514e', 'clinical+FD': '#6250d6', 'clinical': '#1757ac'}
    for i, pl in enumerate(POOLS):
        r_ = rows[rows.pool == pl]
        m, sd = r_.groupby('n_items').mean(numeric_only=True), r_.groupby('n_items').std(numeric_only=True)
        x = m.index.to_numpy()
        ax[0].plot(x + 0.06 * (i - 1), m.train_cv_auc, ':', color=pc[pl], lw=1)
        ax[0].errorbar(x + 0.06 * (i - 1), m.val_auc, yerr=sd.val_auc, fmt='o-', color=pc[pl], capsize=2, ms=4,
                       label=f'{pl} ({r_.n_pool.mean():.0f} items)')
    ax[0].plot([], [], ':', color='#52514e', label='dotted: training CV')
    vc = rows.val_auc_c.mean()
    ax[0].axhline(vc, color='#1baf7a', lw=1.2)
    ax[0].text(x[0], vc + 0.004, f'(c) S+T+H {vc:.3f}', ha='left', fontsize=7.5, color='#1b7a55')
    ax[0].set_xticks(x)
    ax[0].set_xlabel('Items on the card')
    ax[0].set_ylabel('AUROC')
    ax[0].set_ylim(0.54, 0.76)
    ax[0].legend(frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2,
                 title='validation AUROC, item pool', title_fontsize=7.5)
    ax[0].set_title('a  How many lines does a card need?', loc='left')
    a = rows[rows.auto & (rows.pool == SHOW_POOL)]
    med_seed = int(a.sort_values('val_auc').iloc[len(a) // 2].seed)
    g = items[items.auto & (items.seed == med_seed) & (items.pool == SHOW_POOL)]
    ax[1].axis('off')
    ax[1].grid(False)
    va_med = a[a.seed == med_seed].val_auc.iloc[0]
    ax[1].set_title(f'b  A {SHOW_POOL} card (seed {med_seed}, median of 5; val AUROC {va_med:.3f})', loc='left')
    y0 = 0.86
    for i, (nm, pt) in enumerate(zip(g['item'], g['points'])):
        ax[1].add_patch(plt.Rectangle((0.02, y0 - 0.13 * i - 0.05), 0.96, 0.11, color='#f4f8fd' if i % 2 else '#e8f1fc',
                                      transform=ax[1].transAxes, lw=0))
        ax[1].text(0.05, y0 - 0.13 * i, f'{i + 1}.  {pretty(nm)}', transform=ax[1].transAxes, va='center', fontsize=9)
        ax[1].text(0.94, y0 - 0.13 * i, f'{pt:+d} points', transform=ax[1].transAxes, va='center', ha='right',
                   fontsize=9, color='#1757ac' if pt > 0 else '#b35a00', fontweight='bold')
    rk = risk[(risk.seed == med_seed) & (risk.pool == SHOW_POOL)]
    yb = y0 - 0.13 * len(g) - 0.06
    ax[1].text(0.05, yb, 'total score', transform=ax[1].transAxes, fontsize=8, color='#52514e')
    ax[1].text(0.05, yb - 0.09, 'P(ASD), sample', transform=ax[1].transAxes, fontsize=8, color='#52514e')
    for j, (_, rr) in enumerate(rk.iterrows()):
        xx = 0.36 + j * min(0.6 / max(len(rk) - 1, 1), 0.1)
        ax[1].text(xx, yb, f'{int(rr.score):d}', transform=ax[1].transAxes, fontsize=8, ha='center')
        ax[1].text(xx, yb - 0.09, f'{rr.risk:.0%}', transform=ax[1].transAxes, fontsize=8, ha='center')
    ax[1].text(0.05, yb - 0.2, 'Answer "no" when a value is missing. Risks are for the ABIDE sample (≈47 % ASD),\n'
               'not for the general population.', transform=ax[1].transAxes, fontsize=7, color='#52514e', va='top')
    ax[2].plot(rk.score, rk.risk, '-', color='#1757ac', lw=1.5, label='card risk (training fit)')
    ax[2].scatter(rk.score, rk.asd_val, s=rk.n_val * 3, color='#eb6834', alpha=0.8, label='validation ASD share\n(area = n)')
    ax[2].set_xlabel('Total score')
    ax[2].set_ylabel('P(ASD)')
    ax[2].set_ylim(-0.02, 1.02)
    ax[2].legend(frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax[2].set_title(f'c  Does the risk hold on validation? (seed {med_seed})', loc='left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(fig_dir, f'fig_dy_pointscore.{ext}'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
