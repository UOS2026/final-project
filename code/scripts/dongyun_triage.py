"""Three-tier triage at real prevalence for the leak-free test candidates. Validation only.

Reads the cache of dongyun_sth_cache.py. No model is refit.

Tiers from the per-subject calibrated P(ASD) of (a), (b), (c) (as in generalization_study_sth):
  rule-out  P(ASD) < L   ASD is excluded from the class-conditional conformal set
  high      P(ASD) > H   TC is excluded
  refer     otherwise
L and H come only from the seed's training-row OOF probabilities: L = 1 - q_ASD(alpha_out), H = q_TC(alpha_high),
q being the split-conformal threshold of dongyun_conformal.py. alpha_out bounds the share of ASD that is ruled out,
alpha_high the share of TC that is flagged high.
The tier rates within ASD and within TC are measured on validation and do not depend on prevalence. Counts per 1,000
children then follow at the target prevalence 3.2 % (CDC ADDM 2022, Shaw et al. MMWR 2025; as in the v2 notebooks).
The risk ratio of a tier is P(ASD | tier) / prevalence: < 1 means the tier holds fewer ASD than a random draw.

Usage: python -I dongyun_triage.py <abide.csv> <sth_cache.pkl> <out_dir> <fig_dir>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

import dongyun_common as D
from dongyun_conformal import qhat

PREV = 0.032
SCENARIOS = {'strict (5% / 5%)': (0.05, 0.05), 'moderate (10% / 10%)': (0.10, 0.10)}
ALPHA_GRID = np.round(np.arange(0.01, 0.51, 0.01), 2)
TIERS = ('rule-out', 'refer', 'high')


def cuts(p_oof, ytr, a_out, a_high):
    """Rule-out and high cut-offs from the training OOF (class-conditional split conformal)."""
    q_asd = qhat(1 - p_oof[ytr == 1], a_out)
    q_tc = qhat(p_oof[ytr == 0], a_high)
    return 1 - q_asd, q_tc


def tiers(p, lo, hi):
    t = np.full(len(p), 'refer', dtype=object)
    t[p < lo] = 'rule-out'
    t[(p > hi) & ~(p < lo)] = 'high'
    return t


def per_1000(t, y, prev):
    n1, n0 = 1000 * prev, 1000 * (1 - prev)
    out = {}
    for k in TIERS:
        r1, r0 = (t[y == 1] == k).mean(), (t[y == 0] == k).mean()
        out[f'rate_ASD_{k}'], out[f'rate_TC_{k}'] = r1, r0
        out[f'n_{k}'], out[f'asd_{k}'] = n1 * r1 + n0 * r0, n1 * r1
    for k in ('rule-out', 'high'):
        ppv = out[f'asd_{k}'] / out[f'n_{k}'] if out[f'n_{k}'] > 0 else np.nan
        out[f'P_ASD_{k}'], out[f'risk_ratio_{k}'] = ppv, ppv / prev
    out['NPV_rule-out'] = 1 - out['P_ASD_rule-out']
    return out


def main():
    csv, cache, out_dir, fig_dir = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    df, y, C, _, _ = D.load(csv, cache)
    rows, curve = [], []
    for s, R in C.items():
        tr, va = R['tr'], R['va']
        yv = y[va]
        for fam, mem in D.FAMILIES.items():
            pv, po = D.ensemble_prob(mem, R['oof'], R['val'], y[tr])
            for sc, (ao, ah) in SCENARIOS.items():
                lo, hi = cuts(po, y[tr], ao, ah)
                t = tiers(pv, lo, hi)
                for pname, prev in (('3.2%', PREV), ('ABIDE validation', yv.mean())):
                    rows.append(dict(seed=s, model=fam, scenario=sc, prevalence=pname, cut_rule_out=lo, cut_high=hi,
                                     **per_1000(t, yv, prev)))
            for a in ALPHA_GRID:
                lo, _ = cuts(po, y[tr], a, 0.05)
                m = pv < lo
                r1, r0 = m[yv == 1].mean(), m[yv == 0].mean()
                curve.append(dict(seed=s, model=fam, alpha_out=a, cut=lo, rate_ASD=r1, rate_TC=r0,
                                  ruled_out_per_1000=1000 * (PREV * r1 + (1 - PREV) * r0),
                                  missed_ASD_per_1000=1000 * PREV * r1))
    rows, curve = pd.DataFrame(rows), pd.DataFrame(curve)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    rows.to_csv(os.path.join(out_dir, 'triage_per_seed.csv'), index=False)
    summ = rows.drop(columns='seed').groupby(['prevalence', 'scenario', 'model'], sort=False).agg(['mean', 'std'])
    summ.round(4).to_csv(os.path.join(out_dir, 'triage_summary.csv'))
    show = ['cut_rule_out', 'cut_high', 'rate_ASD_rule-out', 'rate_TC_rule-out', 'rate_ASD_high', 'rate_TC_high',
            'n_rule-out', 'asd_rule-out', 'n_refer', 'asd_refer', 'n_high', 'asd_high',
            'NPV_rule-out', 'risk_ratio_rule-out', 'P_ASD_high', 'risk_ratio_high']
    for pname in ('3.2%', 'ABIDE validation'):
        print(f'--- prevalence {pname}: mean over seeds')
        print(rows[rows.prevalence == pname].groupby(['scenario', 'model'], sort=False)[show].mean().round(3).T.to_string())
        print('sd over seeds')
        print(rows[rows.prevalence == pname].groupby(['scenario', 'model'], sort=False)[show].std().round(3).T.to_string())
    r = rows[rows.prevalence == '3.2%']
    for (sc, fam), g in r.groupby(['scenario', 'model'], sort=False):
        d = (g['rate_TC_rule-out'] - g['rate_ASD_rule-out']).to_numpy()  # RR < 1 <=> TC ruled out more often
        print(f'{sc} | {fam}: rule-out risk ratio {g["risk_ratio_rule-out"].mean():.2f}, '
              f'TC - ASD rule-out rate {d.mean():+.3f}, {int((d > 0).sum())}/5 seeds > 0, paired p = {D.paired_t(d):.3f}')
    curve.to_csv(os.path.join(out_dir, 'triage_rule_out_curve.csv'), index=False)
    cs = curve.groupby(['model', 'alpha_out'], sort=False)[['ruled_out_per_1000', 'missed_ASD_per_1000',
                                                           'rate_ASD', 'rate_TC']].mean()
    print(cs.loc[(slice(None), [0.02, 0.05, 0.1, 0.2, 0.3]), :].round(3).to_string())

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e4e3df', 'axes.axisbelow': True})
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    tier_col = {'rule-out': '#b6d5f8', 'refer': '#519ced', 'high': '#1757ac'}
    bars = [(fam, sc) for sc in SCENARIOS for fam in D.FAMILIES]
    m = r.groupby(['scenario', 'model'], sort=False).mean(numeric_only=True)
    for i, (fam, sc) in enumerate(bars):
        left = 0
        for k in TIERS:
            w = m.loc[(sc, fam), f'n_{k}']
            ax[0].barh(i, w, left=left, color=tier_col[k], edgecolor='white', lw=2, height=0.7,
                       label=k if i == 0 else None)
            if w > 60:
                ax[0].text(left + w / 2, i, f'{w:.0f}', ha='center', va='center', fontsize=7.5,
                           color='#191919' if k == 'rule-out' else 'white')
            left += w
        ax[0].text(1010, i, f'missed ASD {m.loc[(sc, fam), "asd_rule-out"]:.1f} / 32', va='center', fontsize=7.5,
                   color='#666666')
    ax[0].set_yticks(range(len(bars)), [f'{fam}\n{sc}' for fam, sc in bars], fontsize=7.5)
    ax[0].invert_yaxis()
    ax[0].set_xlim(0, 1000)
    ax[0].set_xlabel('Children per 1,000 at prevalence 3.2%')
    ax[0].legend(frameon=False, fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.18))
    ax[0].set_title('a  Three-tier triage (cut-offs fixed on training OOF)', loc='left')
    for fam in D.FAMILIES:
        g = curve[curve.model == fam].groupby('alpha_out')[['ruled_out_per_1000', 'missed_ASD_per_1000']].mean()
        ax[1].plot(g.ruled_out_per_1000, g.missed_ASD_per_1000, '-', lw=2, color=D.COLORS[fam], label=fam)
        for a in (0.05, 0.10):
            ax[1].plot(g.loc[a, 'ruled_out_per_1000'], g.loc[a, 'missed_ASD_per_1000'], 'o', ms=6,
                       color=D.COLORS[fam], mec='white', mew=1.5)
    x = np.linspace(0, 700, 2)
    ax[1].plot(x, PREV * x, color='#52514e', lw=1, ls='--', label='random rule-out')
    ax[1].set_xlim(0, 700)
    ax[1].set_ylim(0, 22)
    ax[1].set_xlabel('Ruled out per 1,000 (no full assessment)')
    ax[1].set_ylabel('ASD among them per 1,000')
    ax[1].legend(frameon=False, fontsize=8, loc='upper left')
    ax[1].set_title('b  Rule-out trade-off (dots: 5%, 10%)', loc='left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(fig_dir, f'fig_dy_triage.{ext}'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
