"""Conformal prediction and selective prediction for the leak-free test candidates. Validation only.

Reads the cache of dongyun_sth_cache.py. No model is refit.

Score: the per-subject calibrated P(ASD) of generalization_study_sth (member scores ranked against the training-row
OOF scores, averaged, Platt-scaled on the training OOF). The training-row OOF probabilities are the calibration set.

Split conformal (Vovk 2005; Angelopoulos & Bates 2023), nonconformity a = 1 - P(true class):
  marginal     one threshold from all 222 OOF rows
  class        Mondrian, one threshold per class (coverage guaranteed for ASD and for TC separately)
  class x sex  Mondrian per class and sex
The threshold for a group of n calibration rows at level alpha is the ceil((n + 1)(1 - alpha))-th smallest score.
A validation subject's prediction set holds every class c with 1 - P(c) <= threshold(c, group). A set with one label
is a decision; {ASD, TC} means "refer / cannot decide"; an empty set is also counted.
The thresholds depend only on training rows, so the same rule can be fixed now and applied once to the test rows.

Usage: python -I dongyun_conformal.py <abide.csv> <sth_cache.pkl> <out_dir> <fig_dir>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import dongyun_common as D

ALPHAS = (0.05, 0.10, 0.20)
METHODS = ('marginal', 'class', 'class x sex')
COVERAGES = np.round(np.arange(0.10, 1.001, 0.05), 2)


def qhat(scores, alpha):
    s = np.sort(np.asarray(scores, float))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return np.inf if k > len(s) else s[k - 1]


def thresholds(p_oof, y_tr, sex_tr, alpha, method):
    a_true = np.where(y_tr == 1, 1 - p_oof, p_oof)
    if method == 'marginal':
        q = qhat(a_true, alpha)
        return lambda c, sx: q
    if method == 'class':
        q = {c: qhat(a_true[y_tr == c], alpha) for c in (0, 1)}
        return lambda c, sx: q[c]
    q = {(c, s): qhat(a_true[(y_tr == c) & (sex_tr == s)], alpha) for c in (0, 1) for s in ('F', 'M')}
    return lambda c, sx: q[(c, sx)]


def conformal_sets(p, sex, thr):
    inc1 = np.array([1 - pi <= thr(1, s) for pi, s in zip(p, sex)])
    inc0 = np.array([pi <= thr(0, s) for pi, s in zip(p, sex)])
    return inc1, inc0


def set_metrics(y, sex, inc1, inc0):
    covered = np.where(y == 1, inc1, inc0)
    single = inc1 ^ inc0
    both, empty = inc1 & inc0, ~(inc1 | inc0)
    pred = inc1[single].astype(int)
    m = dict(coverage=covered.mean(), cov_ASD=covered[y == 1].mean(), cov_TC=covered[y == 0].mean(),
             cov_F=covered[sex == 'F'].mean(), cov_M=covered[sex == 'M'].mean(),
             cov_F_ASD=covered[(sex == 'F') & (y == 1)].mean(), cov_F_TC=covered[(sex == 'F') & (y == 0)].mean(),
             decided=single.mean(), refer=both.mean(), empty=empty.mean(),
             acc_decided=(pred == y[single]).mean() if single.any() else np.nan,
             sens_decided=(pred[y[single] == 1] == 1).mean() if (y[single] == 1).any() else np.nan,
             spec_decided=(pred[y[single] == 0] == 0).mean() if (y[single] == 0).any() else np.nan,
             asd_share_decided=y[single].mean() if single.any() else np.nan)
    return m


def top_k_acc(y, p, cov):
    conf = np.abs(p - 0.5)
    k = int(np.ceil(cov * len(p)))
    o = np.argsort(-conf, kind='stable')[:k]
    return ((p[o] > 0.5) == y[o]).mean()


def main():
    csv, cache, out_dir, fig_dir = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    df, y, C, _, _ = D.load(csv, cache)
    SEX = np.where(df['SEX'].to_numpy() == 2, 'F', 'M')

    rows, curve, rule, check = [], [], [], []
    for s, R in C.items():
        tr, va = R['tr'], R['va']
        yv, sexv = y[va], SEX[va]
        probs = {'baseline (leak-free)': (R['baseline'], None)}
        for fam, mem in D.FAMILIES.items():
            probs[fam] = D.ensemble_prob(mem, R['oof'], R['val'], y[tr])
            check.append(dict(seed=s, model=fam, auc_cal=roc_auc_score(yv, probs[fam][0]),
                              auc_valrank=roc_auc_score(yv, D.val_rank(mem, R['val'])),
                              acc_05=((probs[fam][0] > 0.5) == yv).mean()))
        check.append(dict(seed=s, model='baseline (leak-free)', auc_cal=roc_auc_score(yv, R['baseline']),
                          auc_valrank=np.nan, acc_05=((R['baseline'] > 0.5) == yv).mean()))
        for name, (pv, po) in probs.items():
            for cov in COVERAGES:
                curve.append(dict(seed=s, model=name, coverage=cov, acc=top_k_acc(yv, pv, cov)))
            if po is None:
                continue
            for cov in (0.3, 0.5, 0.7):  # cutoff on training OOF, applied unchanged to validation
                cut = np.quantile(np.abs(po - 0.5), 1 - cov)
                m = np.abs(pv - 0.5) >= cut
                rule.append(dict(seed=s, model=name, target=cov, cutoff=cut, coverage=m.mean(),
                                 acc=((pv[m] > 0.5) == yv[m]).mean()))
            for alpha in ALPHAS:
                for meth in METHODS:
                    thr = thresholds(po, y[tr], SEX[tr], alpha, meth)
                    inc1, inc0 = conformal_sets(pv, sexv, thr)
                    rows.append(dict(seed=s, model=name, alpha=alpha, method=meth, target=1 - alpha,
                                     q_ASD_F=thr(1, 'F'), q_ASD_M=thr(1, 'M'), q_TC_F=thr(0, 'F'), q_TC_M=thr(0, 'M'),
                                     **set_metrics(yv, sexv, inc1, inc0)))

    check, rows, curve, rule = map(pd.DataFrame, (check, rows, curve, rule))
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print('reproduction check (validation AUROC; v2 note: (c) calibrated .683, team val-rank .685)')
    print(check.groupby('model', sort=False)[['auc_cal', 'auc_valrank', 'acc_05']].agg(['mean', 'std']).round(3))
    summ = rows.drop(columns='seed').groupby(['model', 'method', 'alpha'], sort=False).agg(['mean', 'std'])
    summ.round(4).to_csv(os.path.join(out_dir, 'conformal_summary.csv'))
    rows.to_csv(os.path.join(out_dir, 'conformal_per_seed.csv'), index=False)
    show = ['coverage', 'cov_ASD', 'cov_TC', 'cov_F', 'cov_M', 'decided', 'refer', 'empty', 'acc_decided']
    print(rows.groupby(['model', 'method', 'alpha'], sort=False)[show].mean().round(3).to_string())
    print(rows.groupby(['model', 'method', 'alpha'], sort=False)[['cov_F_ASD', 'cov_F_TC']].mean().round(3).to_string())
    cs = curve.groupby(['model', 'coverage'], sort=False).acc.agg(['mean', 'std']).round(4)
    cs.to_csv(os.path.join(out_dir, 'selective_curve_leakfree.csv'))
    print(curve[curve.coverage.isin([0.3, 0.5, 0.7, 1.0])].groupby(['model', 'coverage'], sort=False)
          .acc.agg(['mean', 'std']).round(3).unstack().to_string())
    rs = rule.drop(columns='seed').groupby(['model', 'target'], sort=False).agg(['mean', 'std']).round(4)
    rs.to_csv(os.path.join(out_dir, 'selective_rule_leakfree.csv'))
    print(rs[[('coverage', 'mean'), ('acc', 'mean'), ('acc', 'std')]].to_string())
    check.to_csv(os.path.join(out_dir, 'repro_check.csv'), index=False)
    # paired comparisons at 50 % coverage vs the leak-free baseline
    w = curve[curve.coverage == 0.5].pivot(index='seed', columns='model', values='acc')
    for fam in D.FAMILIES:
        d = (w[fam] - w['baseline (leak-free)']).to_numpy()
        print(f'acc@50% {fam} - baseline: {d.mean():+.3f}, {int((d > 0).sum())}/5 seeds, p = {D.paired_t(d):.3f}')

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e4e3df', 'axes.axisbelow': True})
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    c = rows[(rows.model == 'S+T+H (c)')]
    keys = [('cov_ASD', 'ASD'), ('cov_TC', 'TC'), ('cov_F_ASD', 'female\nASD'), ('cov_F_TC', 'female\nTC')]
    width = 0.25
    for i, meth in enumerate(METHODS):
        d = c[(c.method == meth) & (c.alpha == 0.10)]
        ax[0].bar(np.arange(4) + (i - 1) * width, [d[k].mean() for k, _ in keys], width,
                  yerr=[d[k].std() for k, _ in keys], label=meth, color=['#9ec5f4', '#1baf7a', '#6250d6'][i],
                  error_kw=dict(lw=0.8))
    ax[0].axhline(0.9, color='#0b0b0b', lw=1, ls='--')
    ax[0].set_xticks(range(4), [l for _, l in keys])
    ax[0].set_ylim(0.6, 1.0)
    ax[0].set_ylabel('Validation coverage (target .90)')
    ax[0].legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax[0].set_title('a  Who keeps the guarantee? (c), α = .10', loc='left')
    for fam in D.FAMILIES:
        d = rows[(rows.model == fam) & (rows.method == 'class')].groupby('alpha')[['decided', 'acc_decided']].mean()
        ax[1].plot(d.decided * 100, d.acc_decided, 'o-', color=D.COLORS[fam], label=fam)
        for a, r in d.iterrows():
            if fam == 'S+T+H (c)':
                ax[1].annotate(f'α={a:.2f}', (r.decided * 100, r.acc_decided), textcoords='offset points',
                               xytext=(4, -10), fontsize=7)
    ax[1].set_xlabel('Decided (single-label sets, %)')
    ax[1].set_ylabel('Accuracy on decided subjects')
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title('b  Class-conditional conformal', loc='left')
    for name in ['baseline (leak-free)'] + list(D.FAMILIES):
        d = curve[curve.model == name].groupby('coverage').acc.agg(['mean', 'std'])
        ax[2].plot(d.index * 100, d['mean'], color=D.COLORS[name], lw=1.6, label=name)
        ax[2].fill_between(d.index * 100, d['mean'] - d['std'], d['mean'] + d['std'], color=D.COLORS[name],
                           alpha=.12, lw=0)
    ax[2].set_xlim(100, 10)
    ax[2].set_xlabel('Coverage: most confident subjects labeled (%)')
    ax[2].set_ylabel('Validation accuracy')
    ax[2].legend(frameon=False, fontsize=8, loc='upper left')
    ax[2].set_title('c  Selective prediction, leak-free', loc='left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(fig_dir, f'fig_dy_conformal.{ext}'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
