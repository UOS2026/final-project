"""Figure and tables for run_nm_learning_curve.py.

With the argument "ko" the figure gets Korean labels and is saved as fig_nm_learning_curve_ko (for the Korean report).
The figure is drawn at its printed size (one column); the look is shared with the other report figures (report_fig.py).
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import nm_harness as H
import report_fig as R

KO = R.KO
NAME = {'linear logistic (4 columns)': '선형 로지스틱 (4개 열)', 'quadratic-IQ GLM': '2차식 GLM (4개 열)', 'RF': 'RF (모든 열)',
        'PCF (fractional)': 'PCF (모든 열)'}
SHORT = {'linear logistic (4 columns)': 'linear logistic (4 columns)', 'quadratic-IQ GLM': 'quadratic GLM (4 columns)',
         'RF': 'RF (all columns)', 'PCF (fractional)': 'PCF (all columns)'}
TITLE = {'ABIDE I': 'ABIDE I', 'inside ABIDE II': 'ABIDE II 안'}

r = pd.concat([pd.read_csv(H.os.path.join(H.OUT, f'learning_curve_{k}.csv')) for k in ('1', '2')])
ps = r.groupby(['table', 'model', 'n', 'seed'])[['auc', 'within']].mean().reset_index()
pd.set_option('display.width', 200)
print(ps.groupby(['table', 'model', 'n'], sort=False).within.mean().round(3).unstack('n').to_string())
# paired differences between the largest and the previous size, bootstrap over seeds is too coarse: report per-seed signs
for tab, a, b in (('ABIDE I', 166, 222), ('ABIDE I', 111, 222), ('inside ABIDE II', 444, 892), ('inside ABIDE II', 222, 892)):
    w = ps[ps.table == tab].pivot_table(index=['model', 'seed'], columns='n', values='auc')
    d = (w[b] - w[a]).groupby('model')
    print(f'{tab}: {a} -> {b}  ' + '  '.join(f'{m}: {v.mean():+.3f} ({(v > 0).sum()}/5 seeds up)' for m, v in d))

R.setup()
fig, ax = plt.subplots(1, 2, figsize=(R.W, 2.0), sharey=True)
fig.subplots_adjust(left=.13, right=.985, top=.78, bottom=.17, wspace=.1)
style = {'linear logistic (4 columns)': (R.GREY, 'o', (0, (3, 1.5))), 'quadratic-IQ GLM': (R.BLUE, 's', '-'),
         'RF': (R.ORANGE, '^', '-'), 'PCF (fractional)': (R.AQUA, 'D', '-')}
for k, tab in enumerate(('ABIDE I', 'inside ABIDE II')):
    for m, (c, mk, ls) in style.items():
        q = ps[(ps.table == tab) & (ps.model == m)].groupby('n').auc.agg(['mean', 'std'])
        ax[k].errorbar(q.index, q['mean'], yerr=q['std'] / np.sqrt(5), color=c, marker=mk, ls=ls, lw=1.2,
                       ms=4.2 if mk != 'D' else 3.6, mec='white', mew=.6, elinewidth=.7, capsize=0,
                       label=NAME[m] if KO else SHORT[m], zorder=3)
    ns = sorted(ps[ps.table == tab].n.unique())
    ax[k].set_xscale('log', base=2)
    ax[k].set_xlim(ns[0] / 1.16, ns[-1] * 1.16)
    ax[k].set_xticks(ns)
    ax[k].set_xticklabels([str(n) for n in ns])
    ax[k].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[k].set_xlabel('학습 피험자 수' if KO else 'training subjects', labelpad=2)
    ax[k].set_title(TITLE[tab] if KO else tab, pad=3)
    ax[k].grid(axis='y')
ax[0].set_yticks([.55, .60, .65, .70, .75])
ax[0].set_yticklabels(['.55', '.60', '.65', '.70', '.75'])
ax[0].set_ylabel('validation AUROC')
ax[1].tick_params(axis='y', length=0)
h = [matplotlib.lines.Line2D([], [], color=c, marker=mk, ls=ls, lw=1.2, ms=4.2 if mk != 'D' else 3.6, mec='white', mew=.6)
     for c, mk, ls in style.values()]
fig.legend(h, [NAME[m] if KO else SHORT[m] for m in style], loc='upper center', bbox_to_anchor=(.555, 1.005), ncol=2,
           handlelength=2.4, handletextpad=.5, columnspacing=1.4, labelspacing=.25, borderpad=0)
R.save(fig, 'fig_nm_learning_curve')
