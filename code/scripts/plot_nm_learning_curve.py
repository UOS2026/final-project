"""Figure and tables for run_nm_learning_curve.py."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import nm_harness as H

r = pd.concat([pd.read_csv(H.os.path.join(H.OUT, f'learning_curve_{k}.csv')) for k in ('1', '2')])
ps = r.groupby(['table', 'model', 'n', 'seed'])[['auc', 'within']].mean().reset_index()
pd.set_option('display.width', 200)
print(ps.groupby(['table', 'model', 'n'], sort=False).within.mean().round(3).unstack('n').to_string())
# paired differences between the largest and the previous size, bootstrap over seeds is too coarse: report per-seed signs
for tab, a, b in (('ABIDE I', 166, 222), ('ABIDE I', 111, 222), ('inside ABIDE II', 444, 892), ('inside ABIDE II', 222, 892)):
    w = ps[ps.table == tab].pivot_table(index=['model', 'seed'], columns='n', values='auc')
    d = (w[b] - w[a]).groupby('model')
    print(f'{tab}: {a} -> {b}  ' + '  '.join(f'{m}: {v.mean():+.3f} ({(v > 0).sum()}/5 seeds up)' for m, v in d))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
style = {'linear logistic (4 columns)': ('#7f7f7f', 'o', '--'), 'quadratic-IQ GLM': ('#1f77b4', 's', '-'),
         'RF': ('#2ca02c', '^', '-'), 'PCF (fractional)': ('#d62728', 'D', '-')}
for k, tab in enumerate(('ABIDE I', 'inside ABIDE II')):
    for m, (c, mk, ls) in style.items():
        q = ps[(ps.table == tab) & (ps.model == m)].groupby('n').auc.agg(['mean', 'std'])
        ax[k].errorbar(q.index, q['mean'], yerr=q['std'] / np.sqrt(5), color=c, marker=mk, ls=ls, capsize=2, lw=1.4, ms=4, label=m)
    ax[k].set_xscale('log', base=2)
    ax[k].set_xticks(sorted(ps[ps.table == tab].n.unique()))
    ax[k].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[k].set_xlabel('training subjects')
    ax[k].set_title(tab + (' (leak-free inputs, val 222)' if k == 0 else ' (appendix, val 222)'), fontsize=9)
    ax[k].grid(alpha=.3)
ax[0].set_ylabel('validation AUROC (mean of 5 seeds, +- s.e.)')
ax[1].legend(fontsize=7, loc='upper left')
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(H.os.path.join(H.pn.ROOT, 'figures', f'fig_nm_learning_curve.{ext}'), dpi=200)
