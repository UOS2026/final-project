"""Figure for E2 on the original inputs: validation AUROC vs extra hidden fraction r, one panel per mechanism.

Usage: python -I scripts/make_e2_fig.py results/e2_original figures/fig_e2_robustness_original.pdf
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

out_dir = sys.argv[1]
fig_path = sys.argv[2]
parts = [pd.read_csv(f'{out_dir}/e2_trees.csv')]
try:
    parts.append(pd.read_csv(f'{out_dir}/e2_grape.csv'))
except FileNotFoundError:
    pass
d = pd.concat(parts)
d['method'] = d['method'].str.replace(r' \(.*\)$', '', regex=True)
STY = {  # label, color, marker
    'baseline zero+MLP': ('baseline', '#888888', 'o'),
    'miceclip+RF': ('MICE-clip+RF', '#1f77b4', 's'),
    'missforest+RF': ('MissForest+RF', '#2ca02c', '^'),
    'native NaN+HistGB': ('NaN+HistGB', '#ff7f0e', 'v'),
    'GRAPE': ('GRAPE', '#d62728', 'D'),
}
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.linewidth': 0.6})
fig, axes = plt.subplots(1, 3, figsize=(3.35, 1.5), sharey=True)
none = d[d.mech == 'none']
for ax, (mech, title) in zip(axes, [('mcar', 'MCAR'), ('site', 'site-block'), ('mnar', 'MNAR')]):
    sub = pd.concat([none.assign(mech=mech), d[d.mech == mech]])
    for m, (lab, col, mk) in STY.items():
        s = sub[sub.method == m]
        if s.empty:
            continue
        g = s.groupby('r').val_auc.mean()
        ax.plot(g.index, g.values, color=col, marker=mk, ms=2.5, lw=0.9, label=lab)
    ax.set_title(title, fontsize=7, pad=2)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel('extra hidden $r$', fontsize=6.5, labelpad=1)
    ax.tick_params(labelsize=6, length=2, pad=1)
    ax.grid(alpha=0.25, lw=0.4)
axes[0].set_ylabel('val AUROC', fontsize=6.5, labelpad=1)
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
axes[0].yaxis.set_major_locator(MultipleLocator(0.025))
axes[0].yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=5, fontsize=5.6, frameon=False, bbox_to_anchor=(0.53, 1.0),
           handlelength=1.2, columnspacing=0.6, handletextpad=0.3)
fig.subplots_adjust(left=0.135, right=0.995, bottom=0.24, top=0.80, wspace=0.08)
fig.savefig(fig_path)
fig.savefig(fig_path.replace('.pdf', '.png'), dpi=200)
print(d.groupby(['mech', 'r', 'method']).val_auc.mean().unstack().round(3).to_string())
