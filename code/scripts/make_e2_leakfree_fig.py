"""Figure for E2 on the leak-free inputs: validation AUROC vs extra hidden fraction r, one panel per mechanism.

Usage: python -I scripts/make_e2_leakfree_fig.py results/e2_leakfree figures/fig_e2_robustness_leakfree.pdf
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FormatStrFormatter  # noqa: E402

STY = {  # model: (label, colour, marker)
    'baseline': ('baseline (zero+MLP)', '#888888', 'o'),
    'rf': ('(b) RF', '#2ca02c', '^'),
    'hier': ('hier. Gaussian', '#9467bd', 'D'),
    'a: S+T': ('(a) GLM+pat+RF', '#1f77b4', 's'),
    'c: S+T+H': ('(c) (a)+hier', '#d62728', 'v'),
}


def main(src, fig_path):
    d = pd.read_csv(f'{src}/e2_leakfree_val.csv')
    d = d[d.model.isin(STY)]
    none = d[d.mech == 'none']
    plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.linewidth': 0.6})
    fig, axes = plt.subplots(1, 3, figsize=(3.35, 1.55), sharey=True)
    for ax, (mech, title) in zip(axes, [('mcar', 'MCAR'), ('site', 'site-block'), ('mnar', 'MNAR')]):
        sub = pd.concat([none.assign(mech=mech), d[d.mech == mech]])
        for m, (lab, col, mk) in STY.items():
            g = sub[sub.model == m].groupby('r').val_auc.mean()
            ax.plot(g.index, g.values, color=col, marker=mk, ms=2.5, lw=0.9, label=lab)
        ax.set_title(title, fontsize=7, pad=2)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
        ax.set_xlabel('extra hidden $r$', fontsize=6.5, labelpad=1)
        ax.tick_params(labelsize=6, length=2, pad=1)
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].set_ylabel('val AUROC (leak-free)', fontsize=6.5, labelpad=1)
    axes[0].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=3, fontsize=5.6, frameon=False, bbox_to_anchor=(0.53, 1.01),
               handlelength=1.2, columnspacing=0.8, handletextpad=0.3)
    fig.subplots_adjust(left=0.13, right=0.995, bottom=0.22, top=0.74, wspace=0.08)
    fig.savefig(fig_path)
    fig.savefig(fig_path.replace('.pdf', '.png'), dpi=200)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
