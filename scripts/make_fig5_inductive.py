"""Fig. 5 (inductive only): validation AUROC for imputer x classifier, on F0 and F3 features.

Inductive = every imputer is fit on the training split of each seed (fit_on == 'train'); the
transductive rows ('all') and F4 (site z-score over all subjects) are excluded (team decision,
2026-11-24). Validation only; no test score is read.
Usage: python -I make_fig5_inductive.py <results dir> <fig dir>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figstyle import ASD, INK, INK2, SEQ, save, setup

res, out = sys.argv[1], sys.argv[2]
setup()
g = pd.concat([pd.read_csv(os.path.join(res, 'val_grid.csv')), pd.read_csv(os.path.join(res, 'val_grid_miceclip.csv'))])
g = g[g.fit_on == 'train']
a = g.groupby(['feat', 'imp', 'model', 'hp']).val_auc.mean().reset_index()
best = a.sort_values('val_auc', ascending=False).groupby(['feat', 'imp', 'model']).head(1)

IMPS = [('zero', 'zero fill'), ('none', 'native NaN'), ('mean', 'mean'), ('median', 'median'),
        ('knn', 'kNN (k=10)'), ('mice', 'MICE'), ('miceclip', 'MICE + clip')]
MODELS = [('lr', 'LogReg'), ('mlp', 'MLP'), ('hgb', 'HistGB'), ('xgb', 'XGB'), ('rf', 'RF')]
PANELS = [('F0 baseline', '(a) F0: notebook features'),
          ('F3 clean+ind+derived', '(b) F3: + clean categories, missing flags, IQ gaps')]
vmin, vmax = 0.60, 0.68
cmap = matplotlib.colors.LinearSegmentedColormap.from_list('seq', SEQ)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), sharey=True)
for ax, (F, title) in zip(axes, PANELS):
    t = best[best.feat == F].pivot(index='imp', columns='model', values='val_auc')
    t = t.reindex(index=[k for k, _ in IMPS], columns=[k for k, _ in MODELS])
    im = ax.imshow(t.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            if np.isnan(v):
                ax.text(j, i, '-', ha='center', va='center', color=INK2, fontsize=7)
                continue
            ax.text(j, i, f'{v:.3f}', ha='center', va='center', fontsize=6.8,
                    color='white' if (v - vmin) / (vmax - vmin) > 0.55 else INK)
    if F == 'F0 baseline':
        ax.add_patch(plt.Rectangle((0.5, -0.5), 1, 1, fill=False, ec=ASD, lw=1.8))
    else:
        i, j = np.unravel_index(np.nanargmax(t.values), t.shape)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
    ax.set_xticks(range(len(MODELS)), [l for _, l in MODELS], fontsize=7.5)
    ax.set_yticks(range(len(IMPS)), [l for _, l in IMPS], fontsize=7.5)
    ax.set_title(title, loc='left', fontsize=8)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7)
fig.savefig(os.path.join(out, 'fig5_inductive.png'), dpi=200, bbox_inches='tight')
fig.savefig(os.path.join(out, 'fig5_inductive.pdf'), bbox_inches='tight')
plt.close(fig)

# single-column version for the 2-page progress report: panel (b) only
F = 'F3 clean+ind+derived'
t = best[best.feat == F].pivot(index='imp', columns='model', values='val_auc')
t = t.reindex(index=[k for k, _ in IMPS], columns=[k for k, _ in MODELS])
fig, ax = plt.subplots(figsize=(3.4, 1.72))
im = ax.imshow(t.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
for i in range(t.shape[0]):
    for j in range(t.shape[1]):
        v = t.values[i, j]
        txt = '-' if np.isnan(v) else f'{v:.3f}'
        col = INK2 if np.isnan(v) else ('white' if (v - vmin) / (vmax - vmin) > 0.55 else INK)
        ax.text(j, i, txt, ha='center', va='center', fontsize=6.3, color=col)
i, j = np.unravel_index(np.nanargmax(t.values), t.shape)
ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.4))
ax.set_xticks(range(len(MODELS)), [l for _, l in MODELS], fontsize=7)
ax.set_yticks(range(len(IMPS)), [l for _, l in IMPS], fontsize=7)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=6.5)
fig.savefig(os.path.join(out, 'fig5_inductive_f3.png'), dpi=200, bbox_inches='tight')
fig.savefig(os.path.join(out, 'fig5_inductive_f3.pdf'), bbox_inches='tight')
plt.close(fig)
print('wrote', os.path.join(out, 'fig5_inductive[_f3].[png|pdf]'))
