"""Result figures (validation only).  Usage: python -I make_result_figs.py <results dir> <fig dir>"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figstyle import ASD, CAT, INK, INK2, SEQ, TC, save, setup

res, out = sys.argv[1], sys.argv[2]
PAPER = len(sys.argv) > 3 and sys.argv[3] == 'paper'
setup()
g = pd.concat([pd.read_csv(os.path.join(res, 'val_grid.csv')), pd.read_csv(os.path.join(res, 'val_grid_miceclip.csv'))])
g['imp_full'] = g.imp + '/' + g.fit_on
key = ['feat', 'imp_full', 'model', 'hp']
a = g.groupby(key).agg(val_auc=('val_auc', 'mean'), auc_sd=('val_auc', 'std'),
                       val_acc=('val_acc', 'mean'), acc_sd=('val_acc', 'std'), n=('seed', 'size')).reset_index()
best = a.sort_values('val_auc', ascending=False).groupby(['feat', 'imp_full', 'model']).head(1)
summary = {'n_configs': int(len(a))}

# ---------------------------------------------------------------- Fig 5: imputer x model heatmap (baseline features)
IMP_ORDER = [('zero/train', 'zero fill (baseline)'), ('none/train', 'native NaN (trees only)'),
             ('mean/train', 'mean'), ('median/train', 'median'), ('knn/train', 'kNN (k=10)'),
             ('mice/train', 'MICE'), ('miceclip/train', 'MICE + clip'),
             ('knn/all', 'kNN  [all subjects]'), ('mice/all', 'MICE  [all subjects]'),
             ('miceclip/all', 'MICE + clip  [all subjects]')]
MODELS = [('lr', 'LogReg'), ('mlp', 'MLP'), ('hgb', 'HistGB'), ('xgb', 'XGBoost'), ('rf', 'RandomForest')]
F = 'F0 baseline'
t = best[best.feat == F].pivot(index='imp_full', columns='model', values='val_auc')
t = t.reindex(index=[k for k, _ in IMP_ORDER], columns=[k for k, _ in MODELS])
fig, ax = plt.subplots(figsize=(6.4, 4.6))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list('seq', SEQ)
vmin, vmax = 0.60, 0.69
im = ax.imshow(t.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
for i in range(t.shape[0]):
    for j in range(t.shape[1]):
        v = t.values[i, j]
        if np.isnan(v):
            ax.text(j, i, '-', ha='center', va='center', color=INK2, fontsize=8)
            continue
        ax.text(j, i, f'{v:.3f}', ha='center', va='center', fontsize=7.5,
                color='white' if (v - vmin) / (vmax - vmin) > 0.55 else INK)
ax.add_patch(plt.Rectangle((0.5, -0.5), 1, 1, fill=False, ec=ASD, lw=2))
ax.axhline(6.5, color=INK, lw=1.2)
ax.set_xticks(range(len(MODELS)), [l for _, l in MODELS])
ax.set_yticks(range(len(IMP_ORDER)), [l for _, l in IMP_ORDER], fontsize=8)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
if PAPER:
    ax.set_title('mean val AUROC (5 seeds), baseline features', loc='left', fontsize=9)
else:
    ax.set_title('Val AUROC, baseline features (best of small HP set, 5 seeds)\n'
                 'orange box = notebook baseline; below the line the imputer also sees val/test features (no labels)',
                 loc='left', fontsize=8.5)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.outline.set_visible(False)
save(fig, out, 'fig5_imputer_x_model')

# ---------------------------------------------------------------- Fig 6: where is the signal (feature groups)
gr = pd.read_csv(os.path.join(res, 'val_groups_rf_inductive.csv'))
s = gr.groupby('subset').agg(auc=('val_auc', 'mean'), sd=('val_auc', 'std'), n=('n_cols', 'first')).reset_index()
full = s.loc[s.subset == 'all features', 'auc'].item()
only = s[s.subset.str.startswith('only: ')].copy()
only['g'] = only.subset.str.replace('only: ', '')
minus = s[s.subset.str.startswith('all minus: ')].copy()
minus['g'] = minus.subset.str.replace('all minus: ', '')
m = only.merge(minus[['g', 'auc', 'sd']], on='g', suffixes=('_only', '_minus')).sort_values('auc_only')
fig, (a0, a1) = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
yy = np.arange(len(m))
a0.barh(yy, m.auc_only - 0.5, left=0.5, xerr=m.sd_only, color=TC, height=0.6, error_kw=dict(ecolor=INK2, lw=1))
a0.axvline(0.5, color=INK2, lw=1, ls='--')
a0.set_yticks(yy, [f'{g} ({n})' for g, n in zip(m.g, m.n)], fontsize=8)
a0.set_xlim(0.4, 0.72)
a0.set_xlabel('val AUROC')
a0.set_title('(a) Train on ONE group only (chance = 0.5)', loc='left')
a1.barh(yy, m.auc_minus - full, color=ASD, height=0.6)
a1.axvline(0, color=INK2, lw=1)
for i, v in enumerate(m.auc_minus - full):
    a1.text(v + (0.002 if v >= 0 else -0.002), i, f'{v:+.3f}', va='center', ha='left' if v >= 0 else 'right',
            fontsize=7.5, color=INK2)
a1.set_xlim(-0.125, 0.03)
a1.set_xlabel(f'change in val AUROC vs all features ({full:.3f})')
a1.set_title('(b) Drop ONE group (RF + MICE, inductive)', loc='left')
save(fig, out, 'fig6_signal_groups')
summary['groups'] = m.set_index('g')[['n', 'auc_only', 'auc_minus']].round(3).to_dict('index')
summary['groups_full'] = round(full, 3)

# ---------------------------------------------------------------- Fig 7: imputation quality on IQ
q = pd.read_csv(os.path.join(res, 'imputation_quality.csv'))
order = ['zero/train', 'mean/train', 'median/train', 'knn/train', 'knn/all', 'mice/train', 'mice/all']
labels = ['zero', 'mean', 'median', 'kNN', 'kNN [all]', 'MICE', 'MICE [all]']
qq = q.groupby(['imp', 'col'])[['medae', 'max_err']].mean().reset_index()
fig, (a0, a1) = plt.subplots(1, 2, figsize=(10, 3.0))
w = 0.26
for k, (c, col) in enumerate(zip(['FIQ', 'VIQ', 'PIQ'], CAT[:3])):
    v = qq[qq.col == c].set_index('imp').reindex(order)
    a0.bar(np.arange(len(order)) + (k - 1) * w, v.medae, width=w - 0.02, color=col, label=c)
    a1.bar(np.arange(len(order)) + (k - 1) * w, v.max_err, width=w - 0.02, color=col, label=c)
for ax in (a0, a1):
    ax.set_xticks(range(len(order)), labels, fontsize=8)
    ax.legend(frameon=False, ncol=3)
a0.set_ylabel('IQ points')
a0.set_title('(a) Median absolute error on hidden IQ values', loc='left')
a1.set_yscale('log')
a1.set_ylabel('IQ points (log)')
a1.set_title('(b) Worst-case error: linear MICE extrapolates wildly', loc='left')
save(fig, out, 'fig7_imputation_quality')
summary['imputation'] = qq.round(2).to_dict('records')

# ---------------------------------------------------------------- Fig 8: progress so far (paired over seeds)
PICK = [
    ('Baseline\n(zero + MLP)', ('F0 baseline', 'zero/train', 'mlp', '{}')),
    ('Best MLP\n(F4, MICE-clip all)', None),
    ('Best inductive\n(F3, MICE-clip, RF)', None),
    ('Best transductive\n(F4, MICE-clip all, RF)', None),
]
def best_of(mask):
    r = a[mask].sort_values('val_auc', ascending=False).iloc[0]
    return (r.feat, r.imp_full, r.model, r.hp)
PICK[1] = (PICK[1][0], best_of(a.model == 'mlp'))
PICK[2] = (PICK[2][0], best_of(~a.imp_full.str.endswith('/all')))
PICK[3] = (PICK[3][0], best_of(a.imp_full.str.endswith('/all')))
base_rows = g.set_index(key).loc[PICK[0][1]].sort_values('seed')
rows = []
for lab, k in PICK:
    r = g.set_index(key).loc[k].sort_values('seed')
    rows.append(dict(label=lab, cfg=' | '.join(k), auc=r.val_auc.mean(), auc_sd=r.val_auc.std(),
                     acc=r.val_acc.mean(), acc_sd=r.val_acc.std(),
                     d_auc=(r.val_auc.values - base_rows.val_auc.values).mean(),
                     seeds_auc_up=int((r.val_auc.values > base_rows.val_auc.values).sum()),
                     d_acc=(r.val_acc.values - base_rows.val_acc.values).mean(),
                     seeds_acc_up=int((r.val_acc.values > base_rows.val_acc.values).sum())))
P = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(7.2, 3.2))
x = np.arange(len(P))
ax.bar(x - 0.19, P.acc, 0.36, yerr=P.acc_sd, color=TC, label='val accuracy', error_kw=dict(ecolor=INK2, lw=1))
ax.bar(x + 0.19, P.auc, 0.36, yerr=P.auc_sd, color=ASD, label='val AUROC', error_kw=dict(ecolor=INK2, lw=1))
for i, r in P.iterrows():
    ax.text(i - 0.19, r.acc + r.acc_sd + 0.004, f'{r.acc:.3f}', ha='center', fontsize=7.5, color=INK2)
    ax.text(i + 0.19, r.auc + r.auc_sd + 0.004, f'{r.auc:.3f}', ha='center', fontsize=7.5, color=INK2)
ax.set_xticks(x, P.label, fontsize=8)
ax.set_ylim(0.55, 0.74)
ax.set_ylabel('mean over seeds 0-4 (+/- sd)')
ax.legend(frameon=False, ncol=2, loc='upper left')
ax.set_title('Validation results so far (test set untouched for our models)', loc='left')
save(fig, out, 'fig8_progress')
summary['progress'] = P.round(4).to_dict('records')
json.dump(summary, open(os.path.join(res, 'result_summary.json'), 'w'), indent=1)
print(P.round(3).to_string(index=False))
print(json.dumps(summary['groups'], indent=1))
