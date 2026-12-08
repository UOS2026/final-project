"""Inductive-only summary of the stage-2 validation grid (drops imputers fit on all rows and the
all-subject site z-score F4).  Usage: python -I summarize_inductive.py <results dir>"""
import json, sys, pandas as pd
res = sys.argv[1]
g = pd.concat([pd.read_csv(f'{res}/val_grid.csv'), pd.read_csv(f'{res}/val_grid_miceclip.csv')])
ind = g[(g.fit_on == 'train') & (~g.feat.str.startswith('F4'))]
key = ['feat', 'imp', 'model', 'hp']
a = ind.groupby(key).agg(auc=('val_auc', 'mean'), auc_sd=('val_auc', 'std'), acc=('val_acc', 'mean'),
                         acc_sd=('val_acc', 'std'), n=('seed', 'size')).reset_index()
print('configs (inductive, no F4):', len(a), '| all configs:', g.groupby(key + ['fit_on']).ngroups)
base = g[(g.feat == 'F0 baseline') & (g.imp == 'zero') & (g.model == 'mlp') & (g.hp == '{}')].sort_values('seed')
print('baseline', round(base.val_acc.mean(), 3), round(base.val_auc.mean(), 3))
gi = ind.set_index(key)
def up(r):
    s = gi.loc[tuple(r[k] for k in key)].sort_values('seed')
    return int((s.val_auc.values > base.val_auc.values).sum()), int((s.val_acc.values > base.val_acc.values).sum())
print('\n== best per model (by mean val AUROC) ==')
for m, d in a.groupby('model'):
    r = d.sort_values('auc', ascending=False).iloc[0]
    print(f"{m:4s} {r.feat:22s} {r.imp:9s} {r.hp:34s} acc {r.acc:.3f}+-{r.acc_sd:.3f} auc {r.auc:.3f}+-{r.auc_sd:.3f} up(auc,acc)={up(r)}")
print('\n== best per model (by mean val ACC) ==')
for m, d in a.groupby('model'):
    r = d.sort_values('acc', ascending=False).iloc[0]
    print(f"{m:4s} {r.feat:22s} {r.imp:9s} {r.hp:34s} acc {r.acc:.3f}+-{r.acc_sd:.3f} auc {r.auc:.3f}+-{r.auc_sd:.3f}")
print('\n== F0 baseline features: best AUROC per imputer x model ==')
f0 = a[a.feat == 'F0 baseline'].sort_values('auc', ascending=False).groupby(['imp', 'model']).head(1)
print(f0.pivot(index='imp', columns='model', values='auc').round(3).to_string())
print('\n== best per feature set ==')
print(a.sort_values('auc', ascending=False).groupby('feat').head(1)[['feat', 'imp', 'model', 'acc', 'auc']].round(3).to_string(index=False))
s = json.load(open(f'{res}/result_summary.json'))
print('\ngroups_full', s['groups_full'])
print(json.dumps(s['groups'], indent=0))
