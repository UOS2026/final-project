"""Summarise the validation grid.  Usage: python -I summarize_grid.py <val_grid.csv>"""
import sys

import pandas as pd

pd.set_option('display.width', 220)
g = pd.read_csv(sys.argv[1])
g['imp_full'] = g.imp + '/' + g.fit_on
key = ['feat', 'imp_full', 'model', 'hp']
agg = g.groupby(key).agg(val_auc=('val_auc', 'mean'), auc_sd=('val_auc', 'std'),
                         val_acc=('val_acc', 'mean'), acc_sd=('val_acc', 'std'), n=('seed', 'size')).reset_index()
assert (agg.n == 5).all()
print('configs', len(agg))
print('\nTop 25 by mean val AUROC')
print(agg.sort_values('val_auc', ascending=False).head(25).round(3).to_string(index=False))
print('\nTop 15 by mean val ACC')
print(agg.sort_values('val_acc', ascending=False).head(15).round(3).to_string(index=False))
best = agg.sort_values('val_auc', ascending=False).groupby(['feat', 'imp_full', 'model']).head(1)
for f in sorted(g.feat.unique()):
    t = best[best.feat == f].pivot(index='imp_full', columns='model', values='val_auc')
    print(f'\n[{f}] best-hp val AUROC (imputer x model)')
    print(t.round(3).to_string())
print('\nBest per model (any feat/imp)')
print(agg.sort_values('val_auc', ascending=False).groupby('model').head(1).round(3).to_string(index=False))
print('\nBest per feature set')
print(agg.sort_values('val_auc', ascending=False).groupby('feat').head(1).round(3).to_string(index=False))
