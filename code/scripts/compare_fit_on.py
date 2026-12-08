"""Same configuration, imputer fit on the training rows vs on all rows (label-free): the size of the
transductive effect.  Usage: python -I compare_fit_on.py <results dir>"""
import sys, pandas as pd
res = sys.argv[1]
g = pd.concat([pd.read_csv(f'{res}/val_grid.csv'), pd.read_csv(f'{res}/val_grid_miceclip.csv')])
key = ['feat', 'imp', 'model', 'hp']
for feat in ['F3 clean+ind+derived', 'F4 F3+site_norm', 'F0 baseline']:
    for imp in ['miceclip', 'mice']:
        d = g[(g.feat == feat) & (g.imp == imp) & (g.model == 'rf')]
        t = d.pivot_table(index='hp', columns='fit_on', values='val_auc', aggfunc='mean')
        if 'all' in t:
            t['diff'] = t['all'] - t['train']
            print(f'--- {feat} | {imp} | rf'); print(t.round(3).to_string())
# paired per-seed for the A config with fit_on all
a = g[(g.feat == 'F3 clean+ind+derived') & (g.imp == 'miceclip') & (g.model == 'rf') & (g.hp == '{"leaf": 3, "mf": "sqrt"}')]
print(a.pivot_table(index='seed', columns='fit_on', values='val_auc').round(3))
