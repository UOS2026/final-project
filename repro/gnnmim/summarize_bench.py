"""Compare our Part-1 benchmark runs (bench.py) with the paper's Appendix G tables and test the three claims.

AUC = area under the F1-vs-mu curve on OUR grid mu in {0, .3, .5, .7, .9} (trapezoid / 0.9, so it is on the F1
scale); the paper's AUC is recomputed on the same five points from its Appendix G tables (its Figure 2 uses the
full 0-0.99 grid, so those heatmap values are not directly comparable).
Usage: python -I summarize_bench.py <bench_csv> <paper_json> <out_dir>
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

MUS = [0.0, 0.3, 0.5, 0.7, 0.9]
MAP = {'gnnmim': 'GNNmim', 'gcnmi': 'GNNmi', 'gnnzero': 'GNNzero', 'fp': 'FP'}
PAPER_DS = {'synth_own': 'synthetic', 'synth_auth': 'synthetic', 'air': 'air', 'electric': 'electric',
            'tadpole': 'tadpole'}
DS = ['synth_own', 'synth_auth', 'air', 'electric', 'tadpole']


def auc(f):
    return float(np.trapezoid(f, MUS) / MUS[-1])


def main(csv, pjson, out):
    os.makedirs(out, exist_ok=True)
    r = pd.read_csv(csv)
    paper = json.load(open(pjson))
    main_ = r[(r.restore == 'best') & ((r.conv == 'gcn') | (r.model == 'mlpmim'))]
    m = main_.groupby(['dataset', 'mech', 'model', 'mu']).test_f1.agg(['mean', 'std']).reset_index()

    # 1. long table: ours vs paper per (dataset, mech, model, mu)
    rows = []
    for _, x in m.iterrows():
        pk = '%s|%s' % (PAPER_DS[x.dataset], x.mech)
        pm = MAP.get(x.model)
        pv = paper[pk]['%.2f' % x.mu].get(pm) if pm else np.nan
        rows.append(dict(dataset=x.dataset, mech=x.mech, model=x.model, mu=x.mu, ours=x['mean'], ours_sd=x['std'],
                         paper=pv, diff=x['mean'] - pv if pv is not None else np.nan))
    long = pd.DataFrame(rows)
    long.to_csv(os.path.join(out, 'bench_vs_paper_long.csv'), index=False)

    # 2. AUC table
    arows = []
    for (d, mech, model), g in m.groupby(['dataset', 'mech', 'model']):
        f = g.set_index('mu').loc[MUS, 'mean'].to_numpy()
        pm = MAP.get(model)
        pk = '%s|%s' % (PAPER_DS[d], mech)
        pa = auc([paper[pk]['%.2f' % mu][pm] for mu in MUS]) if pm else np.nan
        arows.append(dict(dataset=d, mech=mech, model=model, auc_ours=auc(f), auc_paper=pa,
                          f1_mu0=f[0], f1_mu09=f[-1]))
    A = pd.DataFrame(arows)
    A['rank_ours'] = A[A.model.isin(MAP)].groupby(['dataset', 'mech']).auc_ours.rank(ascending=False)
    A['rank_paper'] = A[A.model.isin(MAP)].groupby(['dataset', 'mech']).auc_paper.rank(ascending=False)
    A.to_csv(os.path.join(out, 'bench_auc.csv'), index=False)
    print('== AUC (F1-vs-mu, 5-point grid): ours vs paper ==')
    piv = A.pivot_table(index=['dataset', 'mech'], columns='model', values=['auc_ours', 'auc_paper'])
    print(piv.round(3).to_string())

    # 3. claim 2: GNNmim - GNNmi, paired by (dataset, mech, mu, seed)
    p = main_.pivot_table(index=['dataset', 'mech', 'mu', 'seed'], columns='model', values='test_f1')
    p['d_mim_mi'] = p['gnnmim'] - p['gcnmi']
    p['d_mim_zero'] = p['gnnmim'] - p['gnnzero']
    p['d_fp_mi'] = p['fp'] - p['gcnmi']
    p['d_mim_mlp'] = p['gnnmim'] - p['mlpmim']
    cell = p.groupby(['dataset', 'mech', 'mu'])[['d_mim_mi', 'd_mim_zero', 'd_fp_mi', 'd_mim_mlp']].mean()
    cell['paper_d_mim_mi'] = [paper['%s|%s' % (PAPER_DS[d], me)]['%.2f' % mu]['GNNmim']
                              - paper['%s|%s' % (PAPER_DS[d], me)]['%.2f' % mu]['GNNmi'] for d, me, mu in cell.index]
    cell['paper_d_fp_mi'] = [paper['%s|%s' % (PAPER_DS[d], me)]['%.2f' % mu]['FP']
                             - paper['%s|%s' % (PAPER_DS[d], me)]['%.2f' % mu]['GNNmi'] for d, me, mu in cell.index]
    cell.to_csv(os.path.join(out, 'bench_paired_cells.csv'))
    print('\n== mean paired differences per dataset x mech (mu > 0 only) ==')
    pos = p[p.index.get_level_values('mu') > 0]
    for (d, me), g in pos.groupby(level=[0, 1]):
        c = cell.loc[(d, me)]
        c = c[c.index > 0]
        print(f'{d:10s} {me:6s} mim-mi {g.d_mim_mi.mean():+.3f} (cells>0 {int((c.d_mim_mi > 0).sum())}/4, '
              f'paper {c.paper_d_mim_mi.mean():+.3f}) | fp-mi {g.d_fp_mi.mean():+.3f} (paper {c.paper_d_fp_mi.mean():+.3f})'
              f' | mim-zero {g.d_mim_zero.mean():+.3f} | mim-mlp {g.d_mim_mlp.mean():+.3f}')
    for col in ('d_mim_mi', 'd_fp_mi', 'd_mim_mlp'):
        for name, sub in (('all', pos), ('excl. synth_auth', pos.drop('synth_auth', level=0, errors='ignore'))):
            w = wilcoxon(sub[col])
            print(f'{col} over {name} (n={len(sub)} seed-cells, mu>0): mean {sub[col].mean():+.4f}, '
                  f'share>0 {(sub[col] > 0).mean():.2f}, share<0 {(sub[col] < 0).mean():.2f}, Wilcoxon p {w.pvalue:.2g}')

    # 4. sensitivity: released-code weight restoring ('last') and the paper's encoder choice
    s = r[r.model.isin(['gnnmim', 'gcnmi'])].groupby(['dataset', 'mech', 'model', 'conv', 'restore', 'mu']) \
        .test_f1.mean().unstack('mu')
    s['auc'] = [auc(v) for v in s[MUS].to_numpy()]
    s.to_csv(os.path.join(out, 'bench_sensitivity.csv'))
    print('\n== sensitivity (AUC): restore best vs last, GCN vs paper encoder ==')
    print(s['auc'].unstack(['model', 'conv', 'restore']).round(3).to_string())

    # 5. absolute agreement with the paper
    lp = long.dropna(subset=['paper'])
    print('\n== |ours - paper| test F1, mean over mu and mech ==')
    print(lp.assign(ad=lp['diff'].abs()).pivot_table(index='dataset', columns='model', values='ad').round(3)
          .to_string())
    print(lp.pivot_table(index='dataset', columns='model', values='diff').round(3).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:4])
